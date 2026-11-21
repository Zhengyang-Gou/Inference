"""Convert Mooncake FAST'25 Conversation JSONL to an explicit stage M scenario."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

from inference_sim.config import (
    BindingConfig,
    RequestConfig,
    SourceRef,
    WorkloadConfig,
    load_config,
    load_scenario,
)
from inference_sim.contracts import SimulationError, time_to_ns
from inference_sim.metrics.runinfo import write_json


DEFAULT_TEMPLATE = Path(__file__).resolve().parents[1] / "configs/scenarios/qwen3-235b-64gpu-ready.json"


@dataclass(frozen=True, order=True)
class TraceRequest:
    timestamp_ms: int
    line: int
    prompt_tokens: int
    output_tokens: int


def read_window(
    path: Path, *, start_ms: int, end_ms: int | None, max_requests: int | None,
) -> tuple[list[TraceRequest], str]:
    digest = sha256()
    window = []
    with path.open("rb") as source:
        for line_no, raw in enumerate(source, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                timestamp, prompt, output = (row[key] for key in ("timestamp", "input_length", "output_length"))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid Mooncake request") from exc
            if type(timestamp) is not int or timestamp < 0:
                raise ValueError(f"{path}:{line_no}: timestamp must be a nonnegative integer in ms")
            if type(prompt) is not int or type(output) is not int or min(prompt, output) < 1:
                raise ValueError(f"{path}:{line_no}: input_length and output_length must be positive integers")
            if timestamp >= start_ms and (end_ms is None or timestamp < end_ms):
                window.append(TraceRequest(timestamp, line_no, prompt, output))
    window.sort()
    if not window:
        raise ValueError("the selected time window has no requests")
    return window[:max_requests], digest.hexdigest()


def adapt(args: argparse.Namespace) -> Path:
    if args.start_ms < 0 or (args.end_ms is not None and args.end_ms <= args.start_ms):
        raise ValueError("use a nonnegative start and an end after it")
    if args.max_requests is not None and args.max_requests < 1:
        raise ValueError("--max-requests must be positive")
    rate_scale = Decimal(args.rate_scale)
    if not rate_scale.is_finite() or rate_scale <= 0:
        raise ValueError("--rate-scale must be finite and positive")

    output = args.out_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    template_path = args.template.resolve()
    bundle = load_scenario(template_path, stage="M")
    template = bundle.scenario
    pairs = {(binding.prefill_instance, binding.decode_instance) for binding in template.bindings}
    if bundle.active_policy.binding_mode != "fixed" or len(pairs) != 1:
        raise ValueError("the template must specify a single fixed P/D pair")
    prefill, decode = pairs.pop()
    max_context = bundle.model(bundle.instance(prefill).model).max_context_tokens

    rows, sha = read_window(args.trace, start_ms=args.start_ms, end_ms=args.end_ms,
                            max_requests=args.max_requests)
    origin = rows[0].timestamp_ms
    requests = []
    for row in rows:
        if row.prompt_tokens + row.output_tokens > max_context:
            raise ValueError(f"{args.trace}:{row.line}: prompt plus output exceeds {max_context} tokens")
        request = f"mc-{row.line:06d}"
        arrival = time_to_ns(Decimal(row.timestamp_ms - origin) / rate_scale,
                             "ms", path=f"workload.{request}.arrival")
        requests.append(RequestConfig(request, arrival, row.prompt_tokens, row.output_tokens, None))

    source = args.source or str(args.trace.resolve())
    workload = WorkloadConfig(
        id="mooncake-conversation", source=SourceRef("derived", f"{source} (sha256 {sha})"),
        seed=template.seed, time_unit="ns", arrival_model="explicit",
        slo=bundle.active_workload.slo, requests=tuple(requests),
        description="Mooncake FAST'25 production conversation requests replayed with cold prefixes.",
    )
    includes = []
    for include in template.includes:
        path = template_path.parent / include
        config = load_config(path)
        if isinstance(config, WorkloadConfig) and config.id == template.workload:
            includes.append("workload.json")
        else:
            includes.append(relpath(path.resolve(), output))
    profile = template.compute_profile
    if profile is not None:
        profile = relpath((template_path.parent / profile).resolve(), output)
    scenario = replace(
        template, id=f"{template.id}-mooncake", includes=tuple(includes), workload=workload.id,
        bindings=tuple(BindingConfig(request.id, prefill, decode) for request in requests),
        compute_profile=profile,
    )
    manifest = {
        "source": source,
        "sha256": sha,
        "template": str(template_path),
        "window_start_ms": args.start_ms,
        "window_end_ms_exclusive": args.end_ms,
        "max_requests": args.max_requests,
        "first_timestamp_ms": origin,
        "last_timestamp_ms": rows[-1].timestamp_ms,
        "rate_scale": str(rate_scale),
        "requests": len(requests),
        "prompt_tokens": sum(request.prompt_tokens for request in requests),
        "output_tokens": sum(request.max_output_tokens for request in requests),
        "first_trace_line": rows[0].line,
        "last_trace_line": rows[-1].line,
        "prefix_model": "cold",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mooncake-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        write_json(scratch / "workload.json", workload.to_document())
        write_json(scratch / "scenario.json", scenario.to_document())
        write_json(scratch / "trace_manifest.json", manifest)
        load_scenario(scratch / "scenario.json", stage="M")
        if output.exists():
            raise FileExistsError(output)
        scratch.rename(output)
    return output / "scenario.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Mooncake Conversation JSONL")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for the replay scenario")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="fixed stage M scenario JSON/YAML")
    parser.add_argument("--source", help="provenance URL or label for the input trace")
    parser.add_argument("--start-ms", type=int, default=0, help="inclusive trace start")
    parser.add_argument("--end-ms", type=int, help="exclusive trace end")
    parser.add_argument("--max-requests", type=int, help="take the first N requests in the selected window")
    parser.add_argument("--rate-scale", default="1",
                        help="replay arrival rate multiplier; 2 halves all inter-arrival times")
    args = parser.parse_args()
    try:
        print(adapt(args))
    except (OSError, ValueError, DecimalException, SimulationError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
