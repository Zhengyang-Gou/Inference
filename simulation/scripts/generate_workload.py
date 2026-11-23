"""Generate a Stage M workload with Poisson arrivals and empirical token lengths."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, DecimalException
from hashlib import sha256
import json
import math
from os.path import relpath
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from inference_sim.config import RequestConfig, SourceRef, WorkloadConfig, load_config, load_scenario
from inference_sim.contracts import SimulationError, time_to_ns
from inference_sim.metrics.runinfo import write_json


DEFAULT_TEMPLATE = (
    Path(__file__).resolve().parents[1] / "configs/scenarios/qwen3-235b-64gpu-rank-round-robin.json"
)
NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class Window:
    start_ns: int
    end_ns: int
    value: float


def parse_windows(specs, duration_ns: int, *, option: str, upper: float = math.inf) -> list[Window]:
    windows = []
    for start, end, value in specs:
        first = time_to_ns(Decimal(start), "s", path=option)
        last = time_to_ns(Decimal(end), "s", path=option)
        number = float(value)
        if not 0 <= first < last <= duration_ns:
            raise ValueError(f"{option} requires 0 <= START < END <= duration")
        if not math.isfinite(number) or not 0 <= number <= upper:
            raise ValueError(f"{option} value must be finite and in range [0, {upper:g}]")
        windows.append(Window(first, last, number))
    windows.sort(key=lambda window: window.start_ns)
    if any(current.end_ns > following.start_ns for current, following in zip(windows, windows[1:])):
        raise ValueError(f"{option} windows cannot overlap")
    return windows


def read_lengths(path: Path, max_context: int, long_prompt_tokens: int):
    digest = sha256()
    ordinary, long = [], []
    excluded = {"zero_length": 0, "over_context": 0}
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                prompt, output = row["input_length"], row["output_length"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: expected a JSONL row with input_length and output_length") from exc
            if any(type(count) is not int or count < 0 for count in (prompt, output)):
                raise ValueError(f"{path}:{line_no}: token lengths must be nonnegative integers")
            if not prompt or not output:
                excluded["zero_length"] += 1
            elif prompt + output > max_context:
                excluded["over_context"] += 1
            elif prompt >= long_prompt_tokens:
                long.append((prompt, output))
            else:
                ordinary.append((prompt, output))
    if not ordinary and not long:
        raise ValueError("the trace has no usable token-length pairs for this model")
    return ordinary, long, digest.hexdigest(), excluded


def arrival_times(rng: Random, duration_ns: int, rate: float, overrides: list[Window]):
    start = 0
    for override in [*overrides, Window(duration_ns, duration_ns, 0)]:
        for interval in (Window(start, override.start_ns, rate), override):
            if interval.start_ns >= interval.end_ns or not interval.value:
                continue
            width = (interval.end_ns - interval.start_ns) / NS_PER_SECOND
            elapsed = rng.expovariate(interval.value)
            while elapsed < width:
                offset = min(int(elapsed * NS_PER_SECOND), interval.end_ns - interval.start_ns - 1)
                yield interval.start_ns + offset
                elapsed += rng.expovariate(interval.value)
        start = override.end_ns


def make_requests(args, ordinary, long, duration_ns, rate_windows, length_windows):
    arrival_rng = Random(args.seed)
    class_rng = Random(f"{args.seed}:length-class")
    ordinary_rng = Random(f"{args.seed}:ordinary")
    long_rng = Random(f"{args.seed}:long")
    baseline = len(long) / (len(ordinary) + len(long))
    if args.long_fraction is not None:
        baseline = args.long_fraction
    fractions = [baseline, *(window.value for window in length_windows)]
    if (not long and any(value > 0 for value in fractions)
            or not ordinary and any(value < 1 for value in fractions)):
        raise ValueError("the requested long fraction requires a length pool that is empty")

    windows = iter(length_windows)
    current = next(windows, None)
    requests = []
    for arrival in arrival_times(arrival_rng, duration_ns, args.rps, rate_windows):
        while current is not None and arrival >= current.end_ns:
            current = next(windows, None)
        fraction = current.value if current is not None and arrival >= current.start_ns else baseline
        if class_rng.random() < fraction:
            prompt, output = long_rng.choice(long)
        else:
            prompt, output = ordinary_rng.choice(ordinary)
        requests.append(RequestConfig(f"req-{len(requests) + 1:06d}", arrival, prompt, output, None))
    if not requests:
        raise ValueError("the schedule generated no requests; increase the rate or duration")
    return requests, baseline


def generate(args: argparse.Namespace) -> Path:
    output = args.out_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(args.rps) or args.rps < 0:
        raise ValueError("--rps must be finite and nonnegative")
    if args.long_prompt_tokens < 1:
        raise ValueError("--long-prompt-tokens must be positive")
    if args.long_fraction is not None and not 0 <= args.long_fraction <= 1:
        raise ValueError("--long-fraction must be in [0, 1]")
    duration_ns = time_to_ns(Decimal(args.duration_s), "s", path="--duration-s")
    if not duration_ns:
        raise ValueError("--duration-s must be at least one nanosecond")
    rates = parse_windows(args.rate_burst, duration_ns, option="--rate-burst")
    lengths = parse_windows(args.long_burst, duration_ns, option="--long-burst", upper=1)

    template_path = args.template.resolve()
    bundle = load_scenario(template_path, stage="M")
    template = bundle.scenario
    if bundle.active_policy.binding_mode not in ("window", "rank_round_robin") or template.bindings:
        raise ValueError("use a Stage M template with rank_round_robin or window and no fixed bindings")
    prefill = next(instance for deployment in bundle.deployments.values()
                   for instance in deployment.instances if instance.role == "prefill")
    context_limit = bundle.model(prefill.model).max_context_tokens
    ordinary, long, trace_hash, excluded = read_lengths(args.trace, context_limit, args.long_prompt_tokens)
    requests, baseline = make_requests(args, ordinary, long, duration_ns, rates, lengths)
    source = args.source or str(args.trace.resolve())
    workload = WorkloadConfig(
        id="marked-poisson",
        source=SourceRef("synthetic", f"empirical token pairs from {source} (sha256 {trace_hash})"),
        seed=args.seed, time_unit="ns", arrival_model="explicit",
        slo=bundle.active_workload.slo, requests=tuple(requests),
        description="Piecewise Poisson arrivals with sampled input/output token pairs and cold prefixes.",
    )
    includes = []
    for include in template.includes:
        path = (template_path.parent / include).resolve()
        config = load_config(path)
        if isinstance(config, WorkloadConfig) and config.id == template.workload:
            includes.append("workload.json")
        else:
            includes.append(relpath(path, output))
    profile = template.compute_profile
    if profile is not None:
        profile = relpath((template_path.parent / profile).resolve(), output)
    scenario = replace(
        template, id=f"{template.id}-generated", includes=tuple(includes), workload=workload.id,
        compute_profile=profile,
    )
    manifest = {
        "generator": "marked_poisson", "seed": args.seed, "duration_ns": duration_ns,
        "rps": args.rps, "rate_bursts": [asdict(window) for window in rates],
        "long_prompt_tokens": args.long_prompt_tokens, "long_fraction": baseline,
        "long_bursts": [asdict(window) for window in lengths],
        "source": source, "source_sha256": trace_hash, "template": str(template_path),
        "pools": {"ordinary": len(ordinary), "long": len(long), "excluded": excluded},
        "requests": len(requests), "long_requests": sum(r.prompt_tokens >= args.long_prompt_tokens for r in requests),
        "prompt_tokens": sum(r.prompt_tokens for r in requests),
        "output_tokens": sum(r.max_output_tokens for r in requests), "prefix_model": "cold",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".workload-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        write_json(scratch / "workload.json", workload.to_document())
        write_json(scratch / "scenario.json", scenario.to_document())
        write_json(scratch / "workload_manifest.json", manifest)
        load_scenario(scratch / "scenario.json", stage="M")
        if output.exists():
            raise FileExistsError(output)
        scratch.rename(output)
    return output / "scenario.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Bailian JSONL with input_length and output_length")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for the generated scenario")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Stage M rank-based scenario")
    parser.add_argument("--source", help="provenance URL or label for the length trace")
    parser.add_argument("--seed", type=int, default=29, help="workload generation seed")
    parser.add_argument("--duration-s", required=True, help="length of the open-loop injection window in seconds")
    parser.add_argument("--rps", type=float, required=True, help="baseline request rate per second")
    parser.add_argument("--rate-burst", nargs=3, action="append", default=[], metavar=("START_S", "END_S", "RPS"),
                        help="replace the rate in a half-open window; repeatable")
    parser.add_argument("--long-prompt-tokens", type=int, default=8192, help="minimum input length of the long pool")
    parser.add_argument("--long-fraction", type=float, help="baseline probability of drawing from the long pool")
    parser.add_argument("--long-burst", nargs=3, action="append", default=[],
                        metavar=("START_S", "END_S", "FRACTION"),
                        help="replace the long-input probability in a half-open window; repeatable")
    args = parser.parse_args()
    try:
        print(generate(args))
    except (OSError, ValueError, DecimalException, SimulationError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
