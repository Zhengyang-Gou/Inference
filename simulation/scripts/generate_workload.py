"""Generate a Stage M workload from sampled lengths or an ordered trace slice."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, DecimalException
from fractions import Fraction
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


def read_lengths(
    path: Path, max_context: int, long_prompt_tokens: int, *, preserve_prefix_hashes=False,
    max_prompt_tokens: int | None = None, max_output_tokens: int | None = None,
):
    ordinary, long, _, digest, excluded = _read_trace(
        path, max_context, long_prompt_tokens, preserve_prefix_hashes=preserve_prefix_hashes,
        max_prompt_tokens=max_prompt_tokens, max_output_tokens=max_output_tokens,
    )
    return ordinary, long, digest, excluded


def _read_trace(
    path, max_context, long_prompt_tokens, *, preserve_prefix_hashes, selection=None,
    max_prompt_tokens=None, max_output_tokens=None,
):
    digest = sha256()
    ordinary, long, sequence = [], [], []
    usable = 0
    excluded = {"zero_length": 0, "over_context": 0}
    for name, limit in (("prompt", max_prompt_tokens), ("output", max_output_tokens)):
        if limit is not None:
            if type(limit) is not int or limit <= 0:
                raise ValueError(f"--max-{name}-tokens must be a positive integer")
            excluded[f"over_{name}_limit"] = 0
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
            hashes = []
            if preserve_prefix_hashes:
                if "hash_ids" not in row:
                    raise ValueError(f"{path}:{line_no}: missing hash_ids with --preserve-prefix-hashes")
                hashes = row["hash_ids"]
                if not isinstance(hashes, list) or any(type(value) is not int or value < 0 for value in hashes):
                    raise ValueError(f"{path}:{line_no}: hash_ids must be a list of nonnegative integers")
            if not prompt or not output:
                excluded["zero_length"] += 1
            elif prompt + output > max_context:
                excluded["over_context"] += 1
            elif max_prompt_tokens is not None and prompt > max_prompt_tokens:
                excluded["over_prompt_limit"] += 1
            elif max_output_tokens is not None and output > max_output_tokens:
                excluded["over_output_limit"] += 1
            else:
                index = usable
                usable += 1
                if selection is not None and not selection.start <= index < selection.stop:
                    continue
                sample = prompt, output, tuple(hashes)
                pool = long if prompt >= long_prompt_tokens else ordinary
                pool.append(sample)
                if selection is not None:
                    sequence.append((*sample, row.get("timestamp")))
    if not usable:
        raise ValueError("the trace has no usable token-length pairs for this model")
    if selection is not None and usable < selection.stop:
        raise ValueError(f"{path}: need {selection.stop} usable trace rows for the requested slice, found {usable}")
    if preserve_prefix_hashes and not any(hashes for pool in (ordinary, long) for _, _, hashes in pool):
        raise ValueError(f"{path}: hash_ids are empty for all usable rows with --preserve-prefix-hashes")
    return ordinary, long, sequence, digest.hexdigest(), excluded


def sequential_requests(sequence, duration_ns):
    timestamps = []
    for _, _, _, timestamp in sequence:
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
            break
        value = Fraction(str(timestamp))
        if timestamps and value < timestamps[-1]:
            break
        timestamps.append(value)
    if len(timestamps) == len(sequence) and timestamps[-1] > timestamps[0]:
        first, last = timestamps[0], timestamps[-1]
        # The affine scale cancels the source unit (seconds or milliseconds).
        arrivals = [int((t - first) * (duration_ns - 1) / (last - first)) for t in timestamps]
    else:
        arrivals = [i * duration_ns // len(sequence) for i in range(len(sequence))]
    return [
        RequestConfig(f"req-{i:06d}", arrival, prompt, output, None, hashes)
        for i, (arrival, (prompt, output, hashes, _)) in enumerate(zip(arrivals, sequence, strict=True), 1)
    ]


def theoretical_prefix_hit_rate(requests, block_tokens):
    edges = {}
    hits = 0
    for request in requests:
        parent = 0
        for hash_id in request.prefix_hashes[:request.prompt_tokens // block_tokens]:
            edge = parent, hash_id
            if edge in edges:
                hits += block_tokens
            else:
                edges[edge] = len(edges) + 1
            parent = edges[edge]
    return hits / sum(request.prompt_tokens for request in requests)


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
            prompt, output, hashes = long_rng.choice(long)
        else:
            prompt, output, hashes = ordinary_rng.choice(ordinary)
        requests.append(RequestConfig(f"req-{len(requests) + 1:06d}", arrival, prompt, output, None, hashes))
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
    preserve_hashes = getattr(args, "preserve_prefix_hashes", False)
    block_tokens = getattr(args, "prefix_block_tokens", None)
    if preserve_hashes and block_tokens is None:
        raise ValueError("--preserve-prefix-hashes requires --prefix-block-tokens")
    if block_tokens is not None and block_tokens <= 0:
        raise ValueError("--prefix-block-tokens must be positive")
    duration_ns = time_to_ns(Decimal(args.duration_s), "s", path="--duration-s")
    if not duration_ns:
        raise ValueError("--duration-s must be at least one nanosecond")
    sequential = getattr(args, "sequential_slice", False)
    trace_offset = getattr(args, "trace_offset", 0)
    if trace_offset < 0 or (trace_offset and not sequential):
        raise ValueError("--trace-offset must be nonnegative and requires --sequential-slice")
    selection = None
    if sequential:
        if args.rate_burst or args.long_burst or args.long_fraction is not None:
            raise ValueError("--sequential-slice cannot be combined with --rate-burst, --long-burst, or --long-fraction")
        count = round(Decimal(str(args.rps)) * duration_ns / NS_PER_SECOND)
        if not count:
            raise ValueError("--sequential-slice needs at least one request from round(duration × rps)")
        selection = range(trace_offset, trace_offset + count)
    rates = parse_windows(args.rate_burst, duration_ns, option="--rate-burst")
    lengths = parse_windows(args.long_burst, duration_ns, option="--long-burst", upper=1)

    template_path = args.template.resolve()
    bundle = load_scenario(template_path, stage="M")
    template = bundle.scenario
    if bundle.active_policy.binding_mode != "rank_round_robin" or template.bindings:
        raise ValueError("use a Stage M rank_round_robin template with an empty bindings list")
    prefill = next(instance for deployment in bundle.deployments.values()
                   for instance in deployment.instances if instance.role == "prefill")
    context_limit = bundle.model(prefill.model).max_context_tokens
    max_prompt_tokens = getattr(args, "max_prompt_tokens", None)
    max_output_tokens = getattr(args, "max_output_tokens", None)
    ordinary, long, sequence, trace_hash, excluded = _read_trace(
        args.trace, context_limit, args.long_prompt_tokens, preserve_prefix_hashes=preserve_hashes,
        selection=selection, max_prompt_tokens=max_prompt_tokens, max_output_tokens=max_output_tokens,
    )
    if sequential:
        requests = sequential_requests(sequence, duration_ns)
        baseline = len(long) / len(requests)
    else:
        requests, baseline = make_requests(args, ordinary, long, duration_ns, rates, lengths)
    source = args.source or str(args.trace.resolve())
    workload = WorkloadConfig(
        id="sequential-slice" if sequential else "marked-poisson",
        source=SourceRef("synthetic", f"empirical token pairs from {source} (sha256 {trace_hash})"),
        seed=args.seed, time_unit="ns", arrival_model="explicit",
        slo=bundle.active_workload.slo, requests=tuple(requests),
        description=(
            "Consecutive usable trace rows with arrivals scaled to the injection window."
            if sequential else "Piecewise Poisson arrivals with sampled input/output token pairs and trace prefixes."
            if preserve_hashes else
            "Piecewise Poisson arrivals with sampled input/output token pairs and cold prefixes."
        ),
        prefix_block_tokens=block_tokens,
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
        "generator": "sequential_slice" if sequential else "marked_poisson",
        "seed": args.seed, "duration_ns": duration_ns,
        "rps": args.rps, "rate_bursts": [asdict(window) for window in rates],
        "long_prompt_tokens": args.long_prompt_tokens, "long_fraction": baseline,
        "long_bursts": [asdict(window) for window in lengths],
        "source": source, "source_sha256": trace_hash, "template": str(template_path),
        "pools": {"ordinary": len(ordinary), "long": len(long), "excluded": excluded},
        "requests": len(requests), "long_requests": sum(r.prompt_tokens >= args.long_prompt_tokens for r in requests),
        "prompt_tokens": sum(r.prompt_tokens for r in requests),
        "output_tokens": sum(r.max_output_tokens for r in requests), "prefix_model": "trace" if preserve_hashes else "cold",
        **({"prefix_block_tokens": block_tokens} if block_tokens is not None else {}),
    }
    if max_prompt_tokens is not None:
        manifest["max_prompt_tokens"] = max_prompt_tokens
    if max_output_tokens is not None:
        manifest["max_output_tokens"] = max_output_tokens
    if sequential:
        manifest["trace_offset"] = trace_offset
        manifest["effective_rps"] = len(requests) * NS_PER_SECOND / duration_ns
        if preserve_hashes:
            manifest["theoretical_prefix_hit_rate"] = theoretical_prefix_hit_rate(requests, block_tokens)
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
    parser.add_argument("--trace", type=Path, required=True, help="JSONL trace with input_length and output_length")
    parser.add_argument("--sequential-slice", action="store_true", help="keep a consecutive slice of usable trace rows")
    parser.add_argument("--trace-offset", type=int, default=0, help="number of usable rows to skip in sequential mode")
    parser.add_argument("--preserve-prefix-hashes", action="store_true", help="copy sampled trace rows' hash_ids")
    parser.add_argument("--prefix-block-tokens", type=int, help="number of tokens per trace hash block")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for the generated scenario")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Stage M rank_round_robin scenario")
    parser.add_argument("--source", help="provenance URL or label for the length trace")
    parser.add_argument("--seed", type=int, default=29, help="workload generation seed")
    parser.add_argument("--duration-s", required=True, help="length of the open-loop injection window in seconds")
    parser.add_argument("--rps", type=float, required=True, help="baseline request rate per second")
    parser.add_argument("--rate-burst", nargs=3, action="append", default=[], metavar=("START_S", "END_S", "RPS"),
                        help="replace the rate in a half-open window; repeatable")
    parser.add_argument("--max-prompt-tokens", type=int, help="drop trace rows above this input length")
    parser.add_argument("--max-output-tokens", type=int, help="drop trace rows above this output length")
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
