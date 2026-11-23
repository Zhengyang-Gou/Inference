"""Application entry point: run one scenario end to end.

    python -m inference_sim run --scenario configs/scenarios/<name>.yaml \\
        --run-dir <dir> --build-dir <dir> [--stage G]

The command writes a configuration snapshot, per-request and per-token records,
and a summary.  It exits non-zero when a request did not finish: an incomplete
run must never look like a successful one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random

from .bridge import FlowEngine, UnifiedClock, load_default_library
from .cluster import build_layout
from .communication import CommunicationManager, load_planner_library
from .config import BindingConfig, load_scenario
from .execution import ComputeProfile, load_compute_profile
from .kv import KvGeometry
from .network import GatePolicy, KvStartGate, NetworkObserver
from .metrics import EventLog, write_json
from .prediction import LatencyPredictor, RequestPlan, build_snapshot
from .requests import FixedBindingPipeline, RequestSpec, build_instance_runtimes
from .resources import MemoryLedger


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _profile(path: Path | None) -> ComputeProfile:
    if path is None:
        path = Path(__file__).resolve().parents[2] / "profiles" / "compute" / "linear-synthetic.json"
    return load_compute_profile(_read_json(path))


def run(args: argparse.Namespace) -> int:
    scenario_path = Path(args.scenario).resolve()
    run_dir = Path(args.run_dir).resolve()
    build_dir = Path(args.build_dir).resolve()
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)

    bundle = load_scenario(scenario_path, stage=getattr(args, "stage", None))
    stage_m = bundle.stage == "M"
    predict = getattr(args, "predict", False)
    summary_only = getattr(args, "summary_only", None)
    if summary_only is None:
        summary_only = stage_m and not predict
    if summary_only and (not stage_m or predict):
        raise SystemExit("--summary-only requires Stage M without --predict")
    compact_kv_telemetry = getattr(args, "compact_kv_telemetry", None)
    if compact_kv_telemetry is None:
        compact_kv_telemetry = summary_only
    collect_kv_details = not compact_kv_telemetry
    max_clock_steps = getattr(args, "max_clock_steps", None)
    if max_clock_steps is None:
        max_clock_steps = 100_000_000 if stage_m else 1_000_000
    if max_clock_steps < 1:
        raise SystemExit("--max-clock-steps requires a positive integer")

    kv_after_prefill = getattr(args, "kv_after_prefill", False)
    if kv_after_prefill and (bundle.active_policy.kv_gate_mode != "ready"
                             or getattr(args, "gate_window_ns", None)):
        raise SystemExit("--kv-after-prefill requires ready mode without a KV gate")
    layout = build_layout(bundle)
    profile_path = Path(args.profile).resolve() if args.profile else None
    if profile_path is None and bundle.scenario.compute_profile:
        profile_path = (scenario_path.parent / bundle.scenario.compute_profile).resolve()
    profile = _profile(profile_path)

    bridge_lib = load_default_library(build_dir)
    planner_lib = load_planner_library(build_dir)

    fabric = layout.fabric
    engine = FlowEngine(bridge_lib, device_count=len(fabric.devices), npu_count=fabric.npu_count)
    if stage_m and not (engine.supports_flow_batches and engine.supports_completion_batches):
        engine.destroy()
        raise SystemExit(f"Stage M requires a flowSim bridge with batch support. Rebuild the library at {bridge_lib}.")
    fabric.start(engine)
    log = None if summary_only else EventLog(run_id=f"run-{run_dir.name}", config_digest=bundle.digest)
    if log is not None:
        log.begin_run(payload={"scenario": scenario_path.name, "stage": bundle.stage})
    engine.ledger.retain_records = not summary_only
    clock = UnifiedClock(engine, log=log, flow_prefix="g", collect_details=not summary_only)
    manager = CommunicationManager(clock=clock, layout=layout, library_path=planner_lib)

    domains = {name: domain.capacity_bytes for name, domain in layout.memory_domains.items()}
    ledger = MemoryLedger(domains)

    bindings = {item.request: item for item in bundle.scenario.bindings}
    policy = bundle.active_policy
    joint = policy.binding_mode == "window"
    round_robin = policy.binding_mode == "rank_round_robin"
    decode_shuffle_seed = getattr(args, "decode_shuffle_seed", None)
    if decode_shuffle_seed is not None and not round_robin:
        raise SystemExit("--decode-shuffle-seed requires rank_round_robin binding")
    current_stage = bundle.stage in ("K", "L", "M")
    deploy = tuple(bundle.instance(item.value) for item in layout.instances)
    if joint or round_robin:
        if bindings:
            raise SystemExit(f"{policy.binding_mode} requires an empty scenario.bindings list")
        prefill_instance = next((item for item in deploy if item.role == "prefill"), None)
        decode_instance = next((item for item in deploy if item.role == "decode"), None)
        if prefill_instance is None or decode_instance is None:
            raise SystemExit(f"{policy.binding_mode} requires prefill and decode instances")
    else:
        if not bindings:
            raise SystemExit("scenario has no fixed P/D bindings; stage G requires them")
        first = next(iter(bindings.values()))
        prefill_instance = bundle.instance(first.prefill_instance)
        decode_instance = bundle.instance(first.decode_instance)
        if not current_stage and any((item.prefill_instance, item.decode_instance)
                != (prefill_instance.id, decode_instance.id) for item in bindings.values()):
            raise SystemExit("stage G runs one fixed P/D pair per process")
    model = bundle.model(prefill_instance.model)
    instances = deploy if current_stage else (prefill_instance, decode_instance)
    if any(item.model != model.id or item.parallel.tp != prefill_instance.parallel.tp
           for item in instances):
        raise SystemExit("P/D instances must share a model and tensor-parallel layout")
    prefill_id, decode_id = prefill_instance.id, decode_instance.id

    geometry = KvGeometry.from_model(model, shards=prefill_instance.parallel.tp)
    runtimes = build_instance_runtimes(
        instances, manager=manager, ledger=ledger, geometry=geometry, model=model, profile=profile,
    )
    prefill_runtime = runtimes[prefill_id]
    decode_runtime = runtimes[decode_id]
    gate = None
    scheduler = None
    gate_mode = getattr(args, "gate_mode", "fifo") or "fifo"
    gate_window = getattr(args, "gate_window_ns", None)
    if current_stage and gate_window is None:
        from .contracts import time_to_ns

        gate_mode = policy.kv_gate_mode
        if gate_mode != "ready":
            gate_window = time_to_ns(policy.kv_budget_window_ms, "ms")
    gate_policy = None
    observer = NetworkObserver(engine, layout)
    if summary_only:
        from .metrics.moe_traffic import CompactTraffic

        compact_traffic = CompactTraffic(manager, observer, run_dir / "progress.json")
    if gate_window:
        explicit_gate = bool(getattr(args, "gate_window_ns", None))
        gate_policy = GatePolicy(
            window_ns=gate_window,
            safety_margin_milli=args.gate_safety_milli if explicit_gate else round(policy.kv_safety_margin * 1000),
            collective_reserve_milli=args.gate_reserve_milli,
            max_concurrent_flows=args.gate_concurrency if explicit_gate else policy.kv_concurrency,
        )
        gate = KvStartGate(observer, gate_policy, on_start=lambda block: None,
                           collect_details=collect_kv_details)

    pipeline = FixedBindingPipeline(
        clock=clock,
        layout=layout,
        model=model,
        geometry=geometry,
        prefill=prefill_runtime,
        decode=decode_runtime,
        log=log,
        gate=gate,
        runtimes=runtimes,
        kv_after_prefill=kv_after_prefill,
        kv_block_bytes=policy.kv_block_bytes,
        ep_batching=bundle.scenario.ep_batching,
        fixed_binding_label=policy.binding_mode if round_robin else "fixed",
    )

    workload = bundle.active_workload
    timeout_ns = getattr(args, "request_timeout_ns", None)
    joint_binder = None
    if joint or (gate is not None and gate_mode == "slo"):
        default_slo = bundle.slos.get(workload.slo)
        if default_slo is None:
            raise SystemExit("window scheduling and SLO ordering require a default workload SLO")
        request_limits = {
            request.id: (bundle.slos[request.slo or workload.slo].ttft_ns,
                         bundle.slos[request.slo or workload.slo].itl_ns)
            for request in workload.requests
        }

    def make_predictor() -> LatencyPredictor:
        return LatencyPredictor(
            layout=layout, model=model, profile=profile,
            prefill=prefill_instance, decode=decode_instance, build_dir=build_dir,
            gate_policy=gate_policy, instances=instances if current_stage else None,
            kv_after_prefill=kv_after_prefill,
            kv_block_bytes=policy.kv_block_bytes,
            ep_batching=bundle.scenario.ep_batching,
        )

    if gate is not None and gate_mode == "slo":
        from .scheduling import SloKvOrderer, SloOrderPolicy

        if not engine.supports_kv_observation:
            raise SystemExit("SLO admission requires a flowSim build with KV link counters")
        scheduler = SloKvOrderer(
            policy=SloOrderPolicy(
                default_ttft_limit_ns=default_slo.ttft_ns,
                default_itl_limit_ns=default_slo.itl_ns,
                poll_interval_ns=int(getattr(args, "gate_slo_poll_ms", 1.0) * 1_000_000),
                request_limits=request_limits,
            ),
            clock=clock, pipeline=pipeline, gate=gate, collect_details=collect_kv_details,
        )

    prefixes = {}
    if joint:
        from .contracts import time_to_ns
        from .scheduling.binding import WindowBinder, WindowPolicy

        if predict:
            raise SystemExit("window mode writes per-decision predictions to binding_decisions.json")
        if args.binding_prefixes:
            prefixes = _read_json(Path(args.binding_prefixes))
            request_ids = {request.id for request in workload.requests}
            if not isinstance(prefixes, dict) or not prefixes.keys() <= request_ids or any(
                not isinstance(value, str) or not value for value in prefixes.values()
            ):
                raise SystemExit("binding prefixes must map known request IDs to nonempty identical-prompt labels")
        joint_binder = WindowBinder(
            pipeline=pipeline, clock=clock, observer=observer,
            policy=WindowPolicy(
                window_ns=time_to_ns(policy.binding_window_ms, "ms"),
                max_wait_ns=time_to_ns(policy.binding_max_wait_ms, "ms"),
                early_ns=args.binding_early_ns,
                dispatch_cost_ns=args.binding_dispatch_ns,
                evaluation_budget=args.binding_budget,
                protect_existing=not args.binding_no_protection,
            ),
            limits=request_limits,
        )

    if round_robin:
        # Stable sort preserves trace order for simultaneous arrivals.
        prefill_ranks = sorted((layout.rank(prefill_id, rank) for rank in range(prefill_instance.parallel.attention_ranks)),
                               key=lambda worker: (worker.node, worker.local_rank))
        decode_ranks = sorted((layout.rank(decode_id, rank) for rank in range(decode_instance.parallel.attention_ranks)),
                              key=lambda worker: (worker.node, worker.local_rank))
        decode_order = decode_ranks
        shuffle = Random(decode_shuffle_seed) if decode_shuffle_seed is not None else None
        for i, request in enumerate(sorted(workload.requests, key=workload.arrival_ns)):
            p = prefill_ranks[i % len(prefill_ranks)]
            d_index = i % len(decode_ranks)
            if shuffle is not None and d_index == 0:
                decode_order = decode_ranks.copy()
                shuffle.shuffle(decode_order)
            d = decode_order[d_index]
            bindings[request.id] = BindingConfig(request.id, prefill_id, decode_id, p.local_rank, d.local_rank)

    for request in workload.requests:
        binding = bindings.get(request.id)
        if not joint and binding is None:
            raise SystemExit(f"request {request.id} has no fixed binding")
        arrival = workload.arrival_ns(request)
        spec = RequestSpec(
            id=request.id, arrival_ns=arrival, prompt_tokens=request.prompt_tokens,
            max_output_tokens=request.max_output_tokens,
            prefill_instance=binding.prefill_instance if binding else "",
            decode_instance=binding.decode_instance if binding else "",
            deadline_ns=None if timeout_ns is None else arrival + timeout_ns,
            prefix=prefixes.get(request.id),
            prefill_rank=binding.prefill_rank if binding else None,
            decode_rank=binding.decode_rank if binding else None,
        )
        if joint_binder is not None:
            joint_binder.submit(spec)
        else:
            pipeline.submit(spec)

    prediction = None
    if predict:
        predictor = make_predictor()
        candidates = [
            RequestPlan(
                id=request.id,
                arrival_ns=workload.arrival_ns(request),
                prompt_tokens=request.prompt_tokens,
                max_output_tokens=request.max_output_tokens,
                prefill_instance=bindings[request.id].prefill_instance,
                decode_instance=bindings[request.id].decode_instance,
                prefill_rank=bindings[request.id].prefill_rank,
                decode_rank=bindings[request.id].decode_rank,
            )
            for request in workload.requests
        ]
        snapshot = build_snapshot(clock, pipeline, observer, gate)
        prediction = predictor.predict(replay=[], candidates=candidates, snapshot=snapshot)
        write_json(
            run_dir / "predictions.json",
            {
                "snapshot": snapshot,
                "prediction": prediction.to_document(),
                "shadow_runs": predictor.shadow_runs,
                "shadow_python_events": predictor.wall_clock_events,
            },
        )

    report = pipeline.run(max_clock_steps=max_clock_steps)
    if log is not None:
        log.end_run(clock.now_ns())

    write_json(
        run_dir / "config_snapshot.json",
        {
            "scenario": bundle.snapshot(),
            "max_clock_steps": max_clock_steps,
            "summary_only": summary_only,
            "compact_kv_telemetry": compact_kv_telemetry,
            **({"decode_shuffle_seed": decode_shuffle_seed} if decode_shuffle_seed is not None else {}),
            "layout": layout.snapshot(),
            "profile": profile.to_document(),
            "geometry": geometry.to_document(),
            "kv_transfer_timing": "prefill_done" if kv_after_prefill else "layer_ready",
            "kv_transfer_block_bytes": None if kv_after_prefill else policy.kv_block_bytes,
            "layer_kv_ready_at": "attention_complete" if prefill_instance.parallel.ep > 1 else "layer_complete",
            "batch_scheduling": "ep_rounds" if prefill_instance.parallel.shared_attention_ep else "per_request",
            "ep_batching": pipeline.ep_batching.to_document() if prefill_instance.parallel.shared_attention_ep else None,
            "memory_domains": {name: domain.to_document() for name, domain in ledger.domains.items()},
        },
    )
    write_json(run_dir / "requests.json", report.to_document())
    with (run_dir / "tokens.jsonl").open("w", encoding="utf-8") as handle:
        for record in report.requests:
            for token_index, when in enumerate(record.token_ns):
                handle.write(
                    json.dumps(
                        {"request": record.id, "token": token_index, "emit_ns": when},
                        sort_keys=True,
                    )
                    + "\n"
                )
    if log is not None:
        with (run_dir / "results" / "event_log.jsonl").open("w", encoding="utf-8") as handle:
            for event in log.events:
                handle.write(
                    json.dumps(
                        {
                            "seq": event.seq,
                            "sim_time_ns": event.sim_time_ns,
                            "kind": event.kind.value,
                            "request": event.request.token if event.request else None,
                            "kv_block": event.kv_block.token if event.kv_block else None,
                            "batch": event.batch.token if event.batch else None,
                            "layer": event.layer.token if event.layer else None,
                            "operation": event.operation.token if event.operation else None,
                            "payload": event.as_dict()["payload"],
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    violations = list(report.events.get("violations", []))
    if summary_only:
        violations.extend(clock.violations)
        violations.extend(engine.ledger.errors)
        violations.extend(manager.violations)
        for runtime in runtimes.values():
            violations.extend(runtime.executor.violations())
    incomplete = [record.id for record in report.requests if not record.terminal]
    failed = [
        record.id for record in report.requests if record.state.value in ("cancelled", "timed_out")
    ]
    rejected = sorted(item for item, result in joint_binder.outcomes.items()
                      if result["state"] == "rejected") if joint_binder is not None else []
    summary = {
        "scenario": scenario_path.name,
        "stage": bundle.stage,
        "requests": len(workload.requests),
        "finished": sum(1 for record in report.requests if record.state.value == "finished"),
        "incomplete": incomplete,
        "cancelled_or_timed_out": failed,
        "tokens": sum(record.emitted for record in report.requests),
        "simulated_time_ns": clock.now_ns(),
        "clock_steps": clock.step_count,
        "max_clock_steps": max_clock_steps,
        "complete": report.complete and not rejected,
        "violations": violations,
        "ledger": ledger.snapshot(),
        "requests_detail": [record.to_document() for record in report.requests],
    }
    if current_stage:
        summary["engine"] = engine.stats()
        audit = ledger.audit()
        peaks = dict.fromkeys(ledger.domains, 0)
        for entry in audit:
            domain = entry["domain"]
            peaks[domain] = max(peaks[domain], entry["occupied_bytes"] + entry["reserved_bytes"])
        summary["ledger_peaks"] = peaks
        summary["rejected"] = rejected
        write_json(run_dir / "results" / "ledger_audit.json", audit)
    if summary_only:
        write_json(run_dir / "results" / "ep_kv_link_summary.json", compact_traffic.to_document(clock.now_ns()))
    elif stage_m:
        from .metrics.moe_traffic import write_moe_traffic

        write_json(run_dir / "results" / "expert_exchanges.json", [operation.to_document()
                    for operation in manager.operations if operation.op in ("ep_dispatch", "ep_combine")])
        execution = {name: runtime.executor.report() for name, runtime in runtimes.items()}
        write_json(run_dir / "results" / "execution.json", {
            name: trace.to_document() for name, trace in execution.items()
        })
        ep_segments = {
            segment.operation: {"instance": name, "batch": segment.batch,
                                "layer": segment.layer, "segment": segment.segment_id}
            for name, trace in execution.items() for segment in trace.segments
            if segment.kind in ("ep_dispatch", "ep_combine")
        }
        traffic = write_moe_traffic(run_dir / "results" / "network_flows.jsonl",
                                    manager.operations, fabric, ep_segments)
        write_json(run_dir / "results" / "ep_kv_link_summary.json", traffic)
    if joint_binder is not None:
        write_json(run_dir / "binding_decisions.json", joint_binder.to_document())
    if gate is not None:
        summary["gate"] = gate.to_document()
    if scheduler is not None:
        summary["kv_scheduler"] = scheduler.to_document()
    if prediction is not None:
        summary["prediction"] = _prediction_errors(report, prediction)
    write_json(run_dir / "run_summary.json", summary)
    if prediction is not None:
        write_json(
            run_dir / "results" / "prediction_errors.json",
            summary["prediction"],
        )

    manager.close()
    if not engine.destroyed:
        engine.destroy()

    if violations:
        print(f"inference_sim: {len(violations)} internal violations", file=sys.stderr)
        return 3
    if incomplete:
        print(
            "inference_sim: run incomplete; requests without a terminal state: " + ", ".join(incomplete),
            file=sys.stderr,
        )
        return 2
    if failed or rejected:
        print(
            "inference_sim: run finished with non-completed requests: " + ", ".join(failed + rejected),
            file=sys.stderr,
        )
        return 4
    return 0


def _prediction_errors(report, prediction) -> dict:
    """Compare predicted F/H/I against the finished run; N/A for the rest."""

    by_request = {item.request: item for item in prediction.requests}
    entries = []
    for record in report.requests:
        predicted = by_request.get(record.id)
        if predicted is None:
            continue
        actual_inter = record.inter_token_ns()
        actual = {
            "ttft_ns": record.ttft_ns if record.token_ns else None,
            "handoff_ns": actual_inter[0] if len(actual_inter) >= 1 else None,
            "max_itl_ns": max(actual_inter[1:]) if len(actual_inter) >= 2 else None,
        }
        row = {
            "request": record.id,
            "state": record.state.value,
            "predicted_state": predicted.final_state,
            "metrics": {},
        }
        for metric, value in actual.items():
            predicted_value = getattr(
                predicted,
                {
                    "ttft_ns": "predicted_ttft_ns",
                    "handoff_ns": "predicted_handoff_ns",
                    "max_itl_ns": "predicted_max_itl_ns",
                }[metric],
            )
            if value is None or predicted_value is None or record.state.value != "finished":
                row["metrics"][metric] = {
                    "actual_ns": value,
                    "predicted_ns": predicted_value,
                    "applicable": False,
                }
                continue
            absolute = predicted_value - value
            row["metrics"][metric] = {
                "actual_ns": value,
                "predicted_ns": predicted_value,
                "applicable": True,
                "error_ns": absolute,
                "relative": (absolute / value) if value else None,
                "within_margin": abs(absolute) <= predicted.margin_ns,
            }
        entries.append(row)
    applicable = [
        metric
        for row in entries
        for metric in row["metrics"].values()
        if metric.get("applicable")
    ]
    return {
        "requests": entries,
        "samples": len(applicable),
        "max_abs_error_ns": max((abs(m["error_ns"]) for m in applicable), default=0),
        "all_within_margin": all(m.get("within_margin", False) for m in applicable),
        "agreement": dict(prediction.agreement),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inference_sim", description="P/D inference simulator")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="execute one scenario end to end")
    run_parser.add_argument("--scenario", required=True, help="scenario YAML/JSON path")
    run_parser.add_argument("--run-dir", required=True, help="directory for outputs")
    run_parser.add_argument("--build-dir", required=True, help="directory holding the flowSim libraries")
    run_parser.add_argument("--stage", help="capability stage (default: stage declared by the scenario)")
    run_parser.add_argument("--profile", default=None, help="compute profile JSON (default: synthetic)")
    run_parser.add_argument("--max-clock-steps", type=int,
                            help="clock step limit (default: 100,000,000 for Stage M, 1,000,000 otherwise)")
    telemetry = run_parser.add_mutually_exclusive_group()
    telemetry.add_argument("--summary-only", action="store_true",
                           help="retain request metrics and aggregate network traffic (Stage M default without --predict)")
    telemetry.add_argument("--full-telemetry", dest="summary_only", action="store_false",
                           help="retain per-event and per-flow records")
    run_parser.set_defaults(summary_only=None)
    kv_telemetry = run_parser.add_mutually_exclusive_group()
    kv_telemetry.add_argument("--compact-kv-telemetry", action="store_true",
                              help="aggregate KV gate decisions and rankings (default with --summary-only)")
    kv_telemetry.add_argument("--detailed-kv-telemetry", dest="compact_kv_telemetry", action="store_false",
                              help="retain every KV gate decision and ranking")
    run_parser.set_defaults(compact_kv_telemetry=None)
    run_parser.add_argument("--kv-after-prefill", action="store_true",
                            help="send one full-prompt KV flow per shard after prefill (ready mode)")
    run_parser.add_argument("--gate-window-ns", type=int, default=None,
                            help="enable KV start gating with this byte window (nanoseconds)")
    run_parser.add_argument("--gate-safety-milli", type=int, default=200)
    run_parser.add_argument("--gate-reserve-milli", type=int, default=300)
    run_parser.add_argument("--gate-concurrency", type=int, default=4, help="FIFO concurrency limit")
    run_parser.add_argument(
        "--gate-mode",
        choices=("fifo", "slo"),
        default="fifo",
        help="pending-KV ordering: fifo (stage H) or slo margin ranking (stage J)",
    )
    run_parser.add_argument("--gate-slo-poll-ms", type=float, default=1.0)
    run_parser.add_argument(
        "--predict",
        action="store_true",
        help="predict F/H/I for the whole workload before running and record the error report (stage I)",
    )
    run_parser.add_argument(
        "--request-timeout-ns",
        type=int,
        default=None,
        help="per-request deadline after arrival; a missed deadline makes the run non-successful",
    )
    run_parser.add_argument("--decode-shuffle-seed", type=int,
                            help="shuffle Decode ranks per round under rank_round_robin")
    run_parser.add_argument("--binding-early-ns", type=int, default=0)
    run_parser.add_argument("--binding-dispatch-ns", type=int, default=0)
    run_parser.add_argument(
        "--binding-budget", type=int, default=64,
        help="detailed pair estimates per request before falling back to the remaining candidates",
    )
    run_parser.add_argument("--binding-no-protection", action="store_true")
    run_parser.add_argument("--binding-prefixes", help="JSON request-to-identical-prompt labels")
    run_parser.set_defaults(func=run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
