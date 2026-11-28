"""Application entry point: run one scenario end to end.

    python -m inference_sim run --scenario configs/scenarios/<name>.yaml \\
        --run-dir <dir> --build-dir <dir> [--stage <stage>]

The command writes a configuration snapshot, per-request and per-token records,
and a summary.  It exits non-zero when a request did not finish: an incomplete
run must never look like a successful one.
"""

from __future__ import annotations

from dataclasses import replace

import argparse
import json
import sys
from pathlib import Path
from random import Random

from .bridge import (
    BANDWIDTH_MODES, NS3_CC_MODES, NS3_PG_SCHEDULERS, BandwidthPolicy, FlowEngine, Ns3Config, Ns3PacketEngine,
    UnifiedClock, load_default_library, load_ns3_library,
)
from .cluster import build_layout
from .communication import CommunicationManager, load_planner_library
from .config import MOE_ROUTING_MODES, BindingConfig, load_scenario
from .execution import ComputeProfile, load_compute_profile
from .kv import KvGeometry
from .network import GatePolicy, KvStartGate, NetworkObserver
from .metrics import EventLog, write_json
from .metrics.moe_traffic import CompactTraffic, write_stage_m_details
from .metrics.run_artifacts import prediction_errors, write_request_artifacts
from .prediction import LatencyPredictor, RequestPlan, build_snapshot
from .requests import FixedBindingPipeline, RequestSpec, build_instance_runtimes
from .resources import MemoryLedger


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _profile(path: Path | None) -> ComputeProfile:
    if path is None:
        path = Path(__file__).resolve().parents[2] / "profiles" / "compute" / "linear-synthetic.json"
    return load_compute_profile(_read_json(path))


def _ns3_overrides(args: argparse.Namespace) -> dict:
    overrides = {}
    for option, field in (
        ("ns3_cc_mode", "cc_mode"),
        ("ns3_mtu", "packet_payload_bytes"),
        ("ns3_ack_coalesce_pkts", "ack_coalesce_pkts"),
        ("ns3_buffer_mib", "switch_buffer_mib"),
        ("ns3_ecmp_seed", "ecmp_seed"),
        ("ns3_ep_pg", "ep_priority_group"),
        ("ns3_kv_pg", "kv_priority_group"),
        ("ns3_kv_low_pg", "kv_low_priority_group"),
        ("ns3_pg_scheduler", "pg_scheduler"),
    ):
        value = getattr(args, option, None)
        if value is not None:
            overrides[field] = value
    if getattr(args, "ns3_fast_intranode", False):
        overrides["fast_intranode"] = True
    if getattr(args, "ns3_no_pfc", False):
        overrides["enable_pfc"] = False
    if getattr(args, "ns3_no_ecn", False):
        overrides["enable_ecn"] = False
    return overrides


def run(args: argparse.Namespace, *, packet_forecast_identity: tuple | None = None):
    network_backend = getattr(args, "network_backend", "flowsim")
    predict = getattr(args, "predict", False)
    ns3_overrides = _ns3_overrides(args)
    if network_backend == "flowsim" and ns3_overrides:
        raise SystemExit("--ns3-* options require --network-backend ns3")
    if network_backend == "ns3" and getattr(args, "kv_queue_delay_ns", 0) != 0:
        raise SystemExit("--kv-queue-delay-ns is flowSim-only because ns-3 models queueing delay natively")

    scenario_path = Path(args.scenario).resolve()
    run_dir = Path(args.run_dir).resolve()
    build_dir = Path(args.build_dir).resolve()
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)

    bundle = load_scenario(scenario_path, stage=getattr(args, "stage", None))
    stage_m = bundle.stage == "M"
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

    try:
        default_mode = "class_fair" if stage_m and network_backend == "flowsim" else "per_flow"
        bandwidth_policy = BandwidthPolicy(
            getattr(args, "bandwidth_mode", None) or default_mode,
            ep_weight=getattr(args, "ep_weight", 1.0), kv_weight=getattr(args, "kv_weight", 1.0),
            kv_queue_delay_ns=getattr(args, "kv_queue_delay_ns", 0),
        )
        if network_backend == "ns3":
            ns3_config = Ns3Config(**ns3_overrides).for_policy(bandwidth_policy)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    planner_root = build_dir
    if network_backend == "ns3":
        bridge_lib = load_ns3_library(build_dir)
    else:
        # The flow loader already accepts both layouts of an individual build.
        # Also accept a parent holding the two independently built backends.
        flow_root = build_dir
        direct = ("libflowsim_bridge.so", "simai_flowsim/libflowsim_bridge.so")
        if (build_dir / "flowsim").is_dir() and not any((build_dir / path).is_file() for path in direct):
            flow_root = build_dir / "flowsim"
        bridge_lib = load_default_library(flow_root)
        if flow_root != build_dir and (bridge_lib.parent / "libsimccl_plan.so").is_file():
            planner_root = bridge_lib.parent
    planner_lib = load_planner_library(planner_root)

    backend_fields = {"network_backend": network_backend}
    fabric = layout.fabric
    engine_args = {
        "device_count": len(fabric.devices), "npu_count": fabric.npu_count,
        "bandwidth_policy": bandwidth_policy,
        "kv_isolated_plane": bool(getattr(args, "kv_isolated_plane", False)),
    }
    if network_backend == "ns3":
        engine = Ns3PacketEngine(bridge_lib, ns3_config=ns3_config, **engine_args)
        backend_fields["ns3_config"] = engine.ns3_config.to_document()
        backend_fields["kv_isolated_plane"] = engine.kv_isolated_plane
    else:
        engine = FlowEngine(bridge_lib, **engine_args)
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
    ledger = MemoryLedger(domains, track_audit=not summary_only)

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
    cli_moe_mode = getattr(args, "moe_routing_mode", None)
    cli_moe_skew = getattr(args, "moe_skew_alpha", None)
    if cli_moe_skew is not None and cli_moe_skew < 0.0:
        raise SystemExit("--moe-skew-alpha must be >= 0.0")
    if model.moe is not None and (cli_moe_mode is not None or cli_moe_skew is not None):
        model = replace(
            model,
            moe=replace(
                model.moe,
                routing_mode=cli_moe_mode if cli_moe_mode is not None else model.moe.routing_mode,
                skew_alpha=float(cli_moe_skew) if cli_moe_skew is not None else model.moe.skew_alpha,
            ),
        )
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
        traffic_type = CompactTraffic
        if network_backend == "ns3":
            from .metrics.ns3_traffic import CompactPacketTraffic
            traffic_type = CompactPacketTraffic
        compact_traffic = traffic_type(manager, observer, run_dir / "progress.json")
    if gate_window:
        explicit_gate = bool(getattr(args, "gate_window_ns", None))
        gate_policy = GatePolicy(
            window_ns=gate_window,
            safety_margin_milli=args.gate_safety_milli if explicit_gate else round(policy.kv_safety_margin * 1000),
            collective_reserve_milli=args.gate_reserve_milli,
            max_concurrent_flows=args.gate_concurrency if explicit_gate else policy.kv_concurrency,
        )
        gate_type, gate_observer = KvStartGate, observer
        if network_backend == "ns3" and gate_mode == "fifo":
            from .network.ns3_gate import PacketFifoGate, PacketGateObserver
            gate_type, gate_observer = PacketFifoGate, PacketGateObserver(engine, layout)
        gate = gate_type(gate_observer, gate_policy, on_start=lambda block: None,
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
            prefill=prefill_instance, decode=decode_instance, build_dir=planner_root,
            gate_policy=gate_policy, instances=instances if current_stage else None,
            kv_after_prefill=kv_after_prefill,
            kv_block_bytes=policy.kv_block_bytes,
            ep_batching=bundle.scenario.ep_batching,
            bandwidth_policy=bandwidth_policy,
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
        prefill_instances = [item for item in deploy if item.role == "prefill"]
        decode_instances = [item for item in deploy if item.role == "decode"]
        prefill_ranks = sorted(
            (
                (inst.id, layout.rank(inst.id, rank))
                for inst in prefill_instances
                for rank in range(inst.parallel.attention_ranks)
            ),
            key=lambda item: (item[1].node, item[1].local_rank),
        )
        decode_ranks = sorted(
            (
                (inst.id, layout.rank(inst.id, rank))
                for inst in decode_instances
                for rank in range(inst.parallel.attention_ranks)
            ),
            key=lambda item: (item[1].node, item[1].local_rank),
        )
        decode_order = decode_ranks
        shuffle = Random(decode_shuffle_seed) if decode_shuffle_seed is not None else None
        for i, request in enumerate(sorted(workload.requests, key=workload.arrival_ns)):
            p_inst_id, p = prefill_ranks[i % len(prefill_ranks)]
            d_index = i % len(decode_ranks)
            if shuffle is not None and d_index == 0:
                decode_order = decode_ranks.copy()
                shuffle.shuffle(decode_order)
            d_inst_id, d = decode_order[d_index]
            bindings[request.id] = BindingConfig(request.id, p_inst_id, d_inst_id, p.local_rank, d.local_rank)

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
    if predict and network_backend == "ns3":
        from .prediction import ns3_replay
        snapshot = build_snapshot(clock, pipeline, observer, gate)
        identity = snapshot["digest"], bundle.digest, profile.to_document()
        if packet_forecast_identity is not None:
            try:
                if identity != packet_forecast_identity:
                    raise RuntimeError("packet forecast initial state differs from the live run")
                forecast = pipeline.run(max_clock_steps=max_clock_steps)
                return ns3_replay.collect(snapshot, forecast, clock, geometry)
            finally:
                manager.close()
                engine.destroy()
        prediction, steps = ns3_replay.predict(args, identity)
        write_json(run_dir / "predictions.json", {
            "network_backend": "ns3", "snapshot": snapshot, "prediction": prediction.to_document(),
            "shadow_runs": 1, "shadow_python_events": steps,
        })
    elif predict:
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
            **backend_fields,
            "max_clock_steps": max_clock_steps,
            "summary_only": summary_only,
            "compact_kv_telemetry": compact_kv_telemetry,
            **({"decode_shuffle_seed": decode_shuffle_seed} if decode_shuffle_seed is not None else {}),
            "layout": layout.snapshot(),
            "profile": profile.to_document(),
            "bandwidth_policy": bandwidth_policy.to_document(),
            "geometry": geometry.to_document(),
            "kv_transfer_timing": "prefill_done" if kv_after_prefill else "layer_ready",
            "kv_transfer_block_bytes": None if kv_after_prefill else policy.kv_block_bytes,
            "layer_kv_ready_at": "attention_complete" if prefill_instance.parallel.ep > 1 else "layer_complete",
            "batch_scheduling": "ep_rounds" if prefill_instance.parallel.shared_attention_ep else "per_request",
            "ep_batching": pipeline.ep_batching.to_document() if prefill_instance.parallel.shared_attention_ep else None,
            "moe_routing": model.moe.to_document() if model.moe is not None else None,
            "memory_domains": {name: domain.to_document() for name, domain in ledger.domains.items()},
        },
    )
    write_request_artifacts(run_dir, report, log)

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
        **backend_fields,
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
        summary["ledger_peaks"] = ledger.peaks()
        summary["rejected"] = rejected
        if not summary_only:
            write_json(run_dir / "results" / "ledger_audit.json", ledger.audit())
    if summary_only:
        write_json(run_dir / "results" / "ep_kv_link_summary.json", compact_traffic.to_document(clock.now_ns()))
    elif stage_m and network_backend == "ns3":
        from .metrics.ns3_traffic import PacketTraffic
        PacketTraffic(engine, fabric).write_stage_m_details(run_dir / "results", manager.operations, runtimes)
    elif stage_m:
        write_stage_m_details(run_dir / "results", manager.operations, runtimes, fabric)
    if joint_binder is not None:
        write_json(run_dir / "binding_decisions.json", joint_binder.to_document())
    if gate is not None:
        summary["gate"] = gate.to_document()
        if network_backend == "ns3":
            write_json(run_dir / "kv_gate.json", summary["gate"])
    if scheduler is not None:
        summary["kv_scheduler"] = scheduler.to_document()
        if network_backend == "ns3":
            write_json(run_dir / "kv_schedule.json", summary["kv_scheduler"])
    if prediction is not None:
        summary["prediction"] = prediction_errors(report, prediction)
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

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inference_sim", description="P/D inference simulator")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="execute one scenario end to end")
    run_parser.add_argument("--scenario", required=True, help="scenario YAML/JSON path")
    run_parser.add_argument("--run-dir", required=True, help="directory for outputs")
    run_parser.add_argument("--build-dir", required=True, help="directory holding the backend libraries")
    run_parser.add_argument("--network-backend", choices=("flowsim", "ns3"), default="flowsim")
    run_parser.add_argument("--ns3-cc-mode", choices=tuple(NS3_CC_MODES))
    run_parser.add_argument("--ns3-mtu", type=int)
    run_parser.add_argument("--ns3-ack-coalesce-pkts", type=int, default=None,
                            help="maximum data frames per requested cumulative ACK (1–64, default 1)")
    run_parser.add_argument("--ns3-fast-intranode", action="store_true",
                            help="use dynamic max-min flows on dedicated intra-node fabric switches")
    run_parser.add_argument("--ns3-buffer-mib", type=int)
    run_parser.add_argument("--ns3-no-pfc", action="store_true")
    run_parser.add_argument("--ns3-no-ecn", action="store_true")
    run_parser.add_argument("--ns3-ecmp-seed", type=lambda value: int(value, 0))
    run_parser.add_argument("--ns3-ep-pg", type=int)
    run_parser.add_argument("--ns3-kv-pg", type=int)
    run_parser.add_argument("--ns3-kv-low-pg", type=int)
    run_parser.add_argument("--ns3-pg-scheduler", choices=tuple(NS3_PG_SCHEDULERS),
                            help="ns-3 data PG arbitration (derived from --bandwidth-mode by default)")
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
    run_parser.add_argument("--bandwidth-mode", choices=BANDWIDTH_MODES,
                            help="link arbitration (class_fair by default for flowSim Stage M, per_flow for other runs)")
    run_parser.add_argument("--ep-weight", type=float, default=1.0,
                            help="class_fair weight of a flowsim EP operation or the ns-3 EP priority group")
    run_parser.add_argument("--kv-weight", type=float, default=1.0,
                            help="class_fair weight of a flowsim KV connection or the ns-3 KV priority group")
    run_parser.add_argument("--kv-queue-delay-ns", type=int, default=0,
                            help="flowSim-only EP startup delay when its path already carries active KV")
    run_parser.add_argument("--kv-after-prefill", action="store_true",
                            help="send one full-prompt KV flow per shard after prefill (ready mode)")
    run_parser.add_argument("--kv-isolated-plane", action="store_true",
                            help="route KV flows on a physically isolated duplicate fabric plane (zero EP/KV link sharing)")
    run_parser.add_argument("--moe-routing-mode", choices=MOE_ROUTING_MODES, default=None,
                            help="MoE expert routing mode (default: scattered with GPU dedup)")
    run_parser.add_argument("--moe-skew-alpha", type=float, default=None,
                            help="Zipf hot-expert skew exponent alpha >= 0 (default: 0.3; 0.0 = uniform)")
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
