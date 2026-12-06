"""Application entry point: run one scenario end to end.

    python -m inference_sim run --scenario configs/scenarios/<name>.yaml \\
        --run-dir <dir> --build-dir <dir> [--stage <stage>]

The command writes a configuration snapshot, per-request and per-token records,
and a summary.  It exits non-zero when a request did not finish: an incomplete
run must never look like a successful one.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, replace

import argparse
import json
from math import isfinite
import sys
from pathlib import Path
from random import Random

from .bridge import (
    BANDWIDTH_MODES, NS3_CC_MODES, NS3_PG_SCHEDULERS, BandwidthPolicy, FlowEngine, Ns3Config, Ns3PacketEngine,
    UnifiedClock, load_default_library, load_ns3_library,
)
from .cluster import build_layout
from .communication import CommunicationManager, load_planner_library
from .config import (
    BINDING_MODES, DYNAMO_BINDING_MODES, KV_GATE_MODES, MACRO_BINDING_MODES, MOE_ROUTING_MODES,
    PAPER_BASELINE_BINDING_MODES, BindingConfig, load_scenario,
)
from .execution import ComputeProfile, load_compute_profile
from .execution.profile import MeasuredComputeProfile
from .kv import KvGeometry
from .network import NetworkObserver
from .metrics import EventLog, write_json
from .metrics.moe_traffic import CompactTraffic, write_stage_m_details
from .metrics.run_artifacts import prediction_errors, write_request_artifacts
from .prediction import LatencyPredictor, RequestPlan, build_snapshot
from .requests import FixedBindingPipeline, RequestSpec, build_instance_runtimes
from .resources import MemoryLedger
from .scheduling import AnalyticalPredictor, JointScheduledPipeline, JointSchedulingConfig, SloSpec
from .scheduling.config import DECODE_RESERVE_MODES, LENGTH_ESTIMATORS
from .scheduling.metrics import slo_goodput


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


def _positive_float(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def _non_negative_float(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative finite number")
    return number


def _unit_interval(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("expected a number between 0 and 1")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _request_slos(bundle, args):
    workload = bundle.active_workload
    overrides = {}
    for option, key in (("slo_ttft_min_ms", "ttft_min_ns"), ("slo_handoff_ms", "handoff_ns"),
                        ("slo_itl_ms", "itl_ns")):
        if (value := getattr(args, option, None)) is not None:
            overrides[key] = max(1, round(value * 1e6))
    for option, key in (("slo_ttft_mode", "ttft_mode"), ("slo_ttft_scale", "ttft_scale")):
        if (value := getattr(args, option, None)) is not None:
            overrides[key] = value
    defaults = SloSpec()
    slos = {}
    for request in workload.requests:
        slo = bundle.slos.get(request.slo or workload.slo)
        spec = defaults if slo is None else SloSpec(
            ttft_ns=slo.ttft_ns, itl_ns=slo.itl_ns, handoff_ns=slo.handoff_itl_ns,
            ttft_mode=slo.ttft_mode, ttft_min_ns=round(slo.ttft_min_ms * 1e6)
            if slo.ttft_min_ms is not None else defaults.ttft_min_ns,
            ttft_scale=slo.ttft_scale if slo.ttft_scale is not None else defaults.ttft_scale,
        )
        if slo is not None and slo.handoff_itl_ms is None and "itl_ns" in overrides and "handoff_ns" not in overrides:
            spec = replace(spec, handoff_ns=overrides["itl_ns"])
        slos[request.id] = replace(spec, **overrides)
    return slos


def run(args: argparse.Namespace, *, packet_forecast_identity: tuple | None = None):
    with ExitStack() as cleanup:
        return _run(args, cleanup, packet_forecast_identity=packet_forecast_identity)


def _run(args: argparse.Namespace, cleanup: ExitStack, *, packet_forecast_identity: tuple | None):
    network_backend = getattr(args, "network_backend", "flowsim")
    predict = getattr(args, "predict", False)
    prefix_cache_mode = getattr(args, "prefix_cache_mode", "off")
    kv_after_prefill = getattr(args, "kv_after_prefill", False)
    if prefix_cache_mode != "off" and predict:
        raise SystemExit("--prefix-cache-mode p_only/pd does not support --predict")
    if prefix_cache_mode != "off" and kv_after_prefill:
        raise SystemExit("--prefix-cache-mode p_only/pd requires layer-ready transfers and cannot use --kv-after-prefill")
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

    binding_override = getattr(args, "binding_mode", None)
    gate_override = getattr(args, "kv_gate_mode", None)
    block_override = getattr(args, "kv_block_bytes", None)
    bundle = load_scenario(
        scenario_path, stage=getattr(args, "stage", None), binding_mode=binding_override,
        kv_gate_mode=gate_override,
        kv_block_bytes=block_override,
        prefill_tokens_per_rank=getattr(args, "prefill_tokens_per_rank", None),
        prefill_chunk_tokens=getattr(args, "prefill_chunk_tokens", None),
    )
    policy = bundle.active_policy
    macro = policy.binding_mode in MACRO_BINDING_MODES
    gated = policy.kv_gate_mode != "ready"
    reserve_mode = getattr(args, "decode_reserve_mode", None) or (
        "dynamic_paged" if macro or gated else "oracle_full"
    )
    if policy.binding_mode in PAPER_BASELINE_BINDING_MODES and reserve_mode != "dynamic_paged":
        raise SystemExit(f"{policy.binding_mode} requires dynamic_paged KV reservation")
    length_estimator = getattr(args, "length_estimator", "rolling")
    if macro and reserve_mode == "oracle_full" and length_estimator == "rolling":
        raise SystemExit("--decode-reserve-mode oracle_full requires --length-estimator oracle for online binding")
    scheduling_enabled = macro or gated
    if predict and (scheduling_enabled or reserve_mode != "oracle_full"):
        raise SystemExit("--predict supports fixed or rank-round-robin ready execution with oracle_full memory")
    if gated and kv_after_prefill:
        modes = "srpt" if policy.kv_gate_mode == "srpt" else "edf and p_ffls"
        raise SystemExit(f"{modes} require layer-ready KV transfers")
    block_bytes = policy.kv_block_bytes
    slos = _request_slos(bundle, args)
    slo_overridden = any(getattr(args, name, None) is not None for name in (
        "slo_ttft_mode", "slo_ttft_min_ms", "slo_ttft_scale", "slo_handoff_ms", "slo_itl_ms",
    ))
    window_ms = getattr(args, "window_ms", None)
    if window_ms is None:
        window_ms = policy.binding_window_ms
    scheduling = JointSchedulingConfig(
        window_ns=max(1, round(window_ms * 1e6)),
        length_estimator=length_estimator,
        llm_d_peak_prefill_tokens_per_second=getattr(args, "llm_d_peak_prefill_tps", None),
        dynamo_overlap_credit=getattr(args, "dynamo_overlap_credit", 1.0),
        dynamo_overlap_decay=getattr(args, "dynamo_overlap_decay", 0.0),
        sglang_cache_affinity_min_matched_tokens=getattr(args, "sglang_cache_affinity_min_matched_tokens", 1024),
        sglang_cache_affinity_min_match_ratio=getattr(args, "sglang_cache_affinity_min_match_ratio", None),
        open_loop=getattr(args, "open_loop", False),
        local_search_rounds=0 if getattr(args, "no_swap", False) else 2,
        endpoint_gate=not getattr(args, "no_endpoint_gate", False),
        length_prior_mean=getattr(args, "length_prior_mean", 333.0),
        length_prior_std=getattr(args, "length_prior_std", 120.0),
        steady_start_ns=round(getattr(args, "steady_start_s", 20.0) * 1e9),
        steady_end_ns=round(getattr(args, "steady_end_s", 45.0) * 1e9),
    )
    if scheduling.steady_end_ns <= scheduling.steady_start_ns:
        raise SystemExit("--steady-end-s must be greater than --steady-start-s")
    stage_m = bundle.stage == "M"
    summary_only = getattr(args, "summary_only", None)
    if summary_only is None:
        summary_only = stage_m and not predict
    if summary_only and (not stage_m or predict):
        raise SystemExit("--summary-only requires Stage M without --predict")
    max_clock_steps = getattr(args, "max_clock_steps", None)
    if max_clock_steps is None:
        max_clock_steps = 100_000_000 if stage_m else 1_000_000
    if max_clock_steps < 1:
        raise SystemExit("--max-clock-steps requires a positive integer")

    layout = build_layout(bundle)
    profile_path = Path(args.profile).resolve() if args.profile else None
    if profile_path is None and bundle.scenario.compute_profile:
        profile_path = (scenario_path.parent / bundle.scenario.compute_profile).resolve()
    profile = _profile(profile_path)
    decode_batch_context = getattr(args, "decode_batch_context", None)
    if decode_batch_context is not None and isinstance(profile, MeasuredComputeProfile):
        profile = replace(profile, decode_batch_context=decode_batch_context)

    try:
        default_mode = "class_fair" if stage_m and network_backend == "flowsim" else "per_flow"
        bandwidth_policy = BandwidthPolicy(
            getattr(args, "bandwidth_mode", None) or default_mode,
            ep_weight=getattr(args, "ep_weight", 1.0), kv_weight=getattr(args, "kv_weight", 1.0),
            kv_queue_delay_ns=getattr(args, "kv_queue_delay_ns", 0),
        )
        if network_backend == "ns3":
            ns3_config = Ns3Config(**ns3_overrides).for_policy(bandwidth_policy)
            if gated and bandwidth_policy.mode == "class_fair" and ns3_config.pg_scheduler == "dwrr":
                print("inference_sim: class_fair uses ns-3 DWRR arbitration for the tagged KV groups; "
                      "ep_priority selects strict priority", file=sys.stderr)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    bindings = {item.request: item for item in bundle.scenario.bindings}
    round_robin = policy.binding_mode == "rank_round_robin"
    decode_shuffle_seed = getattr(args, "decode_shuffle_seed", None)
    if decode_shuffle_seed is not None and not round_robin:
        raise SystemExit("--decode-shuffle-seed requires rank_round_robin binding")
    current_stage = bundle.stage in ("K", "L", "M")
    deploy = tuple(bundle.instance(item.value) for item in layout.instances)
    if round_robin or macro:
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
        engine = cleanup.enter_context(Ns3PacketEngine(bridge_lib, ns3_config=ns3_config, **engine_args))
        backend_fields["ns3_config"] = engine.ns3_config.to_document()
        backend_fields["kv_isolated_plane"] = engine.kv_isolated_plane
    else:
        engine = cleanup.enter_context(FlowEngine(bridge_lib, **engine_args))
    if stage_m and not (engine.supports_flow_batches and engine.supports_completion_batches):
        raise SystemExit(f"Stage M requires a flowSim bridge with batch support. Rebuild the library at {bridge_lib}.")
    fabric.start(engine)
    log = None if summary_only else EventLog(run_id=f"run-{run_dir.name}", config_digest=bundle.digest)
    if log is not None:
        log.begin_run(payload={"scenario": scenario_path.name, "stage": bundle.stage})
    engine.ledger.retain_records = not summary_only
    clock = UnifiedClock(engine, log=log, flow_prefix="g", collect_details=not summary_only)
    manager = CommunicationManager(clock=clock, layout=layout, library_path=planner_lib)
    cleanup.callback(manager.close)

    domains = {name: domain.capacity_bytes for name, domain in layout.memory_domains.items()}
    ledger = MemoryLedger(domains, track_audit=not summary_only)

    workload = bundle.active_workload
    runtimes = build_instance_runtimes(
        instances, manager=manager, ledger=ledger, geometry=geometry, model=model, profile=profile,
        prefix_cache_mode=prefix_cache_mode, prefix_block_tokens=workload.prefix_block_tokens,
    )
    prefill_runtime = runtimes[prefill_id]
    decode_runtime = runtimes[decode_id]
    observer = NetworkObserver(engine, layout)
    if summary_only:
        traffic_type = CompactTraffic
        if network_backend == "ns3":
            from .metrics.ns3_traffic import CompactPacketTraffic
            traffic_type = CompactPacketTraffic
        compact_traffic = traffic_type(manager, observer, run_dir / "progress.json")

    analytical = AnalyticalPredictor(profile, layout, instances, model, bundle.scenario.ep_batching)
    pipeline_class = JointScheduledPipeline if scheduling_enabled else FixedBindingPipeline
    scheduling_options = dict(scheduling=scheduling, predictor=analytical, slos=slos,
                              gate_mode=policy.kv_gate_mode, ep_priority=bandwidth_policy.mode == "ep_priority")
    if policy.binding_mode in PAPER_BASELINE_BINDING_MODES:
        scheduling_options["routing_seed"] = bundle.scenario.seed
        scheduling_options["prefix_block_tokens"] = workload.prefix_block_tokens
    pipeline_options = scheduling_options if scheduling_enabled else {"oracle_output_length": length_estimator == "oracle"}
    pipeline = pipeline_class(
        **pipeline_options,
        clock=clock,
        layout=layout,
        model=model,
        geometry=geometry,
        prefill=prefill_runtime,
        decode=decode_runtime,
        log=log,
        runtimes=runtimes,
        kv_after_prefill=kv_after_prefill,
        kv_block_bytes=block_bytes,
        ep_batching=bundle.scenario.ep_batching,
        fixed_binding_label=policy.binding_mode,
        decode_reserve_mode=reserve_mode,
        prefix_cache_mode=prefix_cache_mode,
    )

    timeout_ns = getattr(args, "request_timeout_ns", None)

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
        if binding is None and not macro:
            raise SystemExit(f"request {request.id} has no fixed binding")
        arrival = workload.arrival_ns(request)
        spec = RequestSpec(
            id=request.id, arrival_ns=arrival, prompt_tokens=request.prompt_tokens,
            max_output_tokens=request.max_output_tokens,
            prefill_instance=binding.prefill_instance if binding else prefill_id,
            decode_instance=binding.decode_instance if binding else decode_id,
            deadline_ns=None if timeout_ns is None else arrival + timeout_ns,
            prefill_rank=binding.prefill_rank if binding else None,
            decode_rank=binding.decode_rank if binding else None,
            prefix_hashes=request.prefix_hashes,
        )
        pipeline.submit(spec)

    prediction = None
    if predict and network_backend == "ns3":
        from .prediction import ns3_replay
        snapshot = build_snapshot(clock, pipeline, observer)
        identity = snapshot["digest"], bundle.digest, profile.to_document()
        if packet_forecast_identity is not None:
            if identity != packet_forecast_identity:
                raise RuntimeError("packet forecast initial state differs from the live run")
            forecast = pipeline.run(max_clock_steps=max_clock_steps)
            return ns3_replay.collect(snapshot, forecast, clock, geometry)
        prediction, steps = ns3_replay.predict(args, identity)
        write_json(run_dir / "predictions.json", {
            "network_backend": "ns3", "snapshot": snapshot, "prediction": prediction.to_document(),
            "shadow_runs": 1, "shadow_python_events": steps,
        })
    elif predict:
        predictor = LatencyPredictor(
            layout=layout, model=model, profile=profile,
            prefill=prefill_instance, decode=decode_instance, build_dir=planner_root,
            instances=instances if current_stage else None,
            kv_after_prefill=kv_after_prefill,
            kv_block_bytes=block_bytes,
            ep_batching=bundle.scenario.ep_batching,
            bandwidth_policy=bandwidth_policy,
        )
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
        snapshot = build_snapshot(clock, pipeline, observer)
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
    drain_end_ns = clock.now_ns()
    if log is not None:
        log.end_run(drain_end_ns)

    scheduling_snapshot = asdict(scheduling)
    if policy.binding_mode == "llm_d_default":
        scheduling_snapshot["llm_d_peak_prefill_tokens_per_second"] = pipeline.paper_baseline.llm_d_peak_prefill_tps
    else:
        scheduling_snapshot.pop("llm_d_peak_prefill_tokens_per_second")
    if policy.binding_mode not in DYNAMO_BINDING_MODES:
        scheduling_snapshot.pop("dynamo_overlap_credit")
        scheduling_snapshot.pop("dynamo_overlap_decay")
    if policy.binding_mode != "sglang_cache_aware":
        scheduling_snapshot.pop("sglang_cache_affinity_min_matched_tokens")
        scheduling_snapshot.pop("sglang_cache_affinity_min_match_ratio")
    write_json(
        run_dir / "config_snapshot.json",
        {
            "scenario": bundle.snapshot(),
            **backend_fields,
            "max_clock_steps": max_clock_steps,
            "summary_only": summary_only,
            **({"decode_shuffle_seed": decode_shuffle_seed} if decode_shuffle_seed is not None else {}),
            "layout": layout.snapshot(),
            "profile": profile.to_document(),
            "bandwidth_policy": bandwidth_policy.to_document(),
            "geometry": geometry.to_document(),
            "kv_transfer_timing": "prefill_done" if kv_after_prefill else "layer_ready",
            "kv_transfer_block_bytes": None if kv_after_prefill else block_bytes,
            **({"scheduling": {
                **scheduling_snapshot, "binding_mode": policy.binding_mode,
                "kv_gate_mode": policy.kv_gate_mode, "decode_reserve_mode": reserve_mode,
                "slo_by_request": {key: asdict(value) for key, value in slos.items()},
            }} if scheduling_enabled or reserve_mode != "oracle_full" or slo_overridden else {}),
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
    summary = {
        "scenario": scenario_path.name,
        **backend_fields,
        "stage": bundle.stage,
        "requests": len(workload.requests),
        "finished": sum(1 for record in report.requests if record.state.value == "finished"),
        "incomplete": incomplete,
        "cancelled_or_timed_out": failed,
        "tokens": sum(record.emitted for record in report.requests),
        "simulated_time_ns": drain_end_ns,
        "clock_steps": clock.step_count,
        "max_clock_steps": max_clock_steps,
        "complete": report.complete,
        "violations": violations,
        "ledger": ledger.snapshot(),
        "requests_detail": [
            record.to_document(include_prefix_cache=report.prefix_cache_enabled) for record in report.requests
        ],
        "prefix_cache": pipeline.prefix_cache_stats(),
    }
    if current_stage:
        summary["engine"] = engine.stats()
        summary["ledger_peaks"] = ledger.peaks()
        summary["rejected"] = pipeline.rejected if scheduling_enabled else []
        if not summary_only:
            write_json(run_dir / "results" / "ledger_audit.json", ledger.audit())
    if summary_only:
        write_json(run_dir / "results" / "ep_kv_link_summary.json", compact_traffic.to_document(drain_end_ns))
    elif stage_m and network_backend == "ns3":
        from .metrics.ns3_traffic import PacketTraffic
        PacketTraffic(engine, fabric).write_stage_m_details(run_dir / "results", manager.operations, runtimes)
    elif stage_m:
        write_stage_m_details(run_dir / "results", manager.operations, runtimes, fabric)
    if prediction is not None:
        summary["prediction"] = prediction_errors(report, prediction)
    demoted = {key for key, choice in pipeline.decisions.items() if choice.demoted} if scheduling_enabled else set()
    decode_domains = {
        domain for name, runtime in runtimes.items() if runtime.instance.role == "decode"
        for domain in (rank.memory_domain for rank in layout.instance_ranks(name))
    }
    summary["slo_goodput"] = slo_goodput(
        report.requests, slos, analytical, end_ns=drain_end_ns, demoted=demoted,
        oom_events=pipeline.oom_events,
        decode_peaks={name: value for name, value in ledger.peaks().items() if name in decode_domains},
        steady_start_ns=scheduling.steady_start_ns, steady_end_ns=scheduling.steady_end_ns,
    )
    if pipeline.oom_events:
        summary["oom_diagnostics"] = pipeline.oom_events
    if scheduling_enabled:
        write_json(run_dir / "results" / "scheduling_summary.json", {
            **pipeline.scheduling_summary(),
            "admission_status": {
                key: "SLO_DEMOTED" if decision.demoted else "SLO_ACTIVE"
                for key, decision in pipeline.decisions.items()
            },
            "demoted_requests": sorted(demoted), "rejected_requests": pipeline.rejected,
        })
    write_json(run_dir / "run_summary.json", summary)
    if prediction is not None:
        write_json(
            run_dir / "results" / "prediction_errors.json",
            summary["prediction"],
        )

    if violations:
        print(f"inference_sim: {len(violations)} internal violations", file=sys.stderr)
        return 3
    if incomplete:
        print(
            "inference_sim: run incomplete; requests without a terminal state: " + ", ".join(incomplete),
            file=sys.stderr,
        )
        return 2
    if failed:
        print(
            "inference_sim: run finished with non-completed requests: " + ", ".join(failed),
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
    run_parser.add_argument("--decode-batch-context", choices=("mean", "max"),
                            help="Decode 2D grid context (default: profile setting or mean, max for padded replay)")
    run_parser.add_argument("--prefill-tokens-per-rank", type=_positive_int,
                            help="override the total Prefill tokens per rank and wave")
    run_parser.add_argument("--prefill-chunk-tokens", type=_positive_int,
                            help="override the Prefill tokens per request and wave")
    run_parser.add_argument("--max-clock-steps", type=int,
                            help="clock step limit (default: 100,000,000 for Stage M, 1,000,000 otherwise)")
    telemetry = run_parser.add_mutually_exclusive_group()
    telemetry.add_argument("--summary-only", action="store_true",
                           help="retain request metrics and aggregate network traffic (Stage M default without --predict)")
    telemetry.add_argument("--full-telemetry", dest="summary_only", action="store_false",
                           help="retain per-event and per-flow records")
    run_parser.set_defaults(summary_only=None)
    run_parser.add_argument("--bandwidth-mode", choices=BANDWIDTH_MODES,
                            help="link arbitration (class_fair by default for flowSim Stage M, per_flow for other runs)")
    run_parser.add_argument("--ep-weight", type=float, default=1.0,
                            help="class_fair weight of a flowsim EP operation or the ns-3 EP priority group")
    run_parser.add_argument("--kv-weight", type=float, default=1.0,
                            help="class_fair weight of a flowsim KV connection or the ns-3 KV priority group")
    run_parser.add_argument("--kv-queue-delay-ns", type=int, default=0,
                            help="flowSim-only EP startup delay when its path already carries active KV")
    run_parser.add_argument("--prefix-cache-mode", choices=("off", "p_only", "pd"), default="off",
                            help="reuse complete GPU-local prefix blocks on Prefill or on both Prefill and Decode")
    run_parser.add_argument("--kv-after-prefill", action="store_true",
                            help="send one full-prompt KV flow per shard after prefill")
    run_parser.add_argument("--kv-isolated-plane", action="store_true",
                            help="route KV flows on a physically isolated duplicate fabric plane (zero EP/KV link sharing)")
    run_parser.add_argument("--moe-routing-mode", choices=MOE_ROUTING_MODES, default=None,
                            help="MoE expert routing mode (default: scattered with GPU dedup)")
    run_parser.add_argument("--moe-skew-alpha", type=float, default=None,
                            help="Zipf hot-expert skew exponent alpha >= 0 (default: 0.3; 0.0 = uniform)")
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
    run_parser.add_argument("--binding-mode", choices=BINDING_MODES)
    run_parser.add_argument("--kv-gate-mode", choices=KV_GATE_MODES)
    run_parser.add_argument("--llm-d-peak-prefill-tps", type=_positive_float,
                            help="llm-d peak Prefill throughput in tokens/s (default: auto-calibrated from compute profile)")
    run_parser.add_argument("--dynamo-overlap-credit", type=_non_negative_float, default=1.0,
                            help="Dynamo Prefill credit per locally cached token (default: %(default)s)")
    run_parser.add_argument("--dynamo-overlap-decay", type=_non_negative_float, default=0.0,
                            help="Dynamo Prefill credit decay per excess block normalized by request blocks")
    run_parser.add_argument("--sglang-cache-affinity-min-matched-tokens", type=_positive_int, default=1024,
                            help="SGLang reorg minimum matched tokens (default: %(default)s)")
    run_parser.add_argument("--sglang-cache-affinity-min-match-ratio", type=_unit_interval,
                            help="SGLang reorg optional minimum matched fraction in [0, 1]")
    run_parser.add_argument("--kv-block-bytes", type=_positive_int)
    run_parser.add_argument("--window-ms", type=_positive_float)
    run_parser.add_argument("--slo-ttft-mode", choices=("fixed", "prompt_aware"))
    run_parser.add_argument("--slo-ttft-min-ms", type=_positive_float)
    run_parser.add_argument("--slo-ttft-scale", type=_positive_float)
    run_parser.add_argument("--slo-handoff-ms", type=_positive_float)
    run_parser.add_argument("--slo-itl-ms", type=_positive_float)
    run_parser.add_argument("--decode-reserve-mode", choices=DECODE_RESERVE_MODES)
    run_parser.add_argument("--length-estimator", choices=LENGTH_ESTIMATORS, default="rolling")
    run_parser.add_argument("--open-loop", action="store_true")
    run_parser.add_argument("--no-swap", action="store_true")
    run_parser.add_argument("--no-endpoint-gate", action="store_true")
    run_parser.add_argument("--steady-start-s", type=_non_negative_float, default=20.0)
    run_parser.add_argument("--steady-end-s", type=_positive_float, default=45.0)
    run_parser.add_argument("--length-prior-mean", type=_positive_float, default=333.0)
    run_parser.add_argument("--length-prior-std", type=_positive_float, default=120.0)
    run_parser.set_defaults(func=run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
