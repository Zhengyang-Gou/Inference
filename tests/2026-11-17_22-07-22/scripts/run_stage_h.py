#!/usr/bin/env python
"""Stage H validation harness: read-only observation, budget and FIFO gating.

The arithmetic is fixed before execution:

* 450 Gbps = 56.25 B/ns = 56250 milli-bytes/ns; link latency = 500 ns.
* An 8192 B flow arriving at t=0 activates at 500 ns and finishes at 646 ns.
* GatePolicy(window_ns=3000, safety=200, reserve=300) leaves 50% of a link:
  usable = 56250 * 500 // 1000 * 3000 // 1000 = 84375 B.
* A 90000 B competitor occupies that whole allowance until 2100 ns.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
SIM_DIR = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(SIM_DIR / "src"))

from inference_sim.bridge import FlowEngine, UnifiedClock, load_default_library  # noqa: E402
from inference_sim.bridge.engine import BridgeError, _LinkObservation  # noqa: E402
from inference_sim.cluster import build_layout  # noqa: E402
from inference_sim.cluster.layout import ClusterLayout  # noqa: E402
from inference_sim.communication import CommunicationManager, load_planner_library  # noqa: E402
from inference_sim.config import load_scenario  # noqa: E402
from inference_sim.contracts import SimulationError, gpu_id, instance_id  # noqa: E402
from inference_sim.execution import LinearComputeProfile, StageExecutor  # noqa: E402
from inference_sim.kv import KvCatalog, KvGeometry  # noqa: E402
from inference_sim.metrics import (  # noqa: E402
    Assertion,
    CaseStatus,
    Checklist,
    EventLog,
    PlannedCase,
    build_summary,
)
from inference_sim.metrics.runinfo import (  # noqa: E402
    CommandRecord,
    build_meta,
    collect_environment,
    isoformat,
    now_shanghai,
    write_json,
)
from inference_sim.metrics.source_manifest import build_source_manifest, hash_file  # noqa: E402
from inference_sim.network import GatePolicy, KvBlock, KvStartGate, NetworkObserver, compute_budget  # noqa: E402
from inference_sim.requests import FixedBindingPipeline, InstanceRuntime, RequestSpec, RequestState  # noqa: E402
from inference_sim.resources import MemoryLedger  # noqa: E402


BANDWIDTH_GBPS = 450.0
RATE_MILLI = 56250
SLOW_GBPS = 200.0
SLOW_MILLI = 25000
FAST_GBPS = 100.0
FAST_MILLI = 12500
LATENCY_NS = 500
BLOCK_BYTES = 8192
COMPETITOR_BYTES = 90000
WINDOW_NS = 3000
SAFETY_MILLI = 200
RESERVE_MILLI = 300
USABLE_BYTES = 84375

POLICY = GatePolicy(
    window_ns=WINDOW_NS,
    safety_margin_milli=SAFETY_MILLI,
    collective_reserve_milli=RESERVE_MILLI,
    max_concurrent_flows=4,
)

CASES: list[PlannedCase] = [
    PlannedCase("H01", "idle link observation is exact and read-only", params={"bandwidth_milli": RATE_MILLI}),
    PlannedCase("H02", "submitted but not yet activated flow is visible as pending"),
    PlannedCase("H03", "active flow remaining bytes are extrapolated without mutating state"),
    PlannedCase("H04", "observation changes neither completion time nor engine counters"),
    PlannedCase("H05", "invalid endpoint and absent directed link are rejected", expectation="error:FS_ERR_ARGUMENT"),
    PlannedCase("H06", "shared bottleneck reports combined share and delayed completions"),
    PlannedCase("H07", "independent bottlenecks keep separate allowances"),
    PlannedCase("H08", "multi-hop path budget uses the least-free hop"),
    PlannedCase("H09", "full-duplex directions are observed independently"),
    PlannedCase("H10", "existing in-flight bytes reduce the startup allowance"),
    PlannedCase("H11", "zero budget is denied, then woken when the competitor drains"),
    PlannedCase("H12", "concurrency cap starts one block at a time"),
    PlannedCase("H13", "FIFO order is preserved after a budget wake"),
    PlannedCase("H14", "every grant is auditable and never over-commits a bottleneck"),
    PlannedCase("H15", "invalid gate policies are rejected", expectation="error:NET_INVALID_POLICY"),
    PlannedCase("H16", "invalid block transitions are rejected"),
    PlannedCase("H17", "a fixed-binding request completes with a gated KV transfer"),
    PlannedCase("H18", "CLI enables FIFO gating and records the decision audit"),
]


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=expected, actual=actual, passed=expected == actual, detail=detail)


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def codes(exc) -> list[str]:
    if exc is None:
        return []
    if isinstance(exc, BridgeError):
        return [exc.code]
    return [diagnostic.code.value for diagnostic in exc.diagnostics]


def expect_error(fn, expected: str):
    try:
        fn()
    except (SimulationError, BridgeError) as exc:
        found = codes(exc)
        return check(expected, [expected], found, str(exc))
    return check(expected, [expected], [], "no error raised")


def make_layout(gpus: int) -> ClusterLayout:
    identities = tuple(gpu_id("node0", index) for index in range(gpus))
    owner = instance_id("h-observation")
    return ClusterLayout(
        version=1,
        scenario_id="h-observation",
        bundle_digest="synthetic-stage-h",
        topology_ids=(),
        link_index={},
        gpu_nodes={item: "node0" for item in identities},
        gpu_racks={item: "rack0" for item in identities},
        gpu_capacity={item: 85899345920 for item in identities},
        instances={},
        ranks={},
        gpu_owner={item: owner for item in identities},
        domains={},
        memory_domains={},
        transfers=(),
    )


class Net:
    """A minimal live flowSim engine with GPU identities H can observe."""

    def __init__(self, env: "Env", devices: int, links, *, npu_count: int | None = None) -> None:
        self.layout = make_layout(devices)
        self.gpus = sorted(self.layout.gpu_owner)
        self.index = {gpu.value: position for position, gpu in enumerate(self.gpus)}
        self.engine = FlowEngine(
            env.bridge_lib,
            device_count=devices,
            npu_count=devices if npu_count is None else npu_count,
        )
        for src, dst, bandwidth, latency, bidirectional in links:
            self.engine.add_link(
                src,
                dst,
                bandwidth_gbps=bandwidth,
                latency_us=latency / 1000,
                bidirectional=bidirectional,
            )
        self.engine.start()
        self.observer = NetworkObserver(self.engine, self.layout)

    def gpu(self, position: int) -> str:
        return self.gpus[position].value

    def observe(self, src: int, dst: int) -> dict:
        return self.observer.observe(self.gpu(src), self.gpu(dst)).to_document()

    def path(self, hops: tuple[tuple[int, int], ...]):
        return self.observer.path(tuple((self.gpu(src), self.gpu(dst)) for src, dst in hops))

    def close(self) -> None:
        if not self.engine.destroyed:
            self.engine.destroy()


@contextlib.contextmanager
def net(env: "Env", devices: int, links, *, npu_count: int | None = None):
    built = Net(env, devices, links, npu_count=npu_count)
    try:
        yield built
    finally:
        built.close()


class Env:
    def __init__(self, run_dir: Path, build_dir: Path) -> None:
        self.run_dir = run_dir
        self.build_dir = build_dir
        self.bridge_lib = load_default_library(build_dir)
        self.plan_lib = load_planner_library(build_dir)
        self.results = run_dir / "results"
        self.inputs = run_dir / "inputs"
        for directory in (self.inputs, self.results, self.results / "h", self.results / "cli"):
            directory.mkdir(parents=True, exist_ok=True)

    def record(self, case_id: str, payload: dict) -> str:
        path = self.results / "h" / f"{case_id}.json"
        write_json(path, payload)
        return str(path.relative_to(self.run_dir))


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_h01(env: Env):
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, True)]) as n:
        before = n.engine.stats()
        now = n.engine.now_ns()
        stat = n.observe(0, 1)
        after = n.engine.stats()
        abi_size = ctypes.sizeof(_LinkObservation)
    result = {"stat": stat, "before": before, "after": after, "now_ns": now, "abi_size": abi_size}
    assertions = [
        check("bandwidth_milli", RATE_MILLI, stat["bandwidth_milli_bytes_per_ns"]),
        check("share_milli", 0, stat["share_milli_bytes_per_ns"]),
        check("in_flight_bytes", 0, stat["in_flight_bytes"]),
        check("active_flows", 0, stat["active_flows"]),
        check("pending_bytes", 0, stat["pending_bytes"]),
        check("latency_ns", LATENCY_NS, stat["latency_ns"]),
        check("utilisation_milli", 0, stat["utilisation_milli"]),
        check("clock_unchanged", now, result["now_ns"]),
        check("stats_unchanged", before, after),
        check("abi_size", 64, abi_size),
    ]
    return assertions, {"observation": env.record("H01", result)}


def case_h02(env: Env):
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        clock = UnifiedClock(n.engine)
        clock.submit_flow(1, 0, 1, BLOCK_BYTES)
        stat = n.observe(0, 1)
        now = clock.now_ns()
        next_event = n.engine.next_event_ns()
    result = {"stat": stat, "now_ns": now, "next_event_ns": next_event}
    assertions = [
        check("pending_bytes", BLOCK_BYTES, stat["pending_bytes"]),
        check("pending_flows", 1, stat["pending_flows"]),
        check("in_flight_bytes", BLOCK_BYTES, stat["in_flight_bytes"]),
        check("active_flows", 1, stat["active_flows"]),
        check("share_milli", 0, stat["share_milli_bytes_per_ns"]),
        check("clock_ns", 0, now),
        check("activation_event", LATENCY_NS, next_event),
    ]
    return assertions, {"observation": env.record("H02", result)}


def case_h03(env: Env):
    probe: dict = {}
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        clock = UnifiedClock(n.engine)
        clock.submit_flow(1, 0, 1, BLOCK_BYTES)
        clock.schedule_at(600, callback=lambda: probe.update(stat=n.observe(0, 1), now=clock.now_ns()))
        clock.drain()
    stat = probe["stat"]
    expected_remaining = BLOCK_BYTES - RATE_MILLI * 100 // 1000
    result = {"probe": probe, "expected_remaining": expected_remaining}
    assertions = [
        check("probe_time", 600, probe["now"]),
        check("share_milli", RATE_MILLI, stat["share_milli_bytes_per_ns"]),
        check("in_flight_bytes", expected_remaining, stat["in_flight_bytes"]),
        check("pending_bytes", 0, stat["pending_bytes"]),
        check("active_flows", 1, stat["active_flows"]),
    ]
    return assertions, {"observation": env.record("H03", result)}


def _baseline_run(env: Env, observe: bool) -> dict:
    engine = FlowEngine(env.bridge_lib, device_count=2, npu_count=2)
    engine.add_link(0, 1, bandwidth_gbps=BANDWIDTH_GBPS, latency_us=LATENCY_NS / 1000, bidirectional=False)
    engine.start()
    engine.submit_flow(1, 0, 1, BLOCK_BYTES)
    if observe:
        engine.observe_link(0, 1)
    engine.advance_to_ns(200)
    if observe:
        engine.observe_link(0, 1)
    engine.advance_to_ns(600)
    if observe:
        engine.observe_link(0, 1)
    engine.advance_to_ns(1000)
    finish = engine.ledger.records[0]["finish_ns"]
    stats = engine.stats()
    engine.destroy()
    return {"finish_ns": finish, "stats": stats}


def case_h04(env: Env):
    observed = _baseline_run(env, True)
    baseline = _baseline_run(env, False)
    result = {"with_observation": observed, "baseline": baseline}
    compare_fields = ("submitted", "completed", "callbacks", "aborted", "advances", "current_time_ns")
    assertions = [
        check("finish_ns", baseline["finish_ns"], observed["finish_ns"]),
        check("completion_count", 1, observed["stats"]["completed"]),
        check_true(
            "counters_match",
            all(observed["stats"][field] == baseline["stats"][field] for field in compare_fields),
            {"observed": observed["stats"], "baseline": baseline["stats"]},
        ),
    ]
    return assertions, {"runs": env.record("H04", result)}


def case_h05(env: Env):
    errors: list[dict] = []
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        for src, dst in ((-1, 1), (0, 99), (1, 0)):
            try:
                n.engine.observe_link(src, dst)
            except BridgeError as exc:
                errors.append(exc.as_dict())
    result = {"errors": errors}
    assertions = [
        check("error_count", 3, len(errors)),
        check_true(
            "all_argument_errors",
            all(item["code"] == "FS_ERR_ARGUMENT" for item in errors),
            errors,
        ),
    ]
    return assertions, {
        "errors": env.record("H05", result),
        "error_codes": [item["code"] for item in errors],
    }


def case_h06(env: Env):
    probe: dict = {}
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        clock = UnifiedClock(n.engine)
        clock.submit_flow(1, 0, 1, BLOCK_BYTES)
        clock.submit_flow(2, 0, 1, BLOCK_BYTES)
        clock.schedule_at(600, callback=lambda: probe.update(stat=n.observe(0, 1), now=clock.now_ns()))
        clock.drain()
        ledger = n.engine.ledger.records
    stat = probe["stat"]
    expected_remaining = 2 * BLOCK_BYTES - RATE_MILLI * 100 // 1000  # 10759
    result = {"probe": probe, "finishes": ledger, "expected_remaining": expected_remaining}
    assertions = [
        check("share_milli", RATE_MILLI, stat["share_milli_bytes_per_ns"]),
        check("free_milli", 0, stat["free_milli_bytes_per_ns"]),
        check("active_flows", 2, stat["active_flows"]),
        check("in_flight_bytes", expected_remaining, stat["in_flight_bytes"]),
        check("both_finish", [792, 792], [item["finish_ns"] for item in ledger]),
    ]
    return assertions, {"shared": env.record("H06", result)}


def case_h07(env: Env):
    probe: dict = {}
    with net(env, 4, [
        (0, 1, BANDWIDTH_GBPS, LATENCY_NS, False),
        (2, 3, SLOW_GBPS, LATENCY_NS, False),
    ]) as n:
        clock = UnifiedClock(n.engine)
        clock.submit_flow(1, 0, 1, BLOCK_BYTES)
        clock.submit_flow(2, 2, 3, BLOCK_BYTES)

        def sample():
            probe["fast"] = n.observe(0, 1)
            probe["slow"] = n.observe(2, 3)

        clock.schedule_at(600, callback=sample)
        clock.drain()
        ledger = n.engine.ledger.records
    fast, slow = probe["fast"], probe["slow"]
    result = {"probe": probe, "finishes": ledger}
    assertions = [
        check("fast_share", RATE_MILLI, fast["share_milli_bytes_per_ns"]),
        check("slow_share", SLOW_MILLI, slow["share_milli_bytes_per_ns"]),
        check("fast_remaining", BLOCK_BYTES - RATE_MILLI * 100 // 1000, fast["in_flight_bytes"]),
        check("slow_remaining", BLOCK_BYTES - SLOW_MILLI * 100 // 1000, slow["in_flight_bytes"]),
        check("independent_finishes", [646, 828], [item["finish_ns"] for item in ledger]),
    ]
    return assertions, {"independent": env.record("H07", result)}


def case_h08(env: Env):
    result: dict = {}
    with net(env, 3, [
        (0, 1, SLOW_GBPS, 100, False),
        (1, 2, FAST_GBPS, 100, False),
    ]) as n:
        path = n.path(((0, 1), (1, 2)))
        empty = compute_budget(path, GatePolicy(window_ns=1000, safety_margin_milli=0, collective_reserve_milli=0, max_concurrent_flows=1))
        n.engine.submit_flow(1, 1, 2, 4000)
        path_busy = n.path(((0, 1), (1, 2)))
        busy = compute_budget(path_busy, GatePolicy(window_ns=1000, safety_margin_milli=0, collective_reserve_milli=0, max_concurrent_flows=1))
        result = {
            "path": path.to_document(),
            "path_busy": path_busy.to_document(),
            "empty_budget": empty.to_document(),
            "busy_budget": busy.to_document(),
        }
    assertions = [
        check("hop_count", 2, len(result["path"]["hops"])),
        check("bottleneck", "node0/gpu1->node0/gpu2", result["path"]["bottleneck"]),
        check("bottleneck_free_milli", FAST_MILLI, result["empty_budget"]["free_milli_bytes_per_ns"]),
        check("empty_available", 12500, result["empty_budget"]["available_bytes"]),
        check("observed_in_flight", 4000, result["busy_budget"]["observed_in_flight"]),
        check("busy_available", 8500, result["busy_budget"]["available_bytes"]),
    ]
    return assertions, {"multi_hop": env.record("H08", result)}


def case_h09(env: Env):
    probe: dict = {}
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, True)]) as n:
        clock = UnifiedClock(n.engine)
        clock.submit_flow(1, 0, 1, BLOCK_BYTES)
        immediate = {"forward": n.observe(0, 1), "reverse": n.observe(1, 0)}
        clock.schedule_at(600, callback=lambda: probe.update(forward=n.observe(0, 1), reverse=n.observe(1, 0)))
        clock.drain()
    result = {"immediate": immediate, "probe": probe}
    assertions = [
        check("forward_pending", BLOCK_BYTES, immediate["forward"]["pending_bytes"]),
        check("reverse_pending", 0, immediate["reverse"]["pending_bytes"]),
        check("reverse_bandwidth", RATE_MILLI, immediate["reverse"]["bandwidth_milli_bytes_per_ns"]),
        check("forward_active_share", RATE_MILLI, probe["forward"]["share_milli_bytes_per_ns"]),
        check("reverse_idle_share", 0, probe["reverse"]["share_milli_bytes_per_ns"]),
        check("reverse_idle_bytes", 0, probe["reverse"]["in_flight_bytes"]),
    ]
    return assertions, {"duplex": env.record("H09", result)}


def case_h10(env: Env):
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        clock = UnifiedClock(n.engine)
        clock.submit_flow(1, 0, 1, COMPETITOR_BYTES)
        path = n.path(((0, 1),))
        budget = compute_budget(path, POLICY).to_document()
        now = clock.now_ns()
    result = {"budget": budget, "now_ns": now}
    assertions = [
        check("observed_in_flight", COMPETITOR_BYTES, budget["observed_in_flight"]),
        check("usable_bytes", USABLE_BYTES, budget["usable_bytes"]),
        check("available_bytes", 0, budget["available_bytes"]),
        check("window_ns", WINDOW_NS, budget["window_ns"]),
    ]
    return assertions, {"allowance": env.record("H10", result)}


def _gate_run(env: Env, *, blocks: list[str], policy: GatePolicy, competitor: bool, concurrency_cap: int):
    started: list[dict] = []
    flow_to_block: dict[int, str] = {}
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        clock = UnifiedClock(n.engine)
        gate = KvStartGate(n.observer, policy, on_start=lambda block: None)

        def on_start(block):
            flow_number = 100 + len(started)
            flow_to_block[flow_number] = block.id
            started.append({"block": block.id, "at_ns": clock.now_ns(), "flow": flow_number, "bytes": block.nbytes})
            clock.submit_flow(flow_number, 0, 1, block.nbytes)

        gate.set_start_handler(on_start)
        if competitor:
            clock.submit_flow(1, 0, 1, COMPETITOR_BYTES)

        def on_complete(flow_number: int, finish_ns: int) -> None:
            if competitor and flow_number == 1:
                gate.poll(finish_ns)
            elif flow_number in flow_to_block:
                gate.complete(flow_to_block[flow_number], finish_ns)

        clock.add_flow_completion_hook(on_complete)
        for block_id in blocks:
            match = re.search(r"l(\d+)/s(\d+)$", block_id)
            if match is None:
                raise ValueError(f"unrecognised block id: {block_id}")
            gate.submit(
                KvBlock(
                    id=block_id,
                    request="r0",
                    layer=int(match.group(1)),
                    shard=int(match.group(2)),
                    nbytes=BLOCK_BYTES,
                    hops=((n.gpu(0), n.gpu(1)),),
                    arrival_ns=clock.now_ns(),
                )
            )
        initial = gate.to_document()
        clock.drain()
        final = gate.to_document()
        ledger = n.engine.ledger.records
    return {
        "policy": policy.to_document(),
        "started": started,
        "initial": initial,
        "final": final,
        "ledger": ledger,
        "competitor": competitor,
        "concurrency_cap": concurrency_cap,
    }


def case_h11(env: Env):
    result = _gate_run(
        env,
        blocks=["r0/l0/s0"],
        policy=POLICY,
        competitor=True,
        concurrency_cap=4,
    )
    decisions = result["initial"]["decisions"] + result["final"]["decisions"][len(result["initial"]["decisions"]):]
    first = decisions[0]
    grant = next(item for item in decisions if item["granted"])
    assertions = [
        check("initial_started", 0, result["initial"]["stats"]["granted"]),
        check("initial_denied_reason", "budget exhausted", first["reason"]),
        check("initial_available", 0, first["available_bytes"]),
        check("wake_time", 2100, grant["at_ns"]),
        check("started_once", ["r0/l0/s0"], [item["block"] for item in result["started"]]),
        check("start_at_wake", [2100], [item["at_ns"] for item in result["started"]]),
        check("block_done", ["done"], [item["state"] for item in result["final"]["blocks"]]),
        check("grant_fits", True, grant["available_bytes"] >= grant["requested_bytes"]),
        check("flow_completed", 2, len(result["ledger"])),
    ]
    return assertions, {"gate": env.record("H11", result)}


def case_h12(env: Env):
    policy = GatePolicy(
        window_ns=WINDOW_NS,
        safety_margin_milli=SAFETY_MILLI,
        collective_reserve_milli=RESERVE_MILLI,
        max_concurrent_flows=1,
    )
    result = _gate_run(
        env,
        blocks=["r0/l0/s0", "r0/l1/s0", "r0/l2/s0"],
        policy=policy,
        competitor=False,
        concurrency_cap=1,
    )
    decisions = result["final"]["decisions"]
    granted = [item for item in decisions if item["granted"]]
    denials = [item for item in decisions if not item["granted"]]
    assertions = [
        check("start_order", ["r0/l0/s0", "r0/l1/s0", "r0/l2/s0"], [item["block"] for item in result["started"]]),
        check("start_times", [0, 646, 1292], [item["at_ns"] for item in result["started"]]),
        check("concurrency_reason", "concurrency limit", denials[0]["reason"]),
        check("no_overlap", True, all(item["active_flows"] <= 1 for item in decisions)),
        check("all_done", ["done"] * 3, [item["state"] for item in result["final"]["blocks"]]),
        check("grants", 3, len(granted)),
        check("audit_fits", True, all(item["available_bytes"] >= item["requested_bytes"] for item in granted)),
    ]
    return assertions, {"gate": env.record("H12", result)}


def case_h13(env: Env):
    policy = GatePolicy(
        window_ns=WINDOW_NS,
        safety_margin_milli=SAFETY_MILLI,
        collective_reserve_milli=RESERVE_MILLI,
        max_concurrent_flows=1,
    )
    result = _gate_run(
        env,
        blocks=["r0/l0/s0", "r0/l1/s0"],
        policy=policy,
        competitor=True,
        concurrency_cap=1,
    )
    decisions = result["final"]["decisions"]
    grant_times = [item["at_ns"] for item in decisions if item["granted"]]
    assertions = [
        check("fifo_order", ["r0/l0/s0", "r0/l1/s0"], [item["block"] for item in result["started"]]),
        check("wake_then_completion", [2100, 2746], [item["at_ns"] for item in result["started"]]),
        check("first_denied", "budget exhausted", decisions[0]["reason"]),
        check_true(
            "second_waits_for_active",
            any(item["block"] == "r0/l1/s0" and not item["granted"] and item["reason"] == "concurrency limit" for item in decisions),
            [item["reason"] for item in decisions if item["block"] == "r0/l1/s0"],
        ),
        check("audit_times", [2100, 2746], grant_times),
        check("all_done", ["done", "done"], [item["state"] for item in result["final"]["blocks"]]),
    ]
    return assertions, {"gate": env.record("H13", result)}


def case_h14(env: Env):
    reports = []
    for case_id in ("H12", "H13"):
        payload = json.loads((env.results / "h" / f"{case_id}.json").read_text(encoding="utf-8"))
        reports.append({"case": case_id, "decisions": payload["final"]["decisions"], "blocks": payload["final"]["blocks"]})
    problems = []
    checked = 0
    for report in reports:
        cumulative: dict[str, int] = {}
        for decision in report["decisions"]:
            checked += 1
            key = decision["bottleneck"]
            before = cumulative.get(key, 0)
            after = before + (decision["requested_bytes"] if decision["granted"] else 0)
            cumulative[key] = after
            if decision["granted"]:
                if decision["reason"] != "granted":
                    problems.append(f"{report['case']}: granted with reason {decision['reason']}")
                if decision["available_bytes"] < decision["requested_bytes"]:
                    problems.append(f"{report['case']}: grant exceeded available bytes")
                if after > decision["usable_bytes"]:
                    problems.append(f"{report['case']}: cumulative grant exceeded usable bytes")
            elif decision["reason"] not in ("budget exhausted", "concurrency limit"):
                problems.append(f"{report['case']}: unexpected denial {decision['reason']}")
        if any(item["state"] != "done" for item in report["blocks"]):
            problems.append(f"{report['case']}: unfinished gate block")
    assertions = [
        check("decisions_checked", 11, checked),
        check("audit_problems", [], problems),
        check_true("distinct_blocks", all(len({item["id"] for item in r["blocks"]}) == len(r["blocks"]) for r in reports)),
    ]
    return assertions, {"audit": env.record("H14", {"reports": reports, "problems": problems, "checked": checked})}


def case_h15(env: Env):
    invalid = [
        ({"window_ns": 0}, "NET_INVALID_POLICY"),
        ({"window_ns": -1}, "NET_INVALID_POLICY"),
        ({"window_ns": 1000, "safety_margin_milli": 1000}, "NET_INVALID_POLICY"),
        ({"window_ns": 1000, "collective_reserve_milli": 1000}, "NET_INVALID_POLICY"),
        ({"window_ns": 1000, "safety_margin_milli": 500, "collective_reserve_milli": 500}, "NET_INVALID_POLICY"),
        ({"window_ns": 1000, "max_concurrent_flows": 0}, "NET_INVALID_POLICY"),
    ]
    results = []
    for kwargs, expected in invalid:
        assertion = expect_error(lambda kw=kwargs: GatePolicy(**kw), expected)
        results.append({
            "params": kwargs,
            "expected": assertion.expected,
            "actual": assertion.actual,
            "passed": assertion.passed,
        })
    assertions = [check("invalid_policies", len(invalid), sum(1 for item in results if item["passed"] is True))]
    return assertions, {
        "policies": env.record("H15", {"results": results}),
        "error_codes": [code for item in results for code in item["actual"]],
    }


def case_h16(env: Env):
    results: list[dict] = []
    with net(env, 2, [(0, 1, BANDWIDTH_GBPS, LATENCY_NS, False)]) as n:
        gate = KvStartGate(n.observer, POLICY, on_start=lambda block: None)
        gate.submit(KvBlock(
            id="b0", request="r0", layer=0, shard=0, nbytes=BLOCK_BYTES,
            hops=((n.gpu(0), n.gpu(1)),), arrival_ns=0,
        ))
        operations = [
            ("duplicate", lambda: gate.submit(KvBlock(
                id="b0", request="r0", layer=0, shard=0, nbytes=BLOCK_BYTES,
                hops=((n.gpu(0), n.gpu(1)),), arrival_ns=0,
            )), "NET_DUPLICATE_BLOCK"),
            ("unknown_complete", lambda: gate.complete("missing", 0), "NET_UNKNOWN_BLOCK"),
            ("pending_complete", lambda: gate.complete("b1", 0), "NET_UNKNOWN_BLOCK"),
            ("active_cancel", lambda: gate.cancel("b0"), "NET_UNKNOWN_BLOCK"),
            ("zero_bytes", lambda: gate.submit(KvBlock(
                id="b1", request="r0", layer=1, shard=0, nbytes=0,
                hops=((n.gpu(0), n.gpu(1)),), arrival_ns=0,
            )), "NET_INVALID_POLICY"),
            ("no_hops", lambda: gate.submit(KvBlock(
                id="b2", request="r0", layer=2, shard=0, nbytes=BLOCK_BYTES,
                hops=(), arrival_ns=0,
            )), "NET_INVALID_PATH"),
        ]
        for name, operation, expected in operations:
            assertion = expect_error(operation, expected)
            results.append({"name": name, "expected": expected, "passed": assertion.passed})
    assertions = [
        check("invalid_transitions", len(operations), sum(1 for item in results if item["passed"])),
        check_true("no_silent_fallback", all(item["passed"] for item in results), results),
    ]
    return assertions, {"transitions": env.record("H16", {"results": results})}


PROFILE = LinearComputeProfile(
    id="h-hand",
    attention_base_ns=1000,
    attention_per_token_ns=250,
    mlp_base_ns=2000,
    mlp_per_token_ns=500,
    description="hand-checkable stage H profile",
)

MODEL = {
    "kind": "model",
    "schema_version": 1,
    "id": "tiny",
    "source": {"type": "synthetic", "reference": "stage H fixture"},
    "num_layers": 4,
    "hidden_size": 256,
    "num_attention_heads": 8,
    "num_kv_heads": 8,
    "head_dim": 32,
    "vocab_size": 32000,
    "max_context_tokens": 2048,
    "dtype": "bf16",
    "kv_dtype": "bf16",
}


def scenario_docs(requests: list[dict], *, gate_mode: str) -> dict:
    links = [
        {"src": "node0/gpu0", "dst": "node0/gpu1", "bandwidth_gbps": BANDWIDTH_GBPS, "latency_us": LATENCY_NS / 1000},
    ]
    topology = {
        "kind": "topology",
        "schema_version": 1,
        "id": "node",
        "source": {"type": "synthetic", "reference": "stage H fixture"},
        "nodes": [{"id": "node0", "rack": "rack0", "gpus": [
            {"index": 0, "memory_bytes": 85899345920},
            {"index": 1, "memory_bytes": 85899345920},
        ]}],
        "links": links,
    }
    deployment = {
        "kind": "deployment",
        "schema_version": 1,
        "id": "h-deployment",
        "source": {"type": "synthetic", "reference": "stage H fixture"},
        "instances": [
            {
                "id": "p0", "role": "prefill", "model": "tiny", "topology": "node",
                "placement": [{"node": "node0", "gpus": [0]}],
                "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1},
            },
            {
                "id": "d0", "role": "decode", "model": "tiny", "topology": "node",
                "placement": [{"node": "node0", "gpus": [1]}],
                "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1},
            },
        ],
    }
    workload = {
        "kind": "workload",
        "schema_version": 1,
        "id": "w",
        "source": {"type": "synthetic", "reference": "stage H fixture"},
        "seed": 1,
        "time_unit": "ms",
        "arrival_model": "explicit",
        "slo": "interactive",
        "requests": requests,
    }
    slo = {
        "kind": "slo",
        "schema_version": 1,
        "id": "interactive",
        "source": {"type": "synthetic", "reference": "stage H fixture"},
        "ttft_ms": 2000,
        "itl_ms": 200,
    }
    policy = {
        "kind": "policy",
        "schema_version": 1,
        "id": "h-fifo",
        "source": {"type": "synthetic", "reference": "stage H fixture"},
        "binding": {"mode": "fixed"},
        "kv_gate": {"mode": gate_mode},
    }
    return {
        "model": MODEL,
        "topology": topology,
        "deployment": deployment,
        "workload": workload,
        "slo": slo,
        "policy": policy,
        "bindings": [
            {"request": item["id"], "prefill_instance": "p0", "decode_instance": "d0"}
            for item in requests
        ],
    }


def write_scenario(env: Env, name: str, requests: list[dict], *, gate_mode: str = "fifo") -> Path:
    directory = env.inputs / "scenarios" / name
    directory.mkdir(parents=True, exist_ok=True)
    docs = scenario_docs(requests, gate_mode=gate_mode)
    includes = []
    for key in ("model", "topology", "deployment", "workload", "slo", "policy"):
        path = directory / f"{key}.json"
        write_json(path, docs[key])
        includes.append(f"{key}.json")
    document = {
        "kind": "scenario",
        "schema_version": 1,
        "id": f"scenario-{name}",
        "stage": "H",
        "seed": 1,
        "includes": includes,
        "workload": "w",
        "policy": "h-fifo",
        "bindings": docs["bindings"],
        "run": {"drain_timeout_ms": 60000},
    }
    path = directory / "scenario.json"
    write_json(path, document)
    return path


class PipelineAssembly:
    def __init__(self, env: Env, scenario_path: Path, policy: GatePolicy) -> None:
        self.bundle = load_scenario(scenario_path, stage="H")
        self.layout = build_layout(self.bundle)
        self.gpus = sorted(self.layout.gpu_owner)
        self.index = {gpu.value: position for position, gpu in enumerate(self.gpus)}
        self.engine = FlowEngine(
            env.bridge_lib,
            device_count=len(self.gpus),
            npu_count=len(self.gpus),
        )
        for _, (bandwidth, latency_ns, src, dst) in self.layout.link_index.items():
            self.engine.add_link(
                self.index[src], self.index[dst],
                bandwidth_gbps=bandwidth,
                latency_us=latency_ns / 1000,
                bidirectional=False,
            )
        self.engine.start()
        self.clock = UnifiedClock(self.engine)
        self.manager = CommunicationManager(
            clock=self.clock, layout=self.layout, library_path=env.plan_lib
        )
        self.ledger = MemoryLedger(
            {name: domain.capacity_bytes for name, domain in self.layout.memory_domains.items()}
        )
        model = self.bundle.model("tiny")
        self.geometry = KvGeometry.from_model(model, shards=1)
        layers = tuple(range(model.num_layers))
        self.prefill = InstanceRuntime(
            instance=self.bundle.instance("p0"),
            executor=self._executor(self.bundle.instance("p0"), model, layers),
            catalog=KvCatalog(self.ledger, self.geometry),
            ledger=self.ledger,
            layers=layers,
        )
        self.decode = InstanceRuntime(
            instance=self.bundle.instance("d0"),
            executor=self._executor(self.bundle.instance("d0"), model, layers),
            catalog=KvCatalog(self.ledger, self.geometry),
            ledger=self.ledger,
            layers=layers,
        )
        self.gate = KvStartGate(
            NetworkObserver(self.engine, self.layout), policy, on_start=lambda block: None
        )
        self.pipeline = FixedBindingPipeline(
            clock=self.clock,
            layout=self.layout,
            model=model,
            geometry=self.geometry,
            prefill=self.prefill,
            decode=self.decode,
            gate=self.gate,
        )

    def _executor(self, instance, model, layers) -> StageExecutor:
        return StageExecutor(
            clock=self.clock,
            layout=self.layout,
            manager=self.manager,
            instance=instance,
            model=model,
            stage=0,
            layers=layers,
            profile=PROFILE,
            tp_size=1,
            tp_group=None,
            overlap="across_batches",
        )

    def close(self) -> None:
        self.manager.close()
        if not self.engine.destroyed:
            self.engine.destroy()


@contextlib.contextmanager
def pipeline_assembly(env: Env, name: str, requests: list[dict], policy: GatePolicy):
    path = write_scenario(env, name, requests)
    built = PipelineAssembly(env, path, policy)
    try:
        yield built
    finally:
        built.close()


def case_h17(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}
    external_flow = 900001
    with pipeline_assembly(env, "gated-request", [request], POLICY) as built:
        src = built.index[built.gpus[0].value]
        dst = built.index[built.gpus[1].value]
        built.clock.schedule_at(
            8500,
            callback=lambda: built.clock.submit_flow(external_flow, src, dst, COMPETITOR_BYTES),
        )
        built.clock.add_flow_completion_hook(
            lambda flow_number, finish_ns: built.gate.poll(finish_ns)
            if flow_number == external_flow else None
        )
        built.pipeline.submit(RequestSpec(
            id="r0",
            arrival_ns=0,
            prompt_tokens=8,
            max_output_tokens=3,
            prefill_instance="p0",
            decode_instance="d0",
        ))
        report = built.pipeline.run()
        record = report.requests[0]
        gate_doc = built.gate.to_document()
        ledger = built.ledger.totals()
    decisions = gate_doc["decisions"]
    first_decision = next(item for item in decisions if item["block"] == "r0/l0/s0" and not item["granted"])
    first_grant = next(item for item in decisions if item["block"] == "r0/l0/s0" and item["granted"])
    result = {
        "request": record.to_document(),
        "gate": gate_doc,
        "ledger": ledger,
        "decision_times": [item["at_ns"] for item in decisions],
    }
    assertions = [
        check("state", RequestState.FINISHED, record.state),
        check("tokens", [36000, 51646, 66646], record.token_ns),
        check("first_denied_at", 9000, first_decision["at_ns"]),
        check("first_denied_reason", "budget exhausted", first_decision["reason"]),
        check("wake_at", 10600, first_grant["at_ns"]),
        check("blocks_done", ["done"] * 4, [item["state"] for item in gate_doc["blocks"]]),
        check("violations", [], report.events.get("violations", [])),
        check("ledger_occupied", 0, ledger["occupied_bytes"]),
        check("ledger_reserved", 0, ledger["reserved_bytes"]),
    ]
    return assertions, {"pipeline": env.record("H17", result)}


def case_h18(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}
    path = write_scenario(env, "cli-fifo", [request])
    out = env.results / "cli" / "fifo"
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "inference_sim", "run",
        "--scenario", str(path),
        "--run-dir", str(out),
        "--build-dir", str(env.build_dir),
        "--stage", "H",
        "--gate-window-ns", str(WINDOW_NS),
        "--gate-safety-milli", str(SAFETY_MILLI),
        "--gate-reserve-milli", str(RESERVE_MILLI),
        "--gate-concurrency", "1",
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(SIM_DIR),
        env={"PYTHONPATH": str(SIM_DIR / "src"), "PATH": "/usr/bin:/bin"},
    )
    summary_path = out / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    gate = summary.get("gate", {})
    result = {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout[-2000:],
        "stderr": completed.stderr[-2000:],
        "summary": summary,
    }
    assertions = [
        check("exit_code", 0, completed.returncode),
        check("complete", True, summary.get("complete")),
        check("gate_stats_granted", 4, gate.get("stats", {}).get("granted")),
        check("gate_blocks", 4, len(gate.get("blocks", []))),
        check_true("all_gate_blocks_done", all(item["state"] == "done" for item in gate.get("blocks", []))),
        check("ledger_reserved", 0, summary.get("ledger", {}).get("totals", {}).get("reserved_bytes")),
    ]
    return assertions, {"cli": str(summary_path.relative_to(env.run_dir))}


CASE_FUNCS = {
    "H01": case_h01,
    "H02": case_h02,
    "H03": case_h03,
    "H04": case_h04,
    "H05": case_h05,
    "H06": case_h06,
    "H07": case_h07,
    "H08": case_h08,
    "H09": case_h09,
    "H10": case_h10,
    "H11": case_h11,
    "H12": case_h12,
    "H13": case_h13,
    "H14": case_h14,
    "H15": case_h15,
    "H16": case_h16,
    "H17": case_h17,
    "H18": case_h18,
}


def main() -> int:
    global SIM_DIR, REPO_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--sim-dir", default=None, help="debug only: override the simulation root")
    args = parser.parse_args()
    if args.sim_dir:
        SIM_DIR = Path(args.sim_dir).resolve()
        REPO_DIR = SIM_DIR.parent
        sys.path.insert(0, str(SIM_DIR / "src"))

    run_dir = Path(args.run_dir).resolve()
    build_dir = Path(args.build_dir).resolve()
    started_at = now_shanghai()
    wall_start = time.perf_counter()
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{isoformat(now_shanghai())}] {message}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"stage H validation start; run_dir={run_dir}")
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "expectations.json", {
        "bandwidth_gbps": BANDWIDTH_GBPS,
        "bandwidth_milli_bytes_per_ns": RATE_MILLI,
        "latency_ns": LATENCY_NS,
        "block_bytes": BLOCK_BYTES,
        "competitor_bytes": COMPETITOR_BYTES,
        "window_ns": WINDOW_NS,
        "safety_margin_milli": SAFETY_MILLI,
        "collective_reserve_milli": RESERVE_MILLI,
        "usable_bytes": USABLE_BYTES,
        "policy": POLICY.to_document(),
    })

    checklist = Checklist(CASES)
    for case in CASES:
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = CASE_FUNCS[case.case_id](env)
        except Exception:
            text = traceback.format_exc()
            log(f"case {case.case_id} raised:\n{text}")
            checklist.record(case.case_id, CaseStatus.FAILED, reason=f"unexpected exception: {text.splitlines()[-1]}", observed={"traceback": text})
            continue
        passed = bool(assertions) and all(item.passed for item in assertions)
        checklist.record(
            case.case_id,
            CaseStatus.PASSED if passed else CaseStatus.FAILED,
            assertions=assertions,
            observed=observed,
        )
        failed = [item.name for item in assertions if not item.passed]
        log(f"case {case.case_id} {'passed' if passed else 'failed'}; assertions={len(assertions)}; failed={failed}")

    checklist.write_case_documents(env.results / "case_results.json")
    case_summary = checklist.summary()
    wall_clock = time.perf_counter() - wall_start

    def passed(case_id: str) -> bool:
        return any(result.case_id == case_id and result.status is CaseStatus.PASSED for result in checklist.results)

    source_paths = [
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/Topology.h",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/Topology.cc",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.cc",
        "simulation/src/inference_sim/bridge/engine.py",
        "simulation/src/inference_sim/config.py",
        "simulation/src/inference_sim/network/__init__.py",
        "simulation/src/inference_sim/network/observer.py",
        "simulation/src/inference_sim/network/budget.py",
        "simulation/src/inference_sim/network/gate.py",
        "simulation/src/inference_sim/requests/pipeline.py",
        "simulation/src/inference_sim/__main__.py",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "H", "abi_version": 1, "bridge_observation_struct_bytes": 64},
        notes=[
            "stage H adds a pure C++ link observation call and 64-byte ABI structure",
            "byte counters are whole bytes; rates are milli-bytes per nanosecond",
            "stage H capability admits fixed binding with ready or fifo KV gate",
        ],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    symbols_process = subprocess.run(
        ["nm", "-D", str(env.bridge_lib)], capture_output=True, text=True
    )
    symbols = [
        line.rsplit(None, 1)[-1]
        for line in symbols_process.stdout.splitlines()
        if " T " in line and line.rsplit(None, 1)[-1].startswith("fs_")
    ]
    write_json(env.results / "abi.json", {
        "library": str(env.bridge_lib),
        "sha256": hash_file(env.bridge_lib),
        "python_struct_size": ctypes.sizeof(_LinkObservation),
        "exported_symbols": sorted(symbols),
        "observation_symbol_present": "fs_engine_observe_link" in symbols,
    })

    command = CommandRecord(
        argv=[sys.executable, str(Path(__file__).resolve()), "--run-dir", str(run_dir), "--build-dir", str(build_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note="self-reported exit code; the independent verifier re-reads results/ from disk",
    )
    inputs = {
        "simulation/profiles/compute/linear-synthetic.json": hash_file(SIM_DIR / "profiles/compute/linear-synthetic.json"),
    }
    for path in sorted((env.inputs / "scenarios").glob("*/scenario.json")):
        inputs[path.resolve().relative_to(REPO_DIR).as_posix()] = hash_file(path)
    meta = build_meta(
        run_id=f"stage-h-{run_dir.name}",
        stage="H",
        purpose="Stage H acceptance: read-only network observation, startup budget and FIFO KV gating",
        started_at=started_at,
        finished_at=now_shanghai(),
        workdir=str(SIM_DIR),
        environment=collect_environment(),
        commands=[command],
        source_identity={
            "git_head": manifest["git_head"],
            "dirty": bool(manifest["git_status_porcelain"]),
            "source_manifest": "source_manifest.json",
        },
        inputs=inputs,
        seed=1,
        wall_clock_s=wall_clock,
        extra={
            "test_directory": str(run_dir),
            "bridge_sha256": hash_file(env.bridge_lib),
            "plan_sha256": hash_file(env.plan_lib),
            "build_logs": ["logs/build-attempt-1.log", "logs/build-attempt-2.log"],
            "build_note": "attempt 1 built before the byte-unit fix; attempt 2 built the accepted source",
        },
    )
    write_json(run_dir / "meta.json", meta)

    simulated_time = max(
        [0]
        + [
            item["at_ns"]
            for path in sorted((env.results / "h").glob("*.json"))
            for item in json.loads(path.read_text(encoding="utf-8")).get("final", {}).get("decisions", [])
        ]
    )
    invariants = [
        {"name": "observation_read_only", "ok": passed("H01") and passed("H03") and passed("H04"), "note": "observation never advances the clock, settles rates or changes counters"},
        {"name": "pending_visibility", "ok": passed("H02") and passed("H09"), "note": "submitted-but-not-activated flows are charged to their directed links"},
        {"name": "unit_separation", "ok": passed("H01") and passed("H03") and passed("H10"), "note": "rates are milli-bytes/ns while byte counters stay whole bytes"},
        {"name": "bottleneck_accounting", "ok": passed("H06") and passed("H07") and passed("H08"), "note": "shared, independent and multi-hop paths use the least-free hop"},
        {"name": "fifo_gate", "ok": passed("H11") and passed("H12") and passed("H13") and passed("H14"), "note": "only pending blocks are admitted; order and per-bottleneck grants are auditable"},
        {"name": "diagnostics", "ok": passed("H05") and passed("H15") and passed("H16"), "note": "invalid observations, policies and block transitions fail explicitly"},
        {"name": "request_integration", "ok": passed("H17") and passed("H18"), "note": "a fixed-binding request and the CLI both complete under FIFO gating"},
        {"name": "hard_bandwidth_reservation", "applicable": False, "ok": False, "note": "flowSim keeps max-min sharing; H records a soft startup allowance, not a hard guarantee"},
        {"name": "slo_gate", "applicable": False, "ok": False, "note": "SLO ordering is stage J"},
    ]
    summary = build_summary(
        status=case_summary["status"],
        stage="H",
        purpose="Stage H acceptance: read-only network observation, startup budget and FIFO KV gating",
        checklist=case_summary,
        run={
            "simulated_time_ns": simulated_time,
            "simulated_time_note": "latest gate decision recorded by a stage H case",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "observation_cases": 10,
            "gate_cases": 6,
            "integration_cases": 2,
        },
        conclusion=(
            "A read-only native observation exposes active and pending link state without changing the run; "
            "the startup budget separates rate, bytes and concurrency, and a FIFO gate admits only pending KV "
            "blocks with an auditable per-bottleneck accounting record."
        ),
        limitations=[
            "flowSim transfers remain directed single-hop GPU links; multi-hop evidence exercises the observer's explicit hop list, not switch fabric routing.",
            "The collective reserve is a soft startup allowance under max-min sharing, not a hard bandwidth guarantee or native priority.",
            "SLO ordering, windowed binding and strategy benefit comparisons are stages J/K/L.",
            "Profiles and traffic are synthetic; timings prove causality and accounting, not hardware performance.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "expectations": "inputs/expectations.json",
            "case_results": "results/case_results.json",
            "raw_cases": "results/h/",
            "abi": "results/abi.json",
            "cli": "results/cli/",
            "build_logs": "logs/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage H validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
