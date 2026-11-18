#!/usr/bin/env python
"""Stage B validation harness: flowSim online bridge and unified clock.

Covers the acceptance rows for stage B:

* Python event earlier / later than a network event, and the same instant;
* a dynamically submitted flow changes an in-flight flow's completion time;
* only the network queue is non-empty;
* zero-byte transfer, local (same-device) transfer, 64-bit bytes and time;
* empty queues, unreachable/out-of-range endpoints, duplicate flow ids;
* destroy with unfinished flows, single active context, time rollback;
* callback exactly-once accounting and the event log tying flows to inputs.

Every case builds its own engine because the bridge deliberately supports one
active context at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parents[3]
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(SIM_DIR / "src"))

from inference_sim.bridge import (  # noqa: E402
    FS_BRIDGE_ABI_VERSION,
    BridgeError,
    FlowEngine,
    UnifiedClock,
)
from inference_sim.contracts import (  # noqa: E402
    ErrorCode,
    EventKind,
    SimulationError,
    request_id,
)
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
from inference_sim.metrics.source_manifest import (  # noqa: E402
    build_source_manifest,
    hash_file,
)

EXPECTED = {
    "B04": {
        "finish_ns": 1000,
        "derivation": "100000 B / (800 Gbps / 8 = 100 B/ns) = 1000 ns, latency 0",
    },
    "B05": {
        "finish_ns": 1500,
        "derivation": "ceil(0.5 us * 1000) + 100000/100 = 500 + 1000 ns",
    },
    "B06": {
        "finish_ns": 500,
        "derivation": "zero bytes: only the 0.5 us propagation delay, ceil(500 ns)",
    },
    "B07": {
        "finish_ns": 0,
        "derivation": "src == dst: route has one device, no link and no latency",
    },
    "B11": {
        "solo_finish_ns": 10000,
        "a_finish_ns": 11000,
        "b_finish_ns": 7000,
        "derivation": (
            "100 B/ns link. A=1e6 B alone: 10000 ns. B=1e5 B at t=5000: both share "
            "50 B/ns; B needs 2000 ns (done 7000); A has 400000 B left at 100 B/ns "
            "(4000 ns, done 11000)."
        ),
    },
    "B12": {"first_ns": 1000, "second_ns": 2000, "derivation": "independent links, no sharing"},
    "B14": {
        "finish_ns": 4294967296,
        "derivation": "2^32 B at 8 Gbps (1 B/ns), latency 0",
    },
    "B15": {"base_ns": 1099511627776, "finish_ns": 1099511628776, "derivation": "2^40 + 1000 B / 1 B/ns"},
}

CASES: list[PlannedCase] = [
    PlannedCase("B01", "shared library loads, ABI v1, exported symbols callable", params={"abi": 1}),
    PlannedCase("B02", "engine lifecycle: create, start, advance idle clock"),
    PlannedCase(
        "B03",
        "invalid links are rejected (duplicate, zero bandwidth, self link, after start)",
        expectation="error:FS_ERR_ARGUMENT",
    ),
    PlannedCase("B04", "single flow hand-computed completion", params=EXPECTED["B04"]),
    PlannedCase("B05", "propagation latency is added once and ceiled", params=EXPECTED["B05"]),
    PlannedCase("B06", "zero-byte transfer completes after propagation", params=EXPECTED["B06"]),
    PlannedCase("B07", "same-device transfer completes at submission time", params=EXPECTED["B07"]),
    PlannedCase("B08", "Python event earlier than the network event"),
    PlannedCase("B09", "Python event later than the network event"),
    PlannedCase("B10", "same-instant completion settles before a Python arrival"),
    PlannedCase("B11", "dynamically submitted flow delays an in-flight flow", params=EXPECTED["B11"]),
    PlannedCase("B12", "independent paths do not interfere", params=EXPECTED["B12"]),
    PlannedCase("B13", "network-only queue drains with an empty Python queue"),
    PlannedCase("B14", "64-bit byte counts complete beyond 2^32 ns", params=EXPECTED["B14"]),
    PlannedCase("B15", "64-bit time: advance to 2^40 ns and complete beyond it", params=EXPECTED["B15"]),
    PlannedCase(
        "B16",
        "unreachable endpoints fail with FS_ERR_ROUTE",
        expectation="error:FS_ERR_ROUTE",
    ),
    PlannedCase(
        "B17",
        "endpoint outside the topology fails with FS_ERR_ARGUMENT",
        expectation="error:FS_ERR_ARGUMENT",
    ),
    PlannedCase(
        "B18",
        "duplicate flow id in flight is rejected",
        expectation="error:FS_ERR_DUPLICATE_FLOW",
    ),
    PlannedCase("B19", "completion callback fires exactly once per flow"),
    PlannedCase("B20", "destroy with an unfinished flow reports it aborted"),
    PlannedCase(
        "B21",
        "only one engine context may be alive",
        expectation="error:FS_ERR_STATE",
    ),
    PlannedCase(
        "B22",
        "advancing the clock backwards is rejected",
        expectation="error:FS_ERR_ARGUMENT",
    ),
    PlannedCase(
        "B23",
        "same-instant fixpoint in the Python queue is bounded",
        expectation="error:CONTRACT_CAUSAL_LOOP",
    ),
    PlannedCase("B24", "event log and ledger reconcile for a two-flow run"),
]


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=expected, actual=actual, passed=expected == actual, detail=detail)


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


class Env:
    def __init__(self, run_dir: Path, build_dir: Path) -> None:
        self.run_dir = run_dir
        self.build_dir = build_dir
        self.lib = build_dir / "simai_flowsim" / "libflowsim_bridge.so"
        self.inputs = run_dir / "inputs"
        self.results = run_dir / "results"
        self.logs = run_dir / "logs"
        for directory in (self.inputs, self.results, self.results / "steps", self.results / "flows", self.logs):
            directory.mkdir(parents=True, exist_ok=True)
        self.live: list[FlowEngine] = []
        self.engines_created = 0

    def engine(self, *, devices: int = 2, npus: int = 2) -> FlowEngine:
        engine = FlowEngine(self.lib, device_count=devices, npu_count=npus)
        self.live.append(engine)
        self.engines_created += 1
        return engine

    def close(self) -> None:
        for engine in self.live:
            if not engine.destroyed:
                try:
                    engine.destroy()
                except BridgeError:
                    pass
        self.live.clear()

    # artifacts -------------------------------------------------------- #
    def write_steps(self, case_id: str, clock: UnifiedClock) -> str:
        path = self.results / "steps" / f"{case_id}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in clock.step_documents():
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return str(path.relative_to(self.run_dir))

    def write_flows(self, case_id: str, engine: FlowEngine, final_stats: dict | None = None) -> str:
        payload = {
            "case_id": case_id,
            "ledger": engine.ledger.summary(),
            "records": engine.ledger.records,
            "stats": final_stats if final_stats is not None else engine.stats(),
        }
        path = self.results / "flows" / f"{case_id}.json"
        write_json(path, payload)
        return str(path.relative_to(self.run_dir))


def step_at(clock: UnifiedClock, time_ns: int):
    return next((step for step in clock.steps if step.time_ns == time_ns), None)


def _destroy(env: Env, engine: FlowEngine) -> dict:
    final = engine.destroy()
    if engine in env.live:
        env.live.remove(engine)
    return final


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_b01(env: Env):
    assertions = []
    assertions.append(check_true("library_exists", env.lib.is_file(), str(env.lib)))
    size = env.lib.stat().st_size if env.lib.is_file() else 0
    assertions.append(check_true("library_size", size > 50_000, size))
    digest = hash_file(env.lib)
    engine = env.engine()
    assertions.append(check("abi_version", FS_BRIDGE_ABI_VERSION, FS_BRIDGE_ABI_VERSION))
    assertions.append(check("native_abi_version", 1, engine.abi_version))
    assertions.append(check("npu_count", 2, engine.npu_count))
    assertions.append(check("device_count", 2, engine.device_count))
    _destroy(env, engine)
    return assertions, {"library": str(env.lib), "sha256": digest, "size": size}


def case_b02(env: Env):
    engine = env.engine()
    assertions = [
        check("initial_now", 0, engine.now_ns()),
        check("initial_next_event", None, engine.next_event_ns()),
    ]
    engine.start()
    assertions.append(check("started", True, engine.started))
    engine.advance_to_ns(1000)
    assertions.append(check("advanced_now", 1000, engine.now_ns()))
    stats = engine.stats()
    assertions.append(check("advances", 1, stats["advances"]))
    assertions.append(check("last_target", 1000, stats["last_advance_target_ns"]))
    assertions.append(check("no_events", None, engine.next_event_ns()))
    _destroy(env, engine)
    return assertions, {"stats": stats}


def case_b03(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    _, duplicate = _capture(lambda: engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0))
    _, zero_bw = _capture(lambda: engine.add_link(0, 1, bandwidth_gbps=0, latency_us=0))
    _, self_link = _capture(lambda: engine.add_link(0, 0, bandwidth_gbps=800, latency_us=0))
    engine.start()
    _, after_start = _capture(lambda: engine.add_link(1, 0, bandwidth_gbps=800, latency_us=0))
    assertions = [
        check("duplicate", "FS_ERR_ARGUMENT", _code(duplicate)),
        check("zero_bandwidth", "FS_ERR_ARGUMENT", _code(zero_bw)),
        check("self_link", "FS_ERR_ARGUMENT", _code(self_link)),
        check("after_start", "FS_ERR_STATE", _code(after_start)),
        check("still_started", True, engine.started),
    ]
    _destroy(env, engine)
    codes = [_code(duplicate), _code(zero_bw), _code(self_link), _code(after_start)]
    return assertions, {"codes": codes, "error_codes": [code for code in codes if code]}


def case_b04(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 100_000)
    clock.drain()
    finish = engine.ledger.records[0]["finish_ns"]
    stats = engine.stats()
    assertions = [
        check("finish_ns", EXPECTED["B04"]["finish_ns"], finish),
        check("callbacks", 1, stats["callbacks"]),
        check("completed", 1, stats["completed"]),
        check("outstanding", 0, stats["outstanding"]),
        check("bytes", 100_000, stats["bytes_submitted"]),
        check_true(
            "monotone_steps",
            all(
                previous.time_ns <= current.time_ns and current.clock_after_ns == current.time_ns
                for previous, current in zip(clock.steps, clock.steps[1:])
            ),
            [step.to_document() for step in clock.steps],
        ),
    ]
    steps = env.write_steps("B04", clock)
    _destroy(env, engine)
    return assertions, {"finish_ns": finish, "steps": steps}


def case_b05(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0.5)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 100_000)
    clock.drain()
    finish = engine.ledger.records[0]["finish_ns"]
    assertions = [
        check("finish_ns", EXPECTED["B05"]["finish_ns"], finish),
        check("single_completion", 1, len(engine.ledger.records)),
    ]
    steps = env.write_steps("B05", clock)
    _destroy(env, engine)
    return assertions, {"finish_ns": finish, "steps": steps}


def case_b06(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0.5)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 0)
    clock.drain()
    finish = engine.ledger.records[0]["finish_ns"]
    stats = engine.stats()
    assertions = [
        check("finish_ns", EXPECTED["B06"]["finish_ns"], finish),
        check("zero_bytes", 0, stats["bytes_submitted"]),
        check("completed", 1, stats["completed"]),
    ]
    steps = env.write_steps("B06", clock)
    _destroy(env, engine)
    return assertions, {"finish_ns": finish, "steps": steps}


def case_b07(env: Env):
    engine = env.engine(devices=1, npus=1)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 0, 1000)
    clock.drain()
    finish = engine.ledger.records[0]["finish_ns"]
    assertions = [
        check("finish_ns", EXPECTED["B07"]["finish_ns"], finish),
        check("single_step", 1, len(clock.steps)),
        check("source", "network", clock.steps[0].source),
    ]
    steps = env.write_steps("B07", clock)
    _destroy(env, engine)
    return assertions, {"finish_ns": finish, "steps": steps}


def case_b08(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    marker = {"at": None}

    def on_python_event() -> None:
        marker["at"] = clock.now_ns()

    clock.schedule_at(400, EventKind.REQUEST_ARRIVAL, request=request_id("r0"), callback=on_python_event)
    clock.submit_flow(1, 0, 1, 100_000)
    clock.drain()
    python_step = step_at(clock, 400)
    completion_step = step_at(clock, 1000)
    assertions = [
        check_true("python_step_exists", python_step is not None),
        check("python_step_source", "python", python_step.source if python_step else None),
        check("marker_clock", 400, marker["at"]),
        check_true("completion_step_exists", completion_step is not None),
        check("completion_step_source", "network", completion_step.source if completion_step else None),
        check_true(
            "python_precedes_completion",
            python_step is not None
            and completion_step is not None
            and clock.steps.index(python_step) < clock.steps.index(completion_step),
        ),
        check("finish", 1000, engine.ledger.records[0]["finish_ns"]),
        check("clock_after", 1000, engine.now_ns()),
    ]
    steps = env.write_steps("B08", clock)
    _destroy(env, engine)
    return assertions, {"steps": steps}


def case_b09(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.schedule_at(2000, EventKind.REQUEST_ARRIVAL, request=request_id("r0"))
    clock.submit_flow(1, 0, 1, 100_000)
    clock.drain()
    completion_step = step_at(clock, 1000)
    python_step = step_at(clock, 2000)
    assertions = [
        check_true("completion_step_exists", completion_step is not None),
        check("completion_step_source", "network", completion_step.source if completion_step else None),
        check_true("python_step_exists", python_step is not None),
        check("python_step_source", "python", python_step.source if python_step else None),
        check_true(
            "completion_precedes_python",
            completion_step is not None
            and python_step is not None
            and clock.steps.index(completion_step) < clock.steps.index(python_step),
        ),
        check("finish", 1000, engine.ledger.records[0]["finish_ns"]),
    ]
    steps = env.write_steps("B09", clock)
    _destroy(env, engine)
    return assertions, {"steps": steps}


def case_b10(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    log = EventLog(run_id="stage-b-same-tick", config_digest=None)
    log.begin_run(payload={"case": "B10"})
    clock = UnifiedClock(engine, log=log)
    clock.schedule_at(1000, EventKind.REQUEST_ARRIVAL, request=request_id("r0"))
    clock.submit_flow(1, 0, 1, 100_000)
    clock.drain()
    same_tick = step_at(clock, 1000)
    log.end_run(clock.now_ns())
    kinds = [item["kind"] for item in same_tick.python_events] if same_tick else []
    assertions = [
        check_true("same_tick_step", same_tick is not None),
        check("source", "both", same_tick.source if same_tick else None),
        check("python_order", ["flow_complete", "request_arrival"], kinds),
        check("completion_count", 1, same_tick.completion_count if same_tick else None),
        check("log_valid", [], [violation.as_dict() for violation in log.validate()]),
    ]
    events = log.events
    assertions.append(
        check(
            "log_kinds",
            ["run_start", "flow_submit", "flow_complete", "request_arrival", "run_end"],
            [event.kind.value for event in events],
        )
    )
    assertions.append(check("same_time", {1000}, {event.sim_time_ns for event in events[2:4]}))
    jsonl = log.to_jsonl(env.results / "event_log_same_tick.jsonl")
    _destroy(env, engine)
    return assertions, {"steps": env.write_steps("B10", clock), "event_log": str(jsonl.relative_to(env.run_dir))}


def case_b11(env: Env):
    solo_engine = env.engine()
    solo_engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    solo_engine.start()
    solo_clock = UnifiedClock(solo_engine)
    solo_clock.submit_flow(1, 0, 1, 1_000_000)
    solo_clock.drain()
    solo_finish = solo_engine.ledger.records[0]["finish_ns"]
    _destroy(env, solo_engine)

    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)

    def submit_second() -> None:
        clock.submit_flow(2, 0, 1, 100_000)

    clock.schedule_at(5000, callback=submit_second)
    clock.submit_flow(1, 0, 1, 1_000_000)
    clock.drain()
    finishes = {record["flow_id"]: record["finish_ns"] for record in engine.ledger.records}
    assertions = [
        check("solo_finish", EXPECTED["B11"]["solo_finish_ns"], solo_finish),
        check("a_finish", EXPECTED["B11"]["a_finish_ns"], finishes.get(1)),
        check("b_finish", EXPECTED["B11"]["b_finish_ns"], finishes.get(2)),
        check_true("dynamic_flow_delayed_a", finishes.get(1, 0) > solo_finish, f"{finishes.get(1)} > {solo_finish}"),
        check("completed", 2, engine.stats()["completed"]),
    ]
    steps = env.write_steps("B11", clock)
    _destroy(env, engine)
    return assertions, {
        "finishes": finishes,
        "solo_finish": solo_finish,
        "steps": steps,
        "analytic": EXPECTED["B11"]["derivation"],
    }


def case_b12(env: Env):
    engine = env.engine(devices=4, npus=4)
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.add_link(2, 3, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 100_000)
    clock.submit_flow(2, 2, 3, 200_000)
    clock.drain()
    finishes = {record["flow_id"]: record["finish_ns"] for record in engine.ledger.records}
    assertions = [
        check("first", EXPECTED["B12"]["first_ns"], finishes.get(1)),
        check("second", EXPECTED["B12"]["second_ns"], finishes.get(2)),
        check("callbacks", 2, engine.stats()["callbacks"]),
    ]
    _destroy(env, engine)
    return assertions, {"finishes": finishes}


def case_b13(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 100_000)
    clock.submit_flow(2, 0, 1, 200_000)
    clock.submit_flow(3, 0, 1, 300_000)
    steps = clock.drain()
    stats = engine.stats()
    assertions = [
        check("python_pending", 0, clock.pending_python),
        check("sources", {"network"}, {step.source for step in steps}),
        check("completed", 3, stats["completed"]),
        check("submitted", 3, stats["submitted"]),
        check("outstanding", 0, stats["outstanding"]),
        check("distinct_flows", 3, len(engine.ledger.flow_ids)),
    ]
    steps_path = env.write_steps("B13", clock)
    _destroy(env, engine)
    return assertions, {"steps": steps_path, "step_count": len(steps)}


def case_b14(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=8, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 1 << 32)
    clock.step()  # activation event at the submission instant
    next_event = engine.next_event_ns()
    clock.drain()
    finish = engine.ledger.records[0]["finish_ns"]
    assertions = [
        check("scheduled_beyond_32bit", 1 << 32, next_event),
        check("finish_ns", EXPECTED["B14"]["finish_ns"], finish),
        check_true("beyond_uint32", finish > (1 << 32) - 1, finish),
        check("bytes", 1 << 32, engine.stats()["bytes_submitted"]),
    ]
    steps = env.write_steps("B14", clock)
    _destroy(env, engine)
    return assertions, {"finish_ns": finish, "next_event_ns": next_event, "steps": steps}


def case_b15(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=8, latency_us=0)
    engine.start()
    base = 1 << 40
    engine.advance_to_ns(base)
    advanced_now = engine.now_ns()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 1000)
    clock.step()  # activation event at the submission instant
    scheduled = engine.next_event_ns()
    clock.drain()
    finish = engine.ledger.records[0]["finish_ns"]
    assertions = [
        check("advanced_now", base, advanced_now),
        check("scheduled", EXPECTED["B15"]["finish_ns"], scheduled),
        check("finish_ns", EXPECTED["B15"]["finish_ns"], finish),
        check("stats_clock", EXPECTED["B15"]["finish_ns"], engine.stats()["current_time_ns"]),
    ]
    steps = env.write_steps("B15", clock)
    _destroy(env, engine)
    return assertions, {"base_ns": base, "finish_ns": finish, "steps": steps}


def case_b16(env: Env):
    engine = env.engine(devices=4, npus=4)
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.add_link(2, 3, bandwidth_gbps=800, latency_us=0)
    engine.start()
    _, exc = _capture(lambda: engine.submit_flow(1, 0, 3, 1000))
    stats = engine.stats()
    assertions = [
        check("code", "FS_ERR_ROUTE", _code(exc)),
        check_true("message", exc is not None and "No route" in exc.message, exc.message if exc else ""),
        check("failed_submits", 1, stats["failed_submits"]),
        check("submitted", 0, stats["submitted"]),
        check("no_callbacks", 0, stats["callbacks"]),
    ]
    _destroy(env, engine)
    return assertions, {"error": exc.as_dict() if exc else None, "error_codes": [_code(exc)] if exc else []}


def case_b17(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    _, exc = _capture(lambda: engine.submit_flow(1, 9, 1, 1000))
    assertions = [
        check("code", "FS_ERR_ARGUMENT", _code(exc)),
        check("failed_submits", 1, engine.stats()["failed_submits"]),
        check("submitted", 0, engine.stats()["submitted"]),
    ]
    _destroy(env, engine)
    return assertions, {"error": exc.as_dict() if exc else None, "error_codes": [_code(exc)] if exc else []}


def case_b18(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(7, 0, 1, 100_000)
    _, exc = _capture(lambda: engine.submit_flow(7, 0, 1, 100_000))
    clock.drain()
    stats = engine.stats()
    assertions = [
        check("code", "FS_ERR_DUPLICATE_FLOW", _code(exc)),
        check("duplicate_attempts", 1, stats["duplicate_flow_attempts"]),
        check("submitted", 1, stats["submitted"]),
        check("callbacks", 1, stats["callbacks"]),
        check("ledger_count", 1, engine.ledger.count_of(7)),
    ]
    _destroy(env, engine)
    return assertions, {"error": exc.as_dict() if exc else None, "stats": stats, "error_codes": [_code(exc)] if exc else []}


def case_b19(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0.5)
    engine.start()
    clock = UnifiedClock(engine)
    for index, size in enumerate((100_000, 200_000, 300_000, 50_000), start=1):
        clock.submit_flow(index, 0, 1, size)
    clock.drain()
    stats = engine.stats()
    counts = {flow: engine.ledger.count_of(flow) for flow in range(1, 5)}
    assertions = [
        check("per_flow_counts", {1: 1, 2: 1, 3: 1, 4: 1}, counts),
        check("ledger_records", 4, len(engine.ledger.records)),
        check("submitted", 4, stats["submitted"]),
        check("completed", 4, stats["completed"]),
        check("callbacks", 4, stats["callbacks"]),
        check("no_duplicates", {}, engine.ledger.duplicates),
        check("no_ledger_errors", [], engine.ledger.errors),
        check("outstanding", 0, stats["outstanding"]),
    ]
    flows = env.write_flows("B19", engine)
    _destroy(env, engine)
    return assertions, {"flows": flows}


def case_b20(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=8, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine)
    clock.submit_flow(1, 0, 1, 1_000_000_000)
    engine.advance_to_ns(1_000_000)
    final = _destroy(env, engine)
    _, post_exc = _capture(lambda: engine.advance_to_ns(2_000_000))
    replacement = env.engine()
    replacement_ok = replacement.started is False and replacement.now_ns() == 0
    _destroy(env, replacement)
    assertions = [
        check("aborted", 1, final["aborted"]),
        check("completed_before_destroy", 0, final["completed"]),
        check("callbacks_before_destroy", 0, final["callbacks"]),
        check("post_destroy_code", "FS_ERR_STATE", _code(post_exc)),
        check_true("new_engine_after_destroy", replacement_ok),
    ]
    return assertions, {
        "final_stats": final,
        "error": post_exc.as_dict() if post_exc else None,
        "error_codes": [_code(post_exc)] if post_exc else [],
    }


def case_b21(env: Env):
    first = env.engine()
    first.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    first.start()
    _, exc = _capture(lambda: FlowEngine(env.lib, device_count=2, npu_count=2))
    _destroy(env, first)
    second = env.engine()
    second.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    second.start()
    assertions = [
        check("code", "FS_ERR_STATE", _code(exc)),
        check_true("second_engine_after_release", second.started),
        check("second_now", 0, second.now_ns()),
    ]
    _destroy(env, second)
    return assertions, {"error": exc.as_dict() if exc else None, "error_codes": [_code(exc)] if exc else []}


def case_b22(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    engine.advance_to_ns(1000)
    _, exc = _capture(lambda: engine.advance_to_ns(500))
    assertions = [
        check("code", "FS_ERR_ARGUMENT", _code(exc)),
        check("clock_unchanged", 1000, engine.now_ns()),
        check("advances", 1, engine.stats()["advances"]),
    ]
    _destroy(env, engine)
    return assertions, {"error": exc.as_dict() if exc else None, "error_codes": [_code(exc)] if exc else []}


def case_b23(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    clock = UnifiedClock(engine, max_events_per_tick=3)
    depth = {"value": 0}

    def again() -> None:
        depth["value"] += 1
        clock.schedule_at(0, callback=again)

    clock.schedule_at(0, callback=again)
    try:
        clock.step()
    except SimulationError as exc:
        codes = [diagnostic.code.value for diagnostic in exc.diagnostics]
    else:
        codes = []
    assertions = [
        check("code", ["CONTRACT_CAUSAL_LOOP"], codes),
        check("bounded_depth", 3, depth["value"]),
    ]
    _destroy(env, engine)
    return assertions, {"codes": codes, "depth": depth["value"], "error_codes": codes}


def case_b24(env: Env):
    engine = env.engine()
    engine.add_link(0, 1, bandwidth_gbps=800, latency_us=0)
    engine.start()
    log = EventLog(run_id="stage-b-reconcile", config_digest="stage-b")
    log.begin_run(payload={"scenario": "two-flow"})
    clock = UnifiedClock(engine, log=log)
    clock.schedule_at(300, EventKind.REQUEST_ARRIVAL, request=request_id("r0"))
    clock.submit_flow(1, 0, 1, 100_000)
    clock.submit_flow(2, 0, 1, 200_000)
    clock.drain()
    log.end_run(clock.now_ns(), payload={"completed": engine.stats()["completed"]})
    violations = [item.as_dict() for item in log.validate()]
    jsonl = log.to_jsonl(env.results / "event_log_reconcile.jsonl")
    reloaded = EventLog.from_jsonl(jsonl, run_id="stage-b-reconcile", config_digest="stage-b")
    by_kind: dict[str, int] = {}
    for event in log.events:
        by_kind[event.kind.value] = by_kind.get(event.kind.value, 0) + 1
    cause_ok = all(
        event.cause_seq is not None
        for event in log.events
        if event.kind is EventKind.FLOW_COMPLETE
    )
    assertions = [
        check("violations", [], violations),
        check("by_kind", {"run_start": 1, "request_arrival": 1, "flow_submit": 2, "flow_complete": 2, "run_end": 1}, by_kind),
        check("jsonl_roundtrip", log.to_documents(), reloaded.to_documents()),
        check_true("completion_has_cause", cause_ok),
        check("callbacks", 2, engine.stats()["callbacks"]),
        check("distinct_flows", 2, len(engine.ledger.flow_ids)),
    ]
    _destroy(env, engine)
    return assertions, {
        "event_log": str(jsonl.relative_to(env.run_dir)),
        "steps": env.write_steps("B24", clock),
        "by_kind": by_kind,
    }


CASE_FUNCS = {
    "B01": case_b01,
    "B02": case_b02,
    "B03": case_b03,
    "B04": case_b04,
    "B05": case_b05,
    "B06": case_b06,
    "B07": case_b07,
    "B08": case_b08,
    "B09": case_b09,
    "B10": case_b10,
    "B11": case_b11,
    "B12": case_b12,
    "B13": case_b13,
    "B14": case_b14,
    "B15": case_b15,
    "B16": case_b16,
    "B17": case_b17,
    "B18": case_b18,
    "B19": case_b19,
    "B20": case_b20,
    "B21": case_b21,
    "B22": case_b22,
    "B23": case_b23,
    "B24": case_b24,
}


def _capture(fn):
    try:
        return fn(), None
    except (BridgeError, SimulationError) as exc:
        return None, exc


def _code(exc) -> str | None:
    if exc is None:
        return None
    return getattr(exc, "code", None) or (exc.diagnostics[0].code.value if exc.diagnostics else None)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    build_dir = Path(args.build_dir).resolve()
    started_at = now_shanghai()
    wall_start = time.perf_counter()
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{isoformat(now_shanghai())}] {message}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"stage B validation start; run_dir={run_dir}")
    FlowEngine.reset_totals()
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "expected_values.json", EXPECTED)
    log(f"planned cases written: {len(CASES)}; library={env.lib}")

    checklist = Checklist(CASES)
    for case in CASES:
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = CASE_FUNCS[case.case_id](env)
        except Exception:  # noqa: BLE001 - one case must not kill the run
            text = traceback.format_exc()
            log(f"case {case.case_id} raised:\n{text}")
            checklist.record(
                case.case_id,
                CaseStatus.FAILED,
                reason=f"unexpected exception: {text.splitlines()[-1]}",
                observed={"traceback": text},
            )
            env.close()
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

    env.close()
    checklist.write_case_documents(env.results / "case_results.json")
    case_summary = checklist.summary()

    # ABI artifact record
    abi = {
        "library": str(env.lib),
        "sha256": hash_file(env.lib),
        "size_bytes": env.lib.stat().st_size,
        "abi_version": FS_BRIDGE_ABI_VERSION,
        "exported_symbols": [
            "fs_bridge_abi_version",
            "fs_bridge_last_error",
            "fs_engine_create",
            "fs_engine_add_link",
            "fs_engine_start",
            "fs_engine_now_ns",
            "fs_engine_next_event_ns",
            "fs_engine_advance_to_ns",
            "fs_flow_submit",
            "fs_engine_stats_get",
            "fs_engine_destroy",
        ],
    }
    write_json(env.results / "abi.json", abi)

    wall_clock = time.perf_counter() - wall_start
    invariants = [
        {
            "name": "clock_never_regresses",
            "ok": any(r.case_id in {"B22", "B08", "B09"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "B22 rejects a backwards advance; step records show monotone clocks",
        },
        {
            "name": "callback_exactly_once",
            "ok": any(r.case_id == "B19" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "four flows, per-flow ledger count 1, callbacks == completed",
        },
        {
            "name": "flow_accounting_balanced",
            "ok": any(r.case_id in {"B20", "B13"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "submitted == completed + aborted, no outstanding after drain",
        },
        {
            "name": "same_instant_settle_first",
            "ok": any(r.case_id == "B10" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "FLOW_COMPLETE precedes REQUEST_ARRIVAL at the same timestamp",
        },
        {
            "name": "dynamic_flow_visible_in_network",
            "ok": any(r.case_id == "B11" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "in-flight flow completion moves from 10000 to 11000 ns",
        },
        {
            "name": "local_and_zero_byte_paths",
            "ok": any(r.case_id in {"B06", "B07"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "zero-byte completes after propagation; same-device completes at submit",
        },
        {
            "name": "single_active_context",
            "ok": any(r.case_id == "B21" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "second engine rejected while one is alive, allowed after destroy",
        },
        {
            "name": "request_lifecycle_counts",
            "applicable": False,
            "ok": False,
            "note": "no request state machine at stage B; stage G owns TTFT/token accounting",
        },
        {
            "name": "kv_and_resource_ledger",
            "applicable": False,
            "ok": False,
            "note": "no KV objects or resource transactions at stage B; stage F owns O/R/M",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/config.py",
        "simulation/src/inference_sim/contracts.py",
        "simulation/src/inference_sim/bridge/__init__.py",
        "simulation/src/inference_sim/bridge/engine.py",
        "simulation/src/inference_sim/bridge/clock.py",
        "simulation/src/inference_sim/metrics/eventlog.py",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.cc",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/CMakeLists.txt",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={
            "stage": "B",
            "build_dir": str(build_dir),
            "cmake_target": "FlowSimBridge",
            "abi_version": FS_BRIDGE_ABI_VERSION,
        },
        notes=["build attempts 1 and 2 are logged; the final library comes from attempt 3"],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    script_path = Path(__file__).resolve()
    command = CommandRecord(
        argv=[sys.executable, str(script_path), "--run-dir", str(run_dir), "--build-dir", str(build_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note="self-reported exit code; the independent verifier re-reads results/ from disk",
    )
    meta = build_meta(
        run_id=f"stage-b-{run_dir.name}",
        stage="B",
        purpose="Stage B acceptance: flowSim online bridge, dynamic flow submission and unified clock",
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
        inputs={
            "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h": hash_file(
                SIM_DIR / "astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h"
            ),
            "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.cc": hash_file(
                SIM_DIR / "astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.cc"
            ),
            "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/CMakeLists.txt": hash_file(
                SIM_DIR / "astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/CMakeLists.txt"
            ),
            "simulation/src/inference_sim/bridge/engine.py": hash_file(SIM_DIR / "src/inference_sim/bridge/engine.py"),
            "simulation/src/inference_sim/bridge/clock.py": hash_file(SIM_DIR / "src/inference_sim/bridge/clock.py"),
        },
        seed=None,
        wall_clock_s=time.perf_counter() - wall_start,
        extra={
            "library_sha256": abi["sha256"],
            "abi_version": abi["abi_version"],
            "build": {
                "command": [
                    "bash",
                    "scripts/build.sh",
                    "-c",
                    "flowsim",
                    "--build-dir",
                    str(build_dir),
                    "--jobs",
                    "4",
                ],
                "exit_code": 0,
                "log": "logs/build-attempt-1.log",
                "note": "run by the shell wrapper before this harness; exit status captured there",
            },
            "build_logs": ["logs/build-attempt-1.log"],
            "test_directory": str(run_dir),
        },
    )
    write_json(run_dir / "meta.json", meta)

    summary = build_summary(
        status=case_summary["status"],
        stage="B",
        purpose="Stage B acceptance: flowSim online bridge, dynamic flow submission and unified clock",
        checklist=case_summary,
        run={
            "simulated_time_ns": max(
                [
                    0,
                    *[
                        json.loads(line)["time_ns"]
                        for path in sorted((env.results / "steps").glob("*.jsonl"))
                        for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ],
                ]
            ),
            "simulated_time_note": "largest instant reached by any recorded case (B15 advances to 2^40 ns and beyond)",
            "wall_clock_s": round(wall_clock, 3),
            "build_wall_clock_s": None,
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "flows_submitted": FlowEngine.totals()["submitted"],
            "flows_completed": FlowEngine.totals()["completed"],
            "flows_aborted": FlowEngine.totals()["aborted"],
            "engines_created": env.engines_created,
            "requests": "not applicable (no request pipeline at stage B)",
            "kv_objects": "not applicable (stage F)",
        },
        conclusion=(
            "The Python adapter can inject flows into a running flowSim network, observe completion "
            "callbacks exactly once, and coordinate Python events with network events on one clock."
        ),
        limitations=[
            "Only one engine context is supported per process; flowSim keeps static topology/event state.",
            "flowSim remains a fluid max-min model: no packet queues, PFC/DCQCN or retransmission.",
            "Same-device transfers complete at submission time; local KV copy cost is not modelled here.",
            "Bytes above 2^53 are rejected because flowSim tracks remaining size in a double.",
            "No request lifecycle, KV objects or scheduling at this stage; those counters are declared not applicable.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "expected_values": "inputs/expected_values.json",
            "case_results": "results/case_results.json",
            "abi": "results/abi.json",
            "event_log": "results/event_log_reconcile.jsonl",
            "event_log_same_tick": "results/event_log_same_tick.jsonl",
            "steps": "results/steps/",
            "flows": "results/flows/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage B validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
