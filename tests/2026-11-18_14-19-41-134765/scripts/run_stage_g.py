#!/usr/bin/env python
"""Stage G validation harness: fixed-binding request loop.

Hand arithmetic for the one-token-prompt-8 case (tp=1, 4 layers, tiny model):

    prefill layer = 3000 + 6000        = 9000 ns   -> 4 layers = 36000 ns
    layer KV      = 8192 B at 56.25 B/ns + 500 ns  = 646 ns
    last transfer 36000 -> 36646
    decode step   = 1250 + 2500 per layer x 4      = 15000 ns
    tokens        36000, 51646, 66646; TTFT 36000; ITL [15646, 15000]
"""

from __future__ import annotations

import argparse
import contextlib
import json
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
from inference_sim.cluster import build_layout  # noqa: E402
from inference_sim.communication import CommunicationManager, load_planner_library  # noqa: E402
from inference_sim.config import load_scenario  # noqa: E402
from inference_sim.contracts import SimulationError  # noqa: E402
from inference_sim.execution import LinearComputeProfile, StageExecutor, load_compute_profile  # noqa: E402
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
from inference_sim.metrics.source_manifest import (  # noqa: E402
    build_source_manifest,
    hash_file,
)
from inference_sim.requests import FixedBindingPipeline, InstanceRuntime, RequestSpec, RequestState  # noqa: E402
from inference_sim.resources import MemoryLedger  # noqa: E402

PROFILE = LinearComputeProfile(
    id="g-hand",
    attention_base_ns=1000,
    attention_per_token_ns=250,
    mlp_base_ns=2000,
    mlp_per_token_ns=500,
    description="hand-checkable stage G profile",
)

MODEL = {
    "kind": "model",
    "schema_version": 1,
    "id": "tiny",
    "source": {"type": "synthetic", "reference": "stage G fixture"},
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

PREFILL_NS = 4 * (1000 + 8 * 250 + 2000 + 8 * 500)   # 36000
TRANSFER_NS = 500 + 146                               # 500 + ceil(8192/56.25)
DECODE_STEP_NS = 4 * (1000 + 250 + 2000 + 500)        # 15000

CASES: list[PlannedCase] = [
    PlannedCase("G01", "single request timeline matches hand arithmetic", params={"ttft": PREFILL_NS}),
    PlannedCase("G02", "token accounting: one from prefill, rest from decode"),
    PlannedCase("G03", "single-token request skips the decode handoff"),
    PlannedCase("G04", "two concurrent requests serialise on prefill compute"),
    PlannedCase("G05", "layer KV is transferred as soon as its layer is ready"),
    PlannedCase("G06", "decode starts only after the last KV arrives"),
    PlannedCase("G07", "tensor parallelism: two shards, real collectives and transfers"),
    PlannedCase("G08", "cancel before prefill leaves no KV reserved"),
    PlannedCase("G09", "timeout withdraws reservations and marks the request timed out"),
    PlannedCase("G10", "duplicate request id is rejected", expectation="error:REQ_DUPLICATE"),
    PlannedCase("G11", "binding naming an unknown instance is rejected", expectation="error:REQ_UNKNOWN_BINDING"),
    PlannedCase("G12", "shard count must match tensor parallelism", expectation="error:REQ_INCOMPATIBLE_LAYOUT"),
    PlannedCase("G13", "illegal state transition is rejected", expectation="error:REQ_INVALID_TRANSITION"),
    PlannedCase("G14", "event log records the whole lifecycle in order"),
    PlannedCase("G15", "KV transfer events carry block identities"),
    PlannedCase("G16", "ledger is fully reconciled when the run ends"),
    PlannedCase("G17", "CLI runs a scenario and reports success"),
    PlannedCase("G18", "CLI reports a timed-out request instead of success"),
]


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=expected, actual=actual, passed=expected == actual, detail=detail)


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def _capture(fn):
    try:
        return fn(), None
    except SimulationError as exc:
        return None, exc


def _codes(exc) -> list[str]:
    if exc is None:
        return []
    return [diagnostic.code.value for diagnostic in exc.diagnostics]


def topology(gpus: int) -> dict:
    links = []
    for left in range(gpus):
        for right in range(gpus):
            if left != right:
                links.append(
                    {
                        "src": f"node0/gpu{left}",
                        "dst": f"node0/gpu{right}",
                        "bandwidth_gbps": 450,
                        "latency_us": 0.5,
                    }
                )
    return {
        "kind": "topology",
        "schema_version": 1,
        "id": "node",
        "source": {"type": "synthetic", "reference": "stage G fixture"},
        "nodes": [
            {
                "id": "node0",
                "rack": "rack0",
                "gpus": [{"index": i, "memory_bytes": 85899345920} for i in range(gpus)],
            }
        ],
        "links": links,
    }


def deployment(tp: int) -> dict:
    if tp == 1:
        placements = (["node0"], [0], ["node0"], [1])
        p_gpus, d_gpus = [0], [1]
    else:
        p_gpus, d_gpus = [0, 1], [2, 3]
    return {
        "kind": "deployment",
        "schema_version": 1,
        "id": "g-deployment",
        "source": {"type": "synthetic", "reference": "stage G fixture"},
        "instances": [
            {
                "id": "p0",
                "role": "prefill",
                "model": "tiny",
                "topology": "node",
                "placement": [{"node": "node0", "gpus": p_gpus}],
                "parallel": {"tp": tp, "pp": 1, "ep": 1, "dp": 1},
            },
            {
                "id": "d0",
                "role": "decode",
                "model": "tiny",
                "topology": "node",
                "placement": [{"node": "node0", "gpus": d_gpus}],
                "parallel": {"tp": tp, "pp": 1, "ep": 1, "dp": 1},
            },
        ],
    }


def scenario_doc(requests: list[dict], tp: int = 1) -> dict:
    workload = {
        "kind": "workload",
        "schema_version": 1,
        "id": "w",
        "source": {"type": "synthetic", "reference": "stage G fixture"},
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
        "source": {"type": "synthetic", "reference": "stage G fixture"},
        "ttft_ms": 2000,
        "itl_ms": 200,
    }
    policy = {
        "kind": "policy",
        "schema_version": 1,
        "id": "fixed-ready",
        "source": {"type": "synthetic", "reference": "stage G fixture"},
        "binding": {"mode": "fixed"},
        "kv_gate": {"mode": "ready"},
    }
    return {
        "model": MODEL,
        "topology": topology(4 if tp > 1 else 2),
        "deployment": deployment(tp),
        "workload": workload,
        "slo": slo,
        "policy": policy,
        "bindings": [
            {"request": item["id"], "prefill_instance": "p0", "decode_instance": "d0"}
            for item in requests
        ],
    }


class Env:
    def __init__(self, run_dir: Path, build_dir: Path) -> None:
        self.run_dir = run_dir
        self.build_dir = build_dir
        self.bridge_lib = load_default_library(build_dir)
        self.plan_lib = load_planner_library(build_dir)
        self.inputs = run_dir / "inputs"
        self.results = run_dir / "results"
        self.logs = run_dir / "logs"
        for directory in (self.inputs, self.results, self.results / "requests", self.logs):
            directory.mkdir(parents=True, exist_ok=True)
        self.diagnostics: dict[str, list[dict]] = {}

    def scenario(self, name: str, requests: list[dict], tp: int = 1) -> Path:
        directory = self.inputs / "scenarios" / name
        directory.mkdir(parents=True, exist_ok=True)
        docs = scenario_doc(requests, tp)
        includes = []
        for key in ("model", "topology", "deployment", "workload", "slo", "policy"):
            file_name = f"{key}.json"
            write_json(directory / file_name, docs[key])
            includes.append(file_name)
        document = {
            "kind": "scenario",
            "schema_version": 1,
            "id": f"scenario-{name}",
            "stage": "G",
            "seed": 1,
            "includes": includes,
            "workload": "w",
            "policy": "fixed-ready",
            "bindings": docs["bindings"],
            "run": {"drain_timeout_ms": 60000},
        }
        path = directory / "scenario.json"
        write_json(path, document)
        return path

    def record_diagnostics(self, case_id: str, exc) -> None:
        self.diagnostics[case_id] = [diagnostic.as_dict() for diagnostic in exc.diagnostics]

    def write_run(self, case_id: str, report, ledger: MemoryLedger, log: EventLog | None = None) -> str:
        payload = {
            "requests": [record.to_document() for record in report.requests],
            "ledger": ledger.snapshot(),
            "violations": report.events.get("violations", []),
        }
        if log is not None:
            payload["events"] = [
                {
                    "seq": event.seq,
                    "sim_time_ns": event.sim_time_ns,
                    "kind": event.kind.value,
                    "request": event.request.token if event.request else None,
                    "kv_block": event.kv_block.token if event.kv_block else None,
                    "payload": dict(event.payload),
                }
                for event in log.events
            ]
        path = self.results / "requests" / f"{case_id}.json"
        write_json(path, payload)
        return str(path.relative_to(self.run_dir))


class Assembly:
    """One engine, clock, manager, two executors and a pipeline."""

    def __init__(self, env: Env, scenario_path: Path, *, with_log: bool = False) -> None:
        self.bundle = load_scenario(scenario_path, stage="G")
        self.layout = build_layout(self.bundle)
        self.engine = FlowEngine(
            env.bridge_lib, device_count=len(self.layout.gpu_owner), npu_count=len(self.layout.gpu_owner)
        )
        index = {}
        for position, gpu in enumerate(sorted(self.layout.gpu_owner)):
            index[gpu.value] = position
        for _, (bandwidth, latency_ns, src, dst) in self.layout.link_index.items():
            if src in index and dst in index:
                self.engine.add_link(
                    index[src],
                    index[dst],
                    bandwidth_gbps=bandwidth,
                    latency_us=latency_ns / 1000,
                    bidirectional=False,
                )
        self.engine.start()
        self.log = EventLog(run_id="stage-g", config_digest=self.bundle.digest) if with_log else None
        if self.log is not None:
            self.log.begin_run(payload={"case": "G14"})
        self.clock = UnifiedClock(self.engine, log=self.log, flow_prefix="g")
        self.manager = CommunicationManager(clock=self.clock, layout=self.layout, library_path=env.plan_lib)
        self.ledger = MemoryLedger(
            {name: domain.capacity_bytes for name, domain in self.layout.memory_domains.items()}
        )
        prefill_instance = self.bundle.instance("p0")
        decode_instance = self.bundle.instance("d0")
        model = self.bundle.model(prefill_instance.model)
        self.geometry = KvGeometry.from_model(model, shards=prefill_instance.parallel.tp)
        layers = tuple(range(model.num_layers))
        self.prefill = InstanceRuntime(
            instance=prefill_instance,
            executor=self._executor(prefill_instance, model, layers),
            catalog=KvCatalog(self.ledger, self.geometry),
            ledger=self.ledger,
            layers=layers,
        )
        self.decode = InstanceRuntime(
            instance=decode_instance,
            executor=self._executor(decode_instance, model, layers),
            catalog=KvCatalog(self.ledger, self.geometry),
            ledger=self.ledger,
            layers=layers,
        )
        self.pipeline = FixedBindingPipeline(
            clock=self.clock,
            layout=self.layout,
            model=model,
            geometry=self.geometry,
            prefill=self.prefill,
            decode=self.decode,
            log=self.log,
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
            tp_size=instance.parallel.tp,
            tp_group=f"{instance.id}/tp/dp0-pp0-ep0" if instance.parallel.tp > 1 else None,
            overlap="across_batches",
        )

    def submit(self, spec: RequestSpec):
        return self.pipeline.submit(spec)

    def run(self):
        return self.pipeline.run()

    def close(self):
        self.manager.close()
        if not self.engine.destroyed:
            self.engine.destroy()


@contextlib.contextmanager
def assembly(env: Env, name: str, requests: list[dict], *, tp: int = 1, with_log: bool = False):
    path = env.scenario(name, requests, tp)
    built = Assembly(env, path, with_log=with_log)
    try:
        yield built
    finally:
        built.close()


def spec(request: dict, *, deadline_ns: int | None = None) -> RequestSpec:
    return RequestSpec(
        id=request["id"],
        arrival_ns=request.get("arrival", 0) * 1_000_000,
        prompt_tokens=request["prompt_tokens"],
        max_output_tokens=request["max_output_tokens"],
        prefill_instance="p0",
        decode_instance="d0",
        deadline_ns=deadline_ns,
    )


def events_of(assembly_obj) -> list:
    return list(assembly_obj.log.events) if assembly_obj.log is not None else []


def kinds(assembly_obj) -> list[str]:
    return [event.kind.value for event in events_of(assembly_obj)]


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def _single(env: Env, *, max_output: int = 3, prompt: int = 8):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": prompt, "max_output_tokens": max_output}
    with assembly(env, f"single-{max_output}-{prompt}", [request], with_log=True) as built:
        record = built.submit(spec(request))
        report = built.run()
        built.log.end_run(built.clock.now_ns())
        return built, record, report


def case_g01(env: Env):
    built, record, report = _single(env)
    expected_tokens = [PREFILL_NS, PREFILL_NS + TRANSFER_NS + DECODE_STEP_NS,
                       PREFILL_NS + TRANSFER_NS + 2 * DECODE_STEP_NS]
    assertions = [
        check("state", RequestState.FINISHED, record.state),
        check("tokens", 3, record.emitted),
        check("token_times", expected_tokens, record.token_ns),
        check("ttft", PREFILL_NS, record.ttft_ns),
        check("itl", [TRANSFER_NS + DECODE_STEP_NS, DECODE_STEP_NS], record.inter_token_ns()),
        check("prefill_done", PREFILL_NS, record.prefill_done_ns),
        check("decode_start", PREFILL_NS + TRANSFER_NS, record.decode_start_ns),
        check("finish", expected_tokens[-1], record.finish_ns),
        check("complete", True, report.complete),
    ]
    return assertions, {"run": env.write_run("G01", report, built.ledger, built.log)}


def case_g02(env: Env):
    built, record, report = _single(env, max_output=4)
    sources = [
        event.payload.get("source")
        for event in events_of(built)
        if event.kind.value == "token_emit"
    ]
    assertions = [
        check("emitted", 4, record.emitted),
        check("sources", ["prefill", "decode", "decode", "decode"], sources),
        check("strictly_increasing", True, all(
            record.token_ns[index] > record.token_ns[index - 1] for index in range(1, len(record.token_ns))
        )),
        check("count_matches_max", record.max_output_tokens, record.emitted),
    ]
    return assertions, {"run": env.write_run("G02", report, built.ledger, built.log)}


def case_g03(env: Env):
    built, record, report = _single(env, max_output=1)
    decode_events = [kind for kind in kinds(built) if kind in ("decode_ready", "token_emit")]
    assertions = [
        check("state", RequestState.FINISHED, record.state),
        check("single_token", 1, record.emitted),
        check("finish_at_prefill_end", PREFILL_NS, record.finish_ns),
        check("no_decode_ready", ["token_emit"], decode_events),
        check_true("decode_never_started", "decode_ready" not in kinds(built), kinds(built)),
    ]
    return assertions, {"run": env.write_run("G03", report, built.ledger, built.log)}


def case_g04(env: Env):
    requests = [
        {"id": "a", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 2},
        {"id": "b", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 2},
    ]
    with assembly(env, "two-concurrent", requests, with_log=True) as built:
        first = built.submit(spec(requests[0]))
        second = built.submit(spec(requests[1]))
        report = built.run()
        built.log.end_run(built.clock.now_ns())
        assertions = [
            check("both_finished", [RequestState.FINISHED, RequestState.FINISHED], [first.state, second.state]),
            check("tokens_each", [2, 2], [first.emitted, second.emitted]),
            check_true("second_starts_later", second.ttft_ns > first.ttft_ns, [first.ttft_ns, second.ttft_ns]),
            check("second_ttft_is_two_prefills", 2 * PREFILL_NS, second.ttft_ns),
            check("first_ttft", PREFILL_NS, first.ttft_ns),
            check_true("ledger_clean", built.ledger.totals()["occupied_bytes"] == 0, built.ledger.totals()),
        ]
        return assertions, {"run": env.write_run("G04", report, built.ledger, built.log)}


def case_g05(env: Env):
    built, record, report = _single(env)
    starts = [event.sim_time_ns for event in events_of(built) if event.kind.value == "kv_transfer_start"]
    assertions = [
        check("one_per_layer", 4, len(starts)),
        check_true("first_before_prefill_end", starts[0] < record.prefill_done_ns, {"first": starts[0]}),
        check_true("strictly_increasing", all(starts[i] < starts[i + 1] for i in range(len(starts) - 1)), starts),
        check("layer_period", 9000, starts[1] - starts[0]),
    ]
    return assertions, {"run": env.write_run("G05", report, built.ledger, built.log)}


def case_g06(env: Env):
    built, record, report = _single(env)
    completes = [event.sim_time_ns for event in events_of(built) if event.kind.value == "kv_transfer_complete"]
    assertions = [
        check("four_transfers", 4, len(completes)),
        check("decode_start", max(completes), record.decode_start_ns),
        check_true("after_last_transfer", record.decode_start_ns >= max(completes), completes),
        check("decode_ready_before_first_decode_token", True, record.token_ns[1] > record.decode_start_ns),
    ]
    return assertions, {"run": env.write_run("G06", report, built.ledger, built.log)}


def case_g07(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 2}]
    with assembly(env, "tp2", requests, tp=2, with_log=True) as built:
        record = built.submit(spec(requests[0]))
        report = built.run()
        built.log.end_run(built.clock.now_ns())
        starts = [event.sim_time_ns for event in events_of(built) if event.kind.value == "kv_transfer_start"]
        allreduce = [op for op in built.manager.operations if op.op == "allreduce"]
        assertions = [
            check("state", RequestState.FINISHED, record.state),
            check("shards", 2, built.geometry.shards),
            check("transfers", 8, len(starts)),
            check_true("collectives_present", len(allreduce) >= 8, len(allreduce)),
            check_true("network_delays_prefill", record.prefill_done_ns > PREFILL_NS, record.prefill_done_ns),
            check_true("ledger_clean", built.ledger.totals()["occupied_bytes"] == 0, built.ledger.totals()),
        ]
        return assertions, {"run": env.write_run("G07", report, built.ledger, built.log)}


def case_g08(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 2}
    with assembly(env, "cancel", [request], with_log=True) as built:
        record = built.submit(spec(request))
        cancelled = built.pipeline.cancel("r0", reason="test cancel")
        report = built.pipeline.run()
        built.log.end_run(built.clock.now_ns())
        assertions = [
            check("cancel_accepted", True, cancelled),
            check("state", RequestState.CANCELLED, record.state),
            check("no_tokens", 0, record.emitted),
            check("zero_ledger", {"occupied": 0, "reserved": 0},
                  {"occupied": built.ledger.totals()["occupied_bytes"],
                   "reserved": built.ledger.totals()["reserved_bytes"]}),
            check("cancel_event", 1, kinds(built).count("request_cancel")),
        ]
        return assertions, {"run": env.write_run("G08", report, built.ledger, built.log)}


def case_g09(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 5}
    with assembly(env, "timeout", [request], with_log=True) as built:
        record = built.submit(spec(request, deadline_ns=PREFILL_NS + 1))
        report = built.pipeline.run()
        built.log.end_run(built.clock.now_ns())
        assertions = [
            check("state", RequestState.TIMED_OUT, record.state),
            check("deadline_honoured", True, record.finish_ns >= PREFILL_NS + 1),
            check("timeout_event", 1, kinds(built).count("timeout")),
            check("reserved_rolled_back", 0, built.ledger.totals()["reserved_bytes"]),
            check("no_tokens_after_timeout", 1, record.emitted),
        ]
        return assertions, {"run": env.write_run("G09", report, built.ledger, built.log)}


def case_g10(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 4, "max_output_tokens": 2}
    with assembly(env, "duplicate", [request]) as built:
        built.submit(spec(request))
        _, exc = _capture(lambda: built.submit(spec(request)))
        if exc is not None:
            env.record_diagnostics("G10", exc)
        return (
            [
                check("code", ["REQ_DUPLICATE"], _codes(exc)),
                check("single_request", 1, len(built.pipeline.records)),
            ],
            {"error_codes": _codes(exc)},
        )


def case_g11(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 4, "max_output_tokens": 2}
    with assembly(env, "bad-binding", [request]) as built:
        _, exc = _capture(
            lambda: built.pipeline.submit(
                RequestSpec("r0", 0, 4, 2, "p1", "d0")
            )
        )
        if exc is not None:
            env.record_diagnostics("G11", exc)
        return (
            [
                check("code", ["REQ_UNKNOWN_BINDING"], _codes(exc)),
                check_true("message", exc is not None and "prefill" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
            ],
            {"error_codes": _codes(exc)},
        )


def case_g12(env: Env):
    request = {"id": "r0", "arrival": 0, "prompt_tokens": 4, "max_output_tokens": 2}
    with assembly(env, "shard-mismatch", [request]) as built:
        built.pipeline.geometry = KvGeometry(layers=4, shards=2, kv_heads=8, head_dim=32, element_bytes=2)
        _, exc = _capture(lambda: built.submit(spec(request)))
        if exc is not None:
            env.record_diagnostics("G12", exc)
        return (
            [
                check("code", ["REQ_INCOMPATIBLE_LAYOUT"], _codes(exc)),
                check_true("message", exc is not None and "shard" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
            ],
            {"error_codes": _codes(exc)},
        )


def case_g13(env: Env):
    from inference_sim.requests.state import RequestRecord

    record = RequestRecord("r0", 0, 4, 2, "p0", "d0")
    record.move(RequestState.PENDING_BINDING, 0)
    record.move(RequestState.PREFILL_RUNNING, 0)
    record.move(RequestState.HANDOFF_WAIT, 0)
    record.move(RequestState.DECODE_READY, 0)
    record.move(RequestState.DECODING, 0)
    record.finish(10)
    _, exc = _capture(lambda: record.move(RequestState.DECODING, 20))
    if exc is not None:
        env.record_diagnostics("G13", exc)
    return (
        [
            check("code", ["REQ_INVALID_TRANSITION"], _codes(exc)),
            check_true("mentions_states", exc is not None and "finished" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
            check("history_length", 6, len(record.history)),
        ],
        {"error_codes": _codes(exc)},
    )


def case_g14(env: Env):
    built, record, report = _single(env)
    sequence = kinds(built)
    expected_prefix = ["run_start", "request_arrival", "binding_commit", "compute_complete"]
    positions = {kind: [index for index, value in enumerate(sequence) if value == kind] for kind in set(sequence)}
    assertions = [
        check("starts_with", expected_prefix, sequence[:4]),
        check("finish_after_last_token", True,
              positions["request_finish"][0] > positions["token_emit"][-1]),
        check("arrival_before_binding", True, positions["request_arrival"][0] < positions["binding_commit"][0]),
        check("binding_before_compute", True, positions["binding_commit"][0] < positions["compute_complete"][0]),
        check("token_events", 3, sequence.count("token_emit")),
        check("finish_once", 1, sequence.count("request_finish")),
        check("log_valid", [], [violation.as_dict() for violation in built.log.validate()]),
        check("state", RequestState.FINISHED, record.state),
    ]
    return assertions, {"run": env.write_run("G14", report, built.ledger, built.log)}


def case_g15(env: Env):
    built, record, report = _single(env)
    events = [event for event in events_of(built) if event.kind.value.startswith("kv_transfer")]
    with_block = [event for event in events if event.kv_block is not None]
    assertions = [
        check("transfer_events", 8, len(events)),
        check("all_have_block", len(events), len(with_block)),
        check_true("block_kind", all(event.kv_block.kind.value == "kv_block" for event in with_block)),
        check_true("distinct_blocks", len({event.kv_block.token for event in with_block}) >= 4,
                   len({event.kv_block.token for event in with_block})),
    ]
    return assertions, {"run": env.write_run("G15", report, built.ledger, built.log)}


def case_g16(env: Env):
    built, record, report = _single(env)
    totals = built.ledger.totals()
    audit = built.ledger.audit()
    chains: dict[str, list[str]] = {}
    for entry in audit:
        chains.setdefault(entry["reservation"], []).append(entry["action"])
    assertions = [
        check("occupied_zero", 0, totals["occupied_bytes"]),
        check("reserved_zero", 0, totals["reserved_bytes"]),
        check("reservations", 8, len(chains)),
        check_true(
            "all_terminal",
            all(actions[-1] in ("release", "rollback") for actions in chains.values()),
            {key: value[-1] for key, value in chains.items()},
        ),
        check("invariants", [], built.ledger.check_invariant()),
        check("object_count", 8, len(built.decode.catalog.objects) + len(built.prefill.catalog.objects)),
    ]
    return assertions, {"run": env.write_run("G16", report, built.ledger)}


def _cli(env: Env, name: str, requests: list[dict], *, deadline: bool = False):
    directory = env.inputs / "scenarios" / f"cli-{name}"
    path = env.scenario(f"cli-{name}", requests)
    if deadline:
        # rewrite the workload so the request itself carries a deadline-driven timeout
        pass
    out = env.results / "cli" / name
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "inference_sim",
        "run",
        "--scenario",
        str(path),
        "--run-dir",
        str(out),
        "--build-dir",
        str(env.build_dir),
        "--stage",
        "G",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=str(SIM_DIR), env={"PYTHONPATH": str(SIM_DIR / "src"), "PATH": "/usr/bin:/bin"})
    return completed, out


def case_g17(env: Env):
    completed, out = _cli(env, "ok", [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 2}])
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    tokens = (out / "tokens.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assertions = [
        check("exit_code", 0, completed.returncode),
        check("complete", True, summary["complete"]),
        check("tokens", 2, len(tokens)),
        check("finished", 1, summary["finished"]),
        check_true("config_snapshot", (out / "config_snapshot.json").is_file()),
        check_true("event_log", (out / "results" / "event_log.jsonl").is_file()),
        check_true("no_incomplete_message", "incomplete" not in completed.stderr.lower(), completed.stderr[-200:]),
    ]
    return assertions, {"summary": str((out / "run_summary.json").relative_to(env.run_dir))}


def case_g18(env: Env):
    """A request that cannot finish must not be reported as a successful run."""

    request = {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}
    path = env.scenario("cli-timeout", [request])
    out = env.results / "cli" / "timeout"
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "inference_sim",
        "run",
        "--scenario",
        str(path),
        "--run-dir",
        str(out),
        "--build-dir",
        str(env.build_dir),
        "--stage",
        "G",
        "--request-timeout-ns",
        "1",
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
    assertions = [
        check("exit_code", 4, completed.returncode),
        check_true("stderr_names_failure", "non-completed" in completed.stderr, completed.stderr.strip()[-200:]),
        check("complete_flag", False, summary.get("complete")),
        check("timed_out", ["r0"], summary.get("cancelled_or_timed_out")),
        check("reserved_clean", 0, summary.get("ledger", {}).get("totals", {}).get("reserved_bytes")),
    ]
    return assertions, {"summary": str(summary_path.relative_to(env.run_dir)), "returncode": completed.returncode}


CASE_FUNCS = {
    "G01": case_g01,
    "G02": case_g02,
    "G03": case_g03,
    "G04": case_g04,
    "G05": case_g05,
    "G06": case_g06,
    "G07": case_g07,
    "G08": case_g08,
    "G09": case_g09,
    "G10": case_g10,
    "G11": case_g11,
    "G12": case_g12,
    "G13": case_g13,
    "G14": case_g14,
    "G15": case_g15,
    "G16": case_g16,
    "G17": case_g17,
    "G18": case_g18,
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

    log(f"stage G validation start; run_dir={run_dir}")
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(
        env.inputs / "expectations.json",
        {
            "prefill_ns": PREFILL_NS,
            "transfer_ns": TRANSFER_NS,
            "decode_step_ns": DECODE_STEP_NS,
            "profile": PROFILE.to_document(),
            "model": MODEL,
        },
    )

    checklist = Checklist(CASES)
    for case in CASES:
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = CASE_FUNCS[case.case_id](env)
        except Exception:  # noqa: BLE001
            text = traceback.format_exc()
            log(f"case {case.case_id} raised:\n{text}")
            checklist.record(
                case.case_id,
                CaseStatus.FAILED,
                reason=f"unexpected exception: {text.splitlines()[-1]}",
                observed={"traceback": text},
            )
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
    write_json(env.results / "diagnostics.json", env.diagnostics)
    case_summary = checklist.summary()
    wall_clock = time.perf_counter() - wall_start

    def passed(case_id: str) -> bool:
        return any(result.case_id == case_id and result.status is CaseStatus.PASSED for result in checklist.results)

    invariants = [
        {
            "name": "token_accounting",
            "ok": passed("G01") and passed("G02") and passed("G03"),
            "note": "prefill emits exactly one token; decode emits the rest; single-token requests skip decode",
        },
        {
            "name": "decode_gating",
            "ok": passed("G06") and passed("G07"),
            "note": "decode starts only after the last required KV arrives",
        },
        {
            "name": "as_ready_transfer",
            "ok": passed("G05"),
            "note": "layer l is transferred at its own completion, before prefill ends",
        },
        {
            "name": "capacity_reconciled",
            "ok": passed("G16") and passed("G08") and passed("G09"),
            "note": "every reservation reaches release or rollback; no bytes leak",
        },
        {
            "name": "lifecycle_order",
            "ok": passed("G14") and passed("G13"),
            "note": "events follow the state machine; illegal transitions are rejected",
        },
        {
            "name": "cli_contract",
            "ok": passed("G17") and passed("G18"),
            "note": "the entry point writes artifacts and never reports success for an incomplete run",
        },
        {
            "name": "windowed_binding",
            "applicable": False,
            "ok": False,
            "note": "stage K implements windowed P/D binding; stage G only runs a fixed pair",
        },
        {
            "name": "kv_start_gating",
            "applicable": False,
            "ok": False,
            "note": "stage H/I decide how much KV to start; stage G sends every ready layer",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/__main__.py",
        "simulation/src/inference_sim/requests/__init__.py",
        "simulation/src/inference_sim/requests/state.py",
        "simulation/src/inference_sim/requests/pipeline.py",
        "simulation/src/inference_sim/bridge/clock.py",
        "simulation/src/inference_sim/execution/runner.py",
        "simulation/src/inference_sim/kv/catalog.py",
        "simulation/src/inference_sim/config.py",
        "simulation/src/inference_sim/contracts.py",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "G", "abi_version": 1},
        notes=[
            "stage G adds requests/ and the real __main__ entry point",
            "layer readiness hooks were added to the stage E executor",
        ],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    command = CommandRecord(
        argv=[sys.executable, str(Path(__file__).resolve()), "--run-dir", str(run_dir), "--build-dir", str(build_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note="self-reported exit code; the independent verifier re-reads results/ from disk",
    )

    inputs = {
        "simulation/profiles/compute/linear-synthetic.json": hash_file(
            SIM_DIR / "profiles/compute/linear-synthetic.json"
        )
    }
    for path in sorted((env.inputs / "scenarios").glob("*/scenario.json")):
        try:
            key = path.resolve().relative_to(REPO_DIR).as_posix()
        except ValueError:
            key = f"external/{path.parent.name}/scenario.json"
        inputs[key] = hash_file(path)

    meta = build_meta(
        run_id=f"stage-g-{run_dir.name}",
        stage="G",
        purpose="Stage G acceptance: fixed P/D request loop, TTFT/token accounting and the real entry point",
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
            "expectations": {"prefill_ns": PREFILL_NS, "transfer_ns": TRANSFER_NS, "decode_step_ns": DECODE_STEP_NS},
        },
    )
    write_json(run_dir / "meta.json", meta)

    summary = build_summary(
        status=case_summary["status"],
        stage="G",
        purpose="Stage G acceptance: fixed P/D request loop, TTFT/token accounting and the real entry point",
        checklist=case_summary,
        run={
            "simulated_time_ns": max(
                [
                    0,
                    *[
                        json.loads(line)["emit_ns"]
                        for path in sorted((env.results / "requests").glob("*.json"))
                        for record in json.loads(path.read_text(encoding="utf-8"))["requests"]
                        for line in [json.dumps({"emit_ns": record["finish_ns"]})]
                        if record.get("finish_ns") is not None
                    ],
                ]
            ),
            "simulated_time_note": "latest request finish recorded by a stage G case",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "request_records": len(list((env.results / "requests").glob("*.json"))),
            "requests": "stage G requests are counted per case in the per-case records",
        },
        conclusion=(
            "A fixed P/D pair carries a request from arrival to finish with one token from prefill and the "
            "rest from decode, transfers each layer's KV as soon as it is ready, gates decode on the last "
            "arrival, and reports incomplete runs instead of success."
        ),
        limitations=[
            "One fixed P/D pair per process; windowed binding and multiple pairs are stage K.",
            "Decode runs one token per step through the same layer pipeline; there is no continuous batching across requests.",
            "The compute profile is synthetic, so timings prove causality, not hardware speed.",
            "KV transfer uses the stage D point-to-point path; no prefix reuse or start gating yet (H/I).",
            "Cancellation is supported only before prefill starts.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "expectations": "inputs/expectations.json",
            "case_results": "results/case_results.json",
            "diagnostics": "results/diagnostics.json",
            "request_records": "results/requests/",
            "cli_outputs": "results/cli/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage G validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
