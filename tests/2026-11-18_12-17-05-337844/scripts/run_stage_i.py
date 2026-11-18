#!/usr/bin/env python
"""Stage I validation harness: request F/H/I prediction on an isolated shadow engine.

The arithmetic is fixed before execution:

* 450 Gbps = 56.25 B/ns; link latency = 500 ns; an 8192 B flow activates at
  500 ns and finishes at 646 ns (ceil(8192/56.25) = 146).
* Profile: attention = 1000 + 250*t ns, mlp = 2000 + 500*t ns.  With prompt 8
  and 4 layers the prefill span is 4*(3000+6000) = 36000 ns, a decode step is
  4*(1250+2500) = 15000 ns, so a single TP=1 request emits tokens at
  36000 / 51646 / 66646 ns: F=36000, H=15646, I=15000.
* tiny model KV: 2*8*32*2 = 1024 B per token per layer per shard, so a prompt
  of 8 has 8192 B blocks; a prompt of 32 has 32768 B blocks.
* The fast gate profile (attention = 100 + 10*t, mlp = 100 + 10*t) makes KV
  blocks queue behind each other under a 600 ns window with concurrency 1.

Error thresholds fixed before execution: for every case in this stage the
shadow replays the identical code path on the identical arithmetic, so F/H/I
predictions must equal the actual values exactly (0 ns error) and the replay
agreement check must pass exactly.  Any deviation is a failure, not a warning.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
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
from inference_sim.execution import LinearComputeProfile, StageExecutor  # noqa: E402
from inference_sim.kv import KvCatalog, KvGeometry  # noqa: E402
from inference_sim.metrics import (  # noqa: E402
    Assertion,
    CaseStatus,
    Checklist,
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
from inference_sim.network import GatePolicy, KvStartGate, NetworkObserver  # noqa: E402
from inference_sim.prediction import LatencyPredictor, RequestPlan, build_snapshot  # noqa: E402
from inference_sim.requests import FixedBindingPipeline, InstanceRuntime, RequestSpec, RequestState  # noqa: E402
from inference_sim.resources import MemoryLedger  # noqa: E402


BANDWIDTH_GBPS = 450.0
RATE_MILLI = 56250
LATENCY_NS = 500
BLOCK_BYTES_PROMPT8 = 8192
BLOCK_BYTES_PROMPT32 = 32768
KV_TRANSFER_NS = 646          # 500 + ceil(8192/56.25)

PROFILE = LinearComputeProfile(
    id="linear-synthetic-1000ns",
    attention_base_ns=1000,
    attention_per_token_ns=250,
    mlp_base_ns=2000,
    mlp_per_token_ns=500,
)
FAST_PROFILE = LinearComputeProfile(
    id="fast-gate",
    attention_base_ns=100,
    attention_per_token_ns=10,
    mlp_base_ns=100,
    mlp_per_token_ns=10,
)
GATE_POLICY = GatePolicy(window_ns=600, safety_margin_milli=200, collective_reserve_milli=300, max_concurrent_flows=1)
GATE_WINDOW_NS = 600

CASES: list[PlannedCase] = [
    PlannedCase("I01", "single TP=1 request: predicted F/H/I equal the hand-checked run"),
    PlannedCase("I02", "single TP=2 request with collectives: prediction matches exactly"),
    PlannedCase("I03", "same-round candidates share the P queue and links: both match"),
    PlannedCase("I04", "contention changes the prediction and each plan matches its own run"),
    PlannedCase("I05", "mid-run prediction replays an existing request exactly"),
    PlannedCase("I06", "replay agreement holds while a KV transfer is in flight"),
    PlannedCase("I07", "prediction leaves the real clock, engine, ledger and requests unchanged"),
    PlannedCase("I08", "the snapshot carries only decision-time fields"),
    PlannedCase("I09", "running a prediction between events does not perturb the real run"),
    PlannedCase("I10", "the shadow engine never touches the live engine's flows"),
    PlannedCase("I11", "F/H/I applicability follows the output length and N/A is not zero"),
    PlannedCase("I12", "predicted SLO classification matches the actual classification"),
    PlannedCase("I13", "the conservative margin covers the observed error"),
    PlannedCase("I14", "predictions stay exact under FIFO gating with denials and wakes"),
    PlannedCase("I15", "the error report exposes per-metric errors, samples and margins"),
    PlannedCase("I16", "CLI --predict records predictions and the error report"),
    PlannedCase("I17", "invalid plans and snapshot mismatches fail explicitly"),
    PlannedCase("I18", "repeated prediction is deterministic and counted"),
]


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=expected, actual=actual, passed=expected == actual, detail=detail)


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def codes(exc) -> list[str]:
    if exc is None:
        return []
    return [diagnostic.code.value for diagnostic in exc.diagnostics]


# --------------------------------------------------------------------------- #
# Scenario fixtures
# --------------------------------------------------------------------------- #

def scenario_docs(requests: list[dict], *, tp: int, gate_mode: str, slo: dict | None = None) -> dict:
    gpu_count = 2 * tp
    links = []
    for src in range(gpu_count):
        for dst in range(gpu_count):
            if src != dst:
                links.append({
                    "src": f"node0/gpu{src}", "dst": f"node0/gpu{dst}",
                    "bandwidth_gbps": BANDWIDTH_GBPS, "latency_us": LATENCY_NS / 1000,
                })
    topology = {
        "kind": "topology", "schema_version": 1, "id": "node",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "nodes": [{"id": "node0", "rack": "rack0", "gpus": [
            {"index": index, "memory_bytes": 85899345920} for index in range(gpu_count)
        ]}],
        "links": links,
    }
    deployment = {
        "kind": "deployment", "schema_version": 1, "id": "i-deployment",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "instances": [
            {
                "id": "p0", "role": "prefill", "model": "tiny", "topology": "node",
                "placement": [{"node": "node0", "gpus": list(range(tp))}],
                "parallel": {"tp": tp, "pp": 1, "ep": 1, "dp": 1},
            },
            {
                "id": "d0", "role": "decode", "model": "tiny", "topology": "node",
                "placement": [{"node": "node0", "gpus": list(range(tp, 2 * tp))}],
                "parallel": {"tp": tp, "pp": 1, "ep": 1, "dp": 1},
            },
        ],
    }
    workload = {
        "kind": "workload", "schema_version": 1, "id": "w",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "seed": 1, "time_unit": "ms", "arrival_model": "explicit",
        "slo": "interactive", "requests": requests,
    }
    slo_doc = slo or {
        "kind": "slo", "schema_version": 1, "id": "interactive",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "ttft_ms": 2000, "itl_ms": 200,
    }
    policy = {
        "kind": "policy", "schema_version": 1, "id": "i-policy",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "binding": {"mode": "fixed"},
        "kv_gate": {"mode": gate_mode},
        "prediction": {"enabled": True},
    }
    model = {
        "kind": "model", "schema_version": 1, "id": "tiny",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "num_layers": 4, "hidden_size": 256, "num_attention_heads": 8,
        "num_kv_heads": 8, "head_dim": 32, "vocab_size": 32000,
        "max_context_tokens": 2048, "dtype": "bf16", "kv_dtype": "bf16",
    }
    return {
        "model": model, "topology": topology, "deployment": deployment,
        "workload": workload, "slo": slo_doc, "policy": policy,
        "bindings": [
            {"request": item["id"], "prefill_instance": "p0", "decode_instance": "d0"}
            for item in requests
        ],
    }


def write_scenario(env: "Env", name: str, requests: list[dict], *, tp: int = 1,
                   gate_mode: str = "ready", slo: dict | None = None) -> Path:
    directory = env.inputs / "scenarios" / name
    directory.mkdir(parents=True, exist_ok=True)
    docs = scenario_docs(requests, tp=tp, gate_mode=gate_mode, slo=slo)
    includes = []
    for key in ("model", "topology", "deployment", "workload", "slo", "policy"):
        path = directory / f"{key}.json"
        write_json(path, docs[key])
        includes.append(f"{key}.json")
    document = {
        "kind": "scenario", "schema_version": 1, "id": f"scenario-{name}",
        "stage": "I", "seed": 1, "includes": includes,
        "workload": "w", "policy": "i-policy", "bindings": docs["bindings"],
        "run": {"drain_timeout_ms": 60000},
    }
    path = directory / "scenario.json"
    write_json(path, document)
    return path


# --------------------------------------------------------------------------- #
# World assembly
# --------------------------------------------------------------------------- #

class Assembly:
    """A live fixed-binding pipeline built from a scenario, as the CLI does."""

    def __init__(self, env: "Env", scenario_path: Path, *, tp: int = 1,
                 profile: LinearComputeProfile = PROFILE,
                 gate_policy: GatePolicy | None = None) -> None:
        self.bundle = load_scenario(scenario_path, stage="I")
        self.layout = build_layout(self.bundle)
        self.gpus = sorted(self.layout.gpu_owner)
        self.index = {gpu.value: position for position, gpu in enumerate(self.gpus)}
        self.engine = FlowEngine(
            env.bridge_lib, device_count=len(self.gpus), npu_count=len(self.gpus)
        )
        for _, (bandwidth, latency_ns, src, dst) in self.layout.link_index.items():
            self.engine.add_link(
                self.index[src], self.index[dst],
                bandwidth_gbps=bandwidth, latency_us=latency_ns / 1000,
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
        self.model = model
        self.geometry = KvGeometry.from_model(model, shards=tp)
        layers = tuple(range(model.num_layers))
        self.prefill_instance = self.bundle.instance("p0")
        self.decode_instance = self.bundle.instance("d0")

        def runtime(instance) -> InstanceRuntime:
            return InstanceRuntime(
                instance=instance,
                executor=StageExecutor(
                    clock=self.clock, layout=self.layout, manager=self.manager,
                    instance=instance, model=model, stage=0, layers=layers,
                    profile=profile, tp_size=instance.parallel.tp,
                    tp_group=f"{instance.id}/tp/dp0-pp0-ep0" if instance.parallel.tp > 1 else None,
                    overlap="across_batches",
                ),
                catalog=KvCatalog(self.ledger, self.geometry),
                ledger=self.ledger, layers=layers,
            )

        self.prefill = runtime(self.prefill_instance)
        self.decode = runtime(self.decode_instance)
        self.observer = NetworkObserver(self.engine, self.layout)
        self.gate: KvStartGate | None = None
        if gate_policy is not None:
            self.gate = KvStartGate(self.observer, gate_policy, on_start=lambda block: None)
        self.pipeline = FixedBindingPipeline(
            clock=self.clock, layout=self.layout, model=model, geometry=self.geometry,
            prefill=self.prefill, decode=self.decode, gate=self.gate,
        )
        self.profile = profile

    def predictor(self, env: "Env", gate_policy: GatePolicy | None = None) -> LatencyPredictor:
        return LatencyPredictor(
            layout=self.layout, model=self.model, profile=self.profile,
            prefill=self.prefill_instance, decode=self.decode_instance,
            build_dir=env.build_dir, gate_policy=gate_policy,
        )

    def close(self) -> None:
        self.manager.close()
        if not self.engine.destroyed:
            self.engine.destroy()


@contextlib.contextmanager
def assembly(env: "Env", name: str, requests: list[dict], *, tp: int = 1,
             profile: LinearComputeProfile = PROFILE,
             gate_policy: GatePolicy | None = None, slo: dict | None = None):
    path = write_scenario(env, name, requests, tp=tp,
                          gate_mode="fifo" if gate_policy else "ready", slo=slo)
    built = Assembly(env, path, tp=tp, profile=profile, gate_policy=gate_policy)
    try:
        yield built
    finally:
        built.close()


def _arrival_ns(item: dict) -> int:
    from decimal import Decimal, ROUND_HALF_UP

    return int((Decimal(str(item["arrival"])) * 1000000).to_integral_value(rounding=ROUND_HALF_UP))


def spec_of(plan: dict) -> RequestSpec:
    return RequestSpec(
        id=plan["id"], arrival_ns=_arrival_ns(plan),
        prompt_tokens=plan["prompt_tokens"], max_output_tokens=plan["max_output_tokens"],
        prefill_instance="p0", decode_instance="d0",
    )


def plan_of(plan: dict) -> RequestPlan:
    return RequestPlan(
        id=plan["id"], arrival_ns=_arrival_ns(plan),
        prompt_tokens=plan["prompt_tokens"], max_output_tokens=plan["max_output_tokens"],
        prefill_instance="p0", decode_instance="d0",
    )


def metric_values(record) -> dict:
    inter = record.inter_token_ns()
    return {
        "ttft_ns": record.ttft_ns,
        "handoff_ns": inter[0] if len(inter) >= 1 else None,
        "max_itl_ns": max(inter[1:]) if len(inter) >= 2 else None,
    }


def prediction_metrics(prediction) -> dict:
    return {
        "ttft_ns": prediction.predicted_ttft_ns,
        "handoff_ns": prediction.predicted_handoff_ns,
        "max_itl_ns": prediction.predicted_max_itl_ns,
    }


def world_state(built: Assembly) -> dict:
    return {
        "engine_stats": built.engine.stats(),
        "ledger": built.ledger.snapshot(),
        "pending_python": built.clock.pending_python,
        "now_ns": built.clock.now_ns(),
        "requests": [record.to_document() for record in sorted(built.pipeline.records.values(), key=lambda r: r.id)],
        "gate": built.gate.to_document() if built.gate else None,
    }


class Env:
    def __init__(self, run_dir: Path, build_dir: Path) -> None:
        self.run_dir = run_dir
        self.build_dir = build_dir
        self.bridge_lib = load_default_library(build_dir)
        self.plan_lib = load_planner_library(build_dir)
        self.results = run_dir / "results"
        self.inputs = run_dir / "inputs"
        for directory in (self.inputs, self.results, self.results / "i", self.results / "cli"):
            directory.mkdir(parents=True, exist_ok=True)

    def record(self, case_id: str, payload: dict) -> str:
        path = self.results / "i" / f"{case_id}.json"
        write_json(path, payload)
        return str(path.relative_to(self.run_dir))


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #

def case_i01(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    with assembly(env, "single-tp1", requests, tp=1) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(replay=[], candidates=[plan_of(requests[0])], snapshot=snapshot)
        built.pipeline.submit(spec_of(requests[0]))
        report = built.pipeline.run()
        record = report.requests[0]
        predicted = prediction.for_request("r0")
        result = {
            "snapshot_digest": snapshot["digest"],
            "agreement": prediction.agreement,
            "predicted": predicted.to_document(),
            "actual": record.to_document(),
        }
    metrics = prediction_metrics(predicted)
    assertions = [
        check("agreement_exact", True, prediction.agreement["exact"]),
        check("predicted_tokens", [36000, 51646, 66646], list(predicted.token_ns)),
        check("actual_tokens", [36000, 51646, 66646], record.token_ns),
        check("predicted_ttft", 36000, metrics["ttft_ns"]),
        check("predicted_handoff", 15646, metrics["handoff_ns"]),
        check("predicted_max_itl", 15000, metrics["max_itl_ns"]),
        check("actual_ttft", 36000, record.ttft_ns),
        check("actual_handoff", 15646, record.inter_token_ns()[0]),
        check("actual_max_itl", 15000, max(record.inter_token_ns()[1:])),
        check("state", RequestState.FINISHED, record.state),
        check("applicable_all", {"ttft": True, "handoff": True, "max_itl": True}, dict(predicted.applicable)),
        check("kv_transfer_ns", KV_TRANSFER_NS, 500 + -(-BLOCK_BYTES_PROMPT8 * 1000 // RATE_MILLI)),
        check_true("components_present", all(
            key in predicted.components for key in (
                "prefill_queue_wait_ns", "prefill_span_ns", "handoff_wait_ns",
                "first_decode_step_ns", "decode_tail_ns", "kv_bytes_per_layer_shard")),
        ),
        check("kv_bytes", BLOCK_BYTES_PROMPT8, predicted.components["kv_bytes_per_layer_shard"]),
    ]
    return assertions, {"case": env.record("I01", result)}


def case_i02(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    with assembly(env, "single-tp2", requests, tp=2) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(replay=[], candidates=[plan_of(requests[0])], snapshot=snapshot)
        built.pipeline.submit(spec_of(requests[0]))
        report = built.pipeline.run()
        record = report.requests[0]
        manager_stats = built.manager.stats()
        predicted = prediction.for_request("r0")
        result = {"agreement": prediction.agreement, "predicted": predicted.to_document(),
                  "actual": record.to_document(), "manager_stats": manager_stats}
    assertions = [
        check("agreement_exact", True, prediction.agreement["exact"]),
        check("tokens", record.token_ns, list(predicted.token_ns)),
        check("ttft", record.ttft_ns, predicted.predicted_ttft_ns),
        check_true("handoff_and_itl", predicted.predicted_handoff_ns == record.inter_token_ns()[0]
                   and predicted.predicted_max_itl_ns == max(record.inter_token_ns()[1:])),
        check("state", RequestState.FINISHED, record.state),
        check_true("collectives_present", manager_stats["flows_submitted"] > 0,
                   json.dumps(manager_stats)),
    ]
    return assertions, {"case": env.record("I02", result)}


def case_i03(env: Env):
    requests = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3},
        {"id": "r1", "arrival": 0.004, "prompt_tokens": 8, "max_output_tokens": 3},
    ]
    with assembly(env, "same-round", requests, tp=2) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(
            replay=[], candidates=[plan_of(item) for item in requests], snapshot=snapshot)
        for item in requests:
            built.pipeline.submit(spec_of(item))
        report = built.pipeline.run()
        records = {rec.id: rec for rec in report.requests}
        result = {"agreement": prediction.agreement,
                  "predicted": [p.to_document() for p in prediction.requests],
                  "actual": [records[item["id"]].to_document() for item in requests]}
    assertions = [
        check("agreement_exact", True, prediction.agreement["exact"]),
        check("r0_tokens", records["r0"].token_ns, list(prediction.for_request("r0").token_ns)),
        check("r1_tokens", records["r1"].token_ns, list(prediction.for_request("r1").token_ns)),
        check_true("both_finished", all(records[item["id"]].state is RequestState.FINISHED for item in requests)),
        check_true("contention_visible", prediction.for_request("r1").predicted_ttft_ns
                   > prediction.for_request("r0").predicted_ttft_ns),
    ]
    return assertions, {"case": env.record("I03", result)}


def case_i04(env: Env):
    alone = [{"id": "r1", "arrival": 0.004, "prompt_tokens": 8, "max_output_tokens": 3}]
    together = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3},
        {"id": "r1", "arrival": 0.004, "prompt_tokens": 8, "max_output_tokens": 3},
    ]
    outcomes = {}
    for name, requests in (("alone", alone), ("together", together)):
        with assembly(env, f"contention-{name}", requests, tp=2) as built:
            snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
            prediction = built.predictor(env).predict(
                replay=[], candidates=[plan_of(item) for item in requests], snapshot=snapshot)
            for item in requests:
                built.pipeline.submit(spec_of(item))
            report = built.pipeline.run()
            record = {rec.id: rec for rec in report.requests}
            outcomes[name] = {
                "prediction": prediction.for_request("r1").to_document(),
                "actual": record["r1"].to_document(),
            }
    alone_pred = outcomes["alone"]["prediction"]["predicted"]["ttft_ns"]
    together_pred = outcomes["together"]["prediction"]["predicted"]["ttft_ns"]
    assertions = [
        check("alone_matches", outcomes["alone"]["actual"]["token_ns"],
              outcomes["alone"]["prediction"]["token_ns"]),
        check("together_matches", outcomes["together"]["actual"]["token_ns"],
              outcomes["together"]["prediction"]["token_ns"]),
        check_true("contention_changes_prediction", together_pred > alone_pred),
        check("alone_ttft", outcomes["alone"]["actual"]["ttft_ns"], alone_pred),
        check("together_ttft", outcomes["together"]["actual"]["ttft_ns"], together_pred),
    ]
    return assertions, {"case": env.record("I04", {"outcomes": outcomes})}


def case_i05(env: Env):
    r0 = {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3}
    r1 = {"id": "r1", "arrival": 0.045, "prompt_tokens": 32, "max_output_tokens": 3}
    with assembly(env, "midrun", [r0, r1], tp=1) as built:
        built.pipeline.submit(spec_of(r0))
        built.clock.run_until_ns(40000)
        mid_state = built.pipeline.records["r0"].state.value
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(
            replay=[plan_of(r0)], candidates=[plan_of(r1)], snapshot=snapshot)
        built.pipeline.submit(spec_of(r1))
        report = built.pipeline.run()
        records = {rec.id: rec for rec in report.requests}
        result = {
            "mid_state": mid_state,
            "snapshot_requests": snapshot["requests"],
            "agreement": prediction.agreement,
            "predicted": [p.to_document() for p in prediction.requests],
            "actual": [records[item["id"]].to_document() for item in (r0, r1)],
        }
    assertions = [
        check("mid_state", "prefill_running", mid_state),
        check("agreement_exact", True, prediction.agreement["exact"]),
        check("r0_tokens", records["r0"].token_ns, list(prediction.for_request("r0").token_ns)),
        check("r1_tokens", records["r1"].token_ns, list(prediction.for_request("r1").token_ns)),
        check("r0_role", "replay", prediction.for_request("r0").role),
        check("r1_role", "candidate", prediction.for_request("r1").role),
        check_true("both_finished", all(rec.state is RequestState.FINISHED for rec in records.values())),
    ]
    return assertions, {"case": env.record("I05", result)}


def case_i06(env: Env):
    r0 = {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3}
    with assembly(env, "inflight", [r0], tp=1) as built:
        built.pipeline.submit(spec_of(r0))
        # Layer 0 terminal at 27000 ns; its 32768 B block activates at 27500 ns.
        built.clock.run_until_ns(27500)
        link = built.observer.observe("node0/gpu0", "node0/gpu1")
        in_flight = link.in_flight_bytes
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(
            replay=[plan_of(r0)], candidates=[], snapshot=snapshot)
        report = built.pipeline.run()
        record = report.requests[0]
        result = {
            "in_flight_bytes": in_flight,
            "snapshot_links": [item for item in snapshot["links"]
                               if item["src"] == "node0/gpu0" and item["dst"] == "node0/gpu1"],
            "agreement": prediction.agreement,
            "predicted": prediction.for_request("r0").to_document(),
            "actual": record.to_document(),
        }
    assertions = [
        check("in_flight_bytes", BLOCK_BYTES_PROMPT32, in_flight),
        check("agreement_exact", True, prediction.agreement["exact"]),
        check("tokens", record.token_ns, list(prediction.for_request("r0").token_ns)),
        check("state", RequestState.FINISHED, record.state),
    ]
    return assertions, {"case": env.record("I06", result)}


def case_i07(env: Env):
    r0 = {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3}
    with assembly(env, "unchanged", [r0], tp=1) as built:
        built.pipeline.submit(spec_of(r0))
        built.clock.run_until_ns(40000)
        before = world_state(built)
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        built.predictor(env).predict(replay=[plan_of(r0)], candidates=[], snapshot=snapshot)
        after = world_state(built)
        report = built.pipeline.run()
        result = {"before": before, "after": after}
    assertions = [
        check("engine_stats", before["engine_stats"], after["engine_stats"]),
        check("ledger", before["ledger"], after["ledger"]),
        check("pending_python", before["pending_python"], after["pending_python"]),
        check("now_ns", before["now_ns"], after["now_ns"]),
        check("requests", before["requests"], after["requests"]),
        check("gate", before["gate"], after["gate"]),
        check("finish_state", RequestState.FINISHED, report.requests[0].state),
    ]
    return assertions, {"case": env.record("I07", result)}


def case_i08(env: Env):
    r0 = {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3}
    r1 = {"id": "r1", "arrival": 0.045, "prompt_tokens": 32, "max_output_tokens": 3}
    allowed = {
        "id", "arrival_ns", "prompt_tokens", "max_output_tokens", "prefill_instance",
        "decode_instance", "state", "emitted_tokens", "token_ns", "prefill_done_ns",
        "decode_start_ns", "finish_ns",
    }
    with assembly(env, "future-fields", [r0, r1], tp=1) as built:
        built.pipeline.submit(spec_of(r0))
        built.pipeline.submit(spec_of(r1))
        built.clock.run_until_ns(40000)
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        request_fields = {key for item in snapshot["requests"] for key in item}
        r0_view = next(item for item in snapshot["requests"] if item["id"] == "r0")
        import hashlib
        payload = {k: v for k, v in snapshot.items() if k != "digest"}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        result = {
            "snapshot": snapshot,
            "request_fields": sorted(request_fields),
            "digest_recomputed": digest,
        }
    assertions = [
        check("request_fields_allowed", sorted(allowed), sorted(request_fields)),
        check("no_r1_in_snapshot", ["r0"], [item["id"] for item in snapshot["requests"]]),
        check("r0_no_tokens_yet", 0, len(r0_view["token_ns"])),
        check("r0_finish_none", None, r0_view["finish_ns"]),
        check("r0_state", "prefill_running", r0_view["state"]),
        check("digest", snapshot["digest"], digest),
        check_true("no_future_keys", not ({"actual_finish_ns", "future_tokens"} & request_fields)),
    ]
    return assertions, {"case": env.record("I08", result)}


def case_i09(env: Env):
    r0 = {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}
    r1 = {"id": "r1", "arrival": 0.045, "prompt_tokens": 8, "max_output_tokens": 3}
    outputs = {}
    for name, predict in (("plain", False), ("with_prediction", True)):
        with assembly(env, f"perturb-{name}", [r0, r1], tp=2) as built:
            built.pipeline.submit(spec_of(r0))
            built.pipeline.submit(spec_of(r1))
            built.clock.run_until_ns(40000)
            if predict:
                snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
                built.predictor(env).predict(
                    replay=[plan_of(r0), plan_of(r1)], candidates=[], snapshot=snapshot)
            report = built.pipeline.run()
            outputs[name] = {
                "requests": [rec.to_document() for rec in report.requests],
                "stats": built.engine.stats(),
                "events": len(built.clock.steps),
            }
    same_tokens = all(
        outputs["plain"]["requests"][index]["token_ns"] == outputs["with_prediction"]["requests"][index]["token_ns"]
        for index in range(2)
    )
    assertions = [
        check_true("same_tokens", same_tokens),
        check("same_states",
              [item["state"] for item in outputs["plain"]["requests"]],
              [item["state"] for item in outputs["with_prediction"]["requests"]]),
        check("same_flows", outputs["plain"]["stats"]["submitted"],
              outputs["with_prediction"]["stats"]["submitted"]),
        check("same_completions", outputs["plain"]["stats"]["completed"],
              outputs["with_prediction"]["stats"]["completed"]),
    ]
    return assertions, {"case": env.record("I09", {"outputs": outputs})}


def case_i10(env: Env):
    r0 = {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3}
    with assembly(env, "isolation", [r0], tp=1) as built:
        built.pipeline.submit(spec_of(r0))
        built.clock.run_until_ns(27500)
        stats_before = built.engine.stats()
        records_before = len(built.engine.ledger.records)
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(replay=[plan_of(r0)], candidates=[], snapshot=snapshot)
        stats_after = built.engine.stats()
        records_after = len(built.engine.ledger.records)
        built.pipeline.run()
        result = {
            "before": stats_before, "after": stats_after,
            "shadow_stats": prediction.agreement["engine_stats"],
            "agreement": prediction.agreement,
        }
    assertions = [
        check("engine_stats_unchanged", stats_before, stats_after),
        check("ledger_unchanged", records_before, records_after),
        check("real_flows_zero", 1, stats_after["submitted"]),
        check("agreement_exact", True, prediction.agreement["exact"]),
        check("shadow_separate_counter", 1, prediction.agreement["engine_stats"]["submitted"]),
    ]
    return assertions, {"case": env.record("I10", result)}


def case_i11(env: Env):
    requests = [
        {"id": "one", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 1},
        {"id": "two", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 2},
        {"id": "three", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3},
    ]
    with assembly(env, "applicability", requests, tp=1) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(
            replay=[], candidates=[plan_of(item) for item in requests], snapshot=snapshot)
        for item in requests:
            built.pipeline.submit(spec_of(item))
        report = built.pipeline.run()
        records = {rec.id: rec for rec in report.requests}
        result = {"predicted": [p.to_document() for p in prediction.requests],
                  "actual": [records[item["id"]].to_document() for item in requests]}
    one = prediction.for_request("one")
    two = prediction.for_request("two")
    three = prediction.for_request("three")
    assertions = [
        check("one_ttft_applicable", True, one.applicable["ttft"]),
        check("one_handoff_na", False, one.applicable["handoff"]),
        check("one_itl_na", False, one.applicable["max_itl"]),
        check("one_handoff_none", None, one.predicted_handoff_ns),
        check("one_itl_none", None, one.predicted_max_itl_ns),
        check("two_handoff_applicable", True, two.applicable["handoff"]),
        check("two_itl_na", False, two.applicable["max_itl"]),
        check("two_itl_none", None, two.predicted_max_itl_ns),
        check("three_all_applicable", {"ttft": True, "handoff": True, "max_itl": True}, dict(three.applicable)),
        check("one_matches", records["one"].token_ns, list(one.token_ns)),
        check("two_matches", records["two"].token_ns, list(two.token_ns)),
        check("three_matches", records["three"].token_ns, list(three.token_ns)),
    ]
    return assertions, {"case": env.record("I11", result)}


def case_i12(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    tight = {
        "kind": "slo", "schema_version": 1, "id": "interactive",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "ttft_ms": 0.03, "itl_ms": 0.014,
    }
    loose = {
        "kind": "slo", "schema_version": 1, "id": "interactive",
        "source": {"type": "synthetic", "reference": "stage I fixture"},
        "ttft_ms": 0.05, "itl_ms": 0.02,
    }
    outcomes = {}
    for name, slo in (("tight", tight), ("loose", loose)):
        with assembly(env, f"slo-{name}", requests, tp=1, slo=slo) as built:
            snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
            prediction = built.predictor(env).predict(
                replay=[], candidates=[plan_of(requests[0])], snapshot=snapshot)
            built.pipeline.submit(spec_of(requests[0]))
            report = built.pipeline.run()
            record = report.requests[0]
            predicted = prediction.for_request("r0")

            def meets(ttft, handoff, itl, ttft_limit, itl_limit):
                return ttft <= ttft_limit and (handoff is None or handoff <= itl_limit) and (itl is None or itl <= itl_limit)

            actual_inter = record.inter_token_ns()
            actual = {
                "ttft_ns": record.ttft_ns,
                "handoff_ns": actual_inter[0] if len(actual_inter) >= 1 else None,
                "max_itl_ns": max(actual_inter[1:]) if len(actual_inter) >= 2 else None,
            }
            ttft_limit = int(round(slo["ttft_ms"] * 1e6))
            itl_limit = int(round(slo["itl_ms"] * 1e6))
            predicted_meets = meets(predicted.predicted_ttft_ns, predicted.predicted_handoff_ns,
                                    predicted.predicted_max_itl_ns, ttft_limit, itl_limit)
            actual_meets = meets(actual["ttft_ns"], actual["handoff_ns"], actual["max_itl_ns"],
                                 ttft_limit, itl_limit)
            outcomes[name] = {
                "ttft_limit_ns": ttft_limit, "itl_limit_ns": itl_limit,
                "predicted_meets": predicted_meets, "actual_meets": actual_meets,
                "predicted": predicted.to_document(), "actual": record.to_document(),
            }
    assertions = [
        check("tight_predicted_fails", False, outcomes["tight"]["predicted_meets"]),
        check("tight_actual_fails", False, outcomes["tight"]["actual_meets"]),
        check("loose_predicted_meets", True, outcomes["loose"]["predicted_meets"]),
        check("loose_actual_meets", True, outcomes["loose"]["actual_meets"]),
        check("classification_tight", outcomes["tight"]["actual_meets"], outcomes["tight"]["predicted_meets"]),
        check("classification_loose", outcomes["loose"]["actual_meets"], outcomes["loose"]["predicted_meets"]),
    ]
    return assertions, {"case": env.record("I12", {"outcomes": outcomes})}


def case_i13(env: Env):
    requests = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3},
        {"id": "r1", "arrival": 0.004, "prompt_tokens": 8, "max_output_tokens": 3},
    ]
    covered: list[dict] = []
    with assembly(env, "margin", requests, tp=2) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env).predict(
            replay=[], candidates=[plan_of(item) for item in requests], snapshot=snapshot)
        for item in requests:
            built.pipeline.submit(spec_of(item))
        report = built.pipeline.run()
        records = {rec.id: rec for rec in report.requests}
        for request_id, record in records.items():
            predicted = prediction.for_request(request_id)
            metrics = prediction_metrics(predicted)
            actual = metric_values(record)
            for metric, predicted_value in metrics.items():
                if predicted_value is None:
                    continue
                covered.append({
                    "request": request_id, "metric": metric,
                    "predicted_ns": predicted_value, "actual_ns": actual[metric],
                    "error_ns": predicted_value - actual[metric],
                    "margin_ns": predicted.margin_ns,
                    "covered": abs(predicted_value - actual[metric]) <= predicted.margin_ns,
                })
    assertions = [
        check_true("all_covered", all(item["covered"] for item in covered)),
        check("samples", 6, len(covered)),
        check("max_abs_error", 0, max(abs(item["error_ns"]) for item in covered)),
        check_true("margin_positive", all(item["margin_ns"] > 0 for item in covered)),
    ]
    return assertions, {"case": env.record("I13", {"covered": covered})}


def case_i14(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    with assembly(env, "gated", requests, tp=1, profile=FAST_PROFILE, gate_policy=GATE_POLICY) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        prediction = built.predictor(env, gate_policy=GATE_POLICY).predict(
            replay=[], candidates=[plan_of(requests[0])], snapshot=snapshot)
        built.pipeline.submit(spec_of(requests[0]))
        report = built.pipeline.run()
        record = report.requests[0]
        gate_doc = built.gate.to_document()
        gated_tokens = list(prediction.for_request("r0").token_ns)
    with assembly(env, "gated-baseline", requests, tp=1, profile=FAST_PROFILE) as built:
        built.pipeline.submit(spec_of(requests[0]))
        report = built.pipeline.run()
        ungated_tokens = list(report.requests[0].token_ns)
    denied = sum(1 for item in gate_doc["decisions"] if not item["granted"])
    result = {
        "predicted_tokens": gated_tokens, "actual_tokens": record.token_ns,
        "ungated_tokens": ungated_tokens, "gate": gate_doc, "denied": denied,
    }
    assertions = [
        check("tokens", record.token_ns, gated_tokens),
        check("denied", 4, denied),
        check("blocks_done", ["done"] * 4, [item["state"] for item in gate_doc["blocks"]]),
        check_true("gate_delays_decode", gated_tokens[1] > ungated_tokens[1]),
        check("state", RequestState.FINISHED, record.state),
    ]
    return assertions, {"case": env.record("I14", result)}


def case_i15(env: Env):
    requests = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3},
        {"id": "r1", "arrival": 0.004, "prompt_tokens": 8, "max_output_tokens": 3},
    ]
    with assembly(env, "error-report", requests, tp=2) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        predictor = built.predictor(env)
        prediction = predictor.predict(
            replay=[], candidates=[plan_of(item) for item in requests], snapshot=snapshot)
        for item in requests:
            built.pipeline.submit(spec_of(item))
        report = built.pipeline.run()
        records = {rec.id: rec for rec in report.requests}
        error_report = {"requests": [], "samples": 0, "max_abs_error_ns": 0, "all_within_margin": True}
        for request_id, record in records.items():
            predicted = prediction.for_request(request_id)
            actual = metric_values(record)
            metrics = prediction_metrics(predicted)
            row = {"request": request_id, "metrics": {}}
            for metric, predicted_value in metrics.items():
                if predicted_value is None or actual[metric] is None or record.state.value != "finished":
                    row["metrics"][metric] = {"applicable": False}
                    continue
                error = predicted_value - actual[metric]
                row["metrics"][metric] = {
                    "applicable": True, "error_ns": error,
                    "relative": (error / actual[metric]) if actual[metric] else None,
                    "within_margin": abs(error) <= predicted.margin_ns,
                }
                error_report["samples"] += 1
                error_report["max_abs_error_ns"] = max(error_report["max_abs_error_ns"], abs(error))
                error_report["all_within_margin"] = error_report["all_within_margin"] and abs(error) <= predicted.margin_ns
            error_report["requests"].append(row)
        result = {"error_report": error_report, "shadow_runs": predictor.shadow_runs,
                  "shadow_python_events": predictor.wall_clock_events}
    assertions = [
        check("samples", 6, error_report["samples"]),
        check("max_abs_error", 0, error_report["max_abs_error_ns"]),
        check("all_within_margin", True, error_report["all_within_margin"]),
        check("shadow_runs", 1, result["shadow_runs"]),
        check_true("shadow_events_positive", result["shadow_python_events"] > 0),
        check_true("relative_present",
                   all("relative" in metric for row in error_report["requests"]
                       for metric in row["metrics"].values() if metric.get("applicable"))),
    ]
    return assertions, {"case": env.record("I15", result)}


def case_i16(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    path = write_scenario(env, "cli-predict", requests, tp=1, gate_mode="fifo")
    out = env.results / "cli" / "predict"
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "inference_sim", "run",
        "--scenario", str(path), "--run-dir", str(out),
        "--build-dir", str(env.build_dir), "--stage", "I", "--predict",
        "--gate-window-ns", str(GATE_WINDOW_NS), "--gate-concurrency", "1",
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, cwd=str(SIM_DIR),
        env={"PYTHONPATH": str(SIM_DIR / "src"), "PATH": "/usr/bin:/bin"},
    )
    predictions_path = out / "predictions.json"
    errors_path = out / "results" / "prediction_errors.json"
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8")) if predictions_path.is_file() else {}
    errors = json.loads(errors_path.read_text(encoding="utf-8")) if errors_path.is_file() else {}
    result = {
        "command": command, "returncode": completed.returncode,
        "stdout": completed.stdout[-1000:], "stderr": completed.stderr[-1000:],
        "summary": summary, "errors": errors,
    }
    assertions = [
        check("exit_code", 0, completed.returncode),
        check("complete", True, summary.get("complete")),
        check("predicted_tokens", [36000, 51646, 66646],
              predictions.get("prediction", {}).get("requests", [{}])[0].get("token_ns")),
        check("error_samples", 3, errors.get("samples")),
        check("error_max_abs", 0, errors.get("max_abs_error_ns")),
        check("error_within_margin", True, errors.get("all_within_margin")),
        check("agreement_exact", True, errors.get("agreement", {}).get("exact")),
        check_true("gate_audit_present", "gate" in summary),
    ]
    return assertions, {"case": env.record("I16", result)}


def case_i17(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    outcomes: list[dict] = []
    with assembly(env, "invalid", requests, tp=1) as built:
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        predictor = built.predictor(env)
        plan = plan_of(requests[0])

        try:
            predictor.predict(replay=[plan], candidates=[plan], snapshot=snapshot)
            outcomes.append({"case": "duplicate", "codes": []})
        except SimulationError as exc:
            outcomes.append({"case": "duplicate", "codes": codes(exc)})

        wrong = RequestPlan(id="rX", arrival_ns=0, prompt_tokens=8, max_output_tokens=3,
                            prefill_instance="other", decode_instance="d0")
        try:
            predictor.predict(replay=[], candidates=[wrong], snapshot=snapshot)
            outcomes.append({"case": "foreign_instance", "codes": []})
        except SimulationError as exc:
            outcomes.append({"case": "foreign_instance", "codes": codes(exc)})

        tampered = dict(snapshot)
        tampered["engine_stats"] = dict(snapshot["engine_stats"])
        tampered["engine_stats"]["submitted"] += 7
        try:
            predictor.predict(replay=[], candidates=[plan], snapshot=tampered)
            outcomes.append({"case": "snapshot_mismatch", "codes": []})
        except SimulationError as exc:
            outcomes.append({"case": "snapshot_mismatch", "codes": codes(exc)})

    from inference_sim.config import InstanceConfig
    parallel = dataclasses.replace(built.prefill_instance.parallel, pp=2)
    piped = dataclasses.replace(built.prefill_instance, parallel=parallel)
    try:
        LatencyPredictor(layout=built.layout, model=built.model, profile=PROFILE,
                         prefill=piped, decode=built.decode_instance, build_dir=env.build_dir)
        outcomes.append({"case": "pp2_rejected", "codes": []})
    except SimulationError as exc:
        outcomes.append({"case": "pp2_rejected", "codes": codes(exc)})

    by_case = {item["case"]: item["codes"] for item in outcomes}
    result = {"outcomes": outcomes}
    assertions = [
        check("duplicate", ["PRED_INVALID_CANDIDATE"], by_case["duplicate"]),
        check("foreign_instance", ["PRED_INVALID_CANDIDATE"], by_case["foreign_instance"]),
        check("snapshot_mismatch", ["PRED_SNAPSHOT_MISMATCH"], by_case["snapshot_mismatch"]),
        check("pp2_rejected", ["PRED_INVALID_CANDIDATE"], by_case["pp2_rejected"]),
    ]
    return assertions, {"case": env.record("I17", result)}


def case_i18(env: Env):
    requests = [{"id": "r0", "arrival": 0, "prompt_tokens": 8, "max_output_tokens": 3}]
    with assembly(env, "determinism", requests, tp=1) as built:
        built.pipeline.submit(spec_of(requests[0]))
        built.clock.run_until_ns(20000)
        snapshot = build_snapshot(built.clock, built.pipeline, built.observer, built.gate)
        predictor = built.predictor(env)
        first = predictor.predict(replay=[plan_of(requests[0])], candidates=[], snapshot=snapshot)
        second = predictor.predict(replay=[plan_of(requests[0])], candidates=[], snapshot=snapshot)
        report = built.pipeline.run()
        record = report.requests[0]
        result = {
            "first": first.to_document(), "second": second.to_document(),
            "shadow_runs": predictor.shadow_runs,
            "actual": record.to_document(),
        }
    assertions = [
        check("documents_equal", first.to_document(), second.to_document()),
        check("shadow_runs", 2, predictor.shadow_runs),
        check("agreement_exact", True, first.agreement["exact"] and second.agreement["exact"]),
        check("tokens", record.token_ns, list(first.for_request("r0").token_ns)),
        check("final_state", "finished", record.state.value),
    ]
    return assertions, {"case": env.record("I18", result)}


CASE_FUNCS = {
    "I01": case_i01, "I02": case_i02, "I03": case_i03, "I04": case_i04,
    "I05": case_i05, "I06": case_i06, "I07": case_i07, "I08": case_i08,
    "I09": case_i09, "I10": case_i10, "I11": case_i11, "I12": case_i12,
    "I13": case_i13, "I14": case_i14, "I15": case_i15, "I16": case_i16,
    "I17": case_i17, "I18": case_i18,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--sim-dir", default=None, help="debug only: override the simulation root")
    args = parser.parse_args()
    global SIM_DIR, REPO_DIR
    if args.sim_dir:
        SIM_DIR = Path(args.sim_dir).resolve()
        REPO_DIR = SIM_DIR.parent
        sys.path.insert(0, str(SIM_DIR / "src"))

    run_dir = Path(args.run_dir).resolve()
    build_dir = Path(args.build_dir).resolve()
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    started_at = now_shanghai()
    wall_start = time.perf_counter()
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{isoformat(now_shanghai())}] {message}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"stage I validation start; run_dir={run_dir}")
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "expectations.json", {
        "bandwidth_gbps": BANDWIDTH_GBPS,
        "bandwidth_milli_bytes_per_ns": RATE_MILLI,
        "latency_ns": LATENCY_NS,
        "kv_block_bytes_prompt8": BLOCK_BYTES_PROMPT8,
        "kv_block_bytes_prompt32": BLOCK_BYTES_PROMPT32,
        "kv_transfer_ns": KV_TRANSFER_NS,
        "profile": PROFILE.to_document(),
        "gate_profile": FAST_PROFILE.to_document(),
        "gate_policy": GATE_POLICY.to_document(),
        "hand_checked": {
            "tokens_ns": [36000, 51646, 66646],
            "ttft_ns": 36000, "handoff_ns": 15646, "max_itl_ns": 15000,
        },
        "error_thresholds": {
            "fh_i_abs_ns": 0,
            "note": "the shadow replays the identical code path and arithmetic; "
                    "any deviation is a failure, not a tolerance",
        },
    })

    checklist = Checklist(CASES)
    for case in CASES:
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = CASE_FUNCS[case.case_id](env)
        except Exception:
            text = traceback.format_exc()
            log(f"case {case.case_id} raised:\n{text}")
            checklist.record(case.case_id, CaseStatus.FAILED,
                             reason=f"unexpected exception: {text.splitlines()[-1]}",
                             observed={"traceback": text})
            continue
        passed = bool(assertions) and all(item.passed for item in assertions)
        checklist.record(case.case_id, CaseStatus.PASSED if passed else CaseStatus.FAILED,
                         assertions=assertions, observed=observed)
        failed = [item.name for item in assertions if not item.passed]
        log(f"case {case.case_id} {'passed' if passed else 'failed'}; assertions={len(assertions)}; failed={failed}")

    checklist.write_case_documents(env.results / "case_results.json")
    case_summary = checklist.summary()
    wall_clock = time.perf_counter() - wall_start

    def passed(case_id: str) -> bool:
        return any(result.case_id == case_id and result.status is CaseStatus.PASSED
                   for result in checklist.results)

    source_paths = sorted(
        str(path.relative_to(REPO_DIR))
        for path in (SIM_DIR / "src" / "inference_sim").rglob("*.py")
        if "__pycache__" not in path.parts
    )
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "I", "bridge_abi_version": 1},
        notes=[
            "stage I adds the prediction package: a pure-Python shadow engine plus a replaying predictor",
            "contracts.py gains PRED_* error codes; config.py admits stage I with prediction capability",
            "the CLI gains --predict which records predictions and the post-run error report",
        ],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    command = CommandRecord(
        argv=[sys.executable, str(Path(__file__).resolve()),
              "--run-dir", str(run_dir), "--build-dir", str(build_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note="self-reported exit code; the independent verifier re-reads results/ from disk",
    )
    inputs = {
        "simulation/profiles/compute/linear-synthetic.json":
            hash_file(SIM_DIR / "profiles/compute/linear-synthetic.json"),
    }
    for path in sorted((env.inputs / "scenarios").glob("*/scenario.json")):
        inputs[path.resolve().relative_to(REPO_DIR).as_posix()] = hash_file(path)
    meta = build_meta(
        run_id=f"stage-i-{run_dir.name}",
        stage="I",
        purpose="Stage I acceptance: request F/H/I prediction on an isolated shadow engine",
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
        },
    )
    write_json(run_dir / "meta.json", meta)

    invariants = [
        {"name": "replay_agreement", "ok": passed("I05") and passed("I06"),
         "note": "the shadow replays the accepted past and its engine state matches the snapshot exactly"},
        {"name": "prediction_read_only", "ok": passed("I07") and passed("I09") and passed("I10"),
         "note": "prediction never changes clock, engine, ledger, gate or request state"},
        {"name": "no_future_fields", "ok": passed("I08"),
         "note": "the snapshot whitelist excludes future arrivals, actual outputs and unfinished completions"},
        {"name": "exact_fh_i", "ok": all(passed(case) for case in ("I01", "I02", "I03", "I04", "I05", "I06", "I14")),
         "note": "predicted F/H/I equal the actual values in every covered scenario (0 ns error)"},
        {"name": "applicability", "ok": passed("I11"),
         "note": "N/A metrics are reported as not applicable, never as zero"},
        {"name": "slo_classification", "ok": passed("I12"),
         "note": "predicted SLO pass/fail equals the actual classification"},
        {"name": "margin_coverage", "ok": passed("I13") and passed("I15"),
         "note": "the declared conservative margin covers the observed error"},
        {"name": "diagnostics", "ok": passed("I17"),
         "note": "invalid plans and snapshot mismatches raise PRED_* errors"},
        {"name": "determinism", "ok": passed("I18"),
         "note": "repeated prediction over one snapshot returns an identical document"},
        {"name": "slo_gate", "applicable": False, "ok": False, "note": "SLO-ordered KV gating is stage J"},
        {"name": "window_binding", "applicable": False, "ok": False, "note": "windowed joint binding is stage K"},
    ]
    summary = build_summary(
        status=case_summary["status"],
        stage="I",
        purpose="Stage I acceptance: request F/H/I prediction on an isolated shadow engine",
        checklist=case_summary,
        run={
            "simulated_time_ns": 40000,
            "simulated_time_note": "deepest decision instant exercised by the stage I cases",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "prediction_cases": 16,
            "cli_cases": 1,
        },
        conclusion=(
            "A pure-Python shadow engine replays the accepted past of a fixed-binding run and extends it "
            "with candidate requests; the replay agrees with the live engine exactly, never mutates it, "
            "and the predicted F/H/I equal the actual values in every covered scenario, including "
            "collective contention, same-round candidates, in-flight transfers and FIFO gating."
        ),
        limitations=[
            "Prediction supports fixed binding, pp=1, TP-only execution and ready/fifo gating only; SLO-ordered gating is stage J and windowed binding stage K.",
            "Cancellations and timeouts are not predicted: a prediction assumes the request completes.",
            "The shadow is bit-faithful for the single-hop directed links this project supports; heterogeneous multi-flow in-flight aggregation is approximated by replay instead of seeding and is not exercised.",
            "Profiles and traffic are synthetic; prediction accuracy here proves causality, not hardware performance.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "expectations": "inputs/expectations.json",
            "case_results": "results/case_results.json",
            "raw_cases": "results/i/",
            "cli": "results/cli/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage I validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
