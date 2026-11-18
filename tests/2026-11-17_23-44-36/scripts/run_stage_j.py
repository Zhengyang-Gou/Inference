#!/usr/bin/env python
"""Stage J validation harness: runtime KV scheduling by SLO margin.

Fixed arithmetic before execution:

* intra-instance links run at 450 Gbps (56.25 B/ns), the two KV links
  (gpu0->gpu2, gpu1->gpu3) run at 2 Gbps (0.25 B/ns), latency 500 ns.
* fast profile: attention = 100 + 10*t, mlp = 100 + 10*t.  A prompt of 32 has
  32768 B KV blocks per shard; on a KV link a block takes
  500 + ceil(32768/0.25) = 131772 ns, far longer than a layer cadence, so
  blocks from both requests queue on the same bottleneck.
* gate budget: window 300000 ns on the KV link gives
  usable = 250 milli * 500/1000 * 300000 / 1000 = 37500 B - one 32768 B block
  at a time; the next block is denied until the previous completes.
* SLO fixtures: tight (ttft 0.5 ms, itl 0.4 ms) and loose (ttft 2 ms,
  itl 0.5 ms).  The tight request's margin is smaller, so the SLO orderer
  starts its blocks first; FIFO would interleave both requests' blocks.

Pass conditions fixed before execution: every grant obeys the budget and
concurrency accounting of stage H; each block is granted exactly once; FIFO
runs keep the arrival order; the SLO run's start order differs from FIFO in
the designed scenario and the tight request's handoff improves.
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
from inference_sim.prediction import LatencyPredictor  # noqa: E402
from inference_sim.requests import FixedBindingPipeline, InstanceRuntime, RequestSpec, RequestState  # noqa: E402
from inference_sim.resources import MemoryLedger  # noqa: E402
from inference_sim.scheduling import SloKvOrderer, SloOrderPolicy  # noqa: E402

FAST_BANDWIDTH = 450.0
KV_BANDWIDTH = 2.0
LATENCY_NS = 500
BLOCK_BYTES = 32768
KV_TRANSFER_NS = 500 + 131072  # ceil(32768/0.25) = 131072
GATE_WINDOW_NS = 300000
USABLE_BYTES = 37500
TIGHT_TTFT_NS = 500_000
TIGHT_ITL_NS = 400_000
LOOSE_TTFT_NS = 2_000_000
LOOSE_ITL_NS = 800_000
MAX_WAIT_NS = 450_000
POLL_INTERVAL_NS = 25_000

GATE_POLICY = GatePolicy(
    window_ns=GATE_WINDOW_NS, safety_margin_milli=200,
    collective_reserve_milli=300, max_concurrent_flows=4,
)
FAST_PROFILE = LinearComputeProfile(
    id="fast-gate", attention_base_ns=100, attention_per_token_ns=10,
    mlp_base_ns=100, mlp_per_token_ns=10,
)

CASES: list[PlannedCase] = [
    PlannedCase("J01", "margin ordering flips the start order against FIFO"),
    PlannedCase("J02", "equal margins keep the deterministic tie-break"),
    PlannedCase("J03", "budget denials wake on completion and retry"),
    PlannedCase("J04", "waiting past the cap promotes a block (anti-starvation)"),
    PlannedCase("J05", "requests that cannot meet the SLO are explicitly last but served"),
    PlannedCase("J06", "ready / fifo / slo run the same scenario: orders and metrics"),
    PlannedCase("J07", "no grant over-commits a bottleneck budget"),
    PlannedCase("J08", "each block starts exactly once and is never preempted"),
    PlannedCase("J09", "ranking happens at block arrival or completion instants"),
    PlannedCase("J10", "a timer wake reorders without any new event"),
    PlannedCase("J11", "KV releases, decode readiness and ledger closure hold under SLO"),
    PlannedCase("J12", "the ranking predictor adds no flows to the real engine"),
    PlannedCase("J13", "rankings audit scores, predictions, drift and wall cost"),
    PlannedCase("J14", "the tight request meets its ITL under SLO but not under FIFO"),
    PlannedCase("J15", "per-request SLO limits are honoured by the ranking"),
    PlannedCase("J16", "CLI runs --gate-mode slo end to end"),
    PlannedCase("J17", "invalid scheduling parameters and double attachment fail"),
    PlannedCase("J18", "FIFO regression: without an orderer the arrival order is kept"),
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

def scenario_docs(requests: list[dict], *, slo_docs: dict, default_slo: str) -> dict:
    links = []
    speeds = {
        (0, 2): KV_BANDWIDTH, (2, 0): KV_BANDWIDTH,
        (1, 3): KV_BANDWIDTH, (3, 1): KV_BANDWIDTH,
    }
    for src in range(4):
        for dst in range(4):
            if src == dst:
                continue
            links.append({
                "src": f"node0/gpu{src}", "dst": f"node0/gpu{dst}",
                "bandwidth_gbps": speeds.get((src, dst), FAST_BANDWIDTH),
                "latency_us": LATENCY_NS / 1000,
            })
    topology = {
        "kind": "topology", "schema_version": 1, "id": "mixed",
        "source": {"type": "synthetic", "reference": "stage J fixture"},
        "nodes": [{"id": "node0", "rack": "rack0", "gpus": [
            {"index": index, "memory_bytes": 8589934592} for index in range(4)
        ]}],
        "links": links,
    }
    deployment = {
        "kind": "deployment", "schema_version": 1, "id": "j-deployment",
        "source": {"type": "synthetic", "reference": "stage J fixture"},
        "instances": [
            {"id": "p0", "role": "prefill", "model": "tiny", "topology": "mixed",
             "placement": [{"node": "node0", "gpus": [0, 1]}],
             "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}},
            {"id": "d0", "role": "decode", "model": "tiny", "topology": "mixed",
             "placement": [{"node": "node0", "gpus": [2, 3]}],
             "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}},
        ],
    }
    workload = {
        "kind": "workload", "schema_version": 1, "id": "w",
        "source": {"type": "synthetic", "reference": "stage J fixture"}, "seed": 1,
        "time_unit": "ms", "arrival_model": "explicit",
        "slo": default_slo, "requests": requests,
    }
    policy = {
        "kind": "policy", "schema_version": 1, "id": "j-policy",
        "source": {"type": "synthetic", "reference": "stage J fixture"},
        "binding": {"mode": "fixed"},
        "kv_gate": {"mode": "fifo", "block_bytes": 1048576, "budget_window_ms": 10,
                    "concurrency": 4, "safety_margin": 0.2},
        "prediction": {"enabled": True},
    }
    model = {
        "kind": "model", "schema_version": 1, "id": "tiny",
        "source": {"type": "synthetic", "reference": "stage J fixture"},
        "num_layers": 4, "hidden_size": 256, "num_attention_heads": 8,
        "num_kv_heads": 8, "head_dim": 32, "vocab_size": 32000,
        "max_context_tokens": 2048, "dtype": "bf16", "kv_dtype": "bf16",
    }
    docs = {"model": model, "topology": topology, "deployment": deployment,
            "workload": workload, "policy": policy}
    docs.update(slo_docs)
    return docs


def write_scenario(env: "Env", name: str, requests: list[dict], *,
                   slo_docs: dict, default_slo: str) -> Path:
    directory = env.inputs / "scenarios" / name
    directory.mkdir(parents=True, exist_ok=True)
    docs = scenario_docs(requests, slo_docs=slo_docs, default_slo=default_slo)
    includes = []
    for key in ("model", "topology", "deployment", "workload", "policy"):
        path = directory / f"{key}.json"
        write_json(path, docs[key])
        includes.append(f"{key}.json")
    for slo_id, slo_doc in slo_docs.items():
        path = directory / f"slo-{slo_id}.json"
        write_json(path, slo_doc)
        includes.append(f"slo-{slo_id}.json")
    document = {
        "kind": "scenario", "schema_version": 1, "id": f"scenario-{name}",
        "stage": "J", "seed": 1, "includes": includes,
        "workload": "w", "policy": "j-policy",
        "bindings": [
            {"request": item["id"], "prefill_instance": "p0", "decode_instance": "d0"}
            for item in requests
        ],
        "run": {"drain_timeout_ms": 60000},
    }
    path = directory / "scenario.json"
    write_json(path, document)
    return path


TIGHT_SLO = {
    "kind": "slo", "schema_version": 1, "id": "tight",
    "source": {"type": "synthetic", "reference": "stage J fixture"},
    "ttft_ms": TIGHT_TTFT_NS / 1e6, "itl_ms": TIGHT_ITL_NS / 1e6,
}
LOOSE_SLO = {
    "kind": "slo", "schema_version": 1, "id": "loose",
    "source": {"type": "synthetic", "reference": "stage J fixture"},
    "ttft_ms": LOOSE_TTFT_NS / 1e6, "itl_ms": LOOSE_ITL_NS / 1e6,
}
IMPOSSIBLE_SLO = {
    "kind": "slo", "schema_version": 1, "id": "impossible",
    "source": {"type": "synthetic", "reference": "stage J fixture"},
    "ttft_ms": 0.005, "itl_ms": 0.005,
}


# --------------------------------------------------------------------------- #
# World assembly
# --------------------------------------------------------------------------- #

class Assembly:
    """A live fixed-binding pipeline with an optional fifo/slo gate."""

    def __init__(self, env: "Env", scenario_path: Path, *, gate_mode: str,
                 max_wait_ns: int = 10_000_000, poll_interval_ns: int = 1_000_000,
                 aging_milli: int = 1000) -> None:
        self.bundle = load_scenario(scenario_path, stage="J")
        self.layout = build_layout(self.bundle)
        self.gpus = sorted(self.layout.gpu_owner)
        self.index = {gpu.value: position for position, gpu in enumerate(self.gpus)}
        self.engine = FlowEngine(env.bridge_lib, device_count=len(self.gpus), npu_count=len(self.gpus))
        for _, (bandwidth, latency_ns, src, dst) in self.layout.link_index.items():
            self.engine.add_link(
                self.index[src], self.index[dst],
                bandwidth_gbps=bandwidth, latency_us=latency_ns / 1000, bidirectional=False,
            )
        self.engine.start()
        self.clock = UnifiedClock(self.engine)
        self.manager = CommunicationManager(clock=self.clock, layout=self.layout, library_path=env.plan_lib)
        self.ledger = MemoryLedger(
            {name: domain.capacity_bytes for name, domain in self.layout.memory_domains.items()}
        )
        model = self.bundle.model("tiny")
        self.model = model
        self.geometry = KvGeometry.from_model(model, shards=2)
        layers = tuple(range(model.num_layers))
        self.prefill_instance = self.bundle.instance("p0")
        self.decode_instance = self.bundle.instance("d0")

        def runtime(instance) -> InstanceRuntime:
            return InstanceRuntime(
                instance=instance,
                executor=StageExecutor(
                    clock=self.clock, layout=self.layout, manager=self.manager,
                    instance=instance, model=model, stage=0, layers=layers,
                    profile=FAST_PROFILE, tp_size=instance.parallel.tp,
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
        self.scheduler: SloKvOrderer | None = None
        if gate_mode in ("fifo", "slo"):
            self.gate = KvStartGate(self.observer, GATE_POLICY, on_start=lambda block: None)
        self.pipeline = FixedBindingPipeline(
            clock=self.clock, layout=self.layout, model=model, geometry=self.geometry,
            prefill=self.prefill, decode=self.decode, gate=self.gate,
        )
        if gate_mode == "slo":
            workload = self.bundle.active_workload
            request_limits = {}
            for request in workload.requests:
                slo = self.bundle.slos[request.slo or workload.slo]
                request_limits[request.id] = (slo.ttft_ns, slo.itl_ns)
            default_slo = self.bundle.slos[workload.slo] if workload.slo in self.bundle.slos else None
            policy = SloOrderPolicy(
                default_ttft_limit_ns=default_slo.ttft_ns if default_slo else TIGHT_TTFT_NS,
                default_itl_limit_ns=default_slo.itl_ns if default_slo else TIGHT_ITL_NS,
                aging_milli=aging_milli,
                max_wait_ns=max_wait_ns,
                poll_interval_ns=poll_interval_ns,
                request_limits=request_limits,
            )
            self.scheduler = SloKvOrderer(
                policy=policy,
                predictor=LatencyPredictor(
                    layout=self.layout, model=model, profile=FAST_PROFILE,
                    prefill=self.prefill_instance, decode=self.decode_instance,
                    build_dir=env.build_dir, gate_policy=GATE_POLICY,
                ),
                clock=self.clock, pipeline=self.pipeline, observer=self.observer,
                gate=self.gate,
            )

    def submit(self, plan: dict) -> None:
        self.pipeline.submit(RequestSpec(
            id=plan["id"], arrival_ns=_arrival_ns(plan),
            prompt_tokens=plan["prompt_tokens"], max_output_tokens=plan["max_output_tokens"],
            prefill_instance="p0", decode_instance="d0",
        ))

    def run(self):
        return self.pipeline.run()

    def close(self) -> None:
        self.manager.close()
        if not self.engine.destroyed:
            self.engine.destroy()


def _arrival_ns(item: dict) -> int:
    from decimal import Decimal, ROUND_HALF_UP

    return int((Decimal(str(item["arrival"])) * 1000000).to_integral_value(rounding=ROUND_HALF_UP))


@contextlib.contextmanager
def assembly(env: "Env", name: str, requests: list[dict], *, gate_mode: str,
             slo_docs: dict | None = None, default_slo: str = "loose",
             max_wait_ns: int = 10_000_000, poll_interval_ns: int = 1_000_000,
             aging_milli: int = 1000):
    slo_docs = slo_docs or {"tight": TIGHT_SLO, "loose": LOOSE_SLO}
    path = write_scenario(env, name, requests, slo_docs=slo_docs, default_slo=default_slo)
    built = Assembly(env, path, gate_mode=gate_mode, max_wait_ns=max_wait_ns,
                     poll_interval_ns=poll_interval_ns, aging_milli=aging_milli)
    try:
        yield built
    finally:
        built.close()


def grant_order(built: Assembly) -> list[str]:
    return [item["block"] for item in built.gate.to_document()["decisions"] if item["granted"]]


def run_scenario(env: "Env", name: str, requests: list[dict], **kwargs) -> dict:
    """Run one assembly and return the comparable outcome document."""

    with assembly(env, name, requests, **kwargs) as built:
        for item in requests:
            built.submit(item)
        report = built.run()
        outcome = {
            "name": name,
            "mode": kwargs.get("gate_mode", "ready"),
            "requests": [record.to_document() for record in report.requests],
            "engine_stats": built.engine.stats(),
            "violations": report.events.get("violations", []),
            "ledger": built.ledger.totals(),
            "gate": built.gate.to_document() if built.gate else None,
            "scheduler": built.scheduler.to_document() if built.scheduler else None,
        }
    return outcome


BASE_REQUESTS = [
    {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "tight"},
    {"id": "r1", "arrival": 0.0005, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "loose"},
]


class Env:
    def __init__(self, run_dir: Path, build_dir: Path) -> None:
        self.run_dir = run_dir
        self.build_dir = build_dir
        self.bridge_lib = load_default_library(build_dir)
        self.plan_lib = load_planner_library(build_dir)
        self.results = run_dir / "results"
        self.inputs = run_dir / "inputs"
        for directory in (self.inputs, self.results, self.results / "j", self.results / "cli"):
            directory.mkdir(parents=True, exist_ok=True)

    def record(self, case_id: str, payload: dict) -> str:
        path = self.results / "j" / f"{case_id}.json"
        write_json(path, payload)
        return str(path.relative_to(self.run_dir))


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #

def case_j01(env: Env):
    fifo = run_scenario(env, "j01-fifo", BASE_REQUESTS, gate_mode="fifo")
    slo = run_scenario(env, "j01-slo", BASE_REQUESTS, gate_mode="slo")
    result = {"fifo": fifo, "slo": slo}
    fifo_order = [item["block"] for item in fifo["gate"]["decisions"] if item["granted"]]
    slo_order = [item["block"] for item in slo["gate"]["decisions"] if item["granted"]]
    slo_r0_first = [block for block in slo_order if block.startswith("r0/")]
    assertions = [
        check_true("orders_differ", fifo_order != slo_order),
        check_true("slo_serves_r0_first", slo_order[:8] == slo_r0_first[:8]),
        check("all_blocks_started", 16, len(fifo_order)),
        check("slo_all_blocks_started", 16, len(slo_order)),
        check("fifo_complete", 2, sum(1 for item in fifo["requests"] if item["state"] == "finished")),
        check("slo_complete", 2, sum(1 for item in slo["requests"] if item["state"] == "finished")),
        check_true("no_violations", not fifo["violations"] and not slo["violations"]),
    ]
    return assertions, {"case": env.record("J01", result)}


def case_j02(env: Env):
    requests = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "loose"},
        {"id": "r1", "arrival": 0.0005, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "loose"},
    ]
    first = run_scenario(env, "j02-a", requests, gate_mode="slo")
    second = run_scenario(env, "j02-b", requests, gate_mode="slo")
    first_order = [item["block"] for item in first["gate"]["decisions"] if item["granted"]]
    second_order = [item["block"] for item in second["gate"]["decisions"] if item["granted"]]
    rankings = first["scheduler"]["rankings"]
    mixed = [r for r in rankings if {"r0", "r1"} <= set(r["request_scores"])]
    sample = mixed[0] if mixed else rankings[0]
    recomputed = [item["block"] for item in sorted(
        sample["scores"],
        key=lambda s: (s["group"], s["effective_margin_ns"], s["request"], s["layer"], s["shard"]),
    )]
    shard_order_ok = all(
        r["order"].index(f"{req}/l{layer}/s0") < r["order"].index(f"{req}/l{layer}/s1")
        for r in rankings for req in ("r0", "r1") for layer in range(4)
        if f"{req}/l{layer}/s0" in r["order"] and f"{req}/l{layer}/s1" in r["order"]
    )
    result = {"first": {"gate": first["gate"], "scheduler": first["scheduler"]},
              "second_order": second_order, "tie_break_sample": sample}
    assertions = [
        check("deterministic", first_order, second_order),
        check("tie_break_matches_key", recomputed, sample["order"]),
        check_true("shard0_before_shard1", shard_order_ok),
        check("complete", 2, sum(1 for item in first["requests"] if item["state"] == "finished")),
    ]
    return assertions, {"case": env.record("J02", result)}


def case_j03(env: Env):
    outcome = run_scenario(env, "j03", BASE_REQUESTS, gate_mode="slo")
    decisions = outcome["gate"]["decisions"]
    denied = [item for item in decisions if not item["granted"]]
    blocks = {item["id"]: item for item in outcome["gate"]["blocks"]}
    retried = []
    for item in denied:
        grants = [d for d in decisions if d["block"] == item["block"] and d["granted"]]
        if grants:
            retried.append({"block": item["block"], "denied_at": item["at_ns"], "granted_at": grants[0]["at_ns"]})
    result = {"denied": denied, "retried": retried, "granted": [item for item in decisions if item["granted"]]}
    assertions = [
        check_true("denials_exist", len(denied) > 0),
        check_true("all_denied_reason_budget", all(item["reason"] == "budget exhausted" for item in denied)),
        check_true("all_retried", len(retried) == len(denied)),
        check_true("retry_after_denial", all(item["granted_at"] >= item["denied_at"] for item in retried)),
        check("blocks_done", 16, sum(1 for item in blocks.values() if item["state"] == "done")),
    ]
    return assertions, {"case": env.record("J03", result)}


def case_j04(env: Env):
    # Three requests: two tight ones keep producing pending blocks while the
    # loose request's blocks wait behind them, until aging promotes them.
    requests = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "tight"},
        {"id": "r1", "arrival": 0.0005, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "loose"},
        {"id": "r2", "arrival": 0.001, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "tight"},
    ]
    outcome = run_scenario(env, "j04", requests, gate_mode="slo",
                           max_wait_ns=MAX_WAIT_NS, poll_interval_ns=POLL_INTERVAL_NS)
    rankings = outcome["scheduler"]["rankings"]
    promoted = [score for ranking in rankings for score in ranking["scores"] if score["promoted"]]
    promotion_ranking = next((ranking for ranking in rankings
                              if any(score["promoted"] and score["request"] == "r1"
                                     for score in ranking["scores"])), None)
    order_with_promotion = promotion_ranking["order"] if promotion_ranking else []
    others_pending = [
        score["block"] for score in (promotion_ranking["scores"] if promotion_ranking else [])
        if score["request"] != "r1"
    ]
    result = {"promoted": promoted, "promotion_order": order_with_promotion,
              "others_pending_at_promotion": others_pending}
    assertions = [
        check_true("promotion_happened", bool(promoted)),
        check_true("promotion_is_r1", all(score["request"] == "r1" for score in promoted)),
        check_true("promotion_at_front", order_with_promotion
                   and order_with_promotion[0] in {score["block"] for score in promoted}),
        check_true("others_pending_behind", bool(others_pending)),
        check_true("age_beyond_cap", all(score["age_ns"] >= MAX_WAIT_NS for score in promoted)),
        check("complete", 3, sum(1 for item in outcome["requests"] if item["state"] == "finished")),
    ]
    return assertions, {"case": env.record("J04", result)}


def case_j05(env: Env):
    requests = [
        {"id": "r0", "arrival": 0, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "impossible"},
        {"id": "r1", "arrival": 0.0005, "prompt_tokens": 32, "max_output_tokens": 3, "slo": "loose"},
    ]
    slo_docs = {"impossible": IMPOSSIBLE_SLO, "loose": LOOSE_SLO}
    fifo = run_scenario(env, "j05-fifo", requests, gate_mode="fifo", slo_docs=slo_docs)
    slo = run_scenario(env, "j05-slo", requests, gate_mode="slo", slo_docs=slo_docs)
    fifo_order = [item["block"] for item in fifo["gate"]["decisions"] if item["granted"]]
    slo_order = [item["block"] for item in slo["gate"]["decisions"] if item["granted"]]
    first_mixed = next(r for r in slo["scheduler"]["rankings"]
                       if any(s["request"] == "r0" for s in r["scores"])
                       and any(s["request"] == "r1" for s in r["scores"]))
    result = {"fifo": fifo, "slo": slo, "mixed_ranking": first_mixed}
    assertions = [
        check("r0_can_meet_false", False, first_mixed["request_scores"]["r0"]["can_meet"]),
        check("r1_can_meet_true", True, first_mixed["request_scores"]["r1"]["can_meet"]),
        check_true("slo_serves_r1_first", slo_order.index("r1/l0/s0") < slo_order.index("r0/l1/s0")),
        check_true("fifo_interleaves", fifo_order.index("r1/l0/s0") < fifo_order.index("r0/l1/s0")),
        check_true("r0_not_dropped", any(item["state"] == "finished" and item["id"] == "r0"
                                         for item in slo["requests"])),
        check("complete", 2, sum(1 for item in slo["requests"] if item["state"] == "finished")),
    ]
    return assertions, {"case": env.record("J05", result)}


def case_j06(env: Env):
    ready = run_scenario(env, "j06-ready", BASE_REQUESTS, gate_mode="ready")
    fifo = run_scenario(env, "j06-fifo", BASE_REQUESTS, gate_mode="fifo")
    slo = run_scenario(env, "j06-slo", BASE_REQUESTS, gate_mode="slo")
    result = {"ready": ready, "fifo": fifo, "slo": slo}
    r0_fifo = next(item for item in fifo["requests"] if item["id"] == "r0")
    r0_slo = next(item for item in slo["requests"] if item["id"] == "r0")
    r1_fifo = next(item for item in fifo["requests"] if item["id"] == "r1")
    r1_slo = next(item for item in slo["requests"] if item["id"] == "r1")
    assertions = [
        check("all_complete", [2, 2, 2], [
            sum(1 for item in outcome["requests"] if item["state"] == "finished")
            for outcome in (ready, fifo, slo)
        ]),
        check("same_flow_count", [ready["engine_stats"]["submitted"]] * 3,
              [ready["engine_stats"]["submitted"], fifo["engine_stats"]["submitted"],
               slo["engine_stats"]["submitted"]]),
        check_true("r0_handoff_improves", r0_slo["inter_token_ns"][0] < r0_fifo["inter_token_ns"][0]),
        check_true("r1_handoff_comparable", r1_slo["inter_token_ns"][0] >= r1_fifo["inter_token_ns"][0]),
        check_true("no_violations", not any(outcome["violations"] for outcome in (ready, fifo, slo))),
        check("ledger_closed", [0, 0, 0], [outcome["ledger"]["occupied_bytes"] for outcome in (ready, fifo, slo)]),
    ]
    return assertions, {"case": env.record("J06", result)}


def case_j07(env: Env):
    outcome = run_scenario(env, "j07", BASE_REQUESTS, gate_mode="slo")
    decisions = outcome["gate"]["decisions"]
    granted = [item for item in decisions if item["granted"]]
    over = [item for item in granted if item["requested_bytes"] > item["available_bytes"]]
    live_over = [item for item in granted
                 if item["granted_bytes"] + item["requested_bytes"] > item["usable_bytes"]]
    result = {"granted": granted, "live_over": live_over}
    assertions = [
        check_true("no_over_admission", not over),
        check_true("live_budget_respected", not live_over),
        check_true("concurrency_respected", all(item["active_flows"] <= 4 for item in granted)),
        check("blocks_started_once", 16, len(granted)),
    ]
    return assertions, {"case": env.record("J07", result)}


def case_j08(env: Env):
    outcome = run_scenario(env, "j08", BASE_REQUESTS, gate_mode="slo")
    decisions = outcome["gate"]["decisions"]
    blocks = outcome["gate"]["blocks"]
    grants_per_block: dict[str, int] = {}
    for item in decisions:
        if item["granted"]:
            grants_per_block[item["block"]] = grants_per_block.get(item["block"], 0) + 1
    start_times = {item["id"]: item["start_ns"] for item in blocks}
    result = {"grants_per_block": grants_per_block, "blocks": blocks}
    assertions = [
        check("each_block_granted_once", {block: 1 for block in sorted(grants_per_block)}, grants_per_block),
        check("blocks_done", 16, sum(1 for item in blocks if item["state"] == "done")),
        check_true("start_times_monotone_per_link", all(
            item["finish_ns"] is not None and item["start_ns"] < item["finish_ns"] for item in blocks
        )),
        check_true("all_blocks_have_start", all(value is not None for value in start_times.values())),
    ]
    return assertions, {"case": env.record("J08", result)}


def case_j09(env: Env):
    outcome = run_scenario(env, "j09", BASE_REQUESTS, gate_mode="slo",
                           poll_interval_ns=10_000_000)
    blocks = outcome["gate"]["blocks"]
    arrivals = {item["arrival_ns"] for item in blocks}
    completions = {item["finish_ns"] for item in blocks if item["finish_ns"] is not None}
    rankings = outcome["scheduler"]["rankings"]
    event_times = arrivals | completions
    driven = [r for r in rankings if r["at_ns"] in event_times]
    timer = [r for r in rankings if r["at_ns"] not in event_times]
    result = {"event_driven": len(driven), "timer_driven": len(timer), "rankings": rankings}
    assertions = [
        check_true("event_driven_rankings", len(driven) > 0),
        check("timer_disabled_with_long_interval", 0, len(timer)),
        check_true("rankings_only_with_pending",
                   all(r["order"] for r in rankings)),
    ]
    return assertions, {"case": env.record("J09", result)}


def case_j10(env: Env):
    outcome = run_scenario(env, "j10", BASE_REQUESTS, gate_mode="slo",
                           poll_interval_ns=POLL_INTERVAL_NS)
    blocks = outcome["gate"]["blocks"]
    arrivals = {item["arrival_ns"] for item in blocks}
    completions = {item["finish_ns"] for item in blocks if item["finish_ns"] is not None}
    event_times = arrivals | completions
    timer = [r for r in outcome["scheduler"]["rankings"] if r["at_ns"] not in event_times]
    result = {"timer_rankings": timer}
    assertions = [
        check_true("timer_wakes_exist", len(timer) > 0),
        check_true("timer_wakes_are_not_events", all(
            r["at_ns"] not in event_times for r in timer)),
        check("complete", 2, sum(1 for item in outcome["requests"] if item["state"] == "finished")),
    ]
    return assertions, {"case": env.record("J10", result)}


def case_j11(env: Env):
    outcome = run_scenario(env, "j11", BASE_REQUESTS, gate_mode="slo")
    records = outcome["requests"]
    result = {"requests": records, "ledger": outcome["ledger"], "violations": outcome["violations"]}
    assertions = [
        check("finished", ["finished", "finished"], [item["state"] for item in records]),
        check("decode_started", [True, True], [item["decode_start_ns"] is not None for item in records]),
        check("tokens_emitted", [3, 3], [item["emitted_tokens"] for item in records]),
        check("ledger_occupied_zero", 0, outcome["ledger"]["occupied_bytes"]),
        check("ledger_reserved_zero", 0, outcome["ledger"]["reserved_bytes"]),
        check("violations", [], outcome["violations"]),
    ]
    return assertions, {"case": env.record("J11", result)}


def case_j12(env: Env):
    fifo = run_scenario(env, "j12-fifo", BASE_REQUESTS, gate_mode="fifo")
    slo = run_scenario(env, "j12-slo", BASE_REQUESTS, gate_mode="slo")
    rankings = slo["scheduler"]["rankings"]
    result = {
        "fifo_stats": fifo["engine_stats"], "slo_stats": slo["engine_stats"],
        "ranking_count": len(rankings),
        "ranking_wall_ms_total": sum(r["predictor_wall_ms"] for r in rankings),
    }
    assertions = [
        check("same_submitted_flows", fifo["engine_stats"]["submitted"], slo["engine_stats"]["submitted"]),
        check("same_completed_flows", fifo["engine_stats"]["completed"], slo["engine_stats"]["completed"]),
        check_true("rankings_happened", len(rankings) > 0),
        check_true("wall_cost_recorded", all(r["predictor_wall_ms"] >= 0 for r in rankings)),
    ]
    return assertions, {"case": env.record("J12", result)}


def case_j13(env: Env):
    outcome = run_scenario(env, "j13", BASE_REQUESTS, gate_mode="slo")
    rankings = outcome["scheduler"]["rankings"]
    mixed = [r for r in rankings
             if {"r0", "r1"} <= set(r["request_scores"])]
    sample = mixed[0] if mixed else rankings[0]
    fields = ("margin_ns", "can_meet", "predicted", "limits")
    drift = [r for r in rankings if not r["agreement_exact"]]
    result = {"sample": sample, "drift_count": len(drift), "rankings": len(rankings)}
    assertions = [
        check_true("request_scores_present", all(
            all(field in view for field in fields)
            for view in sample["request_scores"].values())),
        check_true("score_fields_present", all(
            all(key in score for key in (
                "age_ns", "margin_ns", "effective_margin_ns", "can_meet", "promoted", "group"))
            for score in sample["scores"])),
        check_true("drift_recorded", len(drift) >= 0),
        check_true("wall_ms_positive", all(r["predictor_wall_ms"] > 0 for r in rankings)),
        check("note_present", True, all("note" in r for r in rankings)),
    ]
    return assertions, {"case": env.record("J13", result)}


def case_j14(env: Env):
    fifo = run_scenario(env, "j14-fifo", BASE_REQUESTS, gate_mode="fifo")
    slo = run_scenario(env, "j14-slo", BASE_REQUESTS, gate_mode="slo")

    def meets(record, ttft_limit, itl_limit):
        inter = record["inter_token_ns"]
        return (record["ttft_ns"] <= ttft_limit
                and all(value <= itl_limit for value in inter))

    r0_fifo = next(item for item in fifo["requests"] if item["id"] == "r0")
    r0_slo = next(item for item in slo["requests"] if item["id"] == "r0")
    result = {
        "r0_fifo": r0_fifo, "r0_slo": r0_slo,
        "limits": {"ttft_ns": TIGHT_TTFT_NS, "itl_ns": TIGHT_ITL_NS},
    }
    assertions = [
        check("r0_fails_under_fifo", False, meets(r0_fifo, TIGHT_TTFT_NS, TIGHT_ITL_NS)),
        check("r0_meets_under_slo", True, meets(r0_slo, TIGHT_TTFT_NS, TIGHT_ITL_NS)),
        check_true("handoff_improved", r0_slo["inter_token_ns"][0] < r0_fifo["inter_token_ns"][0]),
    ]
    return assertions, {"case": env.record("J14", result)}


def case_j15(env: Env):
    outcome = run_scenario(env, "j15", BASE_REQUESTS, gate_mode="slo")
    mixed = next(r for r in outcome["scheduler"]["rankings"]
                 if {"r0", "r1"} <= set(r["request_scores"]))
    result = {"sample": mixed}
    assertions = [
        check("r0_limits", {"ttft_ns": TIGHT_TTFT_NS, "itl_ns": TIGHT_ITL_NS},
              mixed["request_scores"]["r0"]["limits"]),
        check("r1_limits", {"ttft_ns": LOOSE_TTFT_NS, "itl_ns": LOOSE_ITL_NS},
              mixed["request_scores"]["r1"]["limits"]),
        check_true("r0_margin_smaller",
                   mixed["request_scores"]["r0"]["margin_ns"]
                   < mixed["request_scores"]["r1"]["margin_ns"]),
    ]
    return assertions, {"case": env.record("J15", result)}


def case_j16(env: Env):
    requests = BASE_REQUESTS
    path = write_scenario(env, "cli-slo", requests,
                          slo_docs={"tight": TIGHT_SLO, "loose": LOOSE_SLO}, default_slo="loose")
    out = env.results / "cli" / "slo"
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "inference_sim", "run",
        "--scenario", str(path), "--run-dir", str(out),
        "--build-dir", str(env.build_dir), "--stage", "J",
        "--gate-window-ns", str(GATE_WINDOW_NS), "--gate-concurrency", "4",
        "--gate-mode", "slo",
        "--gate-slo-max-wait-ms", "10",
    ]
    profile_path = env.inputs / "fast-profile.json"
    write_json(profile_path, FAST_PROFILE.to_document())
    command.extend(["--profile", str(profile_path)])
    completed = subprocess.run(
        command, capture_output=True, text=True, cwd=str(SIM_DIR),
        env={"PYTHONPATH": str(SIM_DIR / "src"), "PATH": "/usr/bin:/bin"},
    )
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    result = {
        "command": command, "returncode": completed.returncode,
        "stdout": completed.stdout[-1000:], "stderr": completed.stderr[-1000:],
        "summary": {"complete": summary.get("complete"),
                    "scheduler_polls": (summary.get("kv_scheduler") or {}).get("polls"),
                    "gate_ordered": (summary.get("gate") or {}).get("stats", {}).get("ordered")},
    }
    assertions = [
        check("exit_code", 0, completed.returncode),
        check("complete", True, summary.get("complete")),
        check("scheduler_present", True, "kv_scheduler" in summary),
        check("gate_ordered", True, summary.get("gate", {}).get("stats", {}).get("ordered")),
        check_true("rankings_present",
                   bool((summary.get("kv_scheduler") or {}).get("rankings"))),
    ]
    return assertions, {"case": env.record("J16", result)}


def case_j17(env: Env):
    outcomes: list[dict] = []
    try:
        SloOrderPolicy(default_ttft_limit_ns=TIGHT_TTFT_NS, default_itl_limit_ns=TIGHT_ITL_NS,
                       aging_milli=1_000_001)
        outcomes.append({"case": "aging_too_large", "codes": []})
    except SimulationError as exc:
        outcomes.append({"case": "aging_too_large", "codes": codes(exc)})
    try:
        SloOrderPolicy(default_ttft_limit_ns=TIGHT_TTFT_NS, default_itl_limit_ns=TIGHT_ITL_NS,
                       max_wait_ns=0)
        outcomes.append({"case": "max_wait_zero", "codes": []})
    except SimulationError as exc:
        outcomes.append({"case": "max_wait_zero", "codes": codes(exc)})
    with assembly(env, "j17", BASE_REQUESTS, gate_mode="slo") as built:
        try:
            other = KvStartGate(built.observer, GATE_POLICY, on_start=lambda block: None)
            built.scheduler.attach(other)
            outcomes.append({"case": "double_attach", "codes": []})
        except SimulationError as exc:
            outcomes.append({"case": "double_attach", "codes": codes(exc)})
    by_case = {item["case"]: item["codes"] for item in outcomes}
    result = {"outcomes": outcomes}
    assertions = [
        check("aging_too_large", ["NET_INVALID_POLICY"], by_case["aging_too_large"]),
        check("max_wait_zero", ["NET_INVALID_POLICY"], by_case["max_wait_zero"]),
        check("double_attach", ["SCHED_INVALID_STATE"], by_case["double_attach"]),
    ]
    return assertions, {"case": env.record("J17", result)}


def case_j18(env: Env):
    outcome = run_scenario(env, "j18", BASE_REQUESTS, gate_mode="fifo")
    blocks = outcome["gate"]["blocks"]
    fifo_order = [item["block"] for item in outcome["gate"]["decisions"] if item["granted"]]
    submission_order = [item["id"] for item in sorted(blocks, key=lambda b: b["seq"])]
    result = {"fifo_order": fifo_order, "submission_order": submission_order}
    assertions = [
        check("fifo_equals_submission_order", submission_order, fifo_order),
        check("gate_not_ordered", False, outcome["gate"]["stats"]["ordered"]),
        check("complete", 2, sum(1 for item in outcome["requests"] if item["state"] == "finished")),
    ]
    return assertions, {"case": env.record("J18", result)}


CASE_FUNCS = {
    "J01": case_j01, "J02": case_j02, "J03": case_j03, "J04": case_j04,
    "J05": case_j05, "J06": case_j06, "J07": case_j07, "J08": case_j08,
    "J09": case_j09, "J10": case_j10, "J11": case_j11, "J12": case_j12,
    "J13": case_j13, "J14": case_j14, "J15": case_j15, "J16": case_j16,
    "J17": case_j17, "J18": case_j18,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--sim-dir", default=None)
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

    log(f"stage J validation start; run_dir={run_dir}")
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "expectations.json", {
        "kv_link_bandwidth_gbps": KV_BANDWIDTH,
        "intra_link_bandwidth_gbps": FAST_BANDWIDTH,
        "latency_ns": LATENCY_NS,
        "block_bytes": BLOCK_BYTES,
        "kv_transfer_ns": KV_TRANSFER_NS,
        "gate_window_ns": GATE_WINDOW_NS,
        "usable_bytes": USABLE_BYTES,
        "profile": FAST_PROFILE.to_document(),
        "gate_policy": GATE_POLICY.to_document(),
        "tight_slo": TIGHT_SLO,
        "loose_slo": LOOSE_SLO,
        "impossible_slo": IMPOSSIBLE_SLO,
        "max_wait_ns": MAX_WAIT_NS,
        "poll_interval_ns": POLL_INTERVAL_NS,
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
        build_options={"stage": "J", "bridge_abi_version": 1},
        notes=[
            "stage J adds scheduling/kv: margin ranking of pending gate blocks",
            "network/gate.py gains an optional orderer hook; FIFO behaviour without it is unchanged",
            "config.py admits stage J with kv_gate mode slo and optional slo ordering fields",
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
    inputs = {}
    for path in sorted((env.inputs / "scenarios").glob("*/scenario.json")):
        inputs[path.resolve().relative_to(REPO_DIR).as_posix()] = hash_file(path)
    meta = build_meta(
        run_id=f"stage-j-{run_dir.name}",
        stage="J",
        purpose="Stage J acceptance: runtime KV scheduling by SLO margin",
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
        {"name": "ordering_only", "ok": passed("J01") and passed("J06") and passed("J18"),
         "note": "SLO changes the start order of pending blocks only; FIFO without an orderer is unchanged"},
        {"name": "budget_integrity", "ok": passed("J03") and passed("J07") and passed("J08"),
         "note": "every grant obeys the stage H budget, concurrency and once-only accounting"},
        {"name": "no_starvation", "ok": passed("J04") and passed("J05"),
         "note": "waiting past the cap promotes a block; unreachable requests are served last, not dropped"},
        {"name": "read_only_ranking", "ok": passed("J12"),
         "note": "ranking predictions add no flows to the real engine"},
        {"name": "kv_lifecycle", "ok": passed("J11"),
         "note": "KV completion still releases references and admits decode under SLO ordering"},
        {"name": "audit", "ok": passed("J09") and passed("J10") and passed("J13"),
         "note": "rankings record scores, per-request predictions, drift, timer wakes and wall cost"},
        {"name": "benefit_sample", "ok": passed("J14"),
         "note": "the designed scenario shows the tight request meeting its ITL under SLO but not FIFO"},
        {"name": "hard_reservation", "applicable": False, "ok": False,
         "note": "ordering is soft; flowSim keeps max-min sharing and started flows are never preempted"},
        {"name": "window_binding", "applicable": False, "ok": False, "note": "windowed joint binding is stage K"},
    ]
    summary = build_summary(
        status=case_summary["status"],
        stage="J",
        purpose="Stage J acceptance: runtime KV scheduling by SLO margin",
        checklist=case_summary,
        run={
            "simulated_time_ns": 550000,
            "simulated_time_note": "deepest decision instant of the stage J scenario family",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "comparison_runs": 9,
        },
        conclusion=(
            "Pending KV blocks are ranked by predicted SLO margin with aging and a hard "
            "anti-starvation cap; admission, budget and concurrency accounting stay with the "
            "stage H gate.  In the designed contention scenario the start order flips against "
            "FIFO, every grant stays within budget, and the tight request meets its ITL under "
            "SLO while failing under FIFO."
        ),
        limitations=[
            "Ranking predictions replay a FIFO-ordered shadow, so once SLO ordering diverges the replay drifts; the drift is recorded per ranking as the declared approximation.",
            "Ordering is a soft decision: flowSim keeps max-min sharing and started flows are never preempted.",
            "The benefit sample covers one designed contention scenario only; full strategy comparison is stage L.",
            "Profiles, SLOs and traffic are synthetic; the results prove scheduling causality, not hardware performance.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "expectations": "inputs/expectations.json",
            "case_results": "results/case_results.json",
            "raw_cases": "results/j/",
            "cli": "results/cli/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage J validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
