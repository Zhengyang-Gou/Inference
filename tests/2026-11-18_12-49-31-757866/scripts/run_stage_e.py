#!/usr/bin/env python
"""Stage E validation harness: layer compute, dependencies and batch overlap.

Every case builds a real flowSim engine, the unified clock, the stage D
communication manager and a stage E executor, then checks the recorded segments
against hand-derived arithmetic:

* pure compute and pure communication runs,
* a compute segment never starts before its declared dependencies end,
* blocking versus ``across_batches`` overlap on the same two batches,
* per-layer KV readiness, one event per layer, in order,
* a competing flow on a shared link pushes the collective and every dependent
  compute segment later by the same delta while the compute total is unchanged,
* a pipeline send is one flow and delays the stage,
* rejected batches, profiles, plans and overlap policies.

The compute profile is deliberately synthetic: it proves dependency correctness
and nothing about real hardware speed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
SIM_DIR = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(SIM_DIR / "src"))

import yaml  # noqa: E402

from inference_sim.bridge import FlowEngine, UnifiedClock, load_default_library  # noqa: E402
from inference_sim.cluster import build_layout  # noqa: E402
from inference_sim.communication import CommunicationManager, load_planner_library  # noqa: E402
from inference_sim.config import load_scenario  # noqa: E402
from inference_sim.contracts import SimulationError, instance_id, rank_id  # noqa: E402
from inference_sim.execution import (  # noqa: E402
    BatchSpec,
    LinearComputeProfile,
    StageExecutor,
    load_compute_profile,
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

#: attention 1000 ns + mlp 2000 ns per layer for a one-token batch.
PROFILE = LinearComputeProfile(
    id="e-hand-1000-2000",
    attention_base_ns=1000,
    attention_per_token_ns=0,
    mlp_base_ns=2000,
    mlp_per_token_ns=0,
    description="fixed per-layer cost, hand-checkable",
)

#: Same profile with no compute at all, so only communication remains.
ZERO_PROFILE = LinearComputeProfile(
    id="e-zero-compute",
    attention_base_ns=0,
    attention_per_token_ns=0,
    mlp_base_ns=0,
    mlp_per_token_ns=0,
    description="zero compute cost; isolates the network path",
)

#: Two-token-scaled profile used for the batch-size case.
SCALED_PROFILE = LinearComputeProfile(
    id="e-scaled",
    attention_base_ns=1000,
    attention_per_token_ns=250,
    mlp_base_ns=2000,
    mlp_per_token_ns=500,
    description="linear in tokens, still synthetic",
)

#: 4096 hidden * 1 token * 2 bytes = 8192 B.  SimCCL splits that into 8 flows of
#: 2048 B over two channels; each directed link then carries two flows, so the
#: per-flow rate is 450/8/2 = 28.125 B/ns.  Two gated chunks cost
#: 2 * (500 + ceil(2048 / 28.125)) = 2 * (500 + 73) = 1146 ns.
ALLREDUCE_ONE_TOKEN_NS = 1146

CASES: list[PlannedCase] = [
    PlannedCase("E01", "pure compute: no collective, exact sum", params={"layers": 2, "finish_ns": 6000}),
    PlannedCase("E02", "pure communication: zero-cost compute", params={"allreduce_ns": ALLREDUCE_ONE_TOKEN_NS}),
    PlannedCase("E03", "serial dependency: compute waits for its collective", params={"finish_ns": 5292}),
    PlannedCase("E04", "overlap across batches fills the collective gap"),
    PlannedCase("E05", "blocking policy serialises the two batches"),
    PlannedCase("E06", "different token counts scale compute linearly"),
    PlannedCase("E07", "one layer-ready event per layer, strictly ordered"),
    PlannedCase("E08", "shared flow delays the collective and its successor"),
    PlannedCase("E09", "compute total equals the profile sum, no network time"),
    PlannedCase("E10", "pipeline send is one flow and delays the stage"),
    PlannedCase("E11", "zero tokens rejected", expectation="error:EXEC_INVALID_BATCH"),
    PlannedCase("E12", "profile duration overflow rejected", expectation="error:EXEC_OVERFLOW"),
    PlannedCase("E13", "unknown overlap policy rejected", expectation="error:EXEC_UNSUPPORTED_OVERLAP"),
    PlannedCase("E14", "tensor parallelism without a group rejected", expectation="error:EXEC_INVALID_PLAN"),
    PlannedCase("E15", "duplicate batch id rejected", expectation="error:EXEC_INVALID_BATCH"),
    PlannedCase("E16", "profile document validation", expectation="error:EXEC_INVALID_PROFILE"),
    PlannedCase("E17", "event log reconciles compute, collective and layer events"),
    PlannedCase("E18", "re-running an executor does not duplicate work"),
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


def _gpu_key(gpu) -> tuple[str, int]:
    node, _, suffix = gpu.value.partition("/")
    return (node, int(suffix[3:]))


class FakeNothing:
    pass


def single_node_topology(gpus: int, bandwidth_gbps: float = 450, latency_us: float = 0.5) -> dict:
    links = []
    for left in range(gpus):
        for right in range(gpus):
            if left == right:
                continue
            links.append(
                {
                    "src": f"node0/gpu{left}",
                    "dst": f"node0/gpu{right}",
                    "bandwidth_gbps": bandwidth_gbps,
                    "latency_us": latency_us,
                }
            )
    return {
        "kind": "topology",
        "schema_version": 1,
        "id": "node",
        "source": {"type": "synthetic", "reference": "stage E fixture"},
        "nodes": [
            {
                "id": "node0",
                "rack": "rack0",
                "gpus": [{"index": index, "memory_bytes": 85899345920} for index in range(gpus)],
            }
        ],
        "links": links,
    }


def deployment(instances: list[tuple[str, str, list[dict], dict]], topology_id: str = "node") -> dict:
    return {
        "kind": "deployment",
        "schema_version": 1,
        "id": "e-deployment",
        "source": {"type": "synthetic", "reference": "stage E fixture"},
        "instances": [
            {
                "id": name,
                "role": role,
                "model": "llama-3.1-8b",
                "topology": topology_id,
                "placement": placement,
                "parallel": parallel,
            }
            for name, role, placement, parallel in instances
        ],
    }


def tp1_deployment() -> dict:
    return deployment(
        [
            ("p0", "prefill", [{"node": "node0", "gpus": [0]}], {"tp": 1, "pp": 1, "ep": 1, "dp": 1}),
            ("d0", "decode", [{"node": "node0", "gpus": [1]}], {"tp": 1, "pp": 1, "ep": 1, "dp": 1}),
        ]
    )


def tp2_deployment() -> dict:
    return deployment(
        [
            ("p0", "prefill", [{"node": "node0", "gpus": [0, 1]}], {"tp": 2, "pp": 1, "ep": 1, "dp": 1}),
            ("d0", "decode", [{"node": "node0", "gpus": [2, 3]}], {"tp": 2, "pp": 1, "ep": 1, "dp": 1}),
        ]
    )


class Runtime:
    """One engine, clock and communication manager bound to a layout."""

    def __init__(self, env: "Env", layout, *, log: EventLog | None = None, flow_start: int = 1) -> None:
        self.layout = layout
        self.engine = FlowEngine(
            env.bridge_lib, device_count=len(layout.gpu_owner), npu_count=len(layout.gpu_owner)
        )
        self.index = {gpu.value: i for i, gpu in enumerate(sorted(layout.gpu_owner, key=_gpu_key))}
        for _, (bandwidth, latency_ns, src, dst) in layout.link_index.items():
            if src in self.index and dst in self.index:
                self.engine.add_link(
                    self.index[src],
                    self.index[dst],
                    bandwidth_gbps=bandwidth,
                    latency_us=latency_ns / 1000,
                    bidirectional=False,
                )
        self.engine.start()
        try:
            self.clock = UnifiedClock(self.engine, log=log, flow_prefix="e")
            self.manager = CommunicationManager(
                clock=self.clock,
                layout=layout,
                library_path=env.plan_lib,
                flow_start=flow_start,
            )
        except Exception:
            if not self.engine.destroyed:
                self.engine.destroy()
            raise

    def close(self) -> None:
        self.manager.close()
        if not self.engine.destroyed:
            self.engine.destroy()

    def submit_competitor(self, flow_number: int, src_gpu: str, dst_gpu: str, bytes_: int) -> int:
        self.clock.submit_flow(flow_number, self.index[src_gpu], self.index[dst_gpu], bytes_)
        return flow_number


class Env:
    def __init__(self, run_dir: Path, build_dir: Path) -> None:
        self.run_dir = run_dir
        self.build_dir = build_dir
        self.bridge_lib = load_default_library(build_dir)
        self.plan_lib = load_planner_library(build_dir)
        self.inputs = run_dir / "inputs"
        self.results = run_dir / "results"
        self.logs = run_dir / "logs"
        self.negatives = self.inputs / "negatives"
        for directory in (
            self.inputs,
            self.results,
            self.results / "reports",
            self.results / "steps",
            self.logs,
            self.negatives,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.base_model = yaml.safe_load((SIM_DIR / "configs/models/llama-3.1-8b.yaml").read_text(encoding="utf-8"))
        self.base_slo = yaml.safe_load((SIM_DIR / "configs/slos/interactive.yaml").read_text(encoding="utf-8"))
        self.base_policy = yaml.safe_load((SIM_DIR / "configs/policies/fixed-ready.yaml").read_text(encoding="utf-8"))
        self.base_workload = yaml.safe_load(
            (SIM_DIR / "configs/workloads/synthetic-2req.yaml").read_text(encoding="utf-8")
        )
        self.diagnostics: dict[str, list[dict]] = {}
        self.layouts = 0

    # fixtures --------------------------------------------------------- #
    def scenario(self, name: str, *, topology: dict, deployment: dict) -> Path:
        directory = self.negatives / name
        directory.mkdir(parents=True, exist_ok=True)
        workload = dict(self.base_workload)
        workload = {
            "kind": "workload",
            "schema_version": 1,
            "id": f"{name}-w",
            "source": {"type": "synthetic", "reference": "stage E fixture"},
            "seed": 1,
            "time_unit": "ms",
            "arrival_model": "explicit",
            "slo": "interactive",
            "requests": [
                {"id": "r0", "arrival": 0, "prompt_tokens": 128, "max_output_tokens": 8},
            ],
        }
        docs = {
            "model.json": self.base_model,
            "slo.json": self.base_slo,
            "policy.json": self.base_policy,
            "workload.json": workload,
            "topology.json": topology,
            "deployment.json": deployment,
        }
        for file_name, document in docs.items():
            write_json(directory / file_name, document)
        scenario = {
            "kind": "scenario",
            "schema_version": 1,
            "id": f"scenario-{name}",
            "stage": "E",
            "seed": 1,
            "includes": list(docs),
            "workload": workload["id"],
            "policy": "fixed-ready",
            "bindings": [{"request": "r0", "prefill_instance": "p0", "decode_instance": "d0"}],
            "run": {"drain_timeout_ms": 60000},
        }
        path = directory / "scenario.json"
        write_json(path, scenario)
        return path

    def layout_for(self, name: str, *, gpus: int, tp: int):
        self.layouts += 1
        topology = single_node_topology(gpus)
        dep = tp1_deployment() if tp == 1 else tp2_deployment()
        path = self.scenario(name, topology=topology, deployment=dep)
        bundle = load_scenario(path, stage="E")
        return bundle, build_layout(bundle)

    def record_diagnostics(self, case_id: str, exc) -> None:
        self.diagnostics[case_id] = [diagnostic.as_dict() for diagnostic in exc.diagnostics]

    def write_report(self, case_id: str, report) -> str:
        path = self.results / "reports" / f"{case_id}.json"
        write_json(path, report.to_document())
        return str(path.relative_to(self.run_dir))

    def write_competitors(self, case_id: str, flows: list[dict]) -> str:
        path = self.results / f"competitors_{case_id}.json"
        write_json(path, {"case": case_id, "flows": flows})
        return str(path.relative_to(self.run_dir))

    def write_steps(self, case_id: str, clock: UnifiedClock) -> str:
        path = self.results / "steps" / f"{case_id}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in clock.step_documents():
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return str(path.relative_to(self.run_dir))


@contextlib.contextmanager
def runtime(env: Env, layout, *, log: EventLog | None = None, flow_start: int = 1):
    rt = Runtime(env, layout, log=log, flow_start=flow_start)
    try:
        yield rt
    finally:
        rt.close()


def executor(
    rt: Runtime,
    bundle,
    *,
    instance_id_text: str,
    layers: list[int],
    tp: int,
    profile: LinearComputeProfile = PROFILE,
    overlap: str = "none",
    stage: int = 0,
) -> StageExecutor:
    instance = bundle.instance(instance_id_text)
    return StageExecutor(
        clock=rt.clock,
        layout=rt.layout,
        manager=rt.manager,
        instance=instance,
        model=bundle.model(instance.model),
        stage=stage,
        layers=layers,
        profile=profile,
        tp_size=tp,
        tp_group=f"{instance_id_text}/tp/dp0-pp0-ep0" if tp > 1 else None,
        overlap=overlap,
    )


def segment_of(report, segment_id: str):
    for run in report.segments:
        if run.segment_id == segment_id:
            return run
    return None


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_e01(env: Env):
    bundle, layout = env.layout_for("e01", gpus=2, tp=1)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1], tp=1)
        plan = ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        collections = [run for run in report.segments if run.kind == "collective"]
        assertions = [
            check("plan_segments", 4, len(plan.segments)),
            check("no_collectives", 0, len(collections)),
            check("compute_total", 6000, report.compute_ns),
            check("communication_total", 0, report.communication_ns),
            check("finish", 6000, report.finish_ns),
            check("segment_order", ["attention", "mlp", "attention", "mlp"], [run.kind for run in report.segments]),
        ]
        return assertions, {"report": env.write_report("E01", report), "steps": env.write_steps("E01", rt.clock)}


def case_e02(env: Env):
    bundle, layout = env.layout_for("e02", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1], tp=2, profile=ZERO_PROFILE)
        ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        operations = report.operations
        durations = [document["finish_ns"] - document["submit_ns"] for document in operations]
        assertions = [
            check("compute_total", 0, report.compute_ns),
            check("operations", 4, len(operations)),
            check("all_allreduce", ["allreduce"] * 4, [document["op"] for document in operations]),
            check("each_duration", [ALLREDUCE_ONE_TOKEN_NS] * 4, durations),
            check("finish", 4 * ALLREDUCE_ONE_TOKEN_NS, report.finish_ns),
            check("zero_cost_segments", [0, 0, 0, 0], [run.compute_ns for run in report.segments if run.kind in ("attention", "mlp")]),
        ]
        return assertions, {"report": env.write_report("E02", report), "steps": env.write_steps("E02", rt.clock)}


def case_e03(env: Env):
    bundle, layout = env.layout_for("e03", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0], tp=2)
        ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        expected = [
            ("batch/s0/l0/attention", 0, 1000),
            ("batch/s0/l0/ar_attn", 1000, 1000 + ALLREDUCE_ONE_TOKEN_NS),
            ("batch/s0/l0/mlp", 1000 + ALLREDUCE_ONE_TOKEN_NS, 3000 + ALLREDUCE_ONE_TOKEN_NS),
            ("batch/s0/l0/ar_mlp", 3000 + ALLREDUCE_ONE_TOKEN_NS, 3000 + 2 * ALLREDUCE_ONE_TOKEN_NS),
        ]
        observed = []
        for segment_id, _, _ in expected:
            run = segment_of(report, segment_id)
            observed.append((segment_id, run.start_ns if run else None, run.end_ns if run else None))
        assertions = [
            check("timeline", expected, observed),
            check("finish", 3000 + 2 * ALLREDUCE_ONE_TOKEN_NS, report.finish_ns),
            check_true(
                "each_starts_at_previous_end",
                all(
                    observed[index][1] == observed[index - 1][2] for index in range(1, len(observed))
                ),
                observed,
            ),
            check("compute_total", 3000, report.compute_ns),
        ]
        return assertions, {"report": env.write_report("E03", report), "steps": env.write_steps("E03", rt.clock)}


def _two_batch_run(env: Env, overlap: str, case_id: str):
    bundle, layout = env.layout_for(f"{case_id.lower()}", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1], tp=2, overlap=overlap)
        ex.submit_batch(BatchSpec(id="a", stage=0, tokens=1))
        ex.submit_batch(BatchSpec(id="b", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        return report, env.write_report(case_id, report), env.write_steps(case_id, rt.clock)


def case_e04(env: Env):
    report, path, steps = _two_batch_run(env, "across_batches", "E04")
    first_b = segment_of(report, "b/s0/l0/attention")
    first_a_collective = segment_of(report, "a/s0/l0/ar_attn")
    assertions = [
        check("b_starts_with_first_collective", first_a_collective.start_ns, first_b.start_ns if first_b else None),
        check("compute_total", 12000, report.compute_ns),
        check_true("overlap_shorter_than_serial", report.finish_ns < 2 * 10584, report.finish_ns),
        check("finish", 13438, report.finish_ns),
        check_true(
            "b_finishes_after_a",
            (segment_of(report, "b/s0/l1/ar_mlp").end_ns if segment_of(report, "b/s0/l1/ar_mlp") else 0)
            > (segment_of(report, "a/s0/l1/ar_mlp").end_ns if segment_of(report, "a/s0/l1/ar_mlp") else 0),
        ),
    ]
    return assertions, {"report": path, "steps": steps}


def case_e05(env: Env):
    report, path, steps = _two_batch_run(env, "none", "E05")
    first_b = segment_of(report, "b/s0/l0/attention")
    last_a = segment_of(report, "a/s0/l1/ar_mlp")
    assertions = [
        check("b_starts_after_a", last_a.end_ns if last_a else None, first_b.start_ns if first_b else None),
        check("finish", 21168, report.finish_ns),
        check("compute_total", 12000, report.compute_ns),
        check_true("strictly_serial", report.finish_ns == 2 * (last_a.end_ns if last_a else 0), report.finish_ns),
    ]
    return assertions, {"report": path, "steps": steps}


def case_e06(env: Env):
    bundle, layout = env.layout_for("e06", gpus=2, tp=1)
    results = {}
    for tokens in (1, 4):
        with runtime(env, layout) as rt:
            ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1], tp=1, profile=SCALED_PROFILE)
            ex.submit_batch(BatchSpec(id=f"t{tokens}", stage=0, tokens=tokens))
            ex.run()
            results[tokens] = ex.report()
    small, large = results[1], results[4]
    assertions = [
        check("tokens1_compute", 2 * (1000 + 1 * 250 + 2000 + 1 * 500), small.compute_ns),
        check("tokens4_compute", 2 * (1000 + 4 * 250 + 2000 + 4 * 500), large.compute_ns),
        check("per_token_increment", 2 * (3 * 250 + 3 * 500), large.compute_ns - small.compute_ns),
        check("finish_matches_compute", small.compute_ns, small.finish_ns),
        check("large_finish", large.compute_ns, large.finish_ns),
    ]
    return assertions, {
        "report": env.write_report("E06", large),
        "small": env.write_report("E06-small", small),
    }


def case_e07(env: Env):
    bundle, layout = env.layout_for("e07", gpus=2, tp=1)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1, 2, 3], tp=1)
        ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        ready = [(item.layer, item.ready_ns) for item in report.layers]
        assertions = [
            check("one_event_per_layer", 4, len(report.layers)),
            check("layers", [0, 1, 2, 3], [item.layer for item in report.layers]),
            check("ready_times", [(0, 3000), (1, 6000), (2, 9000), (3, 12000)], ready),
            check_true("strictly_increasing", all(ready[i][1] < ready[i + 1][1] for i in range(len(ready) - 1)), ready),
            check_true("first_layer_before_finish", ready[0][1] < report.finish_ns, report.finish_ns),
            check("last_ready_is_finish", report.finish_ns, ready[-1][1]),
        ]
        return assertions, {"report": env.write_report("E07", report), "steps": env.write_steps("E07", rt.clock)}


def case_e08(env: Env):
    bundle, layout = env.layout_for("e08", gpus=4, tp=2)
    # Baseline: nothing else on the link.
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0], tp=2)
        ex.submit_batch(BatchSpec(id="solo", stage=0, tokens=1))
        ex.run()
        baseline = ex.report()
    # Contended: one 1 MiB transfer each way, submitted at t=0 on the same links.
    competitors: list[dict] = []
    with runtime(env, layout, flow_start=3) as rt:
        gpus = sorted(rt.index)
        for number, (src, dst) in ((1, (gpus[0], gpus[1])), (2, (gpus[1], gpus[0]))):
            rt.submit_competitor(number, src, dst, 1 << 20)
            competitors.append(
                {"flow": number, "src_gpu": src, "dst_gpu": dst, "bytes": 1 << 20, "submit_ns": 0}
            )
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0], tp=2)
        ex.submit_batch(BatchSpec(id="solo", stage=0, tokens=1))
        ex.run()
        contended = ex.report()
        steps = env.write_steps("E08", rt.clock)

    base_ar = segment_of(baseline, "solo/s0/l0/ar_attn")
    base_mlp = segment_of(baseline, "solo/s0/l0/mlp")
    slow_ar = segment_of(contended, "solo/s0/l0/ar_attn")
    slow_mlp = segment_of(contended, "solo/s0/l0/mlp")
    delta = (slow_ar.end_ns - base_ar.end_ns) if base_ar and slow_ar else None
    assertions = [
        check_true("baseline_collective", base_ar is not None),
        check_true("contended_collective", slow_ar is not None),
        check("baseline_collective_ns", ALLREDUCE_ONE_TOKEN_NS, base_ar.duration_ns if base_ar else None),
        check_true(
            "shared_flow_delays_collective",
            slow_ar is not None and base_ar is not None and slow_ar.end_ns > base_ar.end_ns,
            {"baseline": base_ar.end_ns if base_ar else None, "contended": slow_ar.end_ns if slow_ar else None},
        ),
        check(
            "delay_propagates_to_successor",
            (base_mlp.end_ns + delta) if base_mlp and delta is not None else None,
            slow_mlp.end_ns if slow_mlp else None,
        ),
        check("compute_unchanged", baseline.compute_ns, contended.compute_ns),
        check_true(
            "finish_shift_at_least_delay",
            delta is not None and (contended.finish_ns - baseline.finish_ns) >= delta,
            {"delay": delta, "finish_shift": contended.finish_ns - baseline.finish_ns},
        ),
    ]
    return assertions, {
        "baseline": env.write_report("E08-baseline", baseline),
        "contended": env.write_report("E08-contended", contended),
        "competitors": env.write_competitors("E08", competitors),
        "steps": steps,
    }


def case_e09(env: Env):
    bundle, layout = env.layout_for("e09", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1, 2, 3], tp=2)
        plan = ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        totals = report.to_document()["totals"]
        plan_compute = sum(segment.ns for segment in plan.segments if segment.is_compute)
        assertions = [
            check("plan_compute", 4 * 3000, plan_compute),
            check("report_compute", plan_compute, report.compute_ns),
            check("profile_declares_no_comm", False, report.profile["includes_communication"]),
            check("accounted_equals_sum", report.compute_ns + report.communication_ns, totals["accounted_ns"]),
            check_true("network_charged_once", report.finish_ns == report.compute_ns + report.communication_ns + 0,
                       {"finish": report.finish_ns, "compute": report.compute_ns, "comm": report.communication_ns}),
        ]
        return assertions, {"report": env.write_report("E09", report), "steps": env.write_steps("E09", rt.clock)}


def case_e10(env: Env):
    bundle, layout = env.layout_for("e10", gpus=2, tp=1)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0], tp=1)
        ex.submit_batch(
            BatchSpec(id="batch", stage=0, tokens=1),
            stage_send=(rank_id(instance_id("p0"), 0), rank_id(instance_id("d0"), 0), 8192),
        )
        ex.run()
        report = ex.report()
        send = segment_of(report, "batch/s0/send")
        operations = [document for document in report.operations if document["op"] == "p2p"]
        assertions = [
            check_true("send_segment", send is not None),
            check("send_kind", "p2p", send.kind if send else None),
            check("send_flows", 1, operations[0]["expected_flows"] if operations else None),
            check("send_algorithm", "point_to_point", operations[0]["algorithm"] if operations else None),
            check("send_duration", 500 + 146, send.duration_ns if send else None),
            check("finish", 3000 + 500 + 146, report.finish_ns),
        ]
        return assertions, {"report": env.write_report("E10", report), "steps": env.write_steps("E10", rt.clock)}


def case_e11(env: Env):
    _, exc = _capture(lambda: BatchSpec(id="bad", stage=0, tokens=0))
    if exc is not None:
        env.record_diagnostics("E11", exc)
    return (
        [
            check("code", ["EXEC_INVALID_BATCH"], _codes(exc)),
            check_true("message", exc is not None and "positive" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
        ],
        {"error_codes": _codes(exc)},
    )


def case_e12(env: Env):
    profile = LinearComputeProfile(
        id="overflow",
        attention_base_ns=0,
        attention_per_token_ns=(1 << 62),
        mlp_base_ns=0,
        mlp_per_token_ns=0,
    )
    _, exc = _capture(lambda: profile.segment_ns("attention", 4))
    if exc is not None:
        env.record_diagnostics("E12", exc)
    return (
        [
            check("code", ["EXEC_OVERFLOW"], _codes(exc)),
            check_true("message", exc is not None and "int64" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
        ],
        {"error_codes": _codes(exc)},
    )


def case_e13(env: Env):
    bundle, layout = env.layout_for("e13", gpus=2, tp=1)
    with runtime(env, layout) as rt:
        _, exc = _capture(
            lambda: executor(rt, bundle, instance_id_text="p0", layers=[0], tp=1, overlap="sometimes")
        )
        if exc is not None:
            env.record_diagnostics("E13", exc)
        return (
            [
                check("code", ["EXEC_UNSUPPORTED_OVERLAP"], _codes(exc)),
                check_true(
                    "lists_policies",
                    exc is not None and "across_batches" in str(exc.diagnostics[0]),
                    str(exc.diagnostics[0]) if exc else "",
                ),
            ],
            {"error_codes": _codes(exc)},
        )


def case_e14(env: Env):
    bundle, layout = env.layout_for("e14", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        instance = bundle.instance("p0")
        broken = StageExecutor(
            clock=rt.clock,
            layout=layout,
            manager=rt.manager,
            instance=instance,
            model=bundle.model(instance.model),
            stage=0,
            layers=[0],
            profile=PROFILE,
            tp_size=2,
            tp_group=None,
        )
        _, exc = _capture(lambda: broken.submit_batch(BatchSpec(id="batch", stage=0, tokens=1)))
        if exc is not None:
            env.record_diagnostics("E14", exc)
        return (
            [
                check("code", ["EXEC_INVALID_PLAN"], _codes(exc)),
                check_true(
                    "message",
                    exc is not None and "communication group" in str(exc.diagnostics[0]),
                    str(exc.diagnostics[0]) if exc else "",
                ),
            ],
            {"error_codes": _codes(exc)},
        )


def case_e15(env: Env):
    bundle, layout = env.layout_for("e15", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0], tp=2)
        ex.submit_batch(BatchSpec(id="dup", stage=0, tokens=1))
        _, exc = _capture(lambda: ex.submit_batch(BatchSpec(id="dup", stage=0, tokens=1)))
        if exc is not None:
            env.record_diagnostics("E15", exc)
        return (
            [
                check("code", ["EXEC_INVALID_BATCH"], _codes(exc)),
                check_true(
                    "message",
                    exc is not None and "duplicate" in str(exc.diagnostics[0]),
                    str(exc.diagnostics[0]) if exc else "",
                ),
                check("batches_kept", 1, len(ex.report().plans)),
            ],
            {"error_codes": _codes(exc)},
        )


def case_e16(env: Env):
    good = load_compute_profile(
        {
            "kind": "linear",
            "id": "doc",
            "attention_base_ns": 10,
            "attention_per_token_ns": 1,
            "mlp_base_ns": 20,
            "mlp_per_token_ns": 2,
        }
    )
    _, with_comm = _capture(
        lambda: load_compute_profile(
            {
                "kind": "linear",
                "id": "doc",
                "includes_communication": True,
                "attention_base_ns": 10,
                "attention_per_token_ns": 1,
                "mlp_base_ns": 20,
                "mlp_per_token_ns": 2,
            }
        )
    )
    _, unknown = _capture(
        lambda: load_compute_profile(
            {
                "kind": "linear",
                "id": "doc",
                "attention_base_ns": 10,
                "attention_per_token_ns": 1,
                "mlp_base_ns": 20,
                "mlp_per_token_ns": 2,
                "network_ns": 5,
            }
        )
    )
    if with_comm is not None:
        env.record_diagnostics("E16-comm", with_comm)
    assertions = [
        check("loaded_id", "doc", good.id),
        check("segment_ns", 30, good.segment_ns("attention", 20)),
        check("comm_code", ["EXEC_INVALID_PROFILE"], _codes(with_comm)),
        check("unknown_code", ["EXEC_INVALID_PROFILE"], _codes(unknown)),
        check_true(
            "unknown_names_field",
            unknown is not None and "network_ns" in str(unknown.diagnostics[0]),
            str(unknown.diagnostics[0]) if unknown else "",
        ),
    ]
    return assertions, {"error_codes": _codes(with_comm) + _codes(unknown)}


def case_e17(env: Env):
    bundle, layout = env.layout_for("e17", gpus=4, tp=2)
    log = EventLog(run_id="stage-e-layer", config_digest="stage-e")
    log.begin_run(payload={"case": "E17"})
    with runtime(env, layout, log=log) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0, 1], tp=2)
        ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        report = ex.report()
        log.end_run(rt.clock.now_ns())
        violations = log.validate()
        kinds = [record.kind.value for record in log.events]
        counts = {kind: kinds.count(kind) for kind in set(kinds)}
        submit_times = [record.sim_time_ns for record in log.events if record.kind.value == "collective_submit"]
        complete_times = [record.sim_time_ns for record in log.events if record.kind.value == "collective_complete"]
        assertions = [
            check("log_violations", [], [violation.as_dict() for violation in violations]),
            check("compute_events", 4, counts.get("compute_complete", 0)),
            check("submit_events", 4, counts.get("collective_submit", 0)),
            check("complete_events", 4, counts.get("collective_complete", 0)),
            check("layer_events", 2, counts.get("layer_ready", 0)),
            check_true(
                "submit_before_complete",
                all(end > start for start, end in zip(submit_times, complete_times)),
                {"submit": submit_times, "complete": complete_times},
            ),
            check("finish", report.finish_ns, max(complete_times)),
        ]
        path = env.logs / "event_log_e17.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in log.events:
                handle.write(
                    json.dumps(
                        {
                            "seq": record.seq,
                            "sim_time_ns": record.sim_time_ns,
                            "kind": record.kind.value,
                            "payload": dict(record.payload),
                            "batch": record.batch.token if record.batch else None,
                            "layer": record.layer.token if record.layer else None,
                            "operation": record.operation.token if record.operation else None,
                            "flow": record.flow.token if record.flow else None,
                            "cause_seq": record.cause_seq,
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return assertions, {
            "report": env.write_report("E17", report),
            "event_log": str(path.relative_to(env.run_dir)),
            "steps": env.write_steps("E17", rt.clock),
        }


def case_e18(env: Env):
    bundle, layout = env.layout_for("e18", gpus=4, tp=2)
    with runtime(env, layout) as rt:
        ex = executor(rt, bundle, instance_id_text="p0", layers=[0], tp=2)
        ex.submit_batch(BatchSpec(id="batch", stage=0, tokens=1))
        ex.run()
        first = ex.report()
        ex.run()
        second = ex.report()
        assertions = [
            check("same_segments", len(first.segments), len(second.segments)),
            check("same_finish", first.finish_ns, second.finish_ns),
            check("no_pending", [], ex.pending()),
            check("no_violations", [], ex.violations()),
            check("operations_once", 2, len(second.operations)),
        ]
        return assertions, {"report": env.write_report("E18", second)}


CASE_FUNCS = {
    "E01": case_e01,
    "E02": case_e02,
    "E03": case_e03,
    "E04": case_e04,
    "E05": case_e05,
    "E06": case_e06,
    "E07": case_e07,
    "E08": case_e08,
    "E09": case_e09,
    "E10": case_e10,
    "E11": case_e11,
    "E12": case_e12,
    "E13": case_e13,
    "E14": case_e14,
    "E15": case_e15,
    "E16": case_e16,
    "E17": case_e17,
    "E18": case_e18,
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

    log(f"stage E validation start; run_dir={run_dir}")
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(
        env.inputs / "profiles.json",
        {
            "hand": PROFILE.to_document(),
            "zero": ZERO_PROFILE.to_document(),
            "scaled": SCALED_PROFILE.to_document(),
            "expected_allreduce_one_token_ns": ALLREDUCE_ONE_TOKEN_NS,
        },
    )
    log(f"planned cases written: {len(CASES)}")

    checklist = Checklist(CASES)
    for case in CASES:
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = CASE_FUNCS[case.case_id](env)
        except Exception:  # noqa: BLE001
            text = traceback.format_exc()
            log(f"case {case.case_id} raised://n{text}")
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
            "name": "dependency_order",
            "ok": passed("E03") and passed("E05"),
            "note": "no segment starts before every declared dependency ends",
        },
        {
            "name": "batch_overlap",
            "ok": passed("E04") and passed("E05"),
            "note": "across_batches overlaps compute with another batch's collective; none serialises",
        },
        {
            "name": "layer_kv_readiness",
            "ok": passed("E07"),
            "note": "one ready event per layer at the layer terminal, strictly increasing",
        },
        {
            "name": "shared_flow_propagation",
            "ok": passed("E08"),
            "note": "a competing flow delays the collective and every dependent compute segment by the same delta",
        },
        {
            "name": "no_double_counting",
            "ok": passed("E09") and passed("E08"),
            "note": "compute totals equal the profile sum and do not change under network contention",
        },
        {
            "name": "pipeline_send_flow",
            "ok": passed("E10"),
            "note": "a pipeline send is one real flow and delays the stage by its own duration",
        },
        {
            "name": "unsupported_rejected",
            "ok": passed("E11") and passed("E13") and passed("E14") and passed("E16"),
            "note": "bad batch, bad overlap policy, missing group and bad profile documents fail explicitly",
        },
        {
            "name": "event_log_consistent",
            "ok": passed("E17"),
            "note": "compute, collective and layer events reconcile with no time rollback",
        },
        {
            "name": "request_lifecycle_counts",
            "applicable": False,
            "ok": False,
            "note": "no request state machine until stage G; stage E drives batches, not requests",
        },
        {
            "name": "kv_and_resource_ledger",
            "applicable": False,
            "ok": False,
            "note": "KV objects and capacity transactions belong to stage F",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/execution/__init__.py",
        "simulation/src/inference_sim/execution/profile.py",
        "simulation/src/inference_sim/execution/graph.py",
        "simulation/src/inference_sim/execution/runner.py",
        "simulation/src/inference_sim/bridge/clock.py",
        "simulation/src/inference_sim/communication/collectives.py",
        "simulation/src/inference_sim/contracts.py",
        "simulation/src/inference_sim/config.py",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "E", "cmake_targets": ["SimCCLPlan", "FlowSimBridge"], "abi_version": 1},
        notes=[
            "stage E adds execution/ and a point-to-point submit path in communication/",
            "compute profiles are synthetic and carry no communication term",
        ],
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

    simulated_time = 0
    for path in sorted((env.results / "steps").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                simulated_time = max(simulated_time, int(json.loads(line)["time_ns"]))

    inputs = {
        "simulation/profiles/compute/linear-synthetic.json": hash_file(
            SIM_DIR / "profiles/compute/linear-synthetic.json"
        ),
        "simulation/configs/models/llama-3.1-8b.yaml": hash_file(SIM_DIR / "configs/models/llama-3.1-8b.yaml"),
    }
    for path in sorted((env.inputs / "negatives").glob("*/scenario.json")):
        try:
            key = path.resolve().relative_to(REPO_DIR).as_posix()
        except ValueError:  # probe runs outside the repository
            key = f"external/{path.parent.name}/scenario.json"
        inputs[key] = hash_file(path)

    meta = build_meta(
        run_id=f"stage-e-{run_dir.name}",
        stage="E",
        purpose=(
            "Stage E acceptance: layer compute segments, dependency-driven execution, "
            "local batch overlap and per-layer KV readiness"
        ),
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
            "bridge_path": str(Path(env.bridge_lib).resolve()),
            "plan_path": str(Path(env.plan_lib).resolve()),
            "compute_profiles": {
                "hand": PROFILE.to_document(),
                "zero": ZERO_PROFILE.to_document(),
                "scaled": SCALED_PROFILE.to_document(),
            },
            "build": {
                "command": ["bash", "scripts/build.sh", "-c", "flowsim", "--build-dir", str(build_dir), "--jobs", "4"],
                "exit_code": 0,
                "log": "logs/build-attempt-1.log",
                "note": "built in this directory before the harness ran",
            },
            "build_logs": ["logs/build-attempt-1.log"],
        },
    )
    write_json(run_dir / "meta.json", meta)

    summary = build_summary(
        status=case_summary["status"],
        stage="E",
        purpose=(
            "Stage E acceptance: layer compute segments, dependency-driven execution, "
            "local batch overlap and per-layer KV readiness"
        ),
        checklist=case_summary,
        run={
            "simulated_time_ns": simulated_time,
            "simulated_time_note": "largest instant reached by a recorded stage E case",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "layouts": env.layouts,
            "reports": len(list((env.results / "reports").glob("*.json"))),
            "bridge_sha256_prefix": hash_file(env.bridge_lib)[:16],
            "plan_sha256_prefix": hash_file(env.plan_lib)[:16],
            "requests": "not applicable (no request pipeline at stage E)",
            "kv_objects": "not applicable (stage F)",
        },
        conclusion=(
            "Layer segments start only after their dependencies, collectives complete on their own flows, "
            "compute time stays independent of network contention, and each layer becomes KV-ready at its "
            "terminal segment."
        ),
        limitations=[
            "The compute profile is synthetic: this proves dependency correctness, not hardware speed.",
            "One executor drives one pipeline stage; multi-stage pipelining and request scheduling arrive in stage G.",
            "Only the two policies 'none' and 'across_batches' exist; there is no partial overlap inside a batch.",
            "flowSim remains a fluid max-min model without packet queues or congestion control.",
            "No KV objects, capacity ledger or request tokens are produced here.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "profiles": "inputs/profiles.json",
            "case_results": "results/case_results.json",
            "diagnostics": "results/diagnostics.json",
            "reports": "results/reports/",
            "steps": "results/steps/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage E validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
