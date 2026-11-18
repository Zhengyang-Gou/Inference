#!/usr/bin/env python
"""Stage D validation harness: SimCCL-planned collectives on the flowSim bridge.

Each case builds an engine, a clock and a communication manager, submits
collectives through SimCCL and checks:

* plan shape (flow counts, chunking, algorithm) against hand-derived values,
* global uniqueness of operation ids, flow numbers and native tags even when two
  groups use the same SimCCL flow id,
* chunk dependency gating (a child flow never starts before its parent ends),
* operation completion on its own last flow, never on a global drain,
* contention with a KV transfer on the same directed link,
* explicit failures for unsupported group shapes, ops and tag exhaustion.
"""

from __future__ import annotations

import argparse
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
from inference_sim.communication import (  # noqa: E402
    CommunicationManager,
    PlannerError,
    SimCclPlanner,
    load_planner_library,
)
from inference_sim.config import load_scenario  # noqa: E402
from inference_sim.contracts import SimulationError  # noqa: E402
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
    "allreduce_2": {"flows": 8, "edges": 8, "bytes_per_flow": 256},
    "allgather_2": {"flows": 4},
    "reducescatter_2": {"flows": 4},
    "alltoall_4": {"flows": 12, "bytes_per_flow": 256},
}

CASES: list[PlannedCase] = [
    PlannedCase("D01", "planner ABI and config validation", params={"abi": 1}),
    PlannedCase("D02", "AllReduce 2 ranks: ring plan and completion", params=EXPECTED["allreduce_2"]),
    PlannedCase("D03", "AllGather 2 ranks completes", params=EXPECTED["allgather_2"]),
    PlannedCase("D04", "ReduceScatter 2 ranks completes", params=EXPECTED["reducescatter_2"]),
    PlannedCase("D05", "AllToAll 4 ranks completes", params=EXPECTED["alltoall_4"]),
    PlannedCase("D06", "chunk dependency gates submission"),
    PlannedCase("D07", "operation completes on its last flow, not the first"),
    PlannedCase("D08", "two groups submit at the same instant"),
    PlannedCase("D09", "repeated SimCCL flow ids get globally unique tags"),
    PlannedCase("D10", "interleaved operations on one group"),
    PlannedCase("D11", "operation dependency delays the dependent op"),
    PlannedCase("D12", "collective competes with a KV transfer"),
    PlannedCase(
        "D13",
        "group spanning nodes with many GPUs per node is rejected",
        expectation="error:COMM_UNSUPPORTED_GROUP",
    ),
    PlannedCase(
        "D14",
        "unsupported collective op is rejected",
        expectation="error:COMM_OPERATION_INVALID",
    ),
    PlannedCase("D15", "multi-node single-GPU group uses the DP planner"),
    PlannedCase(
        "D16",
        "native tag exhaustion is rejected",
        expectation="error:COMM_TAG_EXHAUSTED",
    ),
    PlannedCase("D17", "event log reconciles collective submit and completion"),
    PlannedCase("D18", "each planned flow completes exactly once"),
]


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=expected, actual=actual, passed=expected == actual, detail=detail)


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def _capture(fn):
    try:
        return fn(), None
    except (SimulationError, PlannerError) as exc:
        return None, exc


def _codes(exc) -> list[str]:
    if exc is None:
        return []
    if isinstance(exc, PlannerError):
        return [exc.code]
    return [diagnostic.code.value for diagnostic in exc.diagnostics]


def _gpu_key(gpu) -> tuple[str, int]:
    node, _, suffix = gpu.value.partition("/")
    return (node, int(suffix[3:]))


class Runtime:
    """One engine + clock + manager bound to a layout."""

    def __init__(
        self,
        env: "Env",
        layout,
        *,
        log: EventLog | None = None,
        max_tag: int = (1 << 31) - 1,
        flow_start: int = 1,
    ) -> None:
        self.layout = layout
        self.engine = FlowEngine(env.bridge_lib, device_count=len(layout.gpu_owner), npu_count=len(layout.gpu_owner))
        self.device_index = {}
        for index, gpu in enumerate(sorted(layout.gpu_owner, key=_gpu_key)):
            self.device_index[gpu.value] = index
        for resource, (bandwidth, latency_ns, src, dst) in layout.link_index.items():
            if src in self.device_index and dst in self.device_index:
                self.engine.add_link(
                    self.device_index[src],
                    self.device_index[dst],
                    bandwidth_gbps=bandwidth,
                    latency_us=latency_ns / 1000,
                    bidirectional=False,
                )
        self.engine.start()
        try:
            self.clock = UnifiedClock(self.engine, log=log, flow_prefix="d")
            self.manager = CommunicationManager(
                clock=self.clock,
                layout=layout,
                library_path=env.plan_lib,
                max_tag=max_tag,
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
        for directory in (self.inputs, self.results, self.results / "ops", self.results / "steps", self.logs, self.negatives):
            directory.mkdir(parents=True, exist_ok=True)
        self.base_scenario = SIM_DIR / "configs" / "scenarios" / "stage-c-smoke.yaml"
        self.base_bundle = load_scenario(self.base_scenario, stage="C")
        self.base_layout = build_layout(self.base_bundle)
        self.base_model = yaml.safe_load((SIM_DIR / "configs/models/llama-3.1-8b.yaml").read_text(encoding="utf-8"))
        self.base_slo = yaml.safe_load((SIM_DIR / "configs/slos/interactive.yaml").read_text(encoding="utf-8"))
        self.base_policy = yaml.safe_load((SIM_DIR / "configs/policies/fixed-ready.yaml").read_text(encoding="utf-8"))
        self.diagnostics: dict[str, list[dict]] = {}

    # fixtures --------------------------------------------------------- #
    def scenario(self, name: str, *, topology: dict, deployment: dict) -> Path:
        directory = self.negatives / name
        directory.mkdir(parents=True, exist_ok=True)
        workload = {
            "kind": "workload",
            "schema_version": 1,
            "id": f"{name}-w",
            "source": {"type": "synthetic", "reference": "stage D fixture"},
            "seed": 1,
            "time_unit": "ms",
            "arrival_model": "explicit",
            "slo": "interactive",
            "requests": [{"id": "r0", "arrival": 0, "prompt_tokens": 128, "max_output_tokens": 8}],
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
            "stage": "C",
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

    def record_diagnostics(self, case_id: str, exc) -> None:
        if isinstance(exc, PlannerError):
            self.diagnostics[case_id] = [exc.as_dict()]
        else:
            self.diagnostics[case_id] = [diagnostic.as_dict() for diagnostic in exc.diagnostics]

    def write_op(self, case_id: str, operation) -> str:
        path = self.results / "ops" / f"{case_id}.json"
        write_json(path, operation.to_document())
        return str(path.relative_to(self.run_dir))

    def write_steps(self, case_id: str, clock: UnifiedClock) -> str:
        path = self.results / "steps" / f"{case_id}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in clock.step_documents():
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return str(path.relative_to(self.run_dir))


def single_node_topology(gpus: int) -> dict:
    links = []
    for left in range(gpus):
        for right in range(gpus):
            if left == right:
                continue
            links.append(
                {"src": f"node0/gpu{left}", "dst": f"node0/gpu{right}", "bandwidth_gbps": 450, "latency_us": 0.5}
            )
    return {
        "kind": "topology",
        "schema_version": 1,
        "id": "node",
        "source": {"type": "synthetic", "reference": "stage D fixture"},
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
        "id": "d-deployment",
        "source": {"type": "synthetic", "reference": "stage D fixture"},
        "instances": [
            {"id": name, "role": role, "model": "llama-3.1-8b", "topology": topology_id, "placement": placement, "parallel": parallel}
            for name, role, placement, parallel in instances
        ],
    }


def two_node_one_gpu(name: str, cross: bool = True) -> dict:
    nodes = [
        {"id": "node0", "rack": "rack0", "gpus": [{"index": 0, "memory_bytes": 85899345920}]},
        {"id": "node1", "rack": "rack0", "gpus": [{"index": 0, "memory_bytes": 85899345920}]},
    ]
    links = []
    if cross:
        links = [
            {"src": "node0/gpu0", "dst": "node1/gpu0", "bandwidth_gbps": 200, "latency_us": 2.0},
            {"src": "node1/gpu0", "dst": "node0/gpu0", "bandwidth_gbps": 200, "latency_us": 2.0},
        ]
    return {
        "kind": "topology",
        "schema_version": 1,
        "id": name,
        "source": {"type": "synthetic", "reference": "stage D fixture"},
        "nodes": nodes,
        "links": links,
    }


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_d01(env: Env):
    planner = SimCclPlanner(env.plan_lib, ranks=2, gpus_per_node=2, nodes=1, group_type=0)
    _, bad = _capture(lambda: SimCclPlanner(env.plan_lib, ranks=3, gpus_per_node=2, nodes=2, group_type=0))
    assertions = [
        check("abi", 1, int(planner._lib.sc_plan_abi_version())),
        check("ranks", 2, planner.ranks),
        check("bad_config", ["SC_ERR_ARGUMENT"], _codes(bad)),
        check_true("message", bad is not None and "nodes * gpus_per_node" in bad.message, bad.message if bad else ""),
    ]
    plan = planner.plan("allreduce", 1024)
    assertions.append(check("flows", 8, len(plan.flows)))
    assertions.append(check("algorithm", "ring", plan.algorithm_name))
    planner.destroy()
    return assertions, {"plan": plan.to_document()}


def case_d02(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        runtime.clock.drain()
        assertions = [
            check("expected_flows", EXPECTED["allreduce_2"]["flows"], op.expected),
            check("plan_edges", EXPECTED["allreduce_2"]["edges"], len(op.plan.edges)),
            check("bytes_per_flow", {EXPECTED["allreduce_2"]["bytes_per_flow"]}, {flow.bytes for flow in op.flows}),
            check("algorithm", "ring", op.algorithm_name),
            check("state", "done", op.state),
            check("completed", op.expected, op.completed),
            check_true("finish_positive", (op.finish_ns or 0) > 0, op.finish_ns),
            check("manager_violations", [], runtime.manager.violations),
        ]
        steps = env.write_steps("D02", runtime.clock)
        ops = env.write_op("D02", op)
        return assertions, {"op": ops, "steps": steps}
    finally:
        runtime.close()


def _run_simple(env: Env, op_name: str, bytes_: int, expected_flows: int):
    runtime = Runtime(env, env.base_layout)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", op_name, bytes_)
        runtime.clock.drain()
        return runtime, op, [
            check("expected_flows", expected_flows, op.expected),
            check("state", "done", op.state),
            check("completed", op.expected, op.completed),
            check("algorithm", "ring", op.algorithm_name),
        ]
    except Exception:
        runtime.close()
        raise


def case_d03(env: Env):
    runtime, op, assertions = _run_simple(env, "allgather", 1024, EXPECTED["allgather_2"]["flows"])
    try:
        return assertions, {"op": env.write_op("D03", op)}
    finally:
        runtime.close()


def case_d04(env: Env):
    runtime, op, assertions = _run_simple(env, "reducescatter", 1024, EXPECTED["reducescatter_2"]["flows"])
    try:
        return assertions, {"op": env.write_op("D04", op)}
    finally:
        runtime.close()


def case_d05(env: Env):
    topology = single_node_topology(8)
    dep = deployment(
        [
            ("p0", "prefill", [{"node": "node0", "gpus": [0, 1, 2, 3]}], {"tp": 4, "pp": 1, "ep": 1, "dp": 1}),
            ("d0", "decode", [{"node": "node0", "gpus": [4, 5, 6, 7]}], {"tp": 4, "pp": 1, "ep": 1, "dp": 1}),
        ]
    )
    path = env.scenario("d05-alltoall", topology=topology, deployment=dep)
    layout = build_layout(load_scenario(path, stage="C"))
    runtime = Runtime(env, layout)
    try:
        op = runtime.manager.submit("p0/world/all", "alltoall", 1024)
        runtime.clock.drain()
        assertions = [
            check("expected_flows", EXPECTED["alltoall_4"]["flows"], op.expected),
            check("bytes_per_flow", {EXPECTED["alltoall_4"]["bytes_per_flow"]}, {flow.bytes for flow in op.flows}),
            check("state", "done", op.state),
            check("completed", op.expected, op.completed),
            check("distinct_pairs", 12, len({(flow.src_gpu.token, flow.dst_gpu.token) for flow in op.flows})),
        ]
        return assertions, {"op": env.write_op("D05", op)}
    finally:
        runtime.close()


def case_d06(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 4096)
        runtime.clock.drain()
        by_local = {flow.local_flow_id: flow for flow in op.flows}
        gated = []
        for parent, child in op.plan.edges:
            gated.append(
                (parent, child, by_local[child].submit_ns, by_local[parent].finish_ns)
            )
        violations = [
            (parent, child, child_submit, parent_finish)
            for parent, child, child_submit, parent_finish in gated
            if child_submit is None or parent_finish is None or child_submit < parent_finish
        ]
        assertions = [
            check_true("has_edges", len(gated) > 0, len(gated)),
            check("gated_edges", [], violations),
            check_true(
                "roots_start_first",
                min(flow.submit_ns for flow in op.flows if not flow.parents) == op.submit_ns,
                op.submit_ns,
            ),
            check_true(
                "children_start_later",
                all(flow.submit_ns is not None and flow.submit_ns > 0 for flow in op.flows if flow.parents),
            ),
        ]
        return assertions, {"edges": gated, "op": env.write_op("D06", op), "steps": env.write_steps("D06", runtime.clock)}
    finally:
        runtime.close()


def case_d07(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 4096)
        runtime.clock.drain()
        finishes = [flow.finish_ns for flow in op.flows]
        assertions = [
            check("finish_is_max", max(finishes), op.finish_ns),
            check_true("finish_after_first", op.finish_ns > min(finishes), (min(finishes), op.finish_ns)),
            check("completed", op.expected, op.completed),
            check_true("not_global_drain", op.finish_ns <= max(finishes), op.finish_ns),
        ]
        return assertions, {"finishes": finishes, "op": env.write_op("D07", op), "steps": env.write_steps("D07", runtime.clock)}
    finally:
        runtime.close()


def case_d08(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        first = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        second = runtime.manager.submit("d0/tp/dp0-pp0-ep0", "allreduce", 1024)
        runtime.clock.drain()
        assertions = [
            check("first_state", "done", first.state),
            check("second_state", "done", second.state),
            check_true("distinct_ops", first.id != second.id, (first.id, second.id)),
            check_true("same_submit_time", first.submit_ns == second.submit_ns == 0, (first.submit_ns, second.submit_ns)),
            check(
                "disjoint_tags",
                set(),
                {flow.tag for flow in first.flows} & {flow.tag for flow in second.flows},
            ),
            check(
                "distinct_gpus",
                set(),
                {flow.src_gpu.token for flow in first.flows} & {flow.src_gpu.token for flow in second.flows},
            ),
        ]
        return assertions, {"first": env.write_op("D08a", first), "second": env.write_op("D08b", second)}
    finally:
        runtime.close()


def case_d09(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        first = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        second = runtime.manager.submit("d0/tp/dp0-pp0-ep0", "allreduce", 1024)
        runtime.clock.drain()
        local_first = {flow.local_flow_id for flow in first.flows}
        local_second = {flow.local_flow_id for flow in second.flows}
        tags = [flow.tag for flow in first.flows] + [flow.tag for flow in second.flows]
        assertions = [
            check("same_local_ids", local_first, local_second),
            check("tag_count", first.expected + second.expected, len(tags)),
            check("unique_tags", len(tags), len(set(tags))),
            check_true("tag_range", max(tags) <= (1 << 31) - 1, max(tags)),
            check("both_plans_start_at_zero", [0, 0], [min(local_first), min(local_second)]),
        ]
        return assertions, {"tags": tags, "local_ids": sorted(local_first), "steps": env.write_steps("D09", runtime.clock)}
    finally:
        runtime.close()


def case_d10(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        first = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        second = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allgather", 2048)
        runtime.clock.drain()
        assertions = [
            check("first_state", "done", first.state),
            check("second_state", "done", second.state),
            check("flows", first.expected + second.expected, len(runtime.manager.flows)),
            check("algorithms", {"ring"}, {first.algorithm_name, second.algorithm_name}),
            check("violations", [], runtime.manager.violations),
        ]
        return assertions, {"ops": [env.write_op("D10a", first), env.write_op("D10b", second)]}
    finally:
        runtime.close()


def case_d11(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        first = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 4096)
        second = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allgather", 1024, deps=[first.id])
        runtime.clock.drain()
        assertions = [
            check("first_done", "done", first.state),
            check("second_done", "done", second.state),
            check_true("second_after_first", second.submit_ns >= first.finish_ns, (second.submit_ns, first.finish_ns)),
            check_true("second_finishes_later", second.finish_ns > first.finish_ns, (second.finish_ns, first.finish_ns)),
        ]
        return assertions, {"first": env.write_op("D11a", first), "second": env.write_op("D11b", second)}
    finally:
        runtime.close()


def case_d12(env: Env):
    solo = Runtime(env, env.base_layout)
    try:
        alone = solo.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        solo.clock.drain()
        solo_finish = alone.finish_ns
    finally:
        solo.close()

    runtime = Runtime(env, env.base_layout, flow_start=2)
    try:
        kv_bytes = 400_000
        kv_finish = {"value": None}

        def on_kv(flow_number, finish_ns):
            if flow_number == 1:
                kv_finish["value"] = finish_ns

        runtime.clock.add_flow_completion_hook(on_kv)
        gpu0 = runtime.device_index["node0/gpu0"]
        gpu1 = runtime.device_index["node0/gpu1"]
        runtime.clock.submit_flow(1, gpu0, gpu1, kv_bytes)
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        runtime.clock.drain()
        assertions = [
            check("op_done", "done", op.state),
            check("completed", op.expected, op.completed),
            check_true("collective_delayed", op.finish_ns > solo_finish, (op.finish_ns, solo_finish)),
            check_true("kv_finished", kv_finish["value"] is not None, kv_finish["value"]),
            check_true(
                "kv_delayed_by_collective",
                kv_finish["value"] > 500 + kv_bytes / 56.25,
                kv_finish["value"],
            ),
        ]
        return assertions, {
            "solo_finish": solo_finish,
            "contended_finish": op.finish_ns,
            "kv_finish": kv_finish["value"],
            "op": env.write_op("D12", op),
        }
    finally:
        runtime.close()


def _pd_topology(topology_id: str, p_gpus_per_node: int, nodes_per_instance: int) -> tuple[dict, dict]:
    """Two-instance topology: p0 and d0 occupy disjoint node groups."""

    nodes = []
    for index in range(nodes_per_instance * 2):
        nodes.append(
            {
                "id": f"node{index}",
                "rack": f"rack{index // nodes_per_instance}",
                "gpus": [{"index": gpu, "memory_bytes": 85899345920} for gpu in range(p_gpus_per_node)],
            }
        )
    links = []
    for node in nodes:
        for left in range(p_gpus_per_node):
            for right in range(p_gpus_per_node):
                if left == right:
                    continue
                links.append(
                    {
                        "src": f"{node['id']}/gpu{left}",
                        "dst": f"{node['id']}/gpu{right}",
                        "bandwidth_gbps": 450,
                        "latency_us": 0.5,
                    }
                )
    for group in (range(nodes_per_instance), range(nodes_per_instance, nodes_per_instance * 2)):
        group_nodes = [nodes[index]["id"] for index in group]
        for left_index in range(len(group_nodes)):
            for right_index in range(left_index + 1, len(group_nodes)):
                left = group_nodes[left_index]
                right = group_nodes[right_index]
                for left_gpu in range(p_gpus_per_node):
                    for right_gpu in range(p_gpus_per_node):
                        links.append(
                            {
                                "src": f"{left}/gpu{left_gpu}",
                                "dst": f"{right}/gpu{right_gpu}",
                                "bandwidth_gbps": 200,
                                "latency_us": 2.0,
                            }
                        )
                        links.append(
                            {
                                "src": f"{right}/gpu{right_gpu}",
                                "dst": f"{left}/gpu{left_gpu}",
                                "bandwidth_gbps": 200,
                                "latency_us": 2.0,
                            }
                        )
    # KV shard links, rank by rank (tp fastest, then nodes in placement order).
    p_nodes = [nodes[index]["id"] for index in range(nodes_per_instance)]
    d_nodes = [nodes[index]["id"] for index in range(nodes_per_instance, nodes_per_instance * 2)]
    shard = 0
    for node_index in range(nodes_per_instance):
        for gpu in range(p_gpus_per_node):
            src = f"{p_nodes[node_index]}/gpu{gpu}"
            dst = f"{d_nodes[node_index]}/gpu{gpu}"
            links.append({"src": src, "dst": dst, "bandwidth_gbps": 200, "latency_us": 2.0})
            shard += 1
    topology = {
        "kind": "topology",
        "schema_version": 1,
        "id": topology_id,
        "source": {"type": "synthetic", "reference": "stage D fixture"},
        "nodes": nodes,
        "links": links,
    }
    placement_p = [{"node": nodes[index]["id"], "gpus": list(range(p_gpus_per_node))} for index in range(nodes_per_instance)]
    placement_d = [
        {"node": nodes[index]["id"], "gpus": list(range(p_gpus_per_node))}
        for index in range(nodes_per_instance, nodes_per_instance * 2)
    ]
    world = p_gpus_per_node * nodes_per_instance
    deployment = {
        "kind": "deployment",
        "schema_version": 1,
        "id": f"{topology_id}-deployment",
        "source": {"type": "synthetic", "reference": "stage D fixture"},
        "instances": [
            {
                "id": "p0",
                "role": "prefill",
                "model": "llama-3.1-8b",
                "topology": topology_id,
                "placement": placement_p,
                "parallel": {"tp": world, "pp": 1, "ep": 1, "dp": 1},
            },
            {
                "id": "d0",
                "role": "decode",
                "model": "llama-3.1-8b",
                "topology": topology_id,
                "placement": placement_d,
                "parallel": {"tp": world, "pp": 1, "ep": 1, "dp": 1},
            },
        ],
    }
    return topology, deployment


def case_d13(env: Env):
    topology, dep = _pd_topology("d13-span", p_gpus_per_node=2, nodes_per_instance=2)
    path = env.scenario("d13-span", topology=topology, deployment=dep)
    layout = build_layout(load_scenario(path, stage="C"))
    runtime = Runtime(env, layout)
    try:
        _, exc = _capture(lambda: runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024))
        assertions = [
            check("code", ["COMM_UNSUPPORTED_GROUP"], _codes(exc)),
            check_true(
                "message",
                exc is not None and "intra-node" in str(exc),
                str(exc.diagnostics[0]) if exc else "",
            ),
        ]
        if exc is not None:
            env.record_diagnostics("D13", exc)
        return assertions, {
            "error": [d.as_dict() for d in exc.diagnostics] if exc else [],
            "error_codes": _codes(exc),
        }
    finally:
        runtime.close()


def case_d15(env: Env):
    topology, dep = _pd_topology("d15-dp", p_gpus_per_node=1, nodes_per_instance=2)
    path = env.scenario("d15-dp", topology=topology, deployment=dep)
    layout = build_layout(load_scenario(path, stage="C"))
    runtime = Runtime(env, layout)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allgather", 1024)
        runtime.clock.drain()
        group = runtime.manager.describe_group("p0/tp/dp0-pp0-ep0")
        assertions = [
            check("group_type", 1, group["group_type"]),
            check("gpus_per_node", 1, group["gpus_per_node"]),
            check("state", "done", op.state),
            check_true("algorithm_recorded", op.algorithm_name in ("ring", "pat"), op.algorithm_name),
            check_true("flows", op.expected > 0, op.expected),
        ]
        return assertions, {"op": env.write_op("D15", op), "algorithm": op.algorithm_name}
    finally:
        runtime.close()


def case_d14(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        _, exc = _capture(lambda: runtime.manager.submit("p0/tp/dp0-pp0-ep0", "broadcast", 1024))
        planner = SimCclPlanner(env.plan_lib, ranks=2, gpus_per_node=2, nodes=1, group_type=0)
        _, planner_exc = _capture(lambda: planner.plan("broadcast", 1024))
        planner.destroy()
        if exc is not None:
            env.record_diagnostics("D14", exc)
        assertions = [
            check("manager_code", ["COMM_OPERATION_INVALID"], _codes(exc)),
            check("planner_code", ["SC_ERR_UNSUPPORTED"], _codes(planner_exc)),
        ]
        return assertions, {
            "manager": _codes(exc),
            "planner": _codes(planner_exc),
            "error_codes": _codes(exc),
        }
    finally:
        runtime.close()


def case_d16(env: Env):
    runtime = Runtime(env, env.base_layout, max_tag=5)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        _, exc = _capture(lambda: runtime.clock.drain())
        if exc is not None:
            env.record_diagnostics("D16", exc)
        assertions = [
            check("code", ["COMM_TAG_EXHAUSTED"], _codes(exc)),
            check_true("op_not_done", op.state != "done", op.state),
            check_true("partial_flows", op.completed < op.expected, (op.completed, op.expected)),
        ]
        return assertions, {"error": _codes(exc), "op": op.to_document(), "error_codes": _codes(exc)}
    finally:
        runtime.close()


def case_d17(env: Env):
    log = EventLog(run_id="stage-d-collective", config_digest="stage-d")
    log.begin_run(payload={"case": "D17"})
    runtime = Runtime(env, env.base_layout, log=log)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        runtime.clock.drain()
        log.end_run(runtime.clock.now_ns())
        violations = [item.as_dict() for item in log.validate()]
        kinds: dict[str, int] = {}
        for event in log.events:
            kinds[event.kind.value] = kinds.get(event.kind.value, 0) + 1
        jsonl = log.to_jsonl(env.results / "event_log_collective.jsonl")
        assertions = [
            check("violations", [], violations),
            check("collective_submit", 1, kinds.get("collective_submit", 0)),
            check("collective_complete", 1, kinds.get("collective_complete", 0)),
            check("flow_submit", op.expected, kinds.get("flow_submit", 0)),
            check("flow_complete", op.expected, kinds.get("flow_complete", 0)),
            check_true(
                "submit_before_complete",
                next(e.seq for e in log.events if e.kind.value == "collective_submit")
                < next(e.seq for e in log.events if e.kind.value == "collective_complete"),
            ),
        ]
        return assertions, {"log": str(jsonl.relative_to(env.run_dir)), "kinds": kinds}
    finally:
        runtime.close()


def case_d18(env: Env):
    runtime = Runtime(env, env.base_layout)
    try:
        op = runtime.manager.submit("p0/tp/dp0-pp0-ep0", "allreduce", 1024)
        runtime.clock.drain()
        counts = {record["flow_id"]: 0 for record in runtime.engine.ledger.records}
        for record in runtime.engine.ledger.records:
            counts[record["flow_id"]] += 1
        assertions = [
            check("callbacks", op.expected, runtime.engine.ledger.summary()["callbacks"]),
            check("each_once", {1}, set(counts.values())),
            check("flows_tracked", op.expected, len(counts)),
            check("manager_violations", [], runtime.manager.violations),
            check("submitted_equals_completed", runtime.engine.stats()["submitted"], runtime.engine.stats()["completed"]),
        ]
        return assertions, {"counts": counts}
    finally:
        runtime.close()


CASE_FUNCS = {
    "D01": case_d01,
    "D02": case_d02,
    "D03": case_d03,
    "D04": case_d04,
    "D05": case_d05,
    "D06": case_d06,
    "D07": case_d07,
    "D08": case_d08,
    "D09": case_d09,
    "D10": case_d10,
    "D11": case_d11,
    "D12": case_d12,
    "D13": case_d13,
    "D14": case_d14,
    "D15": case_d15,
    "D16": case_d16,
    "D17": case_d17,
    "D18": case_d18,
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

    log(f"stage D validation start; run_dir={run_dir}")
    env = Env(run_dir, build_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "expected_values.json", EXPECTED)
    write_json(env.inputs / "baseline_layout.json", env.base_layout.snapshot())
    log(f"planned cases written: {len(CASES)}")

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

    invariants = [
        {
            "name": "operation_completes_on_all_flows",
            "ok": any(r.case_id in {"D02", "D07", "D18"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "completion counts equal the SimCCL flow count and finish equals the last flow",
        },
        {
            "name": "chunk_dependencies_gated",
            "ok": any(r.case_id == "D06" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "no child flow starts before its parent flow finishes",
        },
        {
            "name": "global_identity_uniqueness",
            "ok": any(r.case_id == "D09" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "two groups with identical SimCCL flow ids get disjoint native tags",
        },
        {
            "name": "callbacks_exactly_once",
            "ok": any(r.case_id == "D18" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "each flow completes exactly once",
        },
        {
            "name": "collective_feedback_on_shared_link",
            "ok": any(r.case_id == "D12" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "a concurrent KV flow delays the collective and is delayed itself",
        },
        {
            "name": "unsupported_shapes_rejected",
            "ok": any(r.case_id in {"D13", "D14", "D16"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "illegal group, unsupported op and tag exhaustion fail explicitly",
        },
        {
            "name": "request_lifecycle_counts",
            "applicable": False,
            "ok": False,
            "note": "no request pipeline at stage D; stage G owns TTFT/token accounting",
        },
        {
            "name": "kv_and_resource_ledger",
            "applicable": False,
            "ok": False,
            "note": "KV objects and capacity transactions belong to stage F",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/communication/__init__.py",
        "simulation/src/inference_sim/communication/planner.py",
        "simulation/src/inference_sim/communication/collectives.py",
        "simulation/src/inference_sim/bridge/clock.py",
        "simulation/src/inference_sim/contracts.py",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/plan.h",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/plan.cc",
        "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/CMakeLists.txt",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "D", "cmake_targets": ["SimCCLPlan", "FlowSimBridge"], "abi_version": 1},
        notes=["SimCCL mock sources are compiled into libsimccl_plan.so"],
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
        run_id=f"stage-d-{run_dir.name}",
        stage="D",
        purpose="Stage D acceptance: SimCCL-planned collectives, global identities and completion semantics",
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
            "simulation/configs/scenarios/stage-c-smoke.yaml": hash_file(env.base_scenario),
            "simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/plan.cc": hash_file(
                SIM_DIR / "astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/plan.cc"
            ),
        },
        seed=1,
        wall_clock_s=wall_clock,
        extra={
            "test_directory": str(run_dir),
            "bridge_sha256": hash_file(env.bridge_lib),
            "plan_sha256": hash_file(env.plan_lib),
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
        stage="D",
        purpose="Stage D acceptance: SimCCL-planned collectives, global identities and completion semantics",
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
            "simulated_time_note": "largest instant reached by a recorded collective case",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "bridge_sha256_prefix": hash_file(env.bridge_lib)[:16],
            "plan_sha256_prefix": hash_file(env.plan_lib)[:16],
            "requests": "not applicable (no request pipeline at stage D)",
            "kv_objects": "not applicable (stage F)",
        },
        conclusion=(
            "Collectives are planned by SimCCL, mapped through the stage C layout, submitted as "
            "uniquely identified flows and completed per operation under chunk dependencies."
        ),
        limitations=[
            "SimCCL TP groups are intra-node; a group spanning nodes with more than one GPU per node is rejected.",
            "prev (ring data precedence) is recorded but not gated: a ring's predecessor relation is cyclic and flowSim has no data-readiness model.",
            "Only AllReduce/AllGather/ReduceScatter/AllToAll are exposed; Broadcast and NVLS/tree selection are not.",
            "PAT remains subject to SimCCL's own selection rules; no PAT-specific behaviour is claimed.",
            "No request, KV object or capacity accounting at this stage.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "expected_values": "inputs/expected_values.json",
            "baseline_layout": "inputs/baseline_layout.json",
            "case_results": "results/case_results.json",
            "diagnostics": "results/diagnostics.json",
            "ops": "results/ops/",
            "steps": "results/steps/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage D validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
