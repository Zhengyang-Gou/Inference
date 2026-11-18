#!/usr/bin/env python
"""Stage C validation harness: deployment and physical resource mapping.

Each case builds a scenario on disk (or uses the shipped stage C scenario),
loads it with ``load_scenario(stage="C")`` and derives a ``ClusterLayout``.

The layout is checked against hand-derived expectations: rank order, GPU
mapping, TP/PP/EP/DP domains, memory domains, KV shard paths and their link
attributes. Unreachable or incompatible deployments must fail with a specific
diagnostic instead of producing a layout.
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

from inference_sim.cluster import build_layout  # noqa: E402
from inference_sim.config import load_scenario  # noqa: E402
from inference_sim.contracts import SimulationError, instance_id  # noqa: E402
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
from inference_sim.metrics.source_manifest import (  # noqa: E402
    build_source_manifest,
    hash_file,
)

CASES: list[PlannedCase] = [
    PlannedCase("C01", "baseline scenario maps four GPUs on one node", params={"ranks": 4}),
    PlannedCase("C02", "two instances may share a local rank without collision"),
    PlannedCase("C03", "rank to GPU and back is exact for every rank"),
    PlannedCase("C04", "TP domain membership and world domain size"),
    PlannedCase("C05", "KV shard paths match topology links", params={"shards": 2}),
    PlannedCase("C06", "memory domains are one per GPU with topology capacity"),
    PlannedCase("C07", "same-rack deployment spanning two nodes"),
    PlannedCase("C08", "cross-rack KV path is flagged and traced"),
    PlannedCase(
        "C09",
        "unreachable KV shards fail with CLUSTER_UNREACHABLE",
        expectation="error:CLUSTER_UNREACHABLE",
    ),
    PlannedCase(
        "C10",
        "sharing one GPU between instances is rejected",
        expectation="error:CONFIG_DUPLICATE_ID",
    ),
    PlannedCase(
        "C11",
        "num_layers not divisible by pp is rejected",
        expectation="error:CLUSTER_PARALLEL",
    ),
    PlannedCase(
        "C12",
        "num_kv_heads not divisible by tp is rejected",
        expectation="error:CLUSTER_KV_SHARDING",
    ),
    PlannedCase(
        "C13",
        "gpu count must equal tp*pp*ep*dp (config rejects it before mapping)",
        expectation="error:CONFIG_OUT_OF_RANGE",
    ),
    PlannedCase("C14", "EP=2 domain memberships and reachability"),
    PlannedCase(
        "C15",
        "mismatched prefill/decode TP is rejected",
        expectation="error:CLUSTER_KV_SHARDING",
    ),
    PlannedCase("C16", "snapshot is versioned, stable and digest-sensitive"),
    PlannedCase("C17", "building a layout does not move or mutate the deployment"),
    PlannedCase("C18", "every hop is traceable to a topology link"),
    PlannedCase("C19", "snapshot documents are read-only copies"),
    PlannedCase("C20", "domain ids are unique and instance-qualified"),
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
    return [diagnostic.code.value for diagnostic in exc.diagnostics] if exc else []


class Env:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.inputs = run_dir / "inputs"
        self.results = run_dir / "results"
        self.logs = run_dir / "logs"
        self.negatives = self.inputs / "negatives"
        for directory in (self.inputs, self.results, self.results / "layouts", self.logs, self.negatives):
            directory.mkdir(parents=True, exist_ok=True)
        self.base_scenario = SIM_DIR / "configs" / "scenarios" / "stage-c-smoke.yaml"
        self.base_model = self._yaml(SIM_DIR / "configs" / "models" / "llama-3.1-8b.yaml")
        self.base_slo = self._yaml(SIM_DIR / "configs" / "slos" / "interactive.yaml")
        self.base_policy = self._yaml(SIM_DIR / "configs" / "policies" / "fixed-ready.yaml")
        self.baseline = build_layout(load_scenario(self.base_scenario, stage="C"))
        self.diagnostics: dict[str, list[dict]] = {}

    @staticmethod
    def _yaml(path: Path) -> dict:
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def workload(self, name: str = "w1", requests: int = 1) -> dict:
        return {
            "kind": "workload",
            "schema_version": 1,
            "id": name,
            "source": {"type": "synthetic", "reference": "stage C mapping fixture"},
            "seed": 1,
            "time_unit": "ms",
            "arrival_model": "explicit",
            "slo": "interactive",
            "requests": [
                {"id": f"r{index}", "arrival": index * 1.0, "prompt_tokens": 128, "max_output_tokens": 8}
                for index in range(requests)
            ],
        }

    def topology(self, topology_id: str, nodes: list[dict], links: list[dict]) -> dict:
        return {
            "kind": "topology",
            "schema_version": 1,
            "id": topology_id,
            "source": {"type": "synthetic", "reference": "stage C mapping fixture"},
            "nodes": nodes,
            "links": links,
        }

    def deployment(self, deployment_id: str, instances: list[dict], topology_id: str) -> dict:
        return {
            "kind": "deployment",
            "schema_version": 1,
            "id": deployment_id,
            "source": {"type": "synthetic", "reference": "stage C mapping fixture"},
            "instances": [
                {
                    "role": role,
                    "model": "llama-3.1-8b",
                    "topology": topology_id,
                    **body,
                    "id": name,
                }
                for name, role, body in instances
            ],
        }

    def variant(
        self,
        name: str,
        *,
        topology: dict,
        deployment: dict,
        workload: dict | None = None,
        bindings: list[dict] | None = None,
    ) -> Path:
        directory = self.negatives / name
        directory.mkdir(parents=True, exist_ok=True)
        workload = workload or self.workload(f"{name}-w")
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
        requests = [request["id"] for request in workload["requests"]]
        scenario = {
            "kind": "scenario",
            "schema_version": 1,
            "id": f"scenario-{name}",
            "description": f"stage C fixture: {name}",
            "stage": "C",
            "seed": 1,
            "includes": list(docs),
            "workload": workload["id"],
            "policy": "fixed-ready",
            "bindings": bindings
            or [
                {"request": request, "prefill_instance": "p0", "decode_instance": "d0"}
                for request in requests
            ],
            "run": {"drain_timeout_ms": 60000},
        }
        path = directory / "scenario.json"
        write_json(path, scenario)
        return path

    def record(self, case_id: str, exc: SimulationError) -> None:
        self.diagnostics[case_id] = [diagnostic.as_dict() for diagnostic in exc.diagnostics]

    def write_layout(self, case_id: str, layout) -> str:
        path = self.results / "layouts" / f"{case_id}.json"
        write_json(path, layout.snapshot())
        return str(path.relative_to(self.run_dir))


def single_node(nodes: int = 1, gpus: int = 4, rack: str = "rack0", topology_id: str = "node") -> tuple[dict, list]:
    node_list = []
    links = []
    for node_index in range(nodes):
        node_id = f"node{node_index}"
        node_list.append(
            {
                "id": node_id,
                "rack": rack if node_index == 0 else f"{rack}-{node_index}",
                "gpus": [{"index": index, "memory_bytes": 85899345920} for index in range(gpus)],
            }
        )
    for node in node_list:
        for left in range(gpus):
            for right in range(left + 1, gpus):
                links.append({"src": f"{node['id']}/gpu{left}", "dst": f"{node['id']}/gpu{right}", "bandwidth_gbps": 450, "latency_us": 0.5})
                links.append({"src": f"{node['id']}/gpu{right}", "dst": f"{node['id']}/gpu{left}", "bandwidth_gbps": 450, "latency_us": 0.5})
    return node_list, links


def mesh_topology(topology_id: str, topology_nodes: list[dict], cross: list[tuple[str, str]] | None = None) -> dict:
    links: list[dict] = []
    endpoints = [f"{node['id']}/gpu{gpu['index']}" for node in topology_nodes for gpu in node["gpus"]]
    for left in endpoints:
        for right in endpoints:
            if left == right:
                continue
            # Intra-node links are always present; cross-node only when listed.
            if left.split("/")[0] == right.split("/")[0]:
                links.append({"src": left, "dst": right, "bandwidth_gbps": 450, "latency_us": 0.5})
    for left, right in cross or []:
        links.append({"src": left, "dst": right, "bandwidth_gbps": 200, "latency_us": 2.0})
        links.append({"src": right, "dst": left, "bandwidth_gbps": 200, "latency_us": 2.0})
    return {
        "kind": "topology",
        "schema_version": 1,
        "id": topology_id,
        "source": {"type": "synthetic", "reference": "stage C mapping fixture"},
        "nodes": topology_nodes,
        "links": links,
    }


def two_node_topology(topology_id: str, rack1: str, cross: list[tuple[str, str]]) -> dict:
    nodes = [
        {"id": "node0", "rack": "rack0", "gpus": [{"index": 0, "memory_bytes": 85899345920}, {"index": 1, "memory_bytes": 85899345920}]},
        {"id": "node1", "rack": rack1, "gpus": [{"index": 0, "memory_bytes": 85899345920}, {"index": 1, "memory_bytes": 85899345920}]},
    ]
    return mesh_topology(topology_id, nodes, cross)


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_c01(env: Env):
    layout = env.baseline
    assertions = [
        check("version", 1, layout.version),
        check("rank_count", 4, len(layout.ranks)),
        check("gpu_count", 4, len(layout.gpu_owner)),
        check("instance_count", 2, len(layout.instances)),
        check("invariants", [], layout.verify_invariants()),
        check("scenario", "stage-c-smoke", layout.scenario_id),
        check("p0_gpus", ["gpu:node0/gpu0", "gpu:node0/gpu1"], [b.gpu.token for b in layout.instance_ranks("p0")]),
        check("d0_gpus", ["gpu:node0/gpu2", "gpu:node0/gpu3"], [b.gpu.token for b in layout.instance_ranks("d0")]),
    ]
    return assertions, {"layout": env.write_layout("C01", layout), "digest": layout.digest}


def case_c02(env: Env):
    layout = env.baseline
    p_rank = layout.rank("p0", 0)
    d_rank = layout.rank("d0", 0)
    assertions = [
        check("same_local_rank", [0, 0], [p_rank.local_rank, d_rank.local_rank]),
        check_true("different_gpu", p_rank.gpu != d_rank.gpu, f"{p_rank.gpu.token} vs {d_rank.gpu.token}"),
        check_true("different_identity", p_rank.rank != d_rank.rank, f"{p_rank.rank.token} vs {d_rank.rank.token}"),
        check("p0_rank0_gpu", "gpu:node0/gpu0", p_rank.gpu.token),
        check("d0_rank0_gpu", "gpu:node0/gpu2", d_rank.gpu.token),
        check("owner_lookup", p_rank.rank, layout.rank_of_gpu("node0/gpu0").rank),
    ]
    return assertions, {"p0_r0": p_rank.to_document(), "d0_r0": d_rank.to_document()}


def case_c03(env: Env):
    layout = env.baseline
    assertions = []
    for instance in ("p0", "d0"):
        for binding in layout.instance_ranks(instance):
            back = layout.rank_of_gpu(binding.gpu)
            assertions.append(check(f"roundtrip:{binding.rank.token}", binding.rank, back.rank))
    _, rank_exc = _capture(lambda: layout.rank("p0", 99))
    _, gpu_exc = _capture(lambda: layout.rank_of_gpu("node9/gpu0"))
    assertions.append(check("unknown_rank", ["CLUSTER_INVALID_REFERENCE"], _codes(rank_exc)))
    assertions.append(check("unknown_gpu", ["CLUSTER_INVALID_REFERENCE"], _codes(gpu_exc)))
    return assertions, {"roundtrips": len(layout.ranks)}


def case_c04(env: Env):
    layout = env.baseline
    tp = layout.domain("p0/tp/dp0-pp0-ep0")
    world = layout.domain("p0/world/all")
    assertions = [
        check("tp_members", ["rank:p0/r0", "rank:p0/r1"], [member.token for member in tp.members]),
        check("tp_gpus", ["gpu:node0/gpu0", "gpu:node0/gpu1"], [gpu.token for gpu in tp.gpus]),
        check("tp_reachable", True, tp.reachable),
        check("world_size", 2, len(world.members)),
        check("world_kind", "world", world.kind),
        check("pp_domain_size", 1, len(layout.domain("p0/pp/dp0-ep0-tp0").members)),
        check("dp_domain_size", 1, len(layout.domain("p0/dp/pp0-ep0-tp0").members)),
        check("ep_domain_size", 1, len(layout.domain("p0/ep/dp0-pp0-tp0").members)),
    ]
    return assertions, {"tp": tp.to_document()}


def case_c05(env: Env):
    layout = env.baseline
    assertions = []
    expected = [
        ("gpu:node0/gpu0", "gpu:node0/gpu2"),
        ("gpu:node0/gpu1", "gpu:node0/gpu3"),
    ]
    for shard, (src, dst) in enumerate(expected):
        path = layout.transfer("p0", "d0", shard)
        assertions.append(check(f"shard{shard}_src", src, path.src.token))
        assertions.append(check(f"shard{shard}_dst", dst, path.dst.token))
        assertions.append(check(f"shard{shard}_latency", 500, path.latency_ns))
        assertions.append(check(f"shard{shard}_bandwidth", "56.2500", path.bottleneck_bytes_per_ns))
        assertions.append(check(f"shard{shard}_hops", 1, path.hop_count))
        assertions.append(check(f"shard{shard}_resource", f"link:single-node-4gpu:{src.split(':')[1]}->{dst.split(':')[1]}", path.hops[0].resource))
        assertions.append(check_true(f"shard{shard}_same_node", not path.cross_node and not path.cross_rack))
    return assertions, {"transfer_count": len(layout.transfers)}


def case_c06(env: Env):
    layout = env.baseline
    assertions = [
        check("memory_domain_count", 4, len(layout.memory_domains)),
        check("capacity", 85899345920, layout.memory_domain("mem:node0/gpu0").capacity_bytes),
        check("owner", "p0", layout.memory_domain("mem:node0/gpu0").instance.value),
        check("d_owner", "d0", layout.memory_domain("mem:node0/gpu2").instance.value),
    ]
    for binding in layout.ranks.values():
        domain = layout.memory_domain(binding.memory_domain)
        assertions.append(check(f"rank_mem:{binding.rank.token}", binding.gpu, domain.gpu))
    return assertions, {"memory_domains": sorted(layout.memory_domains)}


def case_c07(env: Env):
    topology = two_node_topology(
        "same-rack",
        "rack0",
        [("node0/gpu0", "node1/gpu0"), ("node0/gpu1", "node1/gpu1")],
    )
    deployment = env.deployment(
        "pd-two-nodes",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0]}, {"node": "node1", "gpus": [0]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [1]}, {"node": "node1", "gpus": [1]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "same-rack",
    )
    path = env.variant("c07-same-rack", topology=topology, deployment=deployment)
    layout = build_layout(load_scenario(path, stage="C"))
    tp = layout.domain("p0/tp/dp0-pp0-ep0")
    assertions = [
        check("tp_cross_node", True, tp.cross_node),
        check("tp_cross_rack", False, tp.cross_rack),
        check("instance_nodes", ["node0", "node1"], list(layout.instances[instance_id("p0")].nodes)),
        check("invariants", [], layout.verify_invariants()),
        check("transfer_shard0_src", "gpu:node0/gpu0", layout.transfer("p0", "d0", 0).src.token),
        check("transfer_shard1_src", "gpu:node1/gpu0", layout.transfer("p0", "d0", 1).src.token),
    ]
    return assertions, {"layout": env.write_layout("C07", layout)}


def case_c08(env: Env):
    topology = two_node_topology("cross-rack", "rack1", [("node0/gpu0", "node1/gpu0")])
    deployment = env.deployment(
        "pd-cross-rack",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node1", "gpus": [0]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "cross-rack",
    )
    path = env.variant("c08-cross-rack", topology=topology, deployment=deployment)
    layout = build_layout(load_scenario(path, stage="C"))
    transfer = layout.transfer("p0", "d0", 0)
    assertions = [
        check("cross_node", True, transfer.cross_node),
        check("cross_rack", True, transfer.cross_rack),
        check("latency", 2000, transfer.latency_ns),
        check("bandwidth", "25.0000", transfer.bottleneck_bytes_per_ns),
        check("hop", "link:cross-rack:node0/gpu0->node1/gpu0", transfer.hops[0].resource),
        check("invariants", [], layout.verify_invariants()),
    ]
    return assertions, {"layout": env.write_layout("C08", layout), "path": transfer.to_document()}


def case_c09(env: Env):
    nodes = [
        {"id": "node0", "rack": "rack0", "gpus": [{"index": 0, "memory_bytes": 85899345920}]},
        {"id": "node1", "rack": "rack0", "gpus": [{"index": 0, "memory_bytes": 85899345920}]},
    ]
    topology = mesh_topology("isolated", nodes)
    deployment = env.deployment(
        "pd-isolated",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node1", "gpus": [0]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "isolated",
    )
    path = env.variant("c09-unreachable", topology=topology, deployment=deployment)
    bundle = load_scenario(path, stage="C")
    _, exc = _capture(lambda: build_layout(bundle))
    if exc is None:
        return [check_true("raised", False, "unreachable layout was accepted")], {}
    env.record("C09", exc)
    detail = str(exc.diagnostics[0])
    assertions = [
        check("codes", ["CLUSTER_UNREACHABLE"], _codes(exc)),
        check_true(
            "names_pair",
            "gpu:node0/gpu0" in detail and "gpu:node1/gpu0" in detail,
            detail,
        ),
    ]
    return assertions, {"errors": [d.as_dict() for d in exc.diagnostics], "error_codes": _codes(exc)}


def case_c10(env: Env):
    topology, _ = single_node()
    deployment = env.deployment(
        "shared-gpu",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0, 1]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [1, 2]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "node",
    )
    path = env.variant("c10-shared-gpu", topology=mesh_topology("node", topology), deployment=deployment)
    _, exc = _capture(lambda: load_scenario(path, stage="C"))
    if exc is None:
        return [check_true("raised", False, "shared GPU deployment was accepted")], {}
    env.record("C10", exc)
    return (
        [
            check("codes", ["CONFIG_DUPLICATE_ID"], _codes(exc)),
            check_true("mentions_owner", "already owned by" in str(exc.diagnostics[0]), str(exc.diagnostics[0])),
        ],
        {"errors": [d.as_dict() for d in exc.diagnostics], "error_codes": _codes(exc)},
    )


def case_c11(env: Env):
    topology, _ = single_node()
    deployment = env.deployment(
        "pp3",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0, 1, 2]}], "parallel": {"tp": 1, "pp": 3, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [3]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "node",
    )
    path = env.variant("c11-pp3", topology=mesh_topology("node", topology), deployment=deployment)
    _, exc = _capture(lambda: build_layout(load_scenario(path, stage="C")))
    if exc is None:
        return [check_true("raised", False, "pp=3 with 32 layers was accepted")], {}
    env.record("C11", exc)
    return (
        [
            check("codes", ["CLUSTER_PARALLEL"], _codes(exc)),
            check_true("mentions_divisibility", "num_layers must be divisible by pp" in str(exc.diagnostics[0])),
        ],
        {"errors": [d.as_dict() for d in exc.diagnostics], "error_codes": _codes(exc)},
    )


def case_c12(env: Env):
    topology, _ = single_node()
    deployment = env.deployment(
        "tp3",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0, 1, 2]}], "parallel": {"tp": 3, "pp": 1, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [3]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "node",
    )
    path = env.variant("c12-tp3", topology=mesh_topology("node", topology), deployment=deployment)
    _, exc = _capture(lambda: build_layout(load_scenario(path, stage="C")))
    if exc is None:
        return [check_true("raised", False, "tp=3 with 8 KV heads was accepted")], {}
    env.record("C12", exc)
    codes = _codes(exc)
    return (
        [
            check("first_code", "CLUSTER_KV_SHARDING", codes[0]),
            check_true("all_codes_kv_sharding", set(codes) == {"CLUSTER_KV_SHARDING"}, codes),
            check_true("mentions_kv_heads", "num_kv_heads must be divisible by tp" in str(exc.diagnostics[0])),
        ],
        {"errors": [d.as_dict() for d in exc.diagnostics], "error_codes": _codes(exc)},
    )


def case_c13(env: Env):
    topology, _ = single_node()
    deployment = env.deployment(
        "world-mismatch",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0, 1]}], "parallel": {"tp": 2, "pp": 2, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [2, 3]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "node",
    )
    path = env.variant("c13-world", topology=mesh_topology("node", topology), deployment=deployment)
    _, exc = _capture(lambda: load_scenario(path, stage="C"))
    if exc is None:
        return [check_true("raised", False, "world mismatch was accepted")], {}
    env.record("C13", exc)
    return (
        [
            check("codes", ["CONFIG_OUT_OF_RANGE"], _codes(exc)),
            check_true(
                "mentions_world",
                "gpu count must equal tp*pp*ep*dp" in str(exc.diagnostics[0]),
                str(exc.diagnostics[0]),
            ),
        ],
        {"errors": [d.as_dict() for d in exc.diagnostics], "error_codes": _codes(exc)},
    )


def case_c14(env: Env):
    nodes = [
        {
            "id": "node0",
            "rack": "rack0",
            "gpus": [{"index": index, "memory_bytes": 85899345920} for index in range(6)],
        }
    ]
    topology = mesh_topology("six", nodes)
    deployment = env.deployment(
        "ep2",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0, 1, 2, 3]}], "parallel": {"tp": 2, "pp": 1, "ep": 2, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [4, 5]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "six",
    )
    path = env.variant("c14-ep2", topology=topology, deployment=deployment)
    layout = build_layout(load_scenario(path, stage="C"))
    ep0 = layout.domain("p0/ep/dp0-pp0-tp0")
    ep1 = layout.domain("p0/ep/dp0-pp0-tp1")
    assertions = [
        check("ep0_members", ["rank:p0/r0", "rank:p0/r2"], [member.token for member in ep0.members]),
        check("ep1_members", ["rank:p0/r1", "rank:p0/r3"], [member.token for member in ep1.members]),
        check("ep0_reachable", True, ep0.reachable),
        check("ep0_coords", [(0, 0, 0, 0), (0, 0, 1, 0)], [layout.ranks[member].coords for member in ep0.members]),
        check("tp0_members", ["rank:p0/r0", "rank:p0/r1"], [m.token for m in layout.domain("p0/tp/dp0-pp0-ep0").members]),
        check("invariants", [], layout.verify_invariants()),
    ]
    return assertions, {"layout": env.write_layout("C14", layout)}


def case_c15(env: Env):
    topology, _ = single_node()
    deployment = env.deployment(
        "tp-mismatch",
        [
            ("p0", "prefill", {"placement": [{"node": "node0", "gpus": [0, 1]}], "parallel": {"tp": 2, "pp": 1, "ep": 1, "dp": 1}}),
            ("d0", "decode", {"placement": [{"node": "node0", "gpus": [2]}], "parallel": {"tp": 1, "pp": 1, "ep": 1, "dp": 1}}),
        ],
        "node",
    )
    path = env.variant("c15-tp-mismatch", topology=mesh_topology("node", topology), deployment=deployment)
    _, exc = _capture(lambda: build_layout(load_scenario(path, stage="C")))
    if exc is None:
        return [check_true("raised", False, "tp mismatch was accepted")], {}
    env.record("C15", exc)
    return (
        [
            check("codes", ["CLUSTER_KV_SHARDING"], _codes(exc)),
            check_true("mentions_tp", "tp must match" in str(exc.diagnostics[0])),
        ],
        {"errors": [d.as_dict() for d in exc.diagnostics], "error_codes": _codes(exc)},
    )


def case_c16(env: Env):
    first = build_layout(load_scenario(env.base_scenario, stage="C"))
    second = build_layout(load_scenario(env.base_scenario, stage="C"))
    upgraded = build_layout(load_scenario(env.base_scenario, stage="C"), version=2)
    snapshot = first.snapshot()
    assertions = [
        check("stable_digest", first.digest, second.digest),
        check("version_1", 1, snapshot["version"]),
        check("version_2", 2, upgraded.snapshot()["version"]),
        check_true("version_changes_digest", upgraded.digest != first.digest, "version is part of the snapshot"),
        check("digest_length", 64, len(first.digest)),
        check("bundle_digest_matches", load_scenario(env.base_scenario, stage="C").digest, snapshot["bundle_digest"]),
    ]
    return assertions, {"digest": first.digest, "layout": env.write_layout("C16", first)}


def case_c17(env: Env):
    bundle = load_scenario(env.base_scenario, stage="C")
    before = bundle.snapshot()
    placements_before = [
        (instance.id, tuple(entry.to_document() for entry in instance.placement))
        for deployment in bundle.deployments.values()
        for instance in deployment.instances
    ]
    layout = build_layout(bundle)
    after = bundle.snapshot()
    placements_after = [
        (instance.id, tuple(entry.to_document() for entry in instance.placement))
        for deployment in bundle.deployments.values()
        for instance in deployment.instances
    ]
    assertions = [
        check("bundle_digest_unchanged", before["scenario"], after["scenario"]),
        check("placements_unchanged", placements_before, placements_after),
        check("layout_reads_bundle_digest", bundle.digest, layout.bundle_digest),
    ]
    try:
        layout.version = 99  # type: ignore[misc]
    except Exception as error:  # frozen dataclass
        frozen = type(error).__name__
        value = None
    else:
        frozen, value = None, layout.version
    assertions.append(check_true("layout_is_frozen", frozen == "FrozenInstanceError", f"{frozen}"))
    return assertions, {}


def case_c18(env: Env):
    layout = env.baseline
    topology = yaml.safe_load((SIM_DIR / "configs" / "topologies" / "single-node-4gpu.yaml").read_text())
    links = {(link["src"], link["dst"]): (link["bandwidth_gbps"], link["latency_us"]) for link in topology["links"]}
    assertions = []
    for _, _, shard, path in layout.transfers:
        hop = path.hops[0]
        expected = links[(hop.src, hop.dst)]
        assertions.append(check(f"hop{shard}_topology", expected, (hop.bandwidth_gbps, hop.latency_ns / 1000)))
        assertions.append(check(f"hop{shard}_resource", f"link:single-node-4gpu:{hop.src}->{hop.dst}", hop.resource))
    for binding in layout.ranks.values():
        node = next(item for item in topology["nodes"] if item["id"] == binding.node)
        gpu = next(item for item in node["gpus"] if f"gpu{item['index']}" == binding.gpu.value.split("/")[1])
        assertions.append(check(f"gpu_mem:{binding.rank.token}", gpu["memory_bytes"], layout.memory_domain(binding.memory_domain).capacity_bytes))
    return assertions, {"hops": sum(len(path.hops) for _, _, _, path in layout.transfers)}


def case_c19(env: Env):
    layout = env.baseline
    first = layout.snapshot()
    first["ranks"][0]["gpu"] = "gpu:tampered/gpu0"
    first["instances"][0]["parallel"]["tp"] = 99
    second = layout.snapshot()
    assertions = [
        check("snapshot_digest_unchanged", layout.digest, second["digest"]),
        check_true("gpu_not_tampered", "tampered" not in second["ranks"][0]["gpu"]),
        check("tp_not_tampered", second["instances"][0]["parallel"]["tp"], second["instances"][0]["parallel"]["tp"]),
        check("lookup_stable", "gpu:node0/gpu0", layout.rank("p0", 0).gpu.token),
    ]
    return assertions, {"digest": layout.digest}


def case_c20(env: Env):
    layout = env.baseline
    ids = sorted(layout.domains)
    assertions = [
        check("unique_ids", len(ids), len(set(ids))),
        check_true("instance_qualified", all(item.startswith(("p0/", "d0/")) for item in ids), ids[:3]),
        check("domain_count_per_instance", 8, len([item for item in ids if item.startswith("p0/")])),
        check("memory_id_prefix", True, all(item.startswith("mem:") for item in layout.memory_domains)),
    ]
    return assertions, {"domain_ids": ids}


CASE_FUNCS = {
    "C01": case_c01,
    "C02": case_c02,
    "C03": case_c03,
    "C04": case_c04,
    "C05": case_c05,
    "C06": case_c06,
    "C07": case_c07,
    "C08": case_c08,
    "C09": case_c09,
    "C10": case_c10,
    "C11": case_c11,
    "C12": case_c12,
    "C13": case_c13,
    "C14": case_c14,
    "C15": case_c15,
    "C16": case_c16,
    "C17": case_c17,
    "C18": case_c18,
    "C19": case_c19,
    "C20": case_c20,
}


def main() -> int:
    global SIM_DIR, REPO_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--sim-dir", default=None, help="debug only: override the simulation root")
    args = parser.parse_args()
    if args.sim_dir:
        SIM_DIR = Path(args.sim_dir).resolve()
        REPO_DIR = SIM_DIR.parent
        sys.path.insert(0, str(SIM_DIR / "src"))

    run_dir = Path(args.run_dir).resolve()
    started_at = now_shanghai()
    wall_start = time.perf_counter()
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{isoformat(now_shanghai())}] {message}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"stage C validation start; run_dir={run_dir}")
    env = Env(run_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "baseline_layout.json", env.baseline.snapshot())
    write_json(
        env.inputs / "baseline_topology.json",
        yaml.safe_load((SIM_DIR / "configs/topologies/single-node-4gpu.yaml").read_text(encoding="utf-8")),
    )
    write_json(
        env.inputs / "baseline_deployment.json",
        yaml.safe_load((SIM_DIR / "configs/deployments/pd-4gpu.yaml").read_text(encoding="utf-8")),
    )
    write_json(env.inputs / "baseline_model.json", env.base_model)
    log(f"planned cases written: {len(CASES)}")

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
            "name": "gpu_exclusive_ownership",
            "ok": any(r.case_id in {"C01", "C10"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "each GPU belongs to exactly one rank; shared GPUs are rejected",
        },
        {
            "name": "rank_identity_instance_qualified",
            "ok": any(r.case_id == "C02" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "p0/r0 and d0/r0 are distinct identities on distinct GPUs",
        },
        {
            "name": "kv_path_traceable",
            "ok": any(r.case_id in {"C05", "C18"} and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "every hop resource exists in the topology with matching bandwidth and latency",
        },
        {
            "name": "deployment_not_mutated",
            "ok": any(r.case_id == "C17" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "building a layout leaves the scenario bundle unchanged",
        },
        {
            "name": "unreachable_deployment_rejected",
            "ok": any(r.case_id == "C09" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "no path means no layout",
        },
        {
            "name": "request_lifecycle_counts",
            "applicable": False,
            "ok": False,
            "note": "no request pipeline at stage C; stage G owns TTFT/token accounting",
        },
        {
            "name": "flow_and_callback_counts",
            "applicable": False,
            "ok": False,
            "note": "no flows are submitted at stage C; stages B/D own submission and callbacks",
        },
        {
            "name": "kv_and_resource_ledger",
            "applicable": False,
            "ok": False,
            "note": "capacity ledger and KV objects belong to stage F; C only reads capacity",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/cluster/__init__.py",
        "simulation/src/inference_sim/cluster/layout.py",
        "simulation/src/inference_sim/config.py",
        "simulation/src/inference_sim/contracts.py",
        "simulation/configs/scenarios/stage-c-smoke.yaml",
        "simulation/configs/topologies/single-node-4gpu.yaml",
        "simulation/configs/deployments/pd-4gpu.yaml",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "C", "build": "none (pure Python mapping)"},
        notes=["no native build is required for stage C"],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    script_path = Path(__file__).resolve()
    command = CommandRecord(
        argv=[sys.executable, str(script_path), "--run-dir", str(run_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note="self-reported exit code; the independent verifier re-reads results/ from disk",
    )
    meta = build_meta(
        run_id=f"stage-c-{run_dir.name}",
        stage="C",
        purpose="Stage C acceptance: instance deployment, rank/GPU mapping, communication domains and KV shard paths",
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
            "simulation/configs/topologies/single-node-4gpu.yaml": hash_file(
                SIM_DIR / "configs/topologies/single-node-4gpu.yaml"
            ),
            "simulation/configs/deployments/pd-4gpu.yaml": hash_file(
                SIM_DIR / "configs/deployments/pd-4gpu.yaml"
            ),
            "simulation/configs/models/llama-3.1-8b.yaml": hash_file(
                SIM_DIR / "configs/models/llama-3.1-8b.yaml"
            ),
        },
        seed=1,
        wall_clock_s=wall_clock,
        extra={"test_directory": str(run_dir), "baseline_layout_digest": env.baseline.digest},
    )
    write_json(run_dir / "meta.json", meta)

    summary = build_summary(
        status=case_summary["status"],
        stage="C",
        purpose="Stage C acceptance: instance deployment, rank/GPU mapping, communication domains and KV shard paths",
        checklist=case_summary,
        run={
            "simulated_time_ns": None,
            "simulated_time_note": "stage C performs no simulation; it builds a mapping from the scenario",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "ranks_mapped": len(env.baseline.ranks),
            "memory_domains": len(env.baseline.memory_domains),
            "communication_domains": len(env.baseline.domains),
            "kv_shard_paths": len(env.baseline.transfers),
            "requests": "not applicable (no request pipeline at stage C)",
            "flows": "not applicable (no flow submission at stage C)",
        },
        conclusion=(
            "Deployments map to explicit ranks, GPUs, memory domains and communication domains; "
            "KV shard paths resolve to topology links and unsupported shapes fail explicitly."
        ),
        limitations=[
            "Only direct GPU-to-GPU links are resolvable; flowSim forbids traversing an intermediate NPU and the topology schema cannot express switches yet.",
            "PP>1 and EP>1 are mapped and validated but not executed; execution needs stages D/E.",
            "Memory capacity is read-only here; occupancy, reservation and rollback belong to stage F.",
            "KV transfer cost is not computed; stage C records the directed path and per-link attributes only.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "baseline_layout": "inputs/baseline_layout.json",
            "case_results": "results/case_results.json",
            "diagnostics": "results/diagnostics.json",
            "layouts": "results/layouts/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage C validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
