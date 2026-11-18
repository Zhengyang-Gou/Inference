#!/usr/bin/env python
"""Independent recomputation of the stage C acceptance record.

Standard library only. It re-derives the baseline mapping from the recorded
deployment/topology JSON copies and compares it with the layout snapshot the
harness produced: local rank -> coords -> GPU, TP/EP domain membership, KV shard
paths, per-link attributes, digest, and the expected diagnostics.

Usage:
    python verify_stage_c.py --run-dir <test dir> --repo <repo root> \
        --harness-exit-code <int>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path

EXPECTED_CASES = 20
FAILURE_CASES = {"C09", "C10", "C11", "C12", "C13", "C15"}


def load(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(name: str, ok: bool, detail="") -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def ceil_fraction(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


def coords_of(shape: tuple[int, int, int, int], local_rank: int) -> tuple[int, int, int, int]:
    dp_count, pp_count, ep_count, tp_count = shape
    tp = local_rank % tp_count
    rest = local_rank // tp_count
    ep = rest % ep_count
    rest //= ep_count
    pp = rest % pp_count
    dp = rest // pp_count
    return (dp, pp, ep, tp)


def local_rank_of(shape: tuple[int, int, int, int], coords: tuple[int, int, int, int]) -> int:
    dp_count, pp_count, ep_count, tp_count = shape
    dp, pp, ep, tp = coords
    return ((dp * pp_count + pp) * ep_count + ep) * tp_count + tp


def digest_of(snapshot: dict) -> str:
    document = {key: value for key, value in snapshot.items() if key != "digest"}
    payload = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--harness-exit-code", type=int, required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    repo = Path(args.repo).resolve()
    checks: list[dict] = []

    summary = load(run_dir / "summary.json")
    meta = load(run_dir / "meta.json")
    manifest = load(run_dir / "source_manifest.json")
    planned = load(run_dir / "inputs" / "planned_cases.json")
    cases = load(run_dir / "results" / "case_results.json")
    diagnostics = load(run_dir / "results" / "diagnostics.json")
    baseline = load(run_dir / "inputs" / "baseline_layout.json")
    topology = load(run_dir / "inputs" / "baseline_topology.json")
    deployment = load(run_dir / "inputs" / "baseline_deployment.json")
    model = load(run_dir / "inputs" / "baseline_model.json")

    checks.append(check("harness_exit_code_zero", args.harness_exit_code == 0, args.harness_exit_code))
    checks.append(check("planned_case_count", len(planned) == EXPECTED_CASES, len(planned)))
    checks.append(check("result_count_matches_plan", len(cases) == len(planned), len(cases)))
    checks.append(
        check(
            "every_case_executed",
            all(item.get("executed") is True for item in cases),
            [item["case_id"] for item in cases if not item.get("executed")],
        )
    )
    statuses = {item["case_id"]: item["result"]["status"] for item in cases if item.get("executed")}
    checks.append(
        check("every_case_passed", all(value == "passed" for value in statuses.values()),
              {key: value for key, value in statuses.items() if value != "passed"})
    )
    assertion_total = 0
    assertion_failed = []
    for item in cases:
        assertions = item.get("result", {}).get("assertions", [])
        assertion_total += len(assertions)
        for assertion in assertions:
            if not assertion.get("passed"):
                assertion_failed.append(f"{item['case_id']}:{assertion.get('name')}")
    checks.append(check("assertions_present", assertion_total >= 80, assertion_total))
    checks.append(check("assertions_all_passed", not assertion_failed, assertion_failed))

    checklist = summary["checklist"]
    checks.append(
        check(
            "planned_equals_executed_plus_pending",
            checklist["planned"] == checklist["executed"] + checklist["not_executed"],
            checklist,
        )
    )
    checks.append(check("summary_status_passed", summary["status"] == "passed", summary["status"]))
    checks.append(
        check(
            "applicable_invariants_ok",
            all((not item["applicable"]) or item["ok"] for item in summary["invariants"].values()),
            {k: v for k, v in summary["invariants"].items() if v["applicable"] and not v["ok"]},
        )
    )

    # ---- independent rank mapping ---------------------------------------- #
    shape = (1, 1, 1, 2)  # baseline deployment: tp=2, pp=ep=dp=1
    rank_docs = {item["rank"]: item for item in baseline["ranks"]}
    memory_docs = {item["id"]: item for item in baseline["memory_domains"]}
    nodes = {node["id"]: node for node in topology["nodes"]}
    gpu_index = {}
    for node in topology["nodes"]:
        for gpu in node["gpus"]:
            gpu_index[f"{node['id']}/gpu{gpu['index']}"] = (node["id"], node["rack"], gpu["memory_bytes"])

    mapping_problems = []
    for instance in deployment["instances"]:
        gpus = [f"{entry['node']}/gpu{index}" for entry in instance["placement"] for index in entry["gpus"]]
        if len(gpus) != shape[0] * shape[1] * shape[2] * shape[3]:
            mapping_problems.append(f"{instance['id']}: fixture shape assumption broken")
            continue
        for local_rank, gpu in enumerate(gpus):
            rank_token = f"rank:{instance['id']}/r{local_rank}"
            record = rank_docs.get(rank_token)
            if record is None:
                mapping_problems.append(f"{rank_token} missing from snapshot")
                continue
            expected_coords = dict(zip(("dp", "pp", "ep", "tp"), coords_of(shape, local_rank)))
            if record["coords"] != expected_coords:
                mapping_problems.append(f"{rank_token} coords {record['coords']} != {expected_coords}")
            if record["gpu"] != f"gpu:{gpu}":
                mapping_problems.append(f"{rank_token} gpu {record['gpu']} != gpu:{gpu}")
            node_id, rack, capacity = gpu_index[gpu]
            if (record["node"], record["rack"]) != (node_id, rack):
                mapping_problems.append(f"{rank_token} node/rack mismatch")
            memory = memory_docs.get(record["memory_domain"])
            if memory is None:
                mapping_problems.append(f"{rank_token} memory domain missing")
            else:
                if memory["capacity_bytes"] != capacity:
                    mapping_problems.append(f"{rank_token} memory capacity {memory['capacity_bytes']} != {capacity}")
                if memory["gpu"] != record["gpu"] or memory["instance"] != instance["id"]:
                    mapping_problems.append(f"{rank_token} memory ownership mismatch")
    checks.append(check("rank_mapping_recomputed", not mapping_problems, mapping_problems))

    # ---- TP/EP domain membership ----------------------------------------- #
    domain_docs = {item["id"]: item for item in baseline["domains"]}
    domain_problems = []
    for instance in deployment["instances"]:
        world = shape[0] * shape[1] * shape[2] * shape[3]
        expected_world = [
            f"rank:{instance['id']}/r{index}" for index in range(world)
        ]
        world_domain = domain_docs.get(f"{instance['id']}/world/all")
        if world_domain is None or world_domain["members"] != expected_world:
            domain_problems.append(f"{instance['id']} world domain membership mismatch")
        tp_members = [
            f"rank:{instance['id']}/r{local_rank_of(shape, (0, 0, 0, tp))}"
            for tp in range(shape[3])
        ]
        tp_domain = domain_docs.get(f"{instance['id']}/tp/dp0-pp0-ep0")
        if tp_domain is None or tp_domain["members"] != tp_members:
            domain_problems.append(f"{instance['id']} tp domain mismatch")
        elif not tp_domain["reachable"]:
            domain_problems.append(f"{instance['id']} tp domain unreachable")
    checks.append(check("domain_membership_recomputed", not domain_problems, domain_problems))

    # ---- KV shard paths --------------------------------------------------- #
    links = {(link["src"], link["dst"]): link for link in topology["links"]}
    transfer_docs = baseline["kv_transfers"]
    path_problems = []
    if len(transfer_docs) != shape[3]:
        path_problems.append(f"expected {shape[3]} shard transfers, got {len(transfer_docs)}")
    by_id = {item["id"]: item for item in deployment["instances"]}
    p_gpus = [f"{entry['node']}/gpu{index}" for entry in by_id["p0"]["placement"] for index in entry["gpus"]]
    d_gpus = [f"{entry['node']}/gpu{index}" for entry in by_id["d0"]["placement"] for index in entry["gpus"]]
    for index, transfer in enumerate(transfer_docs):
        path = transfer["path"]
        expected_src = f"gpu:{p_gpus[index]}"
        expected_dst = f"gpu:{d_gpus[index]}"
        if path["src"] != expected_src or path["dst"] != expected_dst:
            path_problems.append(f"shard {index} endpoints {path['src']}->{path['dst']}")
            continue
        if len(path["hops"]) != 1:
            path_problems.append(f"shard {index} expects exactly one hop")
            continue
        hop = path["hops"][0]
        link = links.get((hop["src"], hop["dst"]))
        if link is None:
            path_problems.append(f"shard {index} hop is not a topology link")
            continue
        expected_latency = ceil_fraction(Fraction(str(link["latency_us"])) * 1000)
        expected_bytes = Fraction(str(link["bandwidth_gbps"])) * Fraction(1, 8)
        if hop["latency_ns"] != expected_latency:
            path_problems.append(f"shard {index} latency {hop['latency_ns']} != {expected_latency}")
        if Fraction(str(hop["bytes_per_ns"])) != expected_bytes:
            path_problems.append(f"shard {index} bandwidth {hop['bytes_per_ns']} != {expected_bytes}")
        node_src = hop["src"].split("/")[0]
        node_dst = hop["dst"].split("/")[0]
        rack_src = nodes[node_src]["rack"]
        rack_dst = nodes[node_dst]["rack"]
        if path["cross_node"] != (node_src != node_dst):
            path_problems.append(f"shard {index} cross_node flag mismatch")
        if path["cross_rack"] != (rack_src != rack_dst):
            path_problems.append(f"shard {index} cross_rack flag mismatch")
    checks.append(check("kv_paths_recomputed", not path_problems, path_problems))

    # ---- digest and versions --------------------------------------------- #
    checks.append(check("snapshot_digest", baseline["digest"] == digest_of(baseline), baseline["digest"]))
    checks.append(check("snapshot_version", baseline["version"] == 1, baseline["version"]))
    checks.append(
        check(
            "snapshot_memory_domains",
            len(baseline["memory_domains"]) == sum(len(node["gpus"]) for node in topology["nodes"]),
            len(baseline["memory_domains"]),
        )
    )

    # ---- negative cases produced diagnostics ------------------------------ #
    expectation_problems = []
    for plan in planned:
        expectation = plan.get("expectation", "pass")
        if not expectation.startswith("error:"):
            continue
        expected_code = expectation.split(":", 1)[1]
        observed = diagnostics.get(plan["case_id"], [])
        codes = [item["code"] for item in observed]
        if expected_code not in codes:
            expectation_problems.append(f"{plan['case_id']}: expected {expected_code}, got {codes}")
    checks.append(check("expected_diagnostic_codes", not expectation_problems, expectation_problems))
    checks.append(
        check(
            "failure_cases_have_diagnostics",
            all(case_id in diagnostics and diagnostics[case_id] for case_id in FAILURE_CASES),
            sorted(diagnostics),
        )
    )
    layout_files = {path.stem for path in (run_dir / "results" / "layouts").glob("*.json")}
    checks.append(
        check(
            "no_layout_for_failed_cases",
            not (FAILURE_CASES & layout_files),
            sorted(FAILURE_CASES & layout_files),
        )
    )

    # ---- source identity and inputs -------------------------------------- #
    input_problems = []
    for relative, expected_hash in meta["inputs"].items():
        path = repo / relative
        if not path.is_file():
            input_problems.append(f"{relative}: missing")
        elif sha256_file(path) != expected_hash:
            input_problems.append(f"{relative}: hash mismatch")
    checks.append(check("meta_input_hashes", not input_problems, input_problems))
    manifest_problems = []
    for relative, expected_hash in manifest["source_hashes"].items():
        path = repo / relative
        if not path.is_file():
            manifest_problems.append(f"{relative}: missing")
        elif sha256_file(path) != expected_hash:
            manifest_problems.append(f"{relative}: hash mismatch")
    checks.append(check("source_manifest_hashes", not manifest_problems, manifest_problems))

    started = datetime.fromisoformat(meta["started_at"])
    finished = datetime.fromisoformat(meta["finished_at"])
    checks.append(check("time_order", finished >= started, [meta["started_at"], meta["finished_at"]]))
    checks.append(check("run_dir_matches_start_date", run_dir.name.startswith(meta["started_at"][:10]), run_dir.name))
    checks.append(
        check(
            "model_kv_heads",
            model["num_kv_heads"] % shape[3] == 0,
            {"num_kv_heads": model["num_kv_heads"], "tp": shape[3]},
        )
    )

    all_ok = all(item["ok"] for item in checks)
    report = {
        "status": "passed" if all_ok else "failed",
        "checks": checks,
        "checks_total": len(checks),
        "checks_passed": sum(1 for item in checks if item["ok"]),
        "checks_failed": [item["name"] for item in checks if not item["ok"]],
        "assertions_total": assertion_total,
        "harness_exit_code": args.harness_exit_code,
        "notes": "Recomputed from results/ and recorded JSON copies without importing inference_sim.",
    }
    (run_dir / "results" / "independent_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    meta["commands"][0]["exit_code"] = args.harness_exit_code
    meta["exit_statuses"] = [args.harness_exit_code]
    meta["independent_verification"] = {
        "script": "scripts/verify_stage_c.py",
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "report": "results/independent_check.json",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary["independent_verification"] = meta["independent_verification"]
    if not all_ok:
        summary["status"] = "failed"
        summary["status_downgrade_reason"] = "independent verification failed"
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "failed": report["checks_failed"],
    }, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
