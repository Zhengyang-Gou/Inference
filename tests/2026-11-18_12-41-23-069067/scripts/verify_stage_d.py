#!/usr/bin/env python
"""Independent recomputation of the stage D acceptance record.

Standard library only. It re-reads the recorded operation documents and checks
the invariants that do not depend on the harness code: plan shape, dependency
gating, completion on the last flow, tag uniqueness/range, event-log ordering
and the hashes of both shared libraries.

Usage:
    python verify_stage_d.py --run-dir <test dir> --repo <repo root> \
        --harness-exit-code <int>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

EXPECTED_CASES = 18
FAILURE_CASES = {"D13", "D14", "D16"}
EXPECTED_SHAPES = {"D02": 8, "D03": 4, "D04": 4, "D05": 12}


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


def verify_op(document: dict) -> list[str]:
    problems = []
    flows = document.get("flows", [])
    expected = document.get("expected_flows")
    if expected != len(flows):
        problems.append(f"{document['id']}: expected {expected} != recorded {len(flows)}")
    if document.get("completed_flows") != len(flows):
        problems.append(f"{document['id']}: completed {document.get('completed_flows')} != {len(flows)}")
    finishes = [flow.get("finish_ns") for flow in flows]
    if any(value is None for value in finishes):
        problems.append(f"{document['id']}: a flow has no finish time")
        return problems
    if document.get("finish_ns") != max(finishes):
        problems.append(f"{document['id']}: finish {document.get('finish_ns')} != max flow finish {max(finishes)}")
    by_local = {flow["local_flow_id"]: flow for flow in flows}
    for flow in flows:
        if flow.get("submit_ns") is None:
            problems.append(f"{document['id']}: flow {flow['local_flow_id']} never submitted")
            continue
        if flow["submit_ns"] > flow["finish_ns"]:
            problems.append(f"{document['id']}: flow {flow['local_flow_id']} submits after it finishes")
        for parent in flow.get("parents", []):
            parent_flow = by_local.get(parent)
            if parent_flow is None:
                problems.append(f"{document['id']}: parent {parent} missing")
            elif parent_flow.get("finish_ns") is None or flow["submit_ns"] < parent_flow["finish_ns"]:
                problems.append(
                    f"{document['id']}: flow {flow['local_flow_id']} started before parent {parent} finished"
                )
    tags = [flow.get("tag") for flow in flows]
    if any(tag is None or tag <= 0 for tag in tags):
        problems.append(f"{document['id']}: invalid tag")
    if len(set(tags)) != len(tags):
        problems.append(f"{document['id']}: duplicate tags inside one operation")
    if max(tags) > (1 << 31) - 1:
        problems.append(f"{document['id']}: tag exceeds the native 31-bit range")
    if document.get("algorithm") not in ("ring", "pat", "tree", "nvls", "nvls_tree", "algo_-1"):
        problems.append(f"{document['id']}: unexpected algorithm {document.get('algorithm')}")
    return problems


def verify_steps(path: Path) -> list[str]:
    problems = []
    previous = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("clock_after_ns") != record.get("time_ns"):
                problems.append(f"{path.name}: clock mismatch at {record.get('time_ns')}")
            if previous is not None and record["time_ns"] < previous:
                problems.append(f"{path.name}: time went backwards")
            previous = record["time_ns"]
    return problems


def verify_event_log(path: Path) -> tuple[list[str], dict]:
    problems = []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    kinds: dict[str, int] = {}
    last_time = 0
    submit_seq = None
    complete_seq = None
    for index, record in enumerate(records):
        if record.get("seq") != index:
            problems.append(f"{path.name}: seq {record.get('seq')} != {index}")
        time_ns = record.get("sim_time_ns", -1)
        if time_ns < last_time:
            problems.append(f"{path.name}: time went backwards at seq {index}")
        last_time = time_ns
        kind = record.get("kind")
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind == "collective_submit":
            submit_seq = index
        if kind == "collective_complete":
            complete_seq = index
            cause = record.get("cause_seq")
            if cause != submit_seq:
                problems.append(f"{path.name}: completion cause {cause} != submit {submit_seq}")
        if kind in ("collective_submit", "collective_complete") and not record.get("operation"):
            problems.append(f"{path.name}: {kind} without operation identity")
        if kind in ("flow_submit", "flow_complete") and not record.get("flow"):
            problems.append(f"{path.name}: {kind} without flow identity")
    if submit_seq is None or complete_seq is None or submit_seq >= complete_seq:
        problems.append(f"{path.name}: collective submit/completion ordering is broken")
    return problems, kinds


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
    expected_values = load(run_dir / "inputs" / "expected_values.json")
    cases = load(run_dir / "results" / "case_results.json")
    diagnostics = load(run_dir / "results" / "diagnostics.json")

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
        check(
            "every_case_passed",
            all(value == "passed" for value in statuses.values()),
            {key: value for key, value in statuses.items() if value != "passed"},
        )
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

    # Operation documents: shape, gating, completion and tags.
    op_problems = []
    op_files = sorted((run_dir / "results" / "ops").glob("*.json"))
    shapes = {}
    for path in op_files:
        document = load(path)
        op_problems.extend(verify_op(document))
        shapes[path.stem] = len(document["flows"])
    checks.append(check("operations_present", len(op_files) >= 10, len(op_files)))
    checks.append(check("operation_invariants", not op_problems, op_problems))

    expected_shapes = {
        "D02": expected_values["allreduce_2"]["flows"],
        "D03": expected_values["allgather_2"]["flows"],
        "D04": expected_values["reducescatter_2"]["flows"],
        "D05": expected_values["alltoall_4"]["flows"],
    }
    shape_problems = [
        f"{case}: {shapes.get(case)} != {expected}"
        for case, expected in expected_shapes.items()
        if shapes.get(case) != expected
    ]
    checks.append(check("plan_shapes", not shape_problems, shape_problems))

    # Chunk gating across every recorded operation that has edges.
    gating_problems = []
    for path in op_files:
        document = load(path)
        by_local = {flow["local_flow_id"]: flow for flow in document["flows"]}
        for flow in document["flows"]:
            for parent in flow.get("parents", []):
                parent_flow = by_local[parent]
                if flow["submit_ns"] < parent_flow["finish_ns"]:
                    gating_problems.append(f"{document['id']}: {flow['local_flow_id']}<-{parent}")
    checks.append(check("dependency_gating", not gating_problems, gating_problems))

    # Tag uniqueness inside each operation and across the two-group case.
    two_group = [load(path) for path in op_files if path.stem.startswith("D08")]
    if len(two_group) == 2:
        tags = [flow["tag"] for document in two_group for flow in document["flows"]]
        checks.append(check("two_group_disjoint_tags", len(tags) == len(set(tags)), len(tags)))
    else:
        checks.append(check("two_group_disjoint_tags", False, "D08 documents missing"))

    # Steps and event log.
    step_problems = []
    step_files = sorted((run_dir / "results" / "steps").glob("*.jsonl"))
    for path in step_files:
        step_problems.extend(verify_steps(path))
    checks.append(check("step_traces_present", len(step_files) >= 2, len(step_files)))
    checks.append(check("step_traces_monotone", not step_problems, step_problems))

    log_path = run_dir / "results" / "event_log_collective.jsonl"
    if log_path.is_file():
        log_problems, kinds = verify_event_log(log_path)
    else:
        log_problems, kinds = ["missing event log"], {}
    checks.append(check("event_log_valid", not log_problems, log_problems))
    checks.append(
        check(
            "event_log_counts",
            kinds.get("collective_submit") == 1
            and kinds.get("collective_complete") == 1
            and kinds.get("flow_submit") == kinds.get("flow_complete") == 8,
            kinds,
        )
    )

    # Negative cases.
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

    # Library identity and build evidence.
    build_root = repo / "simulation" / "tests" / run_dir.name / "build" / "flowsim" / "simai_flowsim"
    bridge = build_root / "libflowsim_bridge.so"
    plan_lib = build_root / "libsimccl_plan.so"
    checks.append(check("bridge_library_exists", bridge.is_file(), str(bridge)))
    checks.append(check("plan_library_exists", plan_lib.is_file(), str(plan_lib)))
    if bridge.is_file():
        checks.append(check("bridge_hash", sha256_file(bridge) == meta["bridge_sha256"], meta["bridge_sha256"][:16]))
    if plan_lib.is_file():
        checks.append(check("plan_hash", sha256_file(plan_lib) == meta["plan_sha256"], meta["plan_sha256"][:16]))
    build = meta.get("build", {})
    checks.append(check("build_exit_zero", build.get("exit_code") == 0, build))
    build_logs = [run_dir / name for name in meta.get("build_logs", [])]
    checks.append(
        check("build_logs_present", bool(build_logs) and all(path.is_file() for path in build_logs),
              [path.name for path in build_logs])
    )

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

    all_ok = all(item["ok"] for item in checks)
    report = {
        "status": "passed" if all_ok else "failed",
        "checks": checks,
        "checks_total": len(checks),
        "checks_passed": sum(1 for item in checks if item["ok"]),
        "checks_failed": [item["name"] for item in checks if not item["ok"]],
        "assertions_total": assertion_total,
        "operation_shapes": shapes,
        "event_kinds": kinds,
        "harness_exit_code": args.harness_exit_code,
        "notes": "Recomputed from results/ without importing inference_sim.",
    }
    (run_dir / "results" / "independent_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    meta["commands"][0]["exit_code"] = args.harness_exit_code
    meta["exit_statuses"] = [args.harness_exit_code]
    meta["independent_verification"] = {
        "script": "scripts/verify_stage_d.py",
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
