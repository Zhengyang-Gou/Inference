#!/usr/bin/env python
"""Independent re-computation of the stage A acceptance record.

This script deliberately does *not* import ``inference_sim``: it re-reads the
artifacts from disk with the standard library only and recomputes every count,
hash, event-log invariant and summary accounting identity.  Its purpose is to
make "exit code 0" insufficient on its own.

Usage:
    python verify_stage_a.py --run-dir <test dir> --repo <repo root> \
        --harness-exit-code <int>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

EXPECTED_CASES = 27
TERMINAL_KINDS = {"request_finish", "request_cancel", "timeout"}
CLASS_OF_KIND = {
    "run_start": "READY",
    "run_end": "SETTLE",
    "request_arrival": "READY",
    "binding_commit": "DECIDE",
    "batch_start": "DECIDE",
    "compute_complete": "SETTLE",
    "collective_submit": "DECIDE",
    "collective_complete": "SETTLE",
    "layer_kv_ready": "READY",
    "kv_transfer_start": "DECIDE",
    "kv_transfer_complete": "SETTLE",
    "decode_ready": "READY",
    "token_emit": "SETTLE",
    "request_finish": "SETTLE",
    "request_cancel": "SETTLE",
    "timeout": "READY",
    "flow_submit": "DECIDE",
    "flow_complete": "SETTLE",
    "resource_reserve": "DECIDE",
    "resource_commit": "DECIDE",
    "resource_release": "SETTLE",
    "resource_ready": "READY",
}


def load(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(document) -> str:
    payload = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check(name: str, ok: bool, detail="") -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def verify_event_log(path: Path) -> dict:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    problems = []
    last_time = 0
    terminal_seen: dict[str, str] = {}
    for index, record in enumerate(records):
        if record.get("seq") != index:
            problems.append(f"seq {record.get('seq')} != {index}")
        timestamp = record.get("sim_time_ns")
        if not isinstance(timestamp, int) or timestamp < 0:
            problems.append(f"seq {index}: invalid timestamp {timestamp!r}")
            continue
        if index and timestamp < last_time:
            problems.append(f"seq {index}: time went backwards")
        last_time = timestamp
        cause = record.get("cause_seq")
        if cause is not None and not (isinstance(cause, int) and 0 <= cause < index):
            problems.append(f"seq {index}: bad cause_seq {cause!r}")
        kind = record.get("kind")
        expected_class = CLASS_OF_KIND.get(kind)
        if expected_class is None:
            problems.append(f"seq {index}: unknown kind {kind!r}")
        elif record.get("event_class") != expected_class:
            problems.append(
                f"seq {index}: class {record.get('event_class')!r} != {expected_class!r}"
            )
        if kind in TERMINAL_KINDS:
            request = record.get("request")
            if request in terminal_seen:
                problems.append(f"request {request} has two terminal events")
            terminal_seen[request] = kind
    return {
        "path": str(path),
        "records": len(records),
        "problems": problems,
        "terminal_requests": len(terminal_seen),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--harness-exit-code", type=int, required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    repo = Path(args.repo).resolve()
    checks: list[dict] = []
    notes: dict = {}

    summary = load(run_dir / "summary.json")
    meta = load(run_dir / "meta.json")
    manifest = load(run_dir / "source_manifest.json")
    planned = load(run_dir / "inputs" / "planned_cases.json")
    cases = load(run_dir / "results" / "case_results.json")
    diagnostics = load(run_dir / "results" / "diagnostics.json")
    snapshot = load(run_dir / "inputs" / "scenario_snapshot.json")

    checks.append(check("harness_exit_code_zero", args.harness_exit_code == 0, args.harness_exit_code))
    checks.append(check("planned_case_count", len(planned) == EXPECTED_CASES, len(planned)))
    checks.append(check("result_count_matches_plan", len(cases) == len(planned), len(cases)))
    checks.append(
        check(
            "every_planned_case_executed",
            all(item.get("executed") is True for item in cases),
            [item["case_id"] for item in cases if not item.get("executed")],
        )
    )
    statuses = {item["case_id"]: item["result"]["status"] for item in cases if item.get("executed")}
    checks.append(
        check(
            "every_case_passed",
            all(status == "passed" for status in statuses.values()),
            {key: value for key, value in statuses.items() if value != "passed"},
        )
    )

    assertion_total = 0
    assertion_passed = 0
    assertion_problems = []
    for item in cases:
        if not item.get("executed"):
            continue
        result = item["result"]
        assertions = result.get("assertions", [])
        assertion_total += len(assertions)
        assertion_passed += sum(1 for assertion in assertions if assertion.get("passed"))
        if result.get("assertions_total") != len(assertions):
            assertion_problems.append(f"{item['case_id']}: assertions_total mismatch")
        if not assertions:
            assertion_problems.append(f"{item['case_id']}: no assertions recorded")
        for assertion in assertions:
            if not assertion.get("passed"):
                assertion_problems.append(f"{item['case_id']}: {assertion.get('name')} failed")
    checks.append(check("assertions_present", assertion_total >= 100, assertion_total))
    checks.append(check("assertions_all_passed", assertion_total == assertion_passed, assertion_problems))

    checklist = summary["checklist"]
    checks.append(
        check(
            "planned_equals_executed_plus_pending",
            checklist["planned"] == checklist["executed"] + checklist["not_executed"],
            {"planned": checklist["planned"], "executed": checklist["executed"], "not_executed": checklist["not_executed"]},
        )
    )
    checks.append(
        check(
            "executed_equals_passed_failed_skipped",
            checklist["executed"]
            == checklist["passed"] + checklist["failed"] + checklist["skipped"],
            checklist,
        )
    )
    checks.append(check("no_failed_or_skipped", checklist["failed"] == 0 and checklist["skipped"] == 0, checklist))
    checks.append(check("no_pending_cases", checklist["not_executed"] == 0, checklist["not_executed_cases"]))
    checks.append(check("summary_consistent_flag", checklist["consistent"] is True, checklist))
    checks.append(check("summary_status_passed", summary["status"] == "passed", summary["status"]))
    checks.append(check("no_status_downgrade", "status_downgrade_reason" not in summary, summary.get("status_downgrade_reason")))
    checks.append(
        check(
            "applicable_invariants_ok",
            all(
                (not item["applicable"]) or item["ok"]
                for item in summary["invariants"].values()
            ),
            {key: item for key, item in summary["invariants"].items() if item["applicable"] and not item["ok"]},
        )
    )
    checks.append(
        check(
            "non_applicable_invariants_declared",
            all(
                item.get("note")
                for item in summary["invariants"].values()
                if not item["applicable"]
            ),
            [key for key, item in summary["invariants"].items() if not item["applicable"]],
        )
    )

    # Planned expectations must be backed by the recorded diagnostics.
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
    checks.append(
        check(
            "expected_diagnostic_codes_match",
            not expectation_problems,
            expectation_problems,
        )
    )
    checks.append(
        check(
            "negative_diagnostics_recorded",
            len(diagnostics) >= 12 and all(entries for entries in diagnostics.values()),
            {key: len(value) for key, value in diagnostics.items()},
        )
    )

    event_logs = []
    for name in ("event_log_recording.jsonl", "event_log_tick_order.jsonl"):
        path = run_dir / "results" / name
        if not path.is_file():
            checks.append(check(f"event_log_present:{name}", False, "missing"))
            continue
        event_logs.append(verify_event_log(path))
    checks.append(
        check(
            "event_logs_structurally_valid",
            bool(event_logs) and all(not item["problems"] for item in event_logs),
            event_logs,
        )
    )

    # Inputs: recompute SHA-256 for every path recorded in meta.json.
    input_problems = []
    for relative, expected in meta["inputs"].items():
        path = repo / relative
        if not path.is_file():
            input_problems.append(f"{relative}: missing")
            continue
        actual = sha256_file(path)
        if actual != expected:
            input_problems.append(f"{relative}: {actual} != {expected}")
    checks.append(check("meta_input_hashes", not input_problems, input_problems))
    checks.append(check("meta_input_count", len(meta["inputs"]) == 7, len(meta["inputs"])))

    digest = canonical_digest(snapshot)
    checks.append(check("scenario_snapshot_digest", digest == meta["scenario_digest"], digest))
    checks.append(check("meta_seed", meta["seed"] == snapshot["scenario"]["seed"], meta["seed"]))
    checks.append(check("meta_stage", meta["stage"] == "A" and snapshot["stage"] == "A", meta["stage"]))

    manifest_problems = []
    for relative, expected in manifest["source_hashes"].items():
        path = repo / relative
        if not path.is_file():
            manifest_problems.append(f"{relative}: missing")
            continue
        if sha256_file(path) != expected:
            manifest_problems.append(f"{relative}: hash mismatch")
    checks.append(check("source_manifest_hashes", not manifest_problems, manifest_problems))
    checks.append(check("source_manifest_head", len(manifest["git_head"]) == 40, manifest["git_head"]))

    started = datetime.fromisoformat(meta["started_at"])
    finished = datetime.fromisoformat(meta["finished_at"])
    checks.append(check("time_order", finished >= started, [meta["started_at"], meta["finished_at"]]))
    checks.append(check("wall_clock_positive", meta["wall_clock_s"] > 0, meta["wall_clock_s"]))
    checks.append(
        check(
            "run_dir_matches_start_date",
            run_dir.name.startswith(meta["started_at"][:10]),
            [run_dir.name, meta["started_at"]],
        )
    )

    all_ok = all(item["ok"] for item in checks)
    report = {
        "status": "passed" if all_ok else "failed",
        "checks": checks,
        "checks_total": len(checks),
        "checks_passed": sum(1 for item in checks if item["ok"]),
        "checks_failed": [item["name"] for item in checks if not item["ok"]],
        "event_logs": event_logs,
        "assertions_total": assertion_total,
        "assertions_passed": assertion_passed,
        "harness_exit_code": args.harness_exit_code,
        "notes": "Recomputed from results/ on disk without importing inference_sim.",
    }
    (run_dir / "results" / "independent_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Attach the real process exit code and the audit verdict to the record.
    meta["commands"][0]["exit_code"] = args.harness_exit_code
    meta["exit_statuses"] = [args.harness_exit_code]
    meta["independent_verification"] = {
        "script": "scripts/verify_stage_a.py",
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "report": "results/independent_check.json",
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary["independent_verification"] = meta["independent_verification"]
    if not all_ok:
        summary["status"] = "failed"
        summary["status_downgrade_reason"] = "independent verification failed"
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "failed": report["checks_failed"],
    }, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
