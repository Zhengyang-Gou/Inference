#!/usr/bin/env python
"""Independent recomputation of the stage B acceptance record.

Standard library only; it does not import ``inference_sim``.  It re-reads the
artifacts, recomputes the hand-derived completion times with exact rational
arithmetic, re-checks the clock traces and event logs, and verifies the library
hash that meta.json claims.

Usage:
    python verify_stage_b.py --run-dir <test dir> --repo <repo root> \
        --harness-exit-code <int>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from datetime import datetime

EXPECTED_CASES = 24
SOURCES = {"python", "network", "both"}
TERMINAL = {"request_finish", "request_cancel", "timeout"}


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


def ceil_div(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


def transfer_ns(bytes_: int, gbps: Fraction, latency_us: Fraction) -> int:
    bytes_per_ns = gbps / 8
    return ceil_div(Fraction(bytes_, 1) / bytes_per_ns) + ceil_div(latency_us * 1000)


def verify_steps(path: Path) -> dict:
    problems = []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    previous = None
    for record in records:
        if record.get("clock_after_ns") != record.get("time_ns"):
            problems.append(f"{path.name}: clock_after != time at {record.get('time_ns')}")
        if record.get("clock_before_ns", 0) > record.get("time_ns", 0):
            problems.append(f"{path.name}: advanced before the target instant")
        if record.get("source") not in SOURCES:
            problems.append(f"{path.name}: unknown source {record.get('source')!r}")
        if previous is not None and record["time_ns"] < previous["time_ns"]:
            problems.append(f"{path.name}: time went backwards")
        previous = record
    return {"file": path.name, "steps": len(records), "problems": problems}


def verify_event_log(path: Path) -> dict:
    problems = []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    by_flow_submit: dict[str, int] = {}
    last_time = 0
    terminal_seen: dict[str, str] = {}
    for index, record in enumerate(records):
        if record.get("seq") != index:
            problems.append(f"{path.name}: seq {record.get('seq')} != {index}")
        time_ns = record.get("sim_time_ns")
        if not isinstance(time_ns, int) or time_ns < 0:
            problems.append(f"{path.name}: invalid timestamp at seq {index}")
            continue
        if index and time_ns < last_time:
            problems.append(f"{path.name}: time went backwards at seq {index}")
        last_time = time_ns
        kind = record.get("kind")
        flow = record.get("flow")
        if kind == "flow_submit":
            by_flow_submit[flow] = index
        elif kind == "flow_complete":
            submit_index = by_flow_submit.get(flow)
            if submit_index is None:
                problems.append(f"{path.name}: completion for {flow} without submit")
            elif record.get("cause_seq") != submit_index:
                problems.append(f"{path.name}: completion cause {record.get('cause_seq')} != submit {submit_index}")
        if kind in TERMINAL:
            request = record.get("request")
            if request in terminal_seen:
                problems.append(f"{path.name}: duplicate terminal event for {request}")
            terminal_seen[request] = kind
    return {
        "file": path.name,
        "records": len(records),
        "flows": len(by_flow_submit),
        "problems": problems,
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

    summary = load(run_dir / "summary.json")
    meta = load(run_dir / "meta.json")
    manifest = load(run_dir / "source_manifest.json")
    planned = load(run_dir / "inputs" / "planned_cases.json")
    expected = load(run_dir / "inputs" / "expected_values.json")
    cases = load(run_dir / "results" / "case_results.json")
    abi = load(run_dir / "results" / "abi.json")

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
    checks.append(check("assertions_present", assertion_total >= 100, assertion_total))
    checks.append(check("assertions_all_passed", not assertion_failed, assertion_failed))

    checklist = summary["checklist"]
    checks.append(
        check(
            "planned_equals_executed_plus_pending",
            checklist["planned"] == checklist["executed"] + checklist["not_executed"],
            checklist,
        )
    )
    checks.append(
        check(
            "executed_equals_passed_failed_skipped",
            checklist["executed"] == checklist["passed"] + checklist["failed"] + checklist["skipped"],
            checklist,
        )
    )
    checks.append(check("no_failed_or_skipped", checklist["failed"] == 0 and checklist["skipped"] == 0, checklist))
    checks.append(check("summary_status_passed", summary["status"] == "passed", summary["status"]))
    checks.append(
        check(
            "applicable_invariants_ok",
            all((not item["applicable"]) or item["ok"] for item in summary["invariants"].values()),
            {k: v for k, v in summary["invariants"].items() if v["applicable"] and not v["ok"]},
        )
    )
    checks.append(
        check(
            "non_applicable_invariants_declared",
            all(item.get("note") for item in summary["invariants"].values() if not item["applicable"]),
            [],
        )
    )

    # Hand-derived completions recomputed with exact arithmetic.
    observed = {item["case_id"]: item.get("result", {}).get("observed", {}) for item in cases}
    recomputed = {
        "B04": transfer_ns(100_000, Fraction(800), Fraction(0)),
        "B05": transfer_ns(100_000, Fraction(800), Fraction("0.5")),
        "B06": transfer_ns(0, Fraction(800), Fraction("0.5")),
        "B07": 0,
        "B12": (transfer_ns(100_000, Fraction(800), Fraction(0)), transfer_ns(200_000, Fraction(800), Fraction(0))),
        "B14": transfer_ns(1 << 32, Fraction(8), Fraction(0)),
        "B15": (1 << 40) + transfer_ns(1000, Fraction(8), Fraction(0)),
    }
    checks.append(
        check(
            "hand_values_B04",
            observed.get("B04", {}).get("finish_ns") == recomputed["B04"] == expected["B04"]["finish_ns"],
            [observed.get("B04", {}).get("finish_ns"), recomputed["B04"]],
        )
    )
    checks.append(
        check(
            "hand_values_B05_B06_B07",
            [
                observed.get("B05", {}).get("finish_ns"),
                observed.get("B06", {}).get("finish_ns"),
                observed.get("B07", {}).get("finish_ns"),
            ]
            == [recomputed["B05"], recomputed["B06"], recomputed["B07"]],
            {
                "B05": observed.get("B05", {}).get("finish_ns"),
                "B06": observed.get("B06", {}).get("finish_ns"),
                "B07": observed.get("B07", {}).get("finish_ns"),
            },
        )
    )
    b11 = observed.get("B11", {})
    finishes = b11.get("finishes", {})
    a_finish = finishes.get("1", finishes.get(1))
    b_finish = finishes.get("2", finishes.get(2))
    solo = b11.get("solo_finish")
    checks.append(
        check(
            "contended_two_flow_model",
            [a_finish, b_finish, solo]
            == [
                expected["B11"]["a_finish_ns"],
                expected["B11"]["b_finish_ns"],
                expected["B11"]["solo_finish_ns"],
            ],
            {"a": a_finish, "b": b_finish, "solo": solo},
        )
    )
    checks.append(
        check(
            "independent_paths",
            observed.get("B12", {}).get("finishes", {}).get("1") == recomputed["B12"][0]
            and observed.get("B12", {}).get("finishes", {}).get("2") == recomputed["B12"][1],
            observed.get("B12", {}).get("finishes"),
        )
    )
    checks.append(
        check(
            "wide_byte_and_time",
            observed.get("B14", {}).get("finish_ns") == recomputed["B14"]
            and observed.get("B15", {}).get("finish_ns") == recomputed["B15"],
            [observed.get("B14", {}).get("finish_ns"), observed.get("B15", {}).get("finish_ns")],
        )
    )
    checks.append(
        check(
            "simulated_time_beyond_2^40",
            (summary["run"].get("simulated_time_ns") or 0) >= (1 << 40),
            summary["run"].get("simulated_time_ns"),
        )
    )

    # Flow accounting in every recorded ledger file.
    accounting_problems = []
    flow_files = sorted((run_dir / "results" / "flows").glob("*.json"))
    for path in flow_files:
        payload = load(path)
        stats = payload["stats"]
        ledger = payload["ledger"]
        if stats["submitted"] != stats["completed"] + stats["aborted"]:
            accounting_problems.append(f"{path.name}: submitted != completed + aborted")
        if stats["callbacks"] != stats["completed"]:
            accounting_problems.append(f"{path.name}: callbacks != completed")
        if stats["outstanding"] != 0:
            accounting_problems.append(f"{path.name}: outstanding != 0 after drain")
        if ledger["duplicates"]:
            accounting_problems.append(f"{path.name}: duplicate completions {ledger['duplicates']}")
        if ledger["errors"]:
            accounting_problems.append(f"{path.name}: ledger errors {ledger['errors']}")
        if ledger["callbacks"] != len(payload.get("records", [])):
            accounting_problems.append(f"{path.name}: ledger callback count mismatch")
        counts: dict[int, int] = {}
        for record in payload.get("records", []):
            counts[record["flow_id"]] = counts.get(record["flow_id"], 0) + 1
        for flow_id, count in counts.items():
            if count != 1:
                accounting_problems.append(f"{path.name}: flow {flow_id} completed {count} times")
    checks.append(check("flow_ledgers_balanced", bool(flow_files) and not accounting_problems, accounting_problems))

    steps_problems = []
    step_files = sorted((run_dir / "results" / "steps").glob("*.jsonl"))
    step_reports = [verify_steps(path) for path in step_files]
    for report in step_reports:
        steps_problems.extend(report["problems"])
    checks.append(check("step_traces_present", len(step_files) >= 8, len(step_files)))
    checks.append(check("step_traces_monotone", not steps_problems, steps_problems))

    log_reports = []
    for name in ("event_log_same_tick.jsonl", "event_log_reconcile.jsonl"):
        path = run_dir / "results" / name
        if not path.is_file():
            checks.append(check(f"event_log_present:{name}", False, "missing"))
            continue
        log_reports.append(verify_event_log(path))
    checks.append(
        check(
            "event_logs_valid",
            bool(log_reports) and all(not item["problems"] for item in log_reports),
            log_reports,
        )
    )

    # Shared library identity and build evidence.
    library_path = Path(abi["library"])
    checks.append(check("library_exists", library_path.is_file(), str(library_path)))
    if library_path.is_file():
        checks.append(check("library_hash_matches_meta", sha256_file(library_path) == meta["library_sha256"], abi["sha256"]))
        checks.append(check("library_not_trivial", library_path.stat().st_size > 50_000, library_path.stat().st_size))
    checks.append(check("abi_version", abi["abi_version"] == 1, abi["abi_version"]))
    checks.append(check("exported_symbol_count", len(abi["exported_symbols"]) == 11, len(abi["exported_symbols"])))
    build_logs = [run_dir / name for name in meta.get("build_logs", [])]
    checks.append(
        check(
            "build_logs_present",
            bool(build_logs) and all(path.is_file() for path in build_logs),
            [path.name for path in build_logs],
        )
    )
    checks.append(
        check(
            "build_exit_zero",
            meta.get("build", {}).get("exit_code") == 0,
            meta.get("build", {}),
        )
    )
    totals = summary.get("real_counts", {})
    checks.append(
        check(
            "flow_totals_balanced",
            totals.get("flows_submitted") == 25
            and totals.get("flows_completed") == 24
            and totals.get("flows_aborted") == 1,
            {key: totals.get(key) for key in ("flows_submitted", "flows_completed", "flows_aborted")},
        )
    )

    input_problems = []
    for relative, expected_hash in meta["inputs"].items():
        path = repo / relative
        if not path.is_file():
            input_problems.append(f"{relative}: missing")
        elif sha256_file(path) != expected_hash:
            input_problems.append(f"{relative}: hash mismatch")
    checks.append(check("meta_input_hashes", not input_problems, input_problems))
    checks.append(check("meta_input_count", len(meta["inputs"]) == 5, len(meta["inputs"])))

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
    checks.append(check("wall_clock_positive", meta["wall_clock_s"] > 0, meta["wall_clock_s"]))
    checks.append(check("run_dir_matches_start_date", run_dir.name.startswith(meta["started_at"][:10]), run_dir.name))

    all_ok = all(item["ok"] for item in checks)
    report = {
        "status": "passed" if all_ok else "failed",
        "checks": checks,
        "checks_total": len(checks),
        "checks_passed": sum(1 for item in checks if item["ok"]),
        "checks_failed": [item["name"] for item in checks if not item["ok"]],
        "assertions_total": assertion_total,
        "step_traces": step_reports,
        "event_logs": log_reports,
        "flow_files": [path.name for path in flow_files],
        "harness_exit_code": args.harness_exit_code,
        "notes": "Recomputed from results/ without importing inference_sim.",
    }
    (run_dir / "results" / "independent_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    meta["commands"][0]["exit_code"] = args.harness_exit_code
    meta["exit_statuses"] = [args.harness_exit_code]
    meta["independent_verification"] = {
        "script": "scripts/verify_stage_b.py",
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "report": "results/independent_check.json",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary["independent_verification"] = meta["independent_verification"]
    checklist_ok = (
        checklist["consistent"]
        and checklist["failed"] == 0
        and checklist["not_executed"] == 0
    )
    if all_ok and checklist_ok:
        summary["status"] = "passed"
        summary.pop("status_downgrade_reason", None)
    else:
        summary["status"] = "failed"
        summary["status_downgrade_reason"] = (
            "independent verification failed" if not all_ok else "checklist is not consistent"
        )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report["status"],
                "checks_passed": report["checks_passed"],
                "checks_total": report["checks_total"],
                "failed": report["checks_failed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
