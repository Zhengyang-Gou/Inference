#!/usr/bin/env python
"""Stage J independent verifier: re-reads the run directory from disk.

Recomputes, without importing ``inference_sim``:

* checklist accounting and per-case assertion outcomes,
* the fixed link/budget arithmetic (block transfer time, usable bytes),
* ordering differences between the FIFO and SLO runs,
* budget integrity, once-only grants and the anti-starvation promotion,
* the SLO pass/fail classification of the benefit sample,
* every source hash listed in the manifest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Verifier:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)


def grant_order_of(outcome: dict) -> list[str]:
    return [item["block"] for item in outcome["gate"]["decisions"] if item["granted"]]


def meets_slo(record: dict, ttft_limit: int, itl_limit: int) -> bool:
    inter = record["inter_token_ns"]
    return record["ttft_ns"] <= ttft_limit and all(value <= itl_limit for value in inter)


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    v = Verifier()
    results = run_dir / "results"

    summary = load(run_dir / "summary.json")
    checklist = summary["checklist"]
    v.check("status_passed", summary["status"] == "passed", summary["status"])
    v.check("planned_equals_executed_plus_not_executed",
            checklist["planned"] == checklist["executed"] + checklist["not_executed"])
    v.check("executed_equals_sum",
            checklist["executed"] == checklist["passed"] + checklist["failed"] + checklist["skipped"])
    v.check("no_failures", checklist["failed"] == 0, str(checklist["failed_cases"]))
    v.check("no_skips", checklist["skipped"] == 0)
    v.check("no_not_executed", checklist["not_executed"] == 0)
    v.check("planned_18", checklist["planned"] == 18, str(checklist["planned"]))

    planned = load(run_dir / "inputs" / "planned_cases.json")
    v.check("planned_case_ids",
            [item["case_id"] for item in planned] == [f"J{index:02d}" for index in range(1, 19)])

    case_results = load(results / "case_results.json")
    assertion_total = 0
    for item in case_results:
        result = item.get("result", {})
        assertion_total += result.get("assertions_total", 0)
        v.check(f"{item['case_id']}_passed", item.get("executed") and result.get("status") == "passed",
                result.get("reason", ""))
    v.check("assertions_match_summary", assertion_total == summary["real_counts"]["assertions"],
            f"{assertion_total} vs {summary['real_counts']['assertions']}")

    expectations = load(run_dir / "inputs" / "expectations.json")
    kv_rate_milli = int(expectations["kv_link_bandwidth_gbps"] * 1000 / 8)
    block_bytes = expectations["block_bytes"]
    transfer = expectations["latency_ns"] + -(-block_bytes * 1000 // kv_rate_milli)
    v.check("kv_transfer_ns", expectations["kv_transfer_ns"] == transfer, str(transfer))
    usable = kv_rate_milli * (1000 - 200 - 300) // 1000 * expectations["gate_window_ns"] // 1000
    v.check("usable_bytes", expectations["usable_bytes"] == usable, str(usable))
    v.check("one_block_at_a_time", usable < 2 * block_bytes and usable >= block_bytes)

    def case_doc(case_id: str) -> dict:
        return load(results / "j" / f"{case_id}.json")

    j01 = case_doc("J01")
    fifo_order = grant_order_of(j01["fifo"])
    slo_order = grant_order_of(j01["slo"])
    v.check("j01_orders_differ", fifo_order != slo_order)
    v.check("j01_slo_r0_first", all(block.startswith("r0/") for block in slo_order[:8]))
    v.check("j01_fifo_mixed", any(block.startswith("r1/") for block in fifo_order[:8]))
    v.check("j01_all_blocks_started", len(fifo_order) == 16 and len(slo_order) == 16)
    v.check("j01_complete", all(
        item["state"] == "finished" for key in ("fifo", "slo") for item in j01[key]["requests"]))

    j02 = case_doc("J02")
    first_order = grant_order_of(j02["first"])
    v.check("j02_deterministic", first_order == j02["second_order"])
    sample = j02["tie_break_sample"]
    recomputed = [item["block"] for item in sorted(
        sample["scores"],
        key=lambda s: (s["group"], s["effective_margin_ns"], s["request"], s["layer"], s["shard"]),
    )]
    v.check("j02_tie_break_matches_key", recomputed == sample["order"])

    j03 = case_doc("J03")
    denied_blocks = {item["block"] for item in j03["denied"]}
    granted_blocks = {item["block"] for item in j03["granted"]}
    v.check("j03_denied_retried", denied_blocks <= granted_blocks)
    v.check("j03_denials_exist", bool(denied_blocks))
    v.check("j03_retry_after_denial", all(
        item["granted_at"] >= item["denied_at"] for item in j03["retried"]))

    j04 = case_doc("J04")
    max_wait = expectations["max_wait_ns"]
    blocks = {block["id"]: block for block in j04["blocks"]}
    first_eligible = None
    for ranking in j04["rankings"]:
        ages = {score["block"]: ranking["at_ns"] - blocks[score["block"]]["arrival_ns"]
                for score in ranking["scores"]}
        eligible = {block for block, age in ages.items() if age >= max_wait}
        promoted = {score["block"] for score in ranking["scores"] if score["promoted"]}
        v.check(f"j04_age_and_promotion_at_{ranking['at_ns']}",
                promoted == eligible and all(score["age_ns"] == ages[score["block"]]
                                            for score in ranking["scores"]))
        v.check(f"j04_promotion_prefix_at_{ranking['at_ns']}",
                set(ranking["order"][:len(eligible)]) == eligible)
        if eligible and first_eligible is None:
            first_eligible = (ranking, eligible)

    v.check("j04_promotion_happened", first_eligible is not None)
    if first_eligible is not None:
        ranking, eligible = first_eligible
        v.check("j04_loose_request_promoted_first",
                {blocks[block]["request"] for block in eligible} == {"r1"})
        v.check("j04_competing_request_pending",
                any(score["request"] != "r1" and score["block"] not in eligible
                    for score in ranking["scores"]))
        later_grants = [item for item in j04["decisions"]
                        if item["granted"] and item["at_ns"] >= ranking["at_ns"]]
        v.check("j04_promotion_changes_actual_start_order",
                bool(later_grants) and later_grants[0]["block"] in eligible)
    v.check("j04_all_requests_finished",
            {item["id"] for item in j04["requests"] if item["state"] == "finished"}
            == {"r0", "r1", "r2"})

    j05 = case_doc("J05")
    slo_order5 = grant_order_of(j05["slo"])
    fifo_order5 = grant_order_of(j05["fifo"])
    v.check("j05_slo_r1_first", slo_order5.index("r1/l0/s0") < slo_order5.index("r0/l1/s0"))
    v.check("j05_fifo_r1_l0_before_r0_l1",
            fifo_order5.index("r1/l0/s0") < fifo_order5.index("r0/l1/s0"))
    v.check("j05_r0_not_dropped", any(
        item["state"] == "finished" and item["id"] == "r0" for item in j05["slo"]["requests"]))
    mixed5 = j05["mixed_ranking"]["request_scores"]
    v.check("j05_r0_unreachable", mixed5["r0"]["can_meet"] is False and mixed5["r0"]["margin_ns"] < 0)
    v.check("j05_r1_reachable", mixed5["r1"]["can_meet"] is True)

    j06 = case_doc("J06")
    submitted = [j06[key]["engine_stats"]["submitted"] for key in ("ready", "fifo", "slo")]
    v.check("j06_same_flow_counts", submitted[0] == submitted[1] == submitted[2], str(submitted))
    v.check("j06_all_complete", all(
        item["state"] == "finished" for key in ("ready", "fifo", "slo") for item in j06[key]["requests"]))
    r0_fifo = next(item for item in j06["fifo"]["requests"] if item["id"] == "r0")
    r0_slo = next(item for item in j06["slo"]["requests"] if item["id"] == "r0")
    v.check("j06_r0_handoff_improves", r0_slo["inter_token_ns"][0] < r0_fifo["inter_token_ns"][0])

    j07 = case_doc("J07")
    granted = [item for item in j07["granted"] if item["granted"]]
    v.check("j07_no_over_admission",
            all(item["requested_bytes"] <= item["available_bytes"] for item in granted))
    v.check("j07_live_budget_respected", all(
        item["granted_bytes"] + item["requested_bytes"] <= item["usable_bytes"]
        for item in granted))
    v.check("j07_no_live_over", not j07["live_over"])

    j08 = case_doc("J08")
    v.check("j08_blocks_done", all(item["state"] == "done" for item in j08["blocks"]))
    v.check("j08_starts_present", all(item["start_ns"] is not None for item in j08["blocks"]))
    v.check("j08_grants_once", all(count == 1 for count in j08["grants_per_block"].values()))

    j09 = case_doc("J09")
    v.check("j09_event_driven", j09["event_driven"] > 0)
    v.check("j09_no_timer_wakes", j09["timer_driven"] == 0)

    j10 = case_doc("J10")
    v.check("j10_timer_wakes", len(j10["timer_rankings"]) > 0)

    j11 = case_doc("J11")
    v.check("j11_finished", all(item["state"] == "finished" for item in j11["requests"]))
    v.check("j11_ledger_closed", j11["ledger"]["occupied_bytes"] == 0
            and j11["ledger"]["reserved_bytes"] == 0)
    v.check("j11_no_violations", j11["violations"] == [])

    j12 = case_doc("J12")
    v.check("j12_same_flows", j12["fifo_stats"]["submitted"] == j12["slo_stats"]["submitted"])
    v.check("j12_rankings", j12["ranking_count"] > 0)

    j13 = case_doc("J13")
    sample = j13["sample"]
    v.check("j13_request_scores", all(
        all(key in view for key in ("margin_ns", "can_meet", "predicted", "limits"))
        for view in sample["request_scores"].values()))
    v.check("j13_score_fields", all(
        all(key in score for key in (
            "age_ns", "margin_ns", "effective_margin_ns", "can_meet", "promoted", "group"))
        for score in sample["scores"]))

    j14 = case_doc("J14")
    limits = j14["limits"]
    v.check("j14_fifo_fails", meets_slo(j14["r0_fifo"], limits["ttft_ns"], limits["itl_ns"]) is False)
    v.check("j14_slo_meets", meets_slo(j14["r0_slo"], limits["ttft_ns"], limits["itl_ns"]) is True)

    j15 = case_doc("J15")
    tight = expectations["tight_slo"]
    loose = expectations["loose_slo"]
    v.check("j15_r0_limits",
            j15["sample"]["request_scores"]["r0"]["limits"]
            == {"ttft_ns": int(round(tight["ttft_ms"] * 1e6)), "itl_ns": int(round(tight["itl_ms"] * 1e6))})
    v.check("j15_r1_limits",
            j15["sample"]["request_scores"]["r1"]["limits"]
            == {"ttft_ns": int(round(loose["ttft_ms"] * 1e6)), "itl_ns": int(round(loose["itl_ms"] * 1e6))})

    cli_summary = load(results / "cli" / "slo" / "run_summary.json")
    v.check("j16_complete", cli_summary.get("complete") is True)
    v.check("j16_scheduler", "kv_scheduler" in cli_summary)
    v.check("j16_ordered", cli_summary.get("gate", {}).get("stats", {}).get("ordered") is True)

    j17 = case_doc("J17")
    by_case = {item["case"]: item["codes"] for item in j17["outcomes"]}
    v.check("j17_aging", by_case["aging_too_large"] == ["NET_INVALID_POLICY"])
    v.check("j17_max_wait", by_case["max_wait_zero"] == ["NET_INVALID_POLICY"])
    v.check("j17_double_attach", by_case["double_attach"] == ["SCHED_INVALID_STATE"])

    j18 = case_doc("J18")
    v.check("j18_fifo_order", j18["fifo_order"] == j18["submission_order"])

    manifest = load(run_dir / "source_manifest.json")
    repo = run_dir.parents[2]
    for path, expected_hash in manifest["source_hashes"].items():
        v.check(f"manifest_has_{path}", expected_hash != "MISSING", expected_hash)
        absolute = repo / path
        if not absolute.is_file():
            v.check(f"source_{path}", False, "file missing")
            continue
        actual = hashlib.sha256(absolute.read_bytes()).hexdigest()
        v.check(f"source_{path}", actual == expected_hash)

    meta = load(run_dir / "meta.json")
    v.check("meta_stage", meta["stage"] == "J")
    v.check("meta_timezone", meta["timezone"] == "Asia/Shanghai")

    failed = [item for item in v.checks if not item["ok"]]
    report = {
        "stage": "J",
        "checks_total": len(v.checks),
        "checks_passed": len(v.checks) - len(failed),
        "checks_failed": len(failed),
        "failed": failed,
        "recomputed": {"kv_transfer_ns": transfer, "usable_bytes": usable},
    }
    (run_dir / "results" / "verify_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"verify stage J: {report['checks_passed']}/{report['checks_total']} checks passed")
    for item in failed:
        print(f"  FAILED {item['name']}: {item['detail']}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
