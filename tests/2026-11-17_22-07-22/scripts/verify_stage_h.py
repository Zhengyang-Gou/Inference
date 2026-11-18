#!/usr/bin/env python
"""Independent verification of stage H evidence.

This script deliberately does not import ``inference_sim``.  It re-reads the
recorded JSON artifacts and recomputes the fixed arithmetic from
``inputs/expectations.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
RUN_DIR = _HERE.parents[1]
SIM_DIR = RUN_DIR.parents[1]
REPO_DIR = RUN_DIR.parents[2]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Checks:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, name: str, expected, actual, detail: str = "") -> None:
        self.items.append({
            "name": name,
            "expected": expected,
            "actual": actual,
            "passed": expected == actual,
            "detail": detail,
        })

    def true(self, name: str, condition: bool, detail="") -> None:
        self.add(name, True, bool(condition), detail)

    @property
    def passed(self) -> int:
        return sum(1 for item in self.items if item["passed"])

    @property
    def report(self) -> dict:
        failures = [item["name"] for item in self.items if not item["passed"]]
        return {
            "status": "passed" if not failures else "failed",
            "checks_passed": self.passed,
            "checks_total": len(self.items),
            "failures": failures,
            "checks": self.items,
        }


def main() -> int:
    global RUN_DIR, SIM_DIR, REPO_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(RUN_DIR))
    args = parser.parse_args()
    RUN_DIR = Path(args.run_dir).resolve()
    SIM_DIR = RUN_DIR.parents[1]
    REPO_DIR = RUN_DIR.parents[2]

    checks = Checks()
    summary = read_json(RUN_DIR / "summary.json")
    meta = read_json(RUN_DIR / "meta.json")
    expected = read_json(RUN_DIR / "inputs" / "expectations.json")
    planned = read_json(RUN_DIR / "inputs" / "planned_cases.json")
    cases = read_json(RUN_DIR / "results" / "case_results.json")
    manifest = read_json(RUN_DIR / "source_manifest.json")
    abi = read_json(RUN_DIR / "results" / "abi.json")

    # Accounting identity and case status.
    checks.add("summary_status", "passed", summary["status"])
    checks.add("planned_cases", 18, len(planned))
    checks.add("executed_cases", 18, len(cases))
    checks.add("executed_flag", True, all(item["executed"] for item in cases))
    checks.add("passed_cases", 18, sum(1 for item in cases if item["result"]["status"] == "passed"))
    checks.add("failed_cases", 0, sum(1 for item in cases if item["result"]["status"] == "failed"))
    checks.add("case_ids", [f"H{i:02d}" for i in range(1, 19)], [item["case_id"] for item in cases])
    checks.add(
        "assertions_total",
        sum(len(item["result"]["assertions"]) for item in cases),
        summary["real_counts"]["assertions"],
    )
    checks.true("all_assertions_pass", all(
        assertion["passed"]
        for item in cases
        for assertion in item["result"]["assertions"]
    ))
    checks.add("planned_eq_executed", len(planned), len(cases))

    rate = expected["bandwidth_milli_bytes_per_ns"]
    latency = expected["latency_ns"]
    block = expected["block_bytes"]
    usable = expected["usable_bytes"]
    competitor = expected["competitor_bytes"]

    h01 = read_json(RUN_DIR / "results" / "h" / "H01.json")
    checks.add("idle_bandwidth", rate, h01["stat"]["bandwidth_milli_bytes_per_ns"])
    checks.add("idle_share", 0, h01["stat"]["share_milli_bytes_per_ns"])
    checks.add("idle_latency", latency, h01["stat"]["latency_ns"])
    checks.add("idle_counters", h01["before"], h01["after"])
    checks.add("abi_struct_size", 64, h01["abi_size"])

    h02 = read_json(RUN_DIR / "results" / "h" / "H02.json")
    checks.add("pending_bytes", block, h02["stat"]["pending_bytes"])
    checks.add("pending_flows", 1, h02["stat"]["pending_flows"])
    checks.add("pending_in_flight", block, h02["stat"]["in_flight_bytes"])
    checks.add("pending_share", 0, h02["stat"]["share_milli_bytes_per_ns"])
    checks.add("pending_activation", latency, h02["next_event_ns"])

    h03 = read_json(RUN_DIR / "results" / "h" / "H03.json")
    expected_remaining = block - rate * 100 // 1000
    checks.add("active_remaining_recompute", expected_remaining, h03["expected_remaining"])
    checks.add("active_remaining", expected_remaining, h03["probe"]["stat"]["in_flight_bytes"])
    checks.add("active_share", rate, h03["probe"]["stat"]["share_milli_bytes_per_ns"])

    h04 = read_json(RUN_DIR / "results" / "h" / "H04.json")
    checks.add("observation_same_finish", h04["baseline"]["finish_ns"], h04["with_observation"]["finish_ns"])
    checks.add("observation_completed", 1, h04["with_observation"]["stats"]["completed"])
    checks.add("observation_advances", h04["baseline"]["stats"]["advances"], h04["with_observation"]["stats"]["advances"])

    h05 = read_json(RUN_DIR / "results" / "h" / "H05.json")
    checks.add("invalid_observation_count", 3, len(h05["errors"]))
    checks.true("invalid_observation_codes", all(item["code"] == "FS_ERR_ARGUMENT" for item in h05["errors"]))

    h06 = read_json(RUN_DIR / "results" / "h" / "H06.json")
    shared_remaining = 2 * block - rate * 100 // 1000
    checks.add("shared_share", rate, h06["probe"]["stat"]["share_milli_bytes_per_ns"])
    checks.add("shared_remaining", shared_remaining, h06["probe"]["stat"]["in_flight_bytes"])
    checks.add("shared_finish", [792, 792], [item["finish_ns"] for item in h06["finishes"]])

    h07 = read_json(RUN_DIR / "results" / "h" / "H07.json")
    checks.add("fast_share", rate, h07["probe"]["fast"]["share_milli_bytes_per_ns"])
    checks.add("slow_share", 25000, h07["probe"]["slow"]["share_milli_bytes_per_ns"])
    checks.add("slow_remaining", block - 25000 * 100 // 1000, h07["probe"]["slow"]["in_flight_bytes"])
    checks.add("independent_finish", [646, 828], [item["finish_ns"] for item in h07["finishes"]])

    h08 = read_json(RUN_DIR / "results" / "h" / "H08.json")
    checks.add("multi_hop_count", 2, len(h08["path"]["hops"]))
    checks.add("multi_hop_bottleneck", "node0/gpu1->node0/gpu2", h08["path"]["bottleneck"])
    checks.add("multi_hop_empty", 12500, h08["empty_budget"]["available_bytes"])
    checks.add("multi_hop_busy", 8500, h08["busy_budget"]["available_bytes"])

    h09 = read_json(RUN_DIR / "results" / "h" / "H09.json")
    checks.add("duplex_forward_pending", block, h09["immediate"]["forward"]["pending_bytes"])
    checks.add("duplex_reverse_idle", 0, h09["probe"]["reverse"]["in_flight_bytes"])
    checks.add("duplex_reverse_rate", rate, h09["probe"]["reverse"]["bandwidth_milli_bytes_per_ns"])

    h10 = read_json(RUN_DIR / "results" / "h" / "H10.json")
    checks.add("in_flight_allowance", competitor, h10["budget"]["observed_in_flight"])
    checks.add("usable_allowance", usable, h10["budget"]["usable_bytes"])
    checks.add("zero_available", 0, h10["budget"]["available_bytes"])

    h11 = read_json(RUN_DIR / "results" / "h" / "H11.json")
    h11_decisions = h11["final"]["decisions"]
    checks.add("h11_initial_denial", "budget exhausted", h11_decisions[0]["reason"])
    checks.add("h11_wake", 2100, next(item["at_ns"] for item in h11_decisions if item["granted"]))
    checks.add("h11_start_once", ["r0/l0/s0"], [item["block"] for item in h11["started"]])
    checks.add("h11_done", ["done"], [item["state"] for item in h11["final"]["blocks"]])
    checks.add("h11_fits", True, all(
        item["available_bytes"] >= item["requested_bytes"]
        for item in h11_decisions if item["granted"]
    ))

    h12 = read_json(RUN_DIR / "results" / "h" / "H12.json")
    checks.add("h12_order", ["r0/l0/s0", "r0/l1/s0", "r0/l2/s0"], [item["block"] for item in h12["started"]])
    checks.add("h12_times", [0, 646, 1292], [item["at_ns"] for item in h12["started"]])
    checks.true("h12_no_overlap", all(item["active_flows"] <= 1 for item in h12["final"]["decisions"]))

    h13 = read_json(RUN_DIR / "results" / "h" / "H13.json")
    checks.add("h13_fifo", ["r0/l0/s0", "r0/l1/s0"], [item["block"] for item in h13["started"]])
    checks.add("h13_times", [2100, 2746], [item["at_ns"] for item in h13["started"]])
    checks.true("h13_has_concurrency_denial", any(
        item["reason"] == "concurrency limit" for item in h13["final"]["decisions"]
    ))

    h14 = read_json(RUN_DIR / "results" / "h" / "H14.json")
    checks.add("h14_decisions", 11, h14["checked"])
    checks.add("h14_problems", [], h14["problems"])

    h15 = read_json(RUN_DIR / "results" / "h" / "H15.json")
    checks.add("h15_policies", 6, len(h15["results"]))
    checks.true("h15_all_rejected", all(item["passed"] for item in h15["results"]))
    h16 = read_json(RUN_DIR / "results" / "h" / "H16.json")
    checks.add("h16_transitions", 6, len(h16["results"]))
    checks.true("h16_all_rejected", all(item["passed"] for item in h16["results"]))

    h17 = read_json(RUN_DIR / "results" / "h" / "H17.json")
    decisions = h17["gate"]["decisions"]
    first_denial = next(item for item in decisions if item["block"] == "r0/l0/s0" and not item["granted"])
    first_grant = next(item for item in decisions if item["block"] == "r0/l0/s0" and item["granted"])
    checks.add("integration_tokens", [36000, 51646, 66646], h17["request"]["token_ns"])
    checks.add("integration_denial", 9000, first_denial["at_ns"])
    checks.add("integration_wake", 10600, first_grant["at_ns"])
    checks.add("integration_blocks_done", ["done"] * 4, [item["state"] for item in h17["gate"]["blocks"]])
    checks.add("integration_ledger", 0, h17["ledger"]["reserved_bytes"])

    cli_summary = read_json(RUN_DIR / "results" / "cli" / "fifo" / "run_summary.json")
    checks.add("cli_complete", True, cli_summary["complete"])
    checks.add("cli_gate_granted", 4, cli_summary["gate"]["stats"]["granted"])
    checks.add("cli_gate_blocks", 4, len(cli_summary["gate"]["blocks"]))
    checks.true("cli_gate_done", all(item["state"] == "done" for item in cli_summary["gate"]["blocks"]))
    cli_scenario = read_json(next((RUN_DIR / "inputs" / "scenarios" / "cli-fifo").glob("policy.json")))
    checks.add("cli_policy_mode", "fifo", cli_scenario["kv_gate"]["mode"])

    # ABI, build and source identity.
    checks.add("abi_python_size", 64, abi["python_struct_size"])
    checks.true("abi_symbol", abi["observation_symbol_present"])
    checks.true("abi_symbol_in_export_list", "fs_engine_observe_link" in abi["exported_symbols"])
    header = (SIM_DIR / "astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h").read_text(encoding="utf-8")
    checks.true("abi_header_pending_fields", "uint64_t pending_bytes;" in header and "int32_t pending_flows;" in header)
    checks.true("abi_header_byte_units", "byte counters are whole bytes" in header)
    checks.true("build_attempt1_logged", (RUN_DIR / "logs" / "build-attempt-1.log").is_file())
    build2 = (RUN_DIR / "logs" / "build-attempt-2.log").read_text(encoding="utf-8")
    checks.true("build_attempt2_success", "Built target FlowSimBridge" in build2)
    checks.add("bridge_hash_record", abi["sha256"], meta["bridge_sha256"])
    checks.true("bridge_hash_matches_file", abi["sha256"] == sha256(abi["library_path"] if "library_path" in abi else Path(abi["library"])))

    for relative_path, recorded in manifest["source_hashes"].items():
        actual = sha256(REPO_DIR / relative_path)
        checks.add(f"source_hash:{Path(relative_path).name}", recorded, actual)
    for relative_path, recorded in meta["inputs"].items():
        target = REPO_DIR / relative_path if relative_path.startswith("simulation/") else Path(relative_path)
        if target.is_file():
            checks.add(f"input_hash:{Path(relative_path).name}", recorded, sha256(target))

    report = checks.report
    out_path = RUN_DIR / "results" / "independent_check.json"

    def write_json(path: Path, payload) -> None:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_json(out_path, report)
    verification = {
        "script": "scripts/verify_stage_h.py",
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "report": "results/independent_check.json",
    }
    meta["independent_verification"] = verification
    summary["independent_verification"] = verification
    write_json(RUN_DIR / "meta.json", meta)
    write_json(RUN_DIR / "summary.json", summary)
    print(json.dumps(verification, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
