#!/usr/bin/env python
"""Independent stage E audit.

This script deliberately does **not** import ``inference_sim``.  It re-reads the
artefacts from disk and recomputes:

* checklist accounting against the planned case list,
* every segment's dependency order from the recorded reports,
* the compute total from the recorded profile and batch token counts,
* every flow's duration from the link parameters in the scenario inputs,
* layer readiness times against the terminal segment ends,
* the E04/E05/E08/E10 timing relationships,
* the event log's counts and ordering,
* source and input hashes against the current tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

CHECKS: list[dict] = []


def check(name: str, ok: bool, detail=None) -> None:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ceil_fraction(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--harness-exit-code", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    repo = Path(args.repo).resolve()

    summary = load(run_dir / "summary.json")
    meta = load(run_dir / "meta.json")
    manifest = load(run_dir / "source_manifest.json")
    planned = load(run_dir / "inputs" / "planned_cases.json")
    profiles = load(run_dir / "inputs" / "profiles.json")
    cases = load(run_dir / "results" / "case_results.json")

    # ---------------------------------------------------------------- #
    # 1. Accounting
    # ---------------------------------------------------------------- #
    planned_ids = [item["case_id"] for item in planned]
    executed = [item for item in cases if item.get("executed")]
    passed = [item for item in executed if item["result"]["status"] == "passed"]
    check("planned_cases_match", len(planned_ids) == len(cases), {"planned": len(planned_ids), "records": len(cases)})
    check("all_executed", len(executed) == len(planned_ids), len(executed))
    check("all_passed", len(passed) == len(executed), [item["case_id"] for item in executed if item not in passed])
    check(
        "checklist_summary_consistent",
        summary["checklist"]["passed"] == len(passed)
        and summary["checklist"]["failed"] == 0
        and summary["checklist"]["not_executed"] == 0
        and summary["checklist"]["consistent"] is True,
        summary["checklist"],
    )
    assertion_total = sum(len(item["result"]["assertions"]) for item in executed)
    check(
        "assertions_counted",
        summary["real_counts"]["assertions"] == assertion_total and assertion_total > 0,
        {"summary": summary["real_counts"]["assertions"], "records": assertion_total},
    )
    check("harness_exit_zero", args.harness_exit_code == 0 and meta["commands"][0]["exit_code"] == 0, args.harness_exit_code)
    check(
        "applicable_invariants_ok",
        all(entry["ok"] for entry in summary["invariants"].values() if entry["applicable"]),
        {name: entry["ok"] for name, entry in summary["invariants"].items() if entry["applicable"]},
    )

    # ---------------------------------------------------------------- #
    # 2. Load reports and the link parameters that produced them
    # ---------------------------------------------------------------- #
    reports = {path.stem: load(path) for path in sorted((run_dir / "results" / "reports").glob("*.json"))}
    check("reports_present", len(reports) >= 12, sorted(reports))

    topology = load(run_dir / "inputs" / "negatives" / "e03" / "topology.json")
    link_bw: dict[tuple[str, str], Fraction] = {}
    link_latency: dict[tuple[str, str], int] = {}
    for link in topology["links"]:
        key = (link["src"], link["dst"])
        link_bw[key] = Fraction(str(link["bandwidth_gbps"])) / 8
        link_latency[key] = ceil_fraction(Fraction(str(link["latency_us"])) * 1000)
    check("links_loaded", len(link_bw) == 12, len(link_bw))

    def gpu_of_rank(rank_token: str) -> str:
        # rank tokens appear as "rank:p0/r0"; map through the report's flows only,
        # which already carry physical endpoints.
        return rank_token

    # ---------------------------------------------------------------- #
    # 3. Per-report structural checks
    # ---------------------------------------------------------------- #
    dep_problems = []
    duration_problems = []
    duplicate_segments = []
    layer_problems = []
    flow_problems = []
    for name, report in reports.items():
        segments = {item["segment"]: item for item in report["segments"]}
        if len(segments) != len(report["segments"]):
            duplicate_segments.append(name)
        for item in report["segments"]:
            if item["end_ns"] < item["start_ns"]:
                duration_problems.append((name, item["segment"], "negative duration"))
            if item["kind"] in ("attention", "mlp") and item["end_ns"] - item["start_ns"] < item["compute_ns"]:
                duration_problems.append((name, item["segment"], "compute shorter than its cost"))
            for dep in item["deps"]:
                parent = segments.get(dep)
                if parent is None:
                    dep_problems.append((name, item["segment"], dep, "missing"))
                    continue
                if item["start_ns"] < parent["end_ns"]:
                    dep_problems.append((name, item["segment"], dep, parent["end_ns"]))
        for layer in report["layers"]:
            terminal = segments.get(layer["terminal"])
            if terminal is None or terminal["end_ns"] != layer["ready_ns"]:
                layer_problems.append((name, layer))
        # every flow's own duration from the link parameters; a flow submitted
        # outside the manager (the E08 competitor) is read from its side-car file
        extra_flows: list[dict] = []
        if name.endswith("-contended"):
            side_car = run_dir / "results" / f"competitors_{name.split('-')[0]}.json"
            if side_car.is_file():
                extra_flows = load(side_car)["flows"]
        for operation in report["operations"]:
            for flow in operation["flows"]:
                key = (flow["src_gpu"].split(":", 1)[1], flow["dst_gpu"].split(":", 1)[1])
                bandwidth = link_bw.get(key)
                latency = link_latency.get(key)
                if bandwidth is None:
                    flow_problems.append((name, operation["id"], key, "no such link"))
                    continue
                share = sum(
                    1
                    for other in operation["flows"]
                    if (other["src_gpu"], other["dst_gpu"]) == (flow["src_gpu"], flow["dst_gpu"])
                    and other["submit_ns"] == flow["submit_ns"]
                )
                for other in extra_flows:
                    if (other["src_gpu"], other["dst_gpu"]) != key:
                        continue
                    # active if it started before this flow and still had data left
                    earliest_end = other["submit_ns"] + latency + ceil_fraction(
                        Fraction(other["bytes"]) / bandwidth
                    )
                    if other["submit_ns"] <= flow["submit_ns"] < earliest_end:
                        share += 1
                rate = bandwidth / max(1, share)
                expected = flow["submit_ns"] + latency + ceil_fraction(Fraction(flow["bytes"]) / rate)
                if expected != flow["finish_ns"]:
                    flow_problems.append(
                        (name, operation["id"], flow["local_flow_id"], {"expected": expected, "actual": flow["finish_ns"]})
                    )

    check("dependencies_respected", not dep_problems, dep_problems[:5])
    check("segment_durations_sane", not duration_problems, duration_problems[:5])
    check("segment_ids_unique", not duplicate_segments, duplicate_segments)
    check("layer_ready_matches_terminal", not layer_problems, layer_problems[:5])
    check("flow_times_recomputed", not flow_problems, flow_problems[:5])

    # ---------------------------------------------------------------- #
    # 4. Compute totals from the profile documents
    # ---------------------------------------------------------------- #
    def profile_cost(profile_id: str, tokens: int) -> int:
        document = profiles[profile_id]
        return document["attention_base_ns"] + document["attention_per_token_ns"] * tokens + \
            document["mlp_base_ns"] + document["mlp_per_token_ns"] * tokens

    compute_problems = []
    for name, report in reports.items():
        profile_doc = report["profile"]
        for plan in report["plans"]:
            tokens = plan["batch"]["tokens"]
            layers = len(plan["layers"])
            expected = layers * (
                profile_doc["attention_base_ns"]
                + profile_doc["attention_per_token_ns"] * tokens
                + profile_doc["mlp_base_ns"]
                + profile_doc["mlp_per_token_ns"] * tokens
            )
            if plan["compute_ns"] != expected:
                compute_problems.append((name, plan["batch"]["id"], expected, plan["compute_ns"]))
    check("plan_compute_matches_profile", not compute_problems, compute_problems[:5])
    check(
        "report_compute_equals_plan_sum",
        all(
            report["totals"]["compute_ns"]
            == sum(plan["compute_ns"] for plan in report["plans"])
            for report in reports.values()
        ),
    )
    check(
        "accounted_equals_sum",
        all(
            report["totals"]["accounted_ns"]
            == report["totals"]["compute_ns"] + report["totals"]["communication_ns"]
            for report in reports.values()
        ),
    )
    check(
        "finish_is_last_end",
        all(
            report["totals"]["finish_ns"] == max(item["end_ns"] for item in report["segments"])
            for report in reports.values()
        ),
    )

    # ---------------------------------------------------------------- #
    # 5. Named timing relationships
    # ---------------------------------------------------------------- #
    e03 = reports["E03"]
    ar = next(op for op in e03["operations"] if op["op"] == "allreduce")
    ar_ns = ar["finish_ns"] - ar["submit_ns"]
    check("e03_collective_ns", ar_ns == profiles["expected_allreduce_one_token_ns"], ar_ns)
    check("e03_finish", e03["totals"]["finish_ns"] == 3000 + 2 * ar_ns, e03["totals"]["finish_ns"])

    e04, e05 = reports["E04"], reports["E05"]
    per_batch = 2 * (1000 + 2 * ar_ns + 2000)
    check("e05_serial_finish", e05["totals"]["finish_ns"] == 2 * per_batch, e05["totals"]["finish_ns"])
    check(
        "e04_overlap_strictly_shorter",
        e04["totals"]["finish_ns"] < e05["totals"]["finish_ns"],
        {"overlap": e04["totals"]["finish_ns"], "serial": e05["totals"]["finish_ns"]},
    )
    check(
        "e04_compute_unchanged",
        e04["totals"]["compute_ns"] == e05["totals"]["compute_ns"] == 2 * 2 * 3000,
        [e04["totals"]["compute_ns"], e05["totals"]["compute_ns"]],
    )
    b_first = next(item for item in e04["segments"] if item["segment"] == "b/s0/l0/attention")
    a_first_collective = next(item for item in e04["segments"] if item["segment"] == "a/s0/l0/ar_attn")
    check("e04_second_batch_starts_with_collective", b_first["start_ns"] == a_first_collective["start_ns"], b_first["start_ns"])
    e05_b_first = next(item for item in e05["segments"] if item["segment"] == "b/s0/l0/attention")
    e05_a_last = next(item for item in e05["segments"] if item["segment"] == "a/s0/l1/ar_mlp")
    check("e05_second_batch_starts_after_first", e05_b_first["start_ns"] == e05_a_last["end_ns"], e05_b_first["start_ns"])

    e07 = reports["E07"]
    ready = [(item["layer"], item["ready_ns"]) for item in e07["layers"]]
    check("e07_ready_sequence", ready == [(0, 3000), (1, 6000), (2, 9000), (3, 12000)], ready)

    base = reports["E08-baseline"]
    contended = reports["E08-contended"]
    base_ar = next(item for item in base["segments"] if item["segment"] == "solo/s0/l0/ar_attn")
    slow_ar = next(item for item in contended["segments"] if item["segment"] == "solo/s0/l0/ar_attn")
    base_mlp = next(item for item in base["segments"] if item["segment"] == "solo/s0/l0/mlp")
    slow_mlp = next(item for item in contended["segments"] if item["segment"] == "solo/s0/l0/mlp")
    delta = slow_ar["end_ns"] - base_ar["end_ns"]
    check("e08_collective_delayed", delta > 0, delta)
    check("e08_successor_shift_equal", slow_mlp["end_ns"] - base_mlp["end_ns"] == delta, {"delta": delta})
    check("e08_compute_unchanged", base["totals"]["compute_ns"] == contended["totals"]["compute_ns"], delta)
    check(
        "e08_finish_shift_at_least_delta",
        contended["totals"]["finish_ns"] - base["totals"]["finish_ns"] >= delta,
        {"delta": delta, "finish": contended["totals"]["finish_ns"] - base["totals"]["finish_ns"]},
    )

    e10 = reports["E10"]
    send = next(item for item in e10["segments"] if item["segment"] == "batch/s0/send")
    send_op = next(op for op in e10["operations"] if op["op"] == "p2p")
    check("e10_send_flows", send_op["expected_flows"] == 1 == send_op["completed_flows"], send_op["expected_flows"])
    check("e10_send_duration", send["duration_ns"] == 646, send["duration_ns"])
    check("e10_finish", e10["totals"]["finish_ns"] == 3000 + 646, e10["totals"]["finish_ns"])

    # ---------------------------------------------------------------- #
    # 6. Event log
    # ---------------------------------------------------------------- #
    log_path = run_dir / "logs" / "event_log_e17.jsonl"
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kinds = [record["kind"] for record in records]
    times = [record["sim_time_ns"] for record in records]
    check("log_monotonic", all(times[i] <= times[i + 1] for i in range(len(times) - 1)), times)
    check("log_compute_count", kinds.count("compute_complete") == 4, kinds.count("compute_complete"))
    check("log_submit_count", kinds.count("collective_submit") == 4, kinds.count("collective_submit"))
    check("log_complete_count", kinds.count("collective_complete") == 4, kinds.count("collective_complete"))
    check("log_layer_ready_count", kinds.count("layer_ready") == 2, kinds.count("layer_ready"))
    submits = [record["sim_time_ns"] for record in records if record["kind"] == "collective_submit"]
    completes = [record["sim_time_ns"] for record in records if record["kind"] == "collective_complete"]
    check("log_submit_before_complete", all(a < b for a, b in zip(submits, completes)), {"submit": submits, "complete": completes})
    check(
        "log_layer_identity_present",
        all(record["layer"] for record in records if record["kind"] == "layer_ready"),
        [record["layer"] for record in records if record["kind"] == "layer_ready"],
    )

    # ---------------------------------------------------------------- #
    # 7. Hashes and inputs
    # ---------------------------------------------------------------- #
    manifest_problems = []
    for relative, digest in manifest["source_hashes"].items():
        path = repo / relative
        if not path.is_file():
            manifest_problems.append((relative, "missing"))
        elif sha256_file(path) != digest:
            manifest_problems.append((relative, "hash mismatch"))
    check("source_manifest_matches", not manifest_problems, manifest_problems[:5])

    input_problems = []
    for relative, digest in meta["inputs"].items():
        if relative.startswith("external/"):
            continue
        path = repo / relative
        if not path.is_file():
            input_problems.append((relative, "missing"))
        elif sha256_file(path) != digest:
            input_problems.append((relative, "hash mismatch"))
    check("meta_inputs_match", not input_problems, input_problems[:5])

    bridge_path = Path(meta["bridge_path"])
    plan_path = Path(meta["plan_path"])
    check(
        "libraries_hashed",
        bridge_path.is_file()
        and plan_path.is_file()
        and sha256_file(bridge_path) == meta["bridge_sha256"]
        and sha256_file(plan_path) == meta["plan_sha256"],
        {"bridge": meta["bridge_sha256"][:16], "plan": meta["plan_sha256"][:16]},
    )
    check("build_log_present", all((run_dir / name).is_file() for name in meta["build_logs"]), meta["build_logs"])

    # ---------------------------------------------------------------- #
    # 8. Publish
    # ---------------------------------------------------------------- #
    failed = [item for item in CHECKS if not item["ok"]]
    all_ok = not failed
    report = {
        "checks_passed": len(CHECKS) - len(failed),
        "checks_total": len(CHECKS),
        "checks_failed": failed,
        "status": "passed" if all_ok else "failed",
        "checks": CHECKS,
    }
    (run_dir / "results" / "independent_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    meta["commands"][0]["exit_code"] = args.harness_exit_code
    meta["exit_statuses"] = [args.harness_exit_code]
    meta["independent_verification"] = {
        "script": "scripts/verify_stage_e.py",
        "status": report["status"],
        "checks_passed": report["checks_passed"],
        "checks_total": report["checks_total"],
        "report": "results/independent_check.json",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary["independent_verification"] = meta["independent_verification"]
    if all_ok:
        summary["status"] = "passed"
        summary.pop("status_downgrade_reason", None)
    else:
        summary["status"] = "failed"
        summary["status_downgrade_reason"] = "independent verification failed"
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
