#!/usr/bin/env python
"""Independent stage G audit.

Recomputes the whole request timeline from the model, the compute profile and
the link parameters, without importing ``inference_sim``:

    prefill_layer = (attn_base + attn_per_token*prompt) + (mlp_base + mlp_per_token*prompt)
    transfer      = latency + ceil(kv_bytes / bytes_per_ns)
    decode_step   = layers * (attn(1 token) + mlp(1 token))

It then checks token accounting, decode gating, event order, ledger closure and
the CLI contract.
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


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def ceil_div(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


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
    expectations = load(run_dir / "inputs" / "expectations.json")
    cases = load(run_dir / "results" / "case_results.json")

    executed = [item for item in cases if item.get("executed")]
    passed = [item for item in executed if item["result"]["status"] == "passed"]
    check("planned_matches", len(planned) == len(cases), len(planned))
    check("all_executed_passed", len(executed) == len(planned) == len(passed), len(passed))
    check(
        "checklist_consistent",
        summary["checklist"]["passed"] == len(passed)
        and summary["checklist"]["failed"] == 0
        and summary["checklist"]["consistent"] is True,
        summary["checklist"],
    )
    assertions = sum(len(item["result"]["assertions"]) for item in executed)
    check("assertions_counted", summary["real_counts"]["assertions"] == assertions and assertions > 0, assertions)
    check("exit_zero", args.harness_exit_code == 0 and meta["commands"][0]["exit_code"] == 0, args.harness_exit_code)
    check(
        "applicable_invariants",
        all(entry["ok"] for entry in summary["invariants"].values() if entry["applicable"]),
        {name: entry["ok"] for name, entry in summary["invariants"].items() if entry["applicable"]},
    )

    # ---------------------------------------------------------------- #
    # Recompute the hand arithmetic
    # ---------------------------------------------------------------- #
    model = expectations["model"]
    profile = expectations["profile"]
    layers = model["num_layers"]
    prompt = 8
    per_layer_prefill = (profile["attention_base_ns"] + profile["attention_per_token_ns"] * prompt) + (
        profile["mlp_base_ns"] + profile["mlp_per_token_ns"] * prompt
    )
    prefill_ns = layers * per_layer_prefill
    element_bytes = 2
    kv_bytes = 2 * model["num_kv_heads"] * model["head_dim"] * element_bytes * prompt
    bandwidth = Fraction(450, 8)
    transfer_ns = 500 + ceil_div(Fraction(kv_bytes) / bandwidth)
    decode_step = layers * (
        (profile["attention_base_ns"] + profile["attention_per_token_ns"])
        + (profile["mlp_base_ns"] + profile["mlp_per_token_ns"])
    )
    check("prefill_recomputed", prefill_ns == expectations["prefill_ns"] == 36000, prefill_ns)
    check("transfer_recomputed", transfer_ns == expectations["transfer_ns"] == 646, transfer_ns)
    check("decode_step_recomputed", decode_step == expectations["decode_step_ns"] == 15000, decode_step)
    check("kv_bytes_recomputed", kv_bytes == 8192, kv_bytes)

    records = {path.stem: load(path) for path in sorted((run_dir / "results" / "requests").glob("*.json"))}
    check("records_present", len(records) >= 12, sorted(records))

    # ---------------------------------------------------------------- #
    # Generic invariants over every recorded run
    # ---------------------------------------------------------------- #
    token_problems = []
    ledger_problems = []
    for name, payload in records.items():
        for record in payload["requests"]:
            times = record["token_ns"]
            if len(times) != record["emitted_tokens"]:
                token_problems.append((name, record["id"], "count"))
            if any(times[i] <= times[i - 1] for i in range(1, len(times))):
                token_problems.append((name, record["id"], "order"))
            if record["state"] == "finished" and len(times) != record["max_output_tokens"]:
                token_problems.append((name, record["id"], "short"))
            if record["state"] == "finished" and record["ttft_ns"] != times[0] - record["arrival_ns"]:
                token_problems.append((name, record["id"], "ttft"))
        totals = payload["ledger"]["totals"]
        if totals["occupied_bytes"] != 0 or totals["reserved_bytes"] != 0:
            ledger_problems.append((name, totals))
    check("token_accounting_consistent", not token_problems, token_problems[:5])
    check("ledger_closed_everywhere", not ledger_problems, ledger_problems[:5])

    # ---------------------------------------------------------------- #
    # Named cases
    # ---------------------------------------------------------------- #
    g01 = records["G01"]["requests"][0]
    expected_tokens = [
        prefill_ns,
        prefill_ns + transfer_ns + decode_step,
        prefill_ns + transfer_ns + 2 * decode_step,
    ]
    check("g01_tokens", expected_tokens == g01["token_ns"], g01["token_ns"])
    check("g01_ttft", prefill_ns == g01["ttft_ns"], g01["ttft_ns"])
    check(
        "g01_itl",
        [transfer_ns + decode_step, decode_step] == g01["inter_token_ns"],
        g01["inter_token_ns"],
    )
    check("g01_decode_start", prefill_ns + transfer_ns == g01["decode_start_ns"], g01["decode_start_ns"])
    check("g01_state", g01["state"] == "finished", g01["state"])

    g02_events = records["G02"]["events"]
    sources = [event["payload"].get("source") for event in g02_events if event["kind"] == "token_emit"]
    check("g02_sources", sources == ["prefill", "decode", "decode", "decode"], sources)

    g03_kinds = [event["kind"] for event in records["G03"]["events"]]
    check("g03_no_decode", "decode_ready" not in g03_kinds, g03_kinds[:8])
    check("g03_finish", prefill_ns == records["G03"]["requests"][0]["finish_ns"],
          records["G03"]["requests"][0]["finish_ns"])

    g04 = [record["ttft_ns"] for record in records["G04"]["requests"]]
    check("g04_ttft", g04 == [prefill_ns, 2 * prefill_ns], g04)

    g05_starts = [event["sim_time_ns"] for event in records["G05"]["events"] if event["kind"] == "kv_transfer_start"]
    check(
        "g05_starts",
        g05_starts == [index * per_layer_prefill for index in range(1, layers + 1)],
        g05_starts,
    )

    g06_events = records["G06"]["events"]
    completes = [event["sim_time_ns"] for event in g06_events if event["kind"] == "kv_transfer_complete"]
    check(
        "g06_decode_after_last_kv",
        bool(completes) and max(completes) == records["G06"]["requests"][0]["decode_start_ns"],
        {"last_kv": max(completes) if completes else None,
         "decode_start": records["G06"]["requests"][0]["decode_start_ns"]},
    )

    g07 = records["G07"]
    g07_transfers = [event for event in g07["events"] if event["kind"] == "kv_transfer_start"]
    check("g07_transfers", len(g07_transfers) == 8, len(g07_transfers))
    check("g07_finished", g07["requests"][0]["state"] == "finished", g07["requests"][0]["state"])
    check(
        "g07_prefill_slower",
        g07["requests"][0]["prefill_done_ns"] > prefill_ns,
        {"prefill_done": g07["requests"][0]["prefill_done_ns"], "pure_compute": prefill_ns},
    )

    g08 = records["G08"]
    check("g08_cancelled", g08["requests"][0]["state"] == "cancelled", g08["requests"][0]["state"])
    check("g08_no_tokens", g08["requests"][0]["emitted_tokens"] == 0, g08["requests"][0]["emitted_tokens"])
    check(
        "g08_ledger",
        g08["ledger"]["totals"]["occupied_bytes"] == 0
        and g08["ledger"]["totals"]["reserved_bytes"] == 0,
        g08["ledger"]["totals"],
    )

    g09 = records["G09"]
    timeouts = [event for event in g09["events"] if event["kind"] == "timeout"]
    check("g09_state", g09["requests"][0]["state"] == "timed_out", g09["requests"][0]["state"])
    check("g09_single_timeout", len(timeouts) == 1, len(timeouts))
    check("g09_reserved", g09["ledger"]["totals"]["reserved_bytes"] == 0,
          g09["ledger"]["totals"]["reserved_bytes"])

    g14_kinds = [event["kind"] for event in records["G14"]["events"]]
    positions = {kind: [i for i, value in enumerate(g14_kinds) if value == kind] for kind in set(g14_kinds)}
    check("g14_prefix", g14_kinds[:3] == ["run_start", "request_arrival", "binding_commit"], g14_kinds[:3])
    check(
        "g14_order",
        positions["request_arrival"][0] < positions["binding_commit"][0] < positions["compute_complete"][0],
        {key: positions[key][0] for key in ("request_arrival", "binding_commit", "compute_complete")},
    )
    check("g14_tokens", g14_kinds.count("token_emit") == 3, g14_kinds.count("token_emit"))
    check("g14_finish_once", g14_kinds.count("request_finish") == 1, g14_kinds.count("request_finish"))
    check(
        "g14_finish_after_tokens",
        positions["request_finish"][0] > positions["token_emit"][-1],
        {"finish": positions["request_finish"][0], "last_token": positions["token_emit"][-1]},
    )

    g16 = records["G16"]
    check(
        "g16_objects",
        len(g16["ledger"]["reservations"]) == 8,
        len(g16["ledger"]["reservations"]),
    )

    # ---------------------------------------------------------------- #
    # CLI artifacts
    # ---------------------------------------------------------------- #
    cli_ok = run_dir / "results" / "cli" / "ok"
    cli_timeout = run_dir / "results" / "cli" / "timeout"
    ok_summary = load(cli_ok / "run_summary.json")
    timeout_summary = load(cli_timeout / "run_summary.json")
    tokens = (cli_ok / "tokens.jsonl").read_text(encoding="utf-8").strip().splitlines()
    check("cli_ok_complete", ok_summary["complete"] is True, ok_summary["complete"])
    check("cli_ok_tokens", len(tokens) == 2, len(tokens))
    check("cli_ok_snapshot", (cli_ok / "config_snapshot.json").is_file())
    check("cli_timeout_complete", timeout_summary["complete"] is False, timeout_summary["complete"])
    check(
        "cli_timeout_names_request",
        timeout_summary["cancelled_or_timed_out"] == ["r0"],
        timeout_summary["cancelled_or_timed_out"],
    )
    check(
        "cli_timeout_clean",
        timeout_summary["ledger"]["totals"]["reserved_bytes"] == 0,
        timeout_summary["ledger"]["totals"],
    )

    # ---------------------------------------------------------------- #
    # Hashes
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
        "script": "scripts/verify_stage_g.py",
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
