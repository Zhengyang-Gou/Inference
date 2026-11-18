#!/usr/bin/env python
"""Stage I independent verifier.

Re-reads everything from the run directory without importing ``inference_sim``
and recomputes:

* checklist accounting identities and the pass/fail counts,
* the hand-checked single-request arithmetic (profile, KV bytes, link rate),
* predicted-vs-actual equality for every case that recorded both,
* the snapshot digest and the decision-time field whitelist,
* margin coverage, applicability, gate denials and CLI artefacts,
* every listed source file hash in ``source_manifest.json``.

Any failed check makes the verifier exit non-zero.
"""

from __future__ import annotations

import hashlib
import json
import math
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


def digest_of(document: dict) -> str:
    payload = {k: v for k, v in document.items() if k != "digest"}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    v.check("no_not_executed", checklist["not_executed"] == 0, str(checklist["not_executed_cases"]))
    v.check("planned_18", checklist["planned"] == 18, str(checklist["planned"]))

    planned = load(run_dir / "inputs" / "planned_cases.json")
    v.check("planned_cases_have_ids",
            [item["case_id"] for item in planned] == [f"I{index:02d}" for index in range(1, 19)])

    case_results = load(results / "case_results.json")
    all_assertions = 0
    for item in case_results:
        result = item.get("result", {})
        all_assertions += result.get("assertions_total", 0)
        v.check(f"{item['case_id']}_passed", item.get("executed") and result.get("status") == "passed",
                result.get("reason", ""))
        for assertion in result.get("assertions", []):
            if not assertion.get("passed"):
                v.check(f"{item['case_id']}_{assertion.get('name')}", False, json.dumps(assertion))
    v.check("assertions_match_summary", all_assertions == summary["real_counts"]["assertions"],
            f"{all_assertions} vs {summary['real_counts']['assertions']}")

    expectations = load(run_dir / "inputs" / "expectations.json")
    rate_milli = expectations["bandwidth_milli_bytes_per_ns"]
    latency_ns = expectations["latency_ns"]
    profile = expectations["profile"]
    block_bytes = expectations["kv_block_bytes_prompt8"]
    # Hand arithmetic with integers and rational ceil only.
    attention = profile["attention_base_ns"] + profile["attention_per_token_ns"] * 8
    mlp = profile["mlp_base_ns"] + profile["mlp_per_token_ns"] * 8
    prefill = 4 * (attention + mlp)
    kv_ns = latency_ns + -(-block_bytes * 1000 // rate_milli)
    # The last layer's KV block can only leave after that layer finishes, so the
    # decode side starts at prefill + kv_ns (the KV trails the last layer).
    last_kv = prefill + kv_ns
    decode_step = 4 * (
        profile["attention_base_ns"] + profile["attention_per_token_ns"] * 1
        + profile["mlp_base_ns"] + profile["mlp_per_token_ns"] * 1
    )
    tokens = [prefill, max(prefill, last_kv) + decode_step, max(prefill, last_kv) + 2 * decode_step]
    hand = expectations["hand_checked"]
    v.check("hand_ttft", hand["ttft_ns"] == prefill)
    v.check("hand_handoff", hand["handoff_ns"] == tokens[1] - tokens[0])
    v.check("hand_max_itl", hand["max_itl_ns"] == tokens[2] - tokens[1])
    v.check("hand_transfer_ns", expectations["kv_transfer_ns"] == kv_ns)

    def case_doc(case_id: str) -> dict:
        return load(results / "i" / f"{case_id}.json")

    i01 = case_doc("I01")
    v.check("i01_predicted_tokens", i01["predicted"]["token_ns"] == tokens, str(i01["predicted"]["token_ns"]))
    v.check("i01_actual_tokens", i01["actual"]["token_ns"] == tokens)
    v.check("i01_predicted_ttft", i01["predicted"]["predicted"]["ttft_ns"] == prefill)
    v.check("i01_predicted_handoff", i01["predicted"]["predicted"]["handoff_ns"] == tokens[1] - tokens[0])
    v.check("i01_predicted_max_itl", i01["predicted"]["predicted"]["max_itl_ns"] == tokens[2] - tokens[1])

    def _as_items(value):
        return value if isinstance(value, list) else [value]

    for case_id, doc in (
        ("I02", case_doc("I02")), ("I05", case_doc("I05")),
    ):
        predicted = [item["token_ns"] for item in _as_items(doc["predicted"])]
        actual = [item["token_ns"] for item in _as_items(doc["actual"])]
        v.check(f"{case_id}_predicted_equals_actual", predicted == actual)

    i03 = case_doc("I03")
    v.check("i03_predicted_equals_actual",
            [item["token_ns"] for item in i03["predicted"]] == [item["token_ns"] for item in i03["actual"]])
    v.check("i03_contention_visible",
            i03["predicted"][1]["predicted"]["ttft_ns"] > i03["predicted"][0]["predicted"]["ttft_ns"])

    i04 = case_doc("I04")
    for name in ("alone", "together"):
        outcome = i04["outcomes"][name]
        v.check(f"i04_{name}_matches", outcome["prediction"]["token_ns"] == outcome["actual"]["token_ns"])
    v.check("i04_contention_grows_ttft",
            i04["outcomes"]["together"]["prediction"]["predicted"]["ttft_ns"]
            > i04["outcomes"]["alone"]["prediction"]["predicted"]["ttft_ns"])

    i06 = case_doc("I06")
    v.check("i06_in_flight", i06["in_flight_bytes"] == expectations["kv_block_bytes_prompt32"])
    v.check("i06_matches", i06["predicted"]["token_ns"] == i06["actual"]["token_ns"])
    v.check("i06_agreement", i06["agreement"]["exact"] is True)

    for case_id in ("I01", "I02", "I03", "I05", "I06", "I10"):
        doc = case_doc(case_id)
        if "agreement" not in doc:
            continue
        v.check(f"{case_id}_agreement_exact", doc["agreement"].get("exact") is True)

    i07 = case_doc("I07")
    v.check("i07_engine_stats_unchanged", i07["before"]["engine_stats"] == i07["after"]["engine_stats"])
    v.check("i07_ledger_unchanged", i07["before"]["ledger"] == i07["after"]["ledger"])

    i08 = case_doc("I08")
    snapshot = i08["snapshot"]
    v.check("i08_digest", snapshot["digest"] == digest_of(snapshot))
    v.check("i08_digest_recomputed_field", snapshot["digest"] == i08["digest_recomputed"])
    allowed = {
        "id", "arrival_ns", "prompt_tokens", "max_output_tokens", "prefill_instance",
        "decode_instance", "state", "emitted_tokens", "token_ns", "prefill_done_ns",
        "decode_start_ns", "finish_ns",
    }
    fields = {key for item in snapshot["requests"] for key in item}
    v.check("i08_field_whitelist", fields <= allowed, str(sorted(fields - allowed)))
    v.check("i08_only_past_requests", [item["id"] for item in snapshot["requests"]] == ["r0"])
    r0 = next(item for item in snapshot["requests"] if item["id"] == "r0")
    v.check("i08_no_future_tokens", r0["token_ns"] == [] and r0["finish_ns"] is None)

    i09 = case_doc("I09")
    outputs = i09["outputs"]
    v.check("i09_same_tokens",
            [item["token_ns"] for item in outputs["plain"]["requests"]]
            == [item["token_ns"] for item in outputs["with_prediction"]["requests"]])
    v.check("i09_same_flow_counts",
            outputs["plain"]["stats"]["submitted"] == outputs["with_prediction"]["stats"]["submitted"])

    i11 = case_doc("I11")
    applicability = {item["request"]: item["applicable"] for item in i11["predicted"]}
    v.check("i11_one_na", applicability["one"] == {"ttft": True, "handoff": False, "max_itl": False})
    v.check("i11_two_na", applicability["two"] == {"ttft": True, "handoff": True, "max_itl": False})
    v.check("i11_three", applicability["three"] == {"ttft": True, "handoff": True, "max_itl": True})
    for item in i11["predicted"]:
        if not item["applicable"]["handoff"]:
            v.check(f"i11_{item['request']}_handoff_none", item["predicted"]["handoff_ns"] is None)

    i12 = case_doc("I12")
    v.check("i12_classification_tight",
            i12["outcomes"]["tight"]["predicted_meets"] == i12["outcomes"]["tight"]["actual_meets"] is False)
    v.check("i12_classification_loose",
            i12["outcomes"]["loose"]["predicted_meets"] == i12["outcomes"]["loose"]["actual_meets"] is True)

    i13 = case_doc("I13")
    v.check("i13_samples", len(i13["covered"]) == 6)
    v.check("i13_zero_error", all(item["error_ns"] == 0 for item in i13["covered"]))
    v.check("i13_margin_covers", all(abs(item["error_ns"]) <= item["margin_ns"] for item in i13["covered"]))

    i14 = case_doc("I14")
    v.check("i14_tokens_match", i14["predicted_tokens"] == i14["actual_tokens"])
    v.check("i14_denied", i14["denied"] > 0, str(i14["denied"]))
    v.check("i14_blocks_done", all(state == "done" for state in
                                    [block["state"] for block in i14["gate"]["blocks"]]))
    v.check("i14_gate_delays", i14["predicted_tokens"][1] > i14["ungated_tokens"][1])

    i15 = case_doc("I15")
    v.check("i15_samples", i15["error_report"]["samples"] == 6)
    v.check("i15_max_error", i15["error_report"]["max_abs_error_ns"] == 0)
    v.check("i15_within_margin", i15["error_report"]["all_within_margin"] is True)
    v.check("i15_shadow_runs", i15["shadow_runs"] == 1)
    v.check("i15_shadow_events", i15["shadow_python_events"] > 0)

    cli_dir = results / "cli" / "predict"
    predictions = load(cli_dir / "predictions.json")
    errors = load(cli_dir / "results" / "prediction_errors.json")
    v.check("i16_predicted_tokens", predictions["prediction"]["requests"][0]["token_ns"] == tokens)
    v.check("i16_error_samples", errors["samples"] == 3)
    v.check("i16_max_error", errors["max_abs_error_ns"] == 0)
    v.check("i16_within_margin", errors["all_within_margin"] is True)
    v.check("i16_agreement", errors["agreement"]["exact"] is True)

    i17 = case_doc("I17")
    codes = {item["case"]: item["codes"] for item in i17["outcomes"]}
    v.check("i17_duplicate", codes["duplicate"] == ["PRED_INVALID_CANDIDATE"])
    v.check("i17_foreign", codes["foreign_instance"] == ["PRED_INVALID_CANDIDATE"])
    v.check("i17_mismatch", codes["snapshot_mismatch"] == ["PRED_SNAPSHOT_MISMATCH"])
    v.check("i17_pp2", codes["pp2_rejected"] == ["PRED_INVALID_CANDIDATE"])

    i18 = case_doc("I18")
    v.check("i18_deterministic", i18["first"] == i18["second"])
    v.check("i18_shadow_runs", i18["shadow_runs"] == 2)
    v.check("i18_matches", i18["first"]["requests"][0]["token_ns"] == i18["actual"]["token_ns"])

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
    v.check("meta_stage", meta["stage"] == "I")
    v.check("meta_commands", len(meta["commands"]) == 1)
    v.check("meta_timezone", meta["timezone"] == "Asia/Shanghai")

    failed = [item for item in v.checks if not item["ok"]]
    report = {
        "stage": "I",
        "checks_total": len(v.checks),
        "checks_passed": len(v.checks) - len(failed),
        "checks_failed": len(failed),
        "failed": failed,
        "hand_checked": {
            "tokens_ns": tokens,
            "kv_transfer_ns": kv_ns,
            "prefill_ns": prefill,
            "decode_step_ns": decode_step,
        },
    }
    (run_dir / "results" / "verify_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"verify stage I: {report['checks_passed']}/{report['checks_total']} checks passed")
    for item in failed:
        print(f"  FAILED {item['name']}: {item['detail']}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
