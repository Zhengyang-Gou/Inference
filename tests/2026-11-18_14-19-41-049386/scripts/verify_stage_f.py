#!/usr/bin/env python
"""Independent stage F audit.

Re-reads the recorded ledgers and case results without importing
``inference_sim`` and recomputes the arithmetic:

* shard size from the model document and the shard split,
* ``occupied + reserved <= capacity`` for every domain in every snapshot,
* object bytes summing to the domain's occupied bytes,
* audit chains: each reservation has exactly one terminal action,
* the specific numbers for every case (exact fit, contention, conversion,
  rollback, shared prefix, read protection, P/D budgets).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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


def ledger_of(run_dir: Path, case_id: str) -> dict:
    return load(run_dir / "results" / "ledgers" / f"{case_id}.json")


def domain_state(payload: dict, name: str) -> dict:
    for entry in payload["ledger"]["domains"]:
        if entry["domain"] == name:
            return entry
    raise KeyError(name)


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
    geometry_doc = load(run_dir / "inputs" / "geometry.json")
    cases = load(run_dir / "results" / "case_results.json")

    # ---------------------------------------------------------------- #
    # Accounting
    # ---------------------------------------------------------------- #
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
    # Geometry recomputed from the model document
    # ---------------------------------------------------------------- #
    geometry = geometry_doc["local"]
    model = geometry_doc["model"]
    element_bytes = {"float32": 4, "float16": 2, "bfloat16": 2, "bf16": 2, "fp16": 2}.get(
        str(model["kv_dtype"]).lower(), 2
    )
    per_head = 2 * model["head_dim"] * element_bytes
    expected_per_token_layer_shard = per_head * (model["num_kv_heads"] // geometry["shards"])
    expected_token_bytes = (
        model["num_layers"] * model["num_kv_heads"] * 2 * model["head_dim"] * element_bytes
    )
    check(
        "geometry_shard_bytes",
        geometry["bytes_per_token_layer_shard"] == expected_per_token_layer_shard == 2048,
        {"recorded": geometry["bytes_per_token_layer_shard"], "recomputed": expected_per_token_layer_shard},
    )
    check(
        "geometry_token_bytes_consistent",
        geometry["bytes_per_token"]
        == geometry["layers"] * geometry["shards"] * geometry["bytes_per_token_layer_shard"],
        {"recorded": geometry["bytes_per_token"]},
    )
    check(
        "local_geometry_scaled_from_model",
        geometry["kv_heads"] == model["num_kv_heads"]
        and geometry["head_dim"] == model["head_dim"]
        and geometry["layers"] <= model["num_layers"],
        {"layers": geometry["layers"], "model_layers": model["num_layers"]},
    )

    capacity = geometry_doc["capacity_bytes"]
    token_object = geometry_doc["object_bytes"]
    check("object_is_eight_tokens", token_object == geometry["bytes_per_token_layer_shard"] * 8, token_object)

    # ---------------------------------------------------------------- #
    # Every snapshot respects the capacity bound
    # ---------------------------------------------------------------- #
    snapshots = {}
    bound_problems = []
    sum_problems = []
    for path in sorted((run_dir / "results" / "ledgers").glob("*.json")):
        payload = load(path)
        snapshots[path.stem] = payload
        for entry in payload["ledger"]["domains"]:
            if entry["occupied_bytes"] < 0 or entry["reserved_bytes"] < 0:
                bound_problems.append((path.stem, entry["domain"], "negative"))
            if entry["occupied_bytes"] + entry["reserved_bytes"] > entry["capacity_bytes"]:
                bound_problems.append((path.stem, entry["domain"], entry))
            if entry["free_bytes"] != entry["capacity_bytes"] - entry["occupied_bytes"] - entry["reserved_bytes"]:
                bound_problems.append((path.stem, entry["domain"], "free mismatch"))
        for entry in payload.get("audit", []):
            if entry["free_bytes"] < 0:
                bound_problems.append((path.stem, entry["reservation"], "audit free negative"))
        catalog = payload.get("catalog")
        if catalog:
            for entry in payload["ledger"]["domains"]:
                ready = sum(
                    obj["bytes"]
                    for obj in catalog["objects"]
                    if obj["state"] == "ready" and obj["domain"] == entry["domain"]
                )
                if ready != entry["occupied_bytes"]:
                    sum_problems.append((path.stem, entry["domain"], ready, entry["occupied_bytes"]))
    check("capacity_bound_everywhere", not bound_problems, bound_problems[:5])
    check("objects_sum_to_occupied", not sum_problems, sum_problems[:5])

    # ---------------------------------------------------------------- #
    # Case-specific numbers
    # ---------------------------------------------------------------- #
    f02 = ledger_of(run_dir, "F02")
    state = domain_state(f02, "mem:gpu:node0/gpu0")
    check("f02_exactly_full", state["occupied_bytes"] == capacity and state["free_bytes"] == 0, state)

    f03 = ledger_of(run_dir, "F03")
    state = domain_state(f03, "mem:gpu:node0/gpu0")
    check("f03_unchanged", state["occupied_bytes"] == 0 and state["reserved_bytes"] == capacity, state)
    check("f03_objects", len(f03["catalog"]["objects"]) == 4, len(f03["catalog"]["objects"]))

    f04 = ledger_of(run_dir, "F04")
    state = domain_state(f04, "mem:gpu:node0/gpu0")
    reserved_objects = [
        obj
        for obj in f04["catalog"]["objects"]
        if obj["state"] == "reserved" and obj["instance"] == "d0"
    ]
    check("f04_full_reservation", state["reserved_bytes"] == capacity and state["free_bytes"] == 0, state)
    check("f04_one_winner", len(reserved_objects) == 1 and reserved_objects[0]["instance"] == "d0", reserved_objects)

    f05 = ledger_of(run_dir, "F05")
    prefix = [obj for obj in f05["catalog"]["objects"] if obj["kind"] == "prefix"][0]
    check("f05_single_allocation", prefix["bytes"] == token_object and prefix["state"] == "released", prefix)
    check(
        "f05_counted_once",
        domain_state(f05, "mem:gpu:node0/gpu0")["occupied_bytes"] == 0,
        domain_state(f05, "mem:gpu:node0/gpu0"),
    )

    f06 = ledger_of(run_dir, "F06")
    state = domain_state(f06, "mem:gpu:node0/gpu0")
    check("f06_conversion", state["occupied_bytes"] == token_object and state["reserved_bytes"] == 0, state)

    f07 = ledger_of(run_dir, "F07")
    state = domain_state(f07, "mem:gpu:node0/gpu0")
    check("f07_rollback", state["occupied_bytes"] == 0 and state["reserved_bytes"] == 0, state)
    check("f07_object_aborted", f07["catalog"]["objects"][0]["state"] == "aborted", f07["catalog"]["objects"][0])

    f08 = ledger_of(run_dir, "F08")
    state = domain_state(f08, "mem:gpu:node0/gpu0")
    check("f08_two_committed", state["occupied_bytes"] == 2 * token_object, state)
    check("f08_nothing_reserved", state["reserved_bytes"] == 0, state)
    aborted = [obj for obj in f08["catalog"]["objects"] if obj["state"] == "aborted"]
    check("f08_tx_object_aborted", len(aborted) == 1, aborted)

    f09 = ledger_of(run_dir, "F09")
    released = [obj for obj in f09["catalog"]["objects"] if obj["state"] == "released"]
    check("f09_released_after_read", len(released) == 1 and released[0]["reads"] == 0, released)
    check("f09_occupied_zero", domain_state(f09, "mem:gpu:node0/gpu0")["occupied_bytes"] == 0, f09["ledger"]["totals"])

    f10 = ledger_of(run_dir, "F10")
    states = {obj["state"] for obj in f10["catalog"]["objects"]}
    check("f10_states", states == {"released", "aborted"}, sorted(states))

    f11 = load(run_dir / "results" / "case_results.json")
    observed = next(item for item in f11 if item["case_id"] == "F11")["result"]["observed"]
    prefill_doc, decode_doc = observed["prefill"], observed["decode"]
    check(
        "f11_prefill_bytes",
        prefill_doc["kv_bytes"] == 4 * 2 * expected_per_token_layer_shard * 8,
        prefill_doc["kv_bytes"],
    )
    check(
        "f11_decode_bytes",
        decode_doc["kv_bytes"] == 2 * 2 * expected_per_token_layer_shard * 10,
        decode_doc["kv_bytes"],
    )
    check("f11_objects", prefill_doc["objects"] == 8 and decode_doc["objects"] == 4, [prefill_doc["objects"], decode_doc["objects"]])
    check("f11_buffers", prefill_doc["buffer_bytes"] == 4096 and decode_doc["buffer_bytes"] == 2048, [prefill_doc["buffer_bytes"], decode_doc["buffer_bytes"]])

    f12 = next(item for item in f11 if item["case_id"] == "F12")["result"]["observed"]
    check("f12_growth", f12["plan"]["growth_tokens"] == 5, f12["plan"]["growth_tokens"])
    check("f12_capacity_tokens", f12["plan"]["input_tokens"] + f12["plan"]["growth_tokens"] == 9, f12["plan"])

    f13 = ledger_of(run_dir, "F13")
    buffers = [item for item in f13["ledger"]["reservations"] if item["note"] == "working buffer"]
    check("f13_buffer_separate", len(buffers) == 1 and buffers[0]["bytes"] == 1000, buffers)
    check(
        "f13_occupied_is_kv",
        domain_state(f13, "mem:gpu:node0/gpu0")["occupied_bytes"]
        == 2 * expected_per_token_layer_shard * 4,
        domain_state(f13, "mem:gpu:node0/gpu0"),
    )

    f18 = next(item for item in f11 if item["case_id"] == "F18")["result"]["observed"]
    chains: dict[str, list[str]] = {}
    for entry in f18["audit"]:
        chains.setdefault(entry["reservation"], []).append(entry["action"])
    allowed = {
        ("reserve", "commit", "release"),
        ("reserve", "rollback"),
        ("reserve", "commit"),
        ("reserve",),
    }
    check("f18_chains_valid", all(tuple(actions) in allowed for actions in chains.values()), chains)
    check("f18_two_reservations", len(chains) == 2, chains)
    check(
        "f18_single_terminal",
        all(actions[-1] in ("release", "rollback") for actions in chains.values()),
        {key: value[-1] for key, value in chains.items()},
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

    # ---------------------------------------------------------------- #
    # Publish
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
        "script": "scripts/verify_stage_f.py",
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
