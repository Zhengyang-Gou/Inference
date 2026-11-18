"""Recompute window objectives, completions and ledger facts from raw files."""

from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

from fixtures import read, write

root = Path(sys.argv[1])
checks = []

def check(name, condition):
    checks.append((name, bool(condition)))

cases = read(root / "results/cases.json")
check("planned IDs match executed case IDs", set(read(root / "inputs/planned_cases.json")) ==
      {case["id"] for case in cases})
check("all cases passed", all(case["status"] == "passed" for case in cases))

for directory in sorted((root / "results").glob("k*")):
    if not (directory / "binding_decisions.json").exists():
        continue
    s = read(directory / "run_summary.json")
    tree = read(directory / "binding_decisions.json")
    log = [json.loads(line) for line in (directory / "results/event_log.jsonl").read_text().splitlines()]
    ledger = read(directory / "results/ledger_audit.json")
    requests = read(root / "inputs/scenarios" / directory.name / "workload.json")["requests"]
    name = directory.name
    check(f"{name}: all arrivals accounted for", s["requests"] == len(requests) and
          len(tree["outcomes"]) == len(requests))
    check(f"{name}: token chronology", all(
        times == sorted(times) and (not times or row["ttft_ns"] == times[0] - row["arrival_ns"])
        for row in s["requests_detail"] for times in [row["token_ns"]]))
    check(f"{name}: no request reassigned", max(Counter(
        event["request"] for event in log if event["kind"] == "binding_commit"
    ).values(), default=0) <= 1)
    check(f"{name}: reservations and occupied close", s["ledger"]["totals"]["occupied_bytes"] ==
          s["ledger"]["totals"]["reserved_bytes"] == 0)
    capacities = {domain["domain"]: domain["capacity_bytes"] for domain in s["ledger"]["domains"]}
    check(f"{name}: ledger audit obeys capacities", all(
        row["occupied_bytes"] + row["reserved_bytes"] + row["free_bytes"] == capacities[row["domain"]]
        and min(row["occupied_bytes"], row["reserved_bytes"], row["free_bytes"]) >= 0
        for row in ledger))
    for index, w in enumerate(tree["decisions"]):
        check(f"{name}:{index}: clock cost exact", w["dispatch_ns"] - w["at_ns"] ==
              tree["policy"]["dispatch_cost_ns"] and w["wall_ns"] > 0)
        if w["search"] == "bounded":
            check(f"{name}:{index}: search budget", len(w["trials"]) <= tree["policy"]["evaluation_budget"])
        scored = [((0, 0, Fraction(0), 0), ())]
        for trial in w["trials"]:
            if trial["status"] == "capacity":
                check(f"{name}:{index}: real capacity constraint",
                      any(size > w["free_bytes"][domain] for domain, size in trial["bytes"].items()))
            if trial["status"] != "feasible":
                continue
            margins = {key: Fraction(value) for key, value in trial["margins"].items()}
            objective = (len(set(w["due"]) & margins.keys()), sum(x >= 0 for x in margins.values()),
                         sum(margins.values(), Fraction(0)), len(margins))
            listed = trial["score"]
            check(f"{name}:{index}: objective arithmetic",
                  objective == (listed[0], listed[1], Fraction(listed[2]), listed[3]))
            scored.append((objective, tuple(tuple(row) for row in trial["bindings"])))
        maximum = max(obj for obj, _ in scored)
        chosen = min(key for obj, key in scored if obj == maximum)
        check(f"{name}:{index}: chosen plan leads evaluated plans", chosen == tuple(map(tuple, w["selected"])))

    if name == "k01":
        w = tree["decisions"][0]
        domains = [None, *map(tuple, tree["reachable_pairs"])]
        ids = sorted(row["id"] for row in requests)
        combinations = {
            tuple((id_, *pair) for id_, pair in zip(ids, vector) if pair is not None)
            for vector in product(domains, repeat=len(ids)) if any(vector)
        }
        check("K01 independent enumeration covers all assignments and deferrals",
              {tuple(map(tuple, t["bindings"])) for t in w["trials"]} == combinations)
        check("K01 prediction matches actual token trace",
              {x["request"]: x["token_ns"] for x in w["prediction"]["requests"]} ==
              {x["id"]: x["token_ns"] for x in s["requests_detail"]})

if (root / "results/atomic.json").exists():
    doc = read(root / "results/atomic.json")
    check("shared source survives one participant timeout", doc["shared_read_states"] == {"a": "finished", "c": "timed_out", "d": "finished"})
    rollback = Counter(x["reservation"] for x in doc["rollback_audit"] if x["action"] == "rollback")
    reservations = Counter(x["reservation"] for x in doc["rollback_audit"] if x["action"] == "reserve")
    check("all partial reservations rolled back exactly once", bool(rollback) and rollback == reservations)
    check("retry after rollback fully drains", doc["requests"]["complete"] and
          doc["final"]["totals"]["occupied_bytes"] == doc["final"]["totals"]["reserved_bytes"] == 0)
else:
    check("atomic evidence present", False)

failed = [name for name, ok in checks if not ok]
write(root / "results/independent.json", {"checks": len(checks), "passed": len(checks) - len(failed),
      "failed": len(failed), "failures": failed})
print(len(checks), "checks", failed)
sys.exit(int(bool(failed)))
