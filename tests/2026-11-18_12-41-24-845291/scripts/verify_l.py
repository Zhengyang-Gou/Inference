"""Independent replay of the decision-free evaluation arithmetic."""

import collections
import hashlib
import json
import math
import sys
from pathlib import Path

from fixtures import read, write

root = Path(sys.argv[1]).resolve()
planned = read(root / "inputs/planned_cases.json")
results = read(root / "results/cases.json")
thresholds = read(root / "inputs/acceptance_thresholds.json")
checks = []

def check(key, outcome):
    checks.append((key, bool(outcome)))

check("every planned case ran", planned.keys() == results.keys())
check("every case passed", all(value == "passed" for value in results.values()))
matrix = collections.defaultdict(list)
for name, setup in planned.items():
    metrics = root / "results/metrics" / f"{name}.json"
    if not metrics.is_file():
        check(f"{name}: raw metrics saved", False)
        continue
    result = read(metrics)
    if setup["type"] == "ns3":
        raw_packets = [row.split(",") for row in (root / f"logs/{name}.log").read_text().splitlines()
                       if row.startswith("rx,")]
        last = max(int(line[1]) for line in raw_packets)
        check(f"{name}: packet count and byte total", len(raw_packets) == setup["expected_packets"]
              and sum(int(row[4]) for row in raw_packets) == setup["payload_bytes"])
        error = abs(last - setup["flow_drain_ns"])
        check(f"{name}: calibrated drain", last == result["ns3_drain_ns"]
              and result["flow_drain_ns"] == setup["flow_drain_ns"]
              and error == result["abs_error_ns"] and error <= thresholds["network_max_abs_error_ns"]
              and error / last <= thresholds["network_max_relative_error"])
        flow_count = setup["expected_packets"] // 16
        check(f"{name}: actual completed native flows", result["flow_stats"]["completed"] == flow_count)
        continue
    if setup["type"] == "analytic":
        model = read(root / "inputs/template/model.json")
        kv_per_layer = model["hidden_size"] * 4
        check("KV payload size reconciles across TP", all(
            row["bytes_per_token_model"] == kv_per_layer * model["num_layers"]
            for row in result["rows"]) and {row["tp"] for row in result["rows"]} == {1, 2})
        continue

    inputs = root / "inputs/scenarios" / name
    target = root / "results" / name
    workload = read(inputs / "workload.json")
    summary = read(target / "run_summary.json")
    ledger = read(target / "results/ledger_audit.json")
    events = [json.loads(line) for line in (target / "results/event_log.jsonl").read_text().splitlines()]
    tokens = collections.defaultdict(list)
    for line in (target / "tokens.jsonl").read_text().splitlines():
        row = json.loads(line)
        tokens[row["request"]].append(row["emit_ns"])
    req_metrics = {item["id"]: item for item in result["requests"]}
    req_records = {item["id"]: item for item in summary["requests_detail"]}
    check(f"{name}: input and output denominator", len(req_metrics) == len(workload["requests"]) == summary["requests"])
    all_met = 0
    for req in workload["requests"]:
        id_ = req["id"]
        record = req_records.get(id_)
        times = sorted(tokens[id_])
        gaps = [b - a for a, b in zip(times, times[1:])]
        f = times[0] - round(req["arrival"] * 1_000_000) if times else None
        h, i = (gaps[0] if gaps else None), max(gaps[1:], default=None)
        slo = read(inputs / f"slo-{req['slo']}.json")
        state = record["state"] if record else "rejected" if id_ in summary["rejected"] else "incomplete"
        met = (state == "finished" and len(times) == req["max_output_tokens"] and f is not None
               and f <= round(slo["ttft_ms"] * 1e6) and max(gaps, default=0) <= round(slo["itl_ms"] * 1e6))
        all_met += met
        item = req_metrics[id_]
        check(f"{name}:{id_}: independently recomputed F/H/I and SLO",
              (f,h,i,state,met) == (item["F_ns"],item["H_ns"],item["I_ns"],item["state"],item["slo_met"]))
    check(f"{name}: goodput", all_met == result["slo_passed"] and
          (result["measurement_ns"] == 0 or math.isclose(
              result["slo_goodput_requests_per_s"], 1e9 * all_met / result["measurement_ns"])))
    for domain, peak in result["ledger_peaks"].items():
        check(f"{name}:{domain}: peak", peak == max((
            x["occupied_bytes"] + x["reserved_bytes"] for x in ledger if x["domain"] == domain), default=0))
    commit = {event["operation"]: event["sim_time_ns"] for event in events
              if event["kind"] == "collective_submit" and event["payload"]["op"] != "p2p"}
    finish = {event["operation"]: event["sim_time_ns"] for event in events if event["kind"] == "collective_complete"}
    check(f"{name}: collective timing", len(commit) == result["collectives_submitted"] ==
          len(result["collective_durations"]) and all(
              row["operation"] in finish and finish[row["operation"]] - commit[row["operation"]] == row["ns"]
              for row in result["collective_durations"]))
    check(f"{name}: balanced native flows", result["engine"]["submitted"] == result["engine"]["completed"])
    if setup["type"] == "comparison":
        matrix[setup["parameters"][0]].append((result["binding"], result["gate"],
                                               result["paired_input_sha256"], result))
    if name == "expired-request":
        check("timeout stays in denominator", result["outcomes"] == {"timed_out": 1} and all_met == 0)

for context, variants in matrix.items():
    check(f"{context}: full factorial under identical inputs", len(variants) == 4 and
          {(binding, gate) for binding, gate, _, _ in variants} ==
          {("fixed", "fifo"), ("fixed", "slo"), ("window", "fifo"), ("window", "slo")}
          and len({sha for _, _, sha, _ in variants}) == 1)
    if context == "heterogeneous":
        check("real TP=2 collective samples", all(row["collectives_submitted"] > 0 for _, _, _, row in variants))
check("all planned workload contexts present", set(matrix) == {
    item["parameters"][0] for item in planned.values() if item["type"] == "comparison"})

for variant_a, variant_b in (("budget-with", "budget-without"), ("prefix-with", "prefix-without"),
                             ("protect-with", "protect-without")):
    pair = [root / "results/metrics" / f"{name}.json" for name in (variant_a, variant_b)]
    check(f"{variant_a}: same ablation inputs", all(path.exists() for path in pair) and
          read(pair[0])["paired_input_sha256"] == read(pair[1])["paired_input_sha256"])

failed = [key for key, status in checks if not status]
write(root / "results/independent.json", {"checks": len(checks), "passed": len(checks) - len(failed),
      "failed": len(failed), "failures": failed})
print(f"{len(checks) - len(failed)}/{len(checks)}", failed)
sys.exit(int(bool(failed)))
