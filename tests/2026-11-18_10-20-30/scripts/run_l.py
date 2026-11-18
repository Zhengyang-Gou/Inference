"""Controlled factorial comparison, ablations, and an ns-3 link reference."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

from fixtures import fixture, read, req, write

FACTORS = (("fixed", "fifo"), ("fixed", "slo"), ("window", "fifo"), ("window", "slo"))
CONTEXTS = {
    "uniform": {"seed": 11, "tp": 1, "count": 2, "prompt": 24},
    "burst": {"seed": 29, "tp": 1, "count": 3, "prompt": 32, "slow": 2},
    "heterogeneous": {"seed": 41, "tp": 2, "count": 2, "prompt": 48, "slow": 2},
    "burst-repeat": {"seed": 43, "tp": 1, "count": 3, "prompt": 32, "slow": 2},
}
CALIBRATION = {
    "link-single": {"expected_packets": 16, "payload_bytes": 16384, "flow_drain_ns": 17108, "payload_drain_ns": 16884},
    "link-shared": {"expected_packets": 32, "payload_bytes": 32768, "flow_drain_ns": 33716, "payload_drain_ns": 33268},
    "link-duplex": {"expected_packets": 32, "payload_bytes": 32768, "flow_drain_ns": 17108, "payload_drain_ns": 16884},
}
ABLAT = {
    "budget-with": {"reserve": 300},
    "budget-without": {"reserve": 0},
    "prefix-with": {"prefix": True},
    "prefix-without": {"prefix": False},
    "protect-with": {"protect": True},
    "protect-without": {"protect": False},
    "shorter-window": {"window": 2000},
    "expired-request": {"timeout": 100},
}


def bounds(request, slo):
    return int(round(slo["ttft_ms"] * 1e6)), int(round(slo["itl_ms"] * 1e6))


def command(root, name, argv, *, cwd=None):
    start = perf_counter_ns()
    with (root / "logs" / f"{name}.log").open("w", encoding="utf-8") as handle:
        proc = subprocess.run(argv, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, check=False)
    spent = perf_counter_ns() - start
    write(root / "logs" / f"{name}.json", {"argv": argv, "exit_code": proc.returncode,
                                          "wall_ns": spent})
    return proc.returncode, spent


def events(directory):
    return [json.loads(row) for row in (directory / "results/event_log.jsonl").read_text().splitlines()]


def performance(directory, scenario, spent, returncode):
    summary = read(directory / "run_summary.json")
    input_root = scenario.parent
    workload = read(input_root / "workload.json")
    policy = read(input_root / "policy.json")
    slos = {row["id"]: row for row in (read(path) for path in input_root.glob("slo-*.json"))}
    records = {row["id"]: row for row in summary["requests_detail"]}
    samples = []
    for request in workload["requests"]:
        id_ = request["id"]
        row = records.get(id_)
        ttft_limit, itl_limit = bounds(request, slos[request.get("slo", workload["slo"])])
        metrics = [None, None, None]
        if row and row["token_ns"]:
            ts = row["token_ns"]
            intervals = [b - a for a, b in zip(ts, ts[1:])]
            metrics = [ts[0] - row["arrival_ns"], intervals[0] if intervals else None,
                       max(intervals[1:], default=None)]
        state = row["state"] if row else "rejected" if id_ in summary["rejected"] else "incomplete"
        meets = state == "finished" and all(
            actual is None or actual <= target
            for actual, target in zip(metrics, (ttft_limit, itl_limit, itl_limit), strict=True)
        )
        samples.append({"id": id_, "state": state, "F_ns": metrics[0], "H_ns": metrics[1],
                        "I_ns": metrics[2], "slo_met": meets, "limits_ns": [ttft_limit, itl_limit, itl_limit],
                        "output_budget": request["max_output_tokens"],
                        "output_count": len(row["token_ns"]) if row else 0})
    decisions_path = directory / "binding_decisions.json"
    decisions_doc = read(decisions_path) if decisions_path.exists() else {}
    decisions = decisions_doc.get("decisions", [])
    predicted = {
        row["request"]: row["predicted"]
        for window in decisions if window["committed"]
        for row in window["prediction"].get("requests", []) if row["role"] == "candidate"
    }
    if (directory / "predictions.json").exists():
        offline = read(directory / "predictions.json")
        predicted = {row["request"]: row["predicted"] for row in offline["prediction"]["requests"]}
    error_ns = []
    for row in samples:
        guess = predicted.get(row["id"], {})
        for key, metric in zip(("ttft_ns", "handoff_ns", "max_itl_ns"), ("F_ns", "H_ns", "I_ns"), strict=True):
            if guess.get(key) is not None and row[metric] is not None:
                error_ns.append(abs(guess[key] - row[metric]))
    event_log = events(directory)
    starts = {e["operation"]: e for e in event_log if e["kind"] == "collective_submit"
              and e["payload"]["op"] != "p2p"}
    completes = {e["operation"]: e["sim_time_ns"] for e in event_log if e["kind"] == "collective_complete"}
    durations = [
        {"operation": name, "op": start["payload"]["op"], "bytes": start["payload"]["bytes"],
         "flows": start["payload"]["flows"], "ns": completes[name] - start["sim_time_ns"]}
        for name, start in starts.items() if name in completes
    ]
    served = sum(row["slo_met"] for row in samples)
    start = min(round(row["arrival"] * 1e6) for row in workload["requests"])
    end = max([round(row["arrival"] * 1e6) for row in workload["requests"]]
              + [row["finish_ns"] for row in records.values() if row["finish_ns"] is not None]
              + [o["at_ns"] for o in decisions_doc.get("outcomes", {}).values()
                 if o["state"] == "rejected"])
    duration = end - start
    matrix_sha = hashlib.sha256()
    for name in ("model.json", "deployment.json", "topology.json", "workload.json",
                 "slo-loose.json", "slo-tight.json"):
        matrix_sha.update((input_root / name).read_bytes())
    matrix_sha.update((directory / "../../inputs/profile.json").resolve().read_bytes())

    return {
        "paired_input_sha256": matrix_sha.hexdigest(), "binding": policy["binding"]["mode"],
        "gate": policy["kv_gate"]["mode"], "seed": workload["seed"],
        "tp": read(input_root / "deployment.json")["instances"][0]["parallel"]["tp"], "ep": 1,
        "exit_code": returncode, "end_to_end_wall_ns": spent,
        "binding_wall_ns": sum(row["wall_ns"] for row in decisions),
        "modeled_dispatch_cost_ns_per_admission": decisions_doc.get("policy", {}).get("dispatch_cost_ns", 0),
        "kv_prediction_wall_ms": sum(row["predictor_wall_ms"]
                                     for row in summary.get("kv_scheduler", {}).get("rankings", [])),
        "binding_searches": len(decisions),
        "outcomes": dict(Counter(r["state"] for r in samples)),
        "requests": samples, "slo_passed": served, "measurement_ns": duration,
        "slo_goodput_requests_per_s": served * 1e9 / duration if duration else None,
        "F_ns": sorted(row["F_ns"] for row in samples if row["F_ns"] is not None),
        "H_ns": sorted(row["H_ns"] for row in samples if row["H_ns"] is not None),
        "I_ns": sorted(row["I_ns"] for row in samples if row["I_ns"] is not None),
        "collectives_submitted": len(starts), "collective_durations": durations,
        "ledger_peaks": summary["ledger_peaks"], "prediction_abs_errors_ns": error_ns,
        "engine": summary["engine"],
    }


def workload_case(root, name, requests, *, binding="window", gate="fifo", reserve=300,
                  prefix=False, protect=True, timeout=None, expected=0, **kwargs):
    scenario = fixture(root, name, requests, binding=binding, gate=gate, **kwargs)
    scenario_document = read(scenario)
    scenario_document["stage"] = "L"
    write(scenario, scenario_document)
    target = root / "results" / name
    args = [sys.executable, "-m", "inference_sim", "run", "--stage", "L",
            "--scenario", str(scenario), "--run-dir", str(target),
            "--build-dir", str(root / "build/flowsim"), "--profile", str(root / "inputs/profile.json"),
            "--gate-reserve-milli", str(reserve), "--binding-budget", "32",
            "--binding-dispatch-ns", "150"]
    if prefix:
        prefix_doc = scenario.parent / "prefixes.json"
        write(prefix_doc, {req["id"]: "same-prompt" for req in requests})
        args.extend(("--binding-prefixes", str(prefix_doc)))
    if not protect:
        args.append("--binding-no-protection")
    if timeout is not None:
        args.extend(("--request-timeout-ns", str(timeout)))
    if binding == "fixed":
        args.append("--predict")
    code, spent = command(root, name, args)
    assert code == expected, f"{name}: exit {code}, expected {expected}"
    summary = read(target / "run_summary.json")
    assert not summary["violations"] and not summary["ledger"]["invariant_problems"]
    assert summary["engine"]["completed"] == summary["engine"]["submitted"]
    return performance(target, scenario, spent, code)


def matrix_case(root, name, context, binding, gate):
    config = CONTEXTS[context]
    rng = random.Random(config["seed"])
    requests = [
        req(f"r{i}", (100 if i < 2 else 30_000) + rng.randrange(0, 500),
            prompt=config["prompt"] + (i % 2) * 8, output=2 + i % 3,
            slo="tight" if i != 1 else "loose")
        for i in range(config["count"])
    ]
    return workload_case(root, name, requests, binding=binding, gate=gate, p=2, d=2,
                         tp=config["tp"], seed=config["seed"],
                         speeds={("p0", "d0"): config["slow"]} if "slow" in config else {})


def ablation_case(root, name):
    item = ABLAT[name]
    if name.startswith("budget"):
        return workload_case(root, name, [req("a", 100), req("b", 200)],
                             speeds={("p0", "d0"): 2}, **item)
    if name.startswith("prefix"):
        return workload_case(root, name, [req("a", 100), req("b", 200)],
                             capacity={"p0": 150_000}, **item)
    if name.startswith("protect"):
        return workload_case(root, name, [req("a", 0, slo="tight"), req("b", 20000)],
                             speeds={("p0", "d0"): 2}, tight_itl=.75, **item)
    if name == "expired-request":
        return workload_case(root, name, [req("a", 100)], binding="fixed",
                             gate="ready", expected=4, **item)
    return workload_case(root, name, [req("a", 100), req("b", 200)], **item)


def link_case(root, name):
    mode = name.split("-")[1]
    binaries = list((root / "build/ns3/build/scratch").glob("*link-reference*"))
    executable = next(path for path in binaries if path.is_file() and os.access(path, os.X_OK))
    code, spent = command(root, name, [str(executable), f"--mode={mode}"],
                          cwd=root / "build/ns3")
    assert code == 0, (name, code)
    rows = [line.split(",")[1:] for line in (root / "logs" / f"{name}.log").read_text().splitlines()
            if line.startswith("rx,")]
    packets = [{"at_ns": int(at), "node": int(node), "protocol": int(proto), "bytes": int(size)}
               for at, node, proto, size in rows]
    from inference_sim.bridge import FlowEngine, UnifiedClock, load_default_library

    wire_bytes_per_stream = 16 * (1024 + 14)
    engine = FlowEngine(load_default_library(root / "build/flowsim"), device_count=2, npu_count=2)
    try:
        engine.add_link(0, 1, bandwidth_gbps=8, latency_us=.5, bidirectional=True)
        engine.start()
        clock = UnifiedClock(engine)
        clock.submit_flow(1, 0, 1, wire_bytes_per_stream)
        if mode != "single":
            clock.submit_flow(2, int(mode == "duplex"), int(mode != "duplex"), wire_bytes_per_stream)
        clock.drain()
        flow_ns = clock.now_ns()
        stats = engine.stats()
    finally:
        engine.destroy()
    expected = CALIBRATION[name]
    ns3_ns = max(row["at_ns"] for row in packets)
    error = abs(flow_ns - ns3_ns)
    relative_error = error / ns3_ns
    assert len(packets) == expected["expected_packets"]
    assert sum(row["bytes"] for row in packets) == expected["payload_bytes"]
    assert flow_ns == expected["flow_drain_ns"]
    assert error <= 200 and relative_error <= .01
    return {"packet_rx": packets, "flow_stats": stats, "ns3_wall_ns": spent, "ns3_drain_ns": ns3_ns,
             "flow_drain_ns": flow_ns, "abs_error_ns": error, "relative_error": relative_error,
            "wire_bytes_per_stream": wire_bytes_per_stream,
            "payload_only_reference_error_ns": ns3_ns - expected["payload_drain_ns"],
            "comparator": "ns-3 PointToPointNetDevice, 1024 byte payload + 14 byte vendor PPP header"}


def model_case(root):
    source = root / "inputs/template/model.json"
    model_doc = read(source)
    from inference_sim.config import load_config
    from inference_sim.kv import KvGeometry

    model = load_config(source)
    kv_rows = []
    for tp in (1, 2):
        geo = KvGeometry.from_model(model, tp)
        expected = 2 * model_doc["num_kv_heads"] * model_doc["head_dim"] * 2
        assert geo.bytes_per_token_layer_shard * tp == expected
        kv_rows.append({"tp": tp, "bytes_per_token_layer": expected,
                        "bytes_per_token_model": expected * model_doc["num_layers"]})
    return {"geometry": "analytic exact BF16 K/V payload", "rows": kv_rows,
            "compute_profile": {"calibration": "unverified", "source": "synthetic linear profile",
                                "model": "tiny", "dtype": "bf16", "hardware": None,
                                "batch_size": 1, "prompt_tokens": [24, 56], "output_tokens": [1, 4]},
            "collectives": {"calibration": "unverified against hardware or ns-3",
                            "source": "native SimCCL planner and flowSim",
                            "measured": "TP=2 operation durations in matrix; EP=1"}}


def main(root):
    matrix = {f"m-{context}-{binding}-{gate}": (context, binding, gate)
              for context in CONTEXTS for binding, gate in FACTORS}
    plan = {**{name: {"type": "comparison", "parameters": config} for name, config in matrix.items()},
            **{name: {"type": "ablation", **opts} for name, opts in ABLAT.items()},
            **{name: {"type": "ns3", **opts} for name, opts in CALIBRATION.items()},
            "model-geometry": {"type": "analytic"}}
    write(root / "inputs/planned_cases.json", plan)
    write(root / "inputs/acceptance_thresholds.json", {"network_max_abs_error_ns": 200,
          "network_max_relative_error": .01, "kv_geometry_absolute_tolerance_bytes": 0,
          "quality_improvement_required": False, "compute_hardware_calibrated": False,
          "collective_hardware_calibrated": False})
    began = perf_counter_ns()
    outcomes = {}
    for name, spec in plan.items():
        try:
            if name in matrix:
                measured = matrix_case(root, name, *matrix[name])
            elif name in ABLAT:
                measured = ablation_case(root, name)
            elif name in CALIBRATION:
                measured = link_case(root, name)
            else:
                measured = model_case(root)
            write(root / "results" / "metrics" / f"{name}.json", measured)
            outcomes[name] = "passed"
        except Exception:
            import traceback
            traceback.print_exc()
            outcomes[name] = "failed"
        print(name, outcomes[name], flush=True)
    write(root / "results/cases.json", outcomes)
    goodput = {
        name: {key: doc[key] for key in ("slo_passed", "slo_goodput_requests_per_s",
                                         "measurement_ns", "outcomes", "collectives_submitted")}
        for name in matrix if outcomes[name] == "passed"
        for doc in [read(root / "results" / "metrics" / f"{name}.json")]
    }
    write(root / "results/matrix.json", goodput)
    passed = sum(status == "passed" for status in outcomes.values())
    write(root / "summary.json", {"stage": "L", "status": "passed" if passed == len(plan) else "failed",
          "planned": len(plan), "executed": len(outcomes), "passed": passed, "failed": len(plan) - passed,
          "skipped": 0, "not_executed": len(plan) - len(outcomes), "wall_clock_s": (perf_counter_ns() - began)/1e9,
          "groups": {"comparison": len(matrix), "ablations_and_timeout": len(ABLAT),
                     "ns3_link_cases": len(CALIBRATION), "analytic_geometry": 1},
          "model_scope": {"compute_hardware_calibration": "unverified", "collective_hardware_calibration": "unverified",
                          "ns3": "single-hop link drain on 8 Gbps point-to-point with 500 ns delay"},
          "matrix": "results/matrix.json"})
    return int(passed != len(plan))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
