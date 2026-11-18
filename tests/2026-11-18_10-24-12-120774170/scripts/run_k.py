"""Stage K checks exercised through the production CLI and the atomic API."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from fixtures import fixture, read, req, write

CASES = {
    "K01": "real multi-pair same-window execution and independent exhaustive choice",
    "K02": "combined reservation rejects an otherwise feasible candidate",
    "K03": "same-batch identical-prompt objects are reserved once",
    "K04": "a deferred request retries, binds and finishes",
    "K05": "early TTFT trigger and simulated dispatch delay",
    "K06": "unreachable pairs and permanent capacity failure",
    "K07": "a due request can bind with predicted SLO failure",
    "K08": "existing binding protection compares candidate against active baseline",
    "K09": "bounded deterministic search and budget accounting",
    "K10": "atomic rollback and stale resource version under the native clock",
    "K11": "ready, FIFO and SLO dispatch use the same multi-pair pipeline",
    "K12": "combined competition changes a candidate's forecast",
}


def run_cli(root, name, requests, *, flags=(), expected=0, **kwargs):
    scenario = fixture(root, name, requests, **kwargs)
    target = root / "results" / name
    args = [sys.executable, "-m", "inference_sim", "run", "--stage", "K",
            "--scenario", str(scenario), "--run-dir", str(target),
            "--build-dir", str(root / "build/flowsim"), "--profile",
            str(root / "inputs/profile.json"), *flags]
    log = root / "logs" / f"{name}.log"
    start = perf_counter()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(args, stdout=handle, stderr=subprocess.STDOUT, check=False)
    write(root / "logs" / f"{name}.json", {"argv": args, "exit_code": result.returncode,
                                          "wall_clock_s": perf_counter() - start})
    assert result.returncode == expected, f"{name}: exit {result.returncode}, expected {expected}"
    summary = read(target / "run_summary.json")
    assert not summary["violations"] and not summary["ledger"]["invariant_problems"]
    assert summary["engine"]["completed"] == summary["engine"]["submitted"]
    return summary, read(target / "binding_decisions.json")


def atomic(root):
    from inference_sim.bridge import FlowEngine, UnifiedClock, load_default_library
    from inference_sim.cluster import build_layout
    from inference_sim.communication import CommunicationManager, load_planner_library
    from inference_sim.config import load_scenario
    from inference_sim.execution import StageExecutor, load_compute_profile
    from inference_sim.kv import KvCatalog, KvGeometry
    from inference_sim.requests import FixedBindingPipeline, InstanceRuntime, RequestSpec
    from inference_sim.resources import MemoryLedger

    scenario = fixture(root, "atomic", [req("a", 0), req("b", 0)], capacity=150_000)
    bundle = load_scenario(scenario, stage="K")
    layout = build_layout(bundle)
    library = root / "build/flowsim"
    engine = FlowEngine(load_default_library(library), device_count=2, npu_count=2)
    engine.add_link(0, 1, bandwidth_gbps=100, latency_us=.5, bidirectional=True)
    engine.start()
    clock = UnifiedClock(engine)
    manager = CommunicationManager(clock=clock, layout=layout, library_path=load_planner_library(library))
    try:
        ledger = MemoryLedger({key: val.capacity_bytes for key, val in layout.memory_domains.items()})
        model = bundle.model("tiny")
        geo = KvGeometry.from_model(model, 1)
        layers = tuple(range(model.num_layers))
        profile = load_compute_profile(read(root / "inputs/profile.json"))
        runtimes = {}
        for name in ("p0", "d0"):
            inst = bundle.instance(name)
            executor = StageExecutor(clock=clock, layout=layout, manager=manager, instance=inst,
                                     model=model, stage=0, layers=layers, profile=profile,
                                     tp_size=1, tp_group=None, overlap="across_batches")
            runtimes[name] = InstanceRuntime(inst, executor, KvCatalog(ledger, geo), ledger, layers)
        pipeline = FixedBindingPipeline(clock=clock, layout=layout, model=model, geometry=geo,
                                       prefill=runtimes["p0"], decode=runtimes["d0"])
        a, b = (RequestSpec(name, 0, 32, 3, "p0", "d0") for name in ("a", "b"))
        stale = ledger.version
        assert not pipeline.reserve_bindings((a, b), version=stale, dispatch_ns=0)
        after_rollback = ledger.snapshot()
        rollback_audit = ledger.audit()
        assert not pipeline.records and not pipeline.admissions
        assert after_rollback["totals"]["reserved_bytes"] == 0
        assert any(entry["action"] == "rollback" for entry in rollback_audit)
        assert not pipeline.reserve_bindings((a,), version=stale, dispatch_ns=0)
        assert len(ledger.audit()) == len(rollback_audit)
        assert pipeline.reserve_bindings((a,), version=ledger.version, dispatch_ns=0)
        report = pipeline.run()
        assert report.complete and len(report.requests) == 1
        assert ledger.totals()["occupied_bytes"] == ledger.totals()["reserved_bytes"] == 0
        retry_report = report.to_document()
        now = clock.now_ns()
        c = RequestSpec("c", now, 32, 3, "p0", "d0", deadline_ns=now + 900, prefix="same")
        d = RequestSpec("d", now, 32, 1, "p0", "d0", prefix="same")
        assert pipeline.reserve_bindings((c, d), version=ledger.version, dispatch_ns=now)
        report = pipeline.run()
        shared_read_states = {record.id: record.state.value for record in report.requests}
        assert shared_read_states == {"a": "finished", "c": "timed_out", "d": "finished"}
        assert ledger.totals()["occupied_bytes"] == ledger.totals()["reserved_bytes"] == 0
        write(root / "results/atomic.json", {"rollback_audit": rollback_audit,
              "shared_read_states": shared_read_states,
              "after_rollback": after_rollback, "final": ledger.snapshot(), "requests": retry_report})
    finally:
        manager.close()
        engine.destroy()


def verify_case(root, case):
    r = [req("a", 100), req("b", 200)]
    single = {("p0", "d0"): 2}
    if case in ("K01", "K12"):
        s, b = run_cli(root, case.lower(), r, p=2, d=2, speeds=single)
        assert s["finished"] == 2
        decision = b["decisions"][0]
        assert decision["search"] == "exact" and len(decision["trials"]) == 24
        assert len({x[1] for x in decision["selected"]}) == 2
        if case == "K12":
            trials = [t for t in decision["trials"] if t["status"] == "feasible"]
            alone = next(t for t in trials if t["bindings"] == [["a", "p0", "d0"]])
            mixed = next(t for t in trials if t["bindings"] == [["a", "p0", "d0"], ["b", "p0", "d0"]])
            from fractions import Fraction
            assert Fraction(mixed["margins"]["a"]) < Fraction(alone["margins"]["a"])
            alone_pairs = {}
            for req_id in ("a", "b"):
                single_trials = [t for t in trials if len(t["bindings"]) == 1 and req_id in t["margins"]]
                best = max(Fraction(t["margins"][req_id]) for t in single_trials)
                alone_pairs[req_id] = min(tuple(t["bindings"][0][1:]) for t in single_trials
                                           if Fraction(t["margins"][req_id]) == best)
            assert any(tuple(row[1:]) != alone_pairs[row[0]] for row in decision["selected"])
    elif case in ("K02", "K04"):
        s, b = run_cli(root, case.lower(), r, capacity=150_000, window=10000)
        assert s["finished"] == 2
        assert [t["status"] for t in b["decisions"][0]["trials"]].count("capacity") == 1
        assert any(o["state"] == "deferred" for o in b["decisions"][0]["outcomes"].values())
        if case == "K04":
            assert len(b["decisions"]) >= 2 and len({x["at_ns"] for x in b["outcomes"].values()}) == 2
    elif case == "K03":
        prefixes = root / "inputs/prefixes.json"
        write(prefixes, {"a": "identical", "b": "identical"})
        _, b = run_cli(root, "k03", r, capacity={"p0": 150_000},
                       flags=("--binding-prefixes", str(prefixes)))
        first = b["decisions"][0]
        both = next(t for t in first["trials"] if len(t["bindings"]) == 2)
        assert both["status"] == "feasible" and len(first["selected"]) == 2
        p_reserves = [x for x in read(root / "results/k03/results/ledger_audit.json")
                      if x["action"] == "reserve" and ":p0/" in x["owner"]]
        assert len(p_reserves) == 4 and sum(x["bytes"] for x in p_reserves) == 131072
    elif case == "K05":
        s, b = run_cli(root, "k05", [req("a", 100, output=1, slo="tight")],
                       window=20000, tight_ttft=.006,
                       flags=("--binding-early-ns", "4000", "--binding-dispatch-ns", "150"))
        first = b["decisions"][0]
        assert first["early"] == ["a"] and first["at_ns"] == 2100
        assert first["dispatch_ns"] - first["at_ns"] == 150
        if s["finished"]:
            assert s["requests_detail"][0]["ttft_ns"] >= 2250
    elif case == "K06":
        summary, b = run_cli(root, "k06", r, d=2, missing=(("p0", "d0"),),
                             capacity={"d1": 2000}, expected=4)
        assert b["reachable_pairs"] == [["p0", "d1"]] and summary["rejected"] == ["a", "b"]
    elif case == "K07":
        summary, b = run_cli(root, "k07", [req("a", 100, slo="tight")],
                             window=10000, wait=250, tight_ttft=.0001)
        assert summary["finished"] == 1 and b["outcomes"]["a"]["state"] == "bound_misses"
        assert b["outcomes"]["a"]["at_ns"] == 350
    elif case == "K08":
        _, b = run_cli(root, "k08", [req("a", 0, slo="tight"), req("b", 20000)],
                       speeds=single, tight_itl=.75)
        assert any(x["lost"] == ["a"] for w in b["decisions"]
                   for x in w["trials"] if x["status"] == "protected")
        assert b["outcomes"]["a"]["prefill"] == "p0" and b["outcomes"]["b"]["at_ns"] > 20000
    elif case == "K09":
        _, b = run_cli(root, "k09", r, p=2, d=2, flags=("--binding-budget", "5"))
        assert b["decisions"][0]["search"] == "bounded"
        assert all(len(w["trials"]) <= 5 for w in b["decisions"])
        _, repeated = run_cli(root, "k09-repeat", r, p=2, d=2,
                              flags=("--binding-budget", "5"))
        for outcome in (b, repeated):
            for decision in outcome["decisions"]:
                decision.pop("wall_ns")
        assert b == repeated
    elif case == "K10":
        atomic(root)
    elif case == "K11":
        expected_requests = {"a", "b"}
        for mode in ("ready", "fifo", "slo"):
            s, b = run_cli(root, f"k11-{mode}", r, d=2, gate=mode)
            assert s["finished"] == 2 and b["outcomes"].keys() == expected_requests
            if mode != "ready":
                assert s["gate"]["stats"]["granted"] == 8
            if mode == "slo":
                assert s["kv_scheduler"]["polls"] > 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run.resolve()
    write(root / "inputs/planned_cases.json", CASES)
    start = perf_counter()
    results = []
    for case, description in CASES.items():
        try:
            verify_case(root, case)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            outcome = {"status": "failed", "error": str(exc)}
        else:
            outcome = {"status": "passed"}
        results.append({"id": case, "description": description, **outcome})
        print(case, outcome, flush=True)
    write(root / "results/cases.json", results)
    passed = sum(case["status"] == "passed" for case in results)
    write(root / "summary.json", {"stage": "K", "status": "passed" if passed == len(CASES) else "failed",
          "planned": len(CASES), "executed": len(results), "passed": passed,
          "failed": len(results) - passed, "skipped": 0, "not_executed": len(CASES) - len(results),
          "wall_clock_s": perf_counter() - start})
    return int(passed != len(CASES))


if __name__ == "__main__":
    sys.exit(main())
