"""Deterministic smoke and edge cases for the request-level CLI."""

from dataclasses import dataclass
import json
from pathlib import Path

import yaml

from inference_sim.metrics.runinfo import write_json


SUITE = Path(__file__).resolve().parent
SIM = SUITE.parents[1]
NS3_OPTIONS = ("--ns3-mtu", "4096", "--ns3-fast-intranode", "--ns3-ack-coalesce-pkts", "8")


@dataclass(frozen=True)
class Case:
    scenario: Path
    backend: str
    options: tuple[str, ...]
    finished: int
    exit_code: int = 0
    prefix_cache_mode: str = "off"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage_m(folder, requests=None, *, fixed=False, decode_tokens=None, slos=()):
    template = SUITE / "fixtures/scenario.json"
    doc = read_json(template)
    doc["includes"] = [str((template.parent / item).resolve()) for item in doc["includes"]]
    doc["run"]["compute_profile"] = str((template.parent / doc["run"]["compute_profile"]).resolve())
    if requests is not None or fixed:
        work = read_json(Path(doc["includes"][3]))
        if requests is not None:
            work["time_unit"] = "ns"
            work["requests"] = [
                {"id": f"r{i}", "arrival": t, "prompt_tokens": p, "max_output_tokens": o,
                 **({"slo": slo} if slo else {})}
                for i, (t, p, o, slo) in enumerate(requests)
            ]
        doc["includes"][3] = str(write_json(folder / "workload.json", work))
    if fixed:
        doc["includes"][4] = str(SIM / "configs/policies/fixed-ready.yaml")
        doc["policy"] = "fixed-ready"
        doc["bindings"] = [
            {"request": row["id"], "prefill_instance": "prefill0", "prefill_rank": 0,
             "decode_instance": "decode0", "decode_rank": 0}
            for row in work["requests"]
        ]
    if decode_tokens is not None:
        topology = read_json(Path(doc["includes"][0]))
        model = read_json(Path(doc["includes"][1]))
        size = 2 * model["num_kv_heads"] * model["head_dim"] * model["num_layers"] * 2
        for node in topology["nodes"]:
            if node["id"].startswith("d"):
                for gpu in node["gpus"]:
                    gpu["memory_bytes"] = decode_tokens * size
        doc["includes"][0] = str(write_json(folder / "topology.json", topology))
    for name, handoff_ms in slos:
        slo = {"kind": "slo", "schema_version": 1, "id": name, "ttft_ms": 1000,
               "itl_ms": 125, "handoff_itl_ms": handoff_ms, "ttft_mode": "prompt_aware",
               "ttft_min_ms": 1000, "ttft_scale": 2.8}
        doc["includes"].append(str(write_json(folder / f"{name}.json", slo)))
    return write_json(folder / "scenario.json", doc)


def build_cases(inputs):
    round_robin = stage_m(inputs / "round_robin")
    fixed = stage_m(inputs / "fixed", fixed=True)
    cases = {}
    for backend in ("flowsim", "ns3"):
        net = NS3_OPTIONS if backend == "ns3" else ()
        for binding, scenario in (("fixed", fixed), ("rank_round_robin", round_robin)):
            cases[f"{backend}_{binding}"] = Case(scenario, backend, ("--full-telemetry", *net), 5)
        cases[f"{backend}_finished_before_deadline"] = Case(
            round_robin, backend, ("--full-telemetry", "--request-timeout-ns", "120000000000", *net), 5,
        )
        for binding in ("least_loaded", "window_joint"):
            for gate in ("ready", "edf", "p_ffls"):
                cases[f"{backend}_{binding}_{gate}"] = Case(
                    round_robin, backend, ("--binding-mode", binding, "--kv-gate-mode", gate,
                                            "--bandwidth-mode", "ep_priority", "--full-telemetry", *net), 5,
                )

    for mode in ("llm_d_topology_aware", "dynamo_load_aware"):
        options = ("--binding-mode", mode, "--full-telemetry", "--bandwidth-mode", "ep_priority")
        cases[f"flowsim_{mode}"] = Case(round_robin, "flowsim", options, 5)
        packet_options = (*options, "--kv-gate-mode", "p_ffls", "--kv-block-bytes", "1048576", *NS3_OPTIONS)
        cases[f"ns3_{mode}"] = Case(round_robin, "ns3", packet_options, 5)
    spill = stage_m(inputs / "topology_soft_spill", [(0, 64, 2, None)] * 9)
    spill_doc = read_json(spill)
    topology = read_json(Path(spill_doc["includes"][0]))
    model = read_json(Path(spill_doc["includes"][1]))
    token_bytes = 2 * model["num_kv_heads"] * model["head_dim"] * model["num_layers"] * 2
    for node in topology["nodes"]:
        for index, gpu in enumerate(node["gpus"]):
            if node["id"] == "d0":
                gpu["memory_bytes"] = 256 * token_bytes
            elif node["id"] != "d1" and (node["id"], index) != ("p0", 0):
                gpu["memory_bytes"] = 63 * token_bytes
    spill_doc["includes"][0] = str(write_json(spill.parent / "topology.json", topology))
    write_json(spill, spill_doc)
    cases["flowsim_llm_d_topology_aware_soft_spill"] = Case(
        spill, "flowsim", ("--binding-mode", "llm_d_topology_aware"), 9,
    )

    cases["oom_page"] = Case(
        stage_m(inputs / "oom_page", [(0, 64, 3, None)], fixed=True, decode_tokens=64),
        "flowsim", ("--decode-reserve-mode", "dynamic_paged", "--request-timeout-ns", "120000000000"), 0, 4,
    )
    # Exercise all three PGs with the current closed-loop bandwidth estimate.
    cases["micro_tiers"] = Case(
        stage_m(inputs / "micro_tiers",
                [(0, 128, 3, "urgent"), (0.4, 128, 3, "normal"), (0.8, 128, 3, "expired")],
                slos=(("urgent", 25), ("normal", 220), ("expired", 5))),
        "ns3", ("--binding-mode", "least_loaded", "--kv-gate-mode", "p_ffls",
                "--bandwidth-mode", "ep_priority", "--full-telemetry", *NS3_OPTIONS), 3,
    )
    cases["window_waits"] = Case(
        stage_m(inputs / "window_waits", [(0, 64, 3, None)] * 18, decode_tokens=465),
        "flowsim", ("--binding-mode", "window_joint", "--kv-gate-mode", "p_ffls",
                    "--bandwidth-mode", "ep_priority"), 18,
    )
    cases["gate_timeout"] = Case(
        stage_m(inputs / "gate_timeout", [(0, 4096, 3, None)], fixed=True),
        "flowsim", ("--kv-gate-mode", "p_ffls", "--bandwidth-mode", "ep_priority",
                    "--request-timeout-ns", "4000000", "--slo-handoff-ms", "5",
                    "--kv-block-bytes", "131072"), 0, 4,
    )
    cases["class_fair"] = Case(
        stage_m(inputs / "class_fair", [(0, 128, 3, None)], fixed=True),
        "ns3", ("--kv-gate-mode", "edf", "--bandwidth-mode", "class_fair",
                "--no-endpoint-gate", *NS3_OPTIONS), 1,
    )

    template = SIM / "configs/scenarios/stage-c-smoke.yaml"
    doc = yaml.safe_load(template.read_text(encoding="utf-8"))
    doc["includes"] = [str((template.parent / item).resolve()) for item in doc["includes"]]
    for stage, options in (
        ("K", ("--binding-mode", "least_loaded", "--kv-gate-mode", "edf",
               "--decode-reserve-mode", "oracle_full")),
        ("L", ("--binding-mode", "window_joint", "--kv-gate-mode", "p_ffls",
               "--length-estimator", "oracle", "--no-swap", "--no-endpoint-gate", "--window-ms", "3")),
    ):
        scenario = write_json(inputs / f"stage_{stage}.json", {**doc, "id": "joint-tp2-fixture", "stage": stage})
        cases[f"stage_{stage}"] = Case(scenario, "flowsim", options, 2)
    return cases


def build_prefix_smoke_cases(inputs):
    scenario = stage_m(inputs, [
        (0, 64, 2, None),
        (100_000_000, 80, 2, None),
        (200_000_000, 96, 2, None),
        (200_000_000, 144, 2, None),
    ])
    workload_path = inputs / "workload.json"
    workload = read_json(workload_path)
    workload["prefix_block_tokens"] = 16
    for i, row in enumerate(workload["requests"]):
        common = [1, 2, 3, 4] if i < 3 else [11, 12, 13, 14]
        suffix_start = 100 + 10 * i
        suffix_blocks = row["prompt_tokens"] // 16 - len(common)
        row["prefix_hashes"] = common + list(range(suffix_start, suffix_start + suffix_blocks))
    write_json(workload_path, workload)

    cases = {}
    for mode in ("llm_d_default", "dynamo_ep_aware", "min_ttft", "sglang_cache_aware", "prefix_only"):
        options = ("--binding-mode", mode, "--bandwidth-mode", "ep_priority")
        if mode == "dynamo_ep_aware":
            options += ("--dynamo-overlap-credit", "1.25", "--dynamo-overlap-decay", "0.5")
        if mode == "min_ttft":
            options += ("--kv-gate-mode", "srpt", "--length-estimator", "oracle")
            cases["ns3_min_ttft_srpt"] = Case(scenario, "ns3", (*options, *NS3_OPTIONS), 4, prefix_cache_mode="pd")
        cases[f"flowsim_{mode}"] = Case(scenario, "flowsim", options, 4, prefix_cache_mode="pd")
    return cases


def validate(name, case, output, log, exit_code):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(exit_code == case.exit_code, f"exit status {exit_code}, expected {case.exit_code}")
    summary = read_json(output / "run_summary.json")
    require(summary["finished"] == case.finished, f"finished {summary['finished']}, expected {case.finished}")
    require(not summary["violations"] and not summary["incomplete"], "internal violations or unfinished requests")
    totals = summary["ledger"]["totals"]
    expected_idle_bytes = summary["prefix_cache"]["evictable_bytes"] if case.prefix_cache_mode == "pd" else 0
    require(totals["occupied_bytes"] == expected_idle_bytes and totals["reserved_bytes"] == 0,
            "non-evictable KV memory remains allocated")
    require("slo_goodput" in summary, "SLO goodput summary missing")

    sched_path = output / "results/scheduling_summary.json"
    scheduling = read_json(sched_path) if sched_path.is_file() else {}
    if "--binding-mode" in case.options or "--kv-gate-mode" in case.options:
        require(scheduling, "scheduling summary missing")
    if name.endswith("_finished_before_deadline") or name == "oom_page":
        last_finish_ns = max(request["finish_ns"] for request in summary["requests_detail"])
        full = summary["slo_goodput"]["full"]
        require(full["end_ns"] == summary["simulated_time_ns"] == last_finish_ns,
                "a terminal request deadline extended the run or Goodput window")
    if name == "oom_page":
        require(summary["slo_goodput"]["full"]["oom_events"] == 1 and summary["tokens"] == 1,
                "expected one OOM after the first token")
    elif name == "micro_tiers":
        require(all(scheduling["pg_bytes"][f"PG{pg}"] > 0 for pg in (2, 3, 4)),
                "expected traffic in PG2, PG3 and PG4")
    elif name == "window_waits":
        require(scheduling["deferrals"] > 0, "expected memory-driven admission deferrals")
    elif name == "gate_timeout":
        require(summary["cancelled_or_timed_out"] == ["r0"] and not summary.get("oom_diagnostics"),
                "expected a timeout without an OOM")
        request, = summary["requests_detail"]
        require(request["state"] == "timed_out" and request["finish_ns"] == 4_000_000,
                "the live request did not expire at its deadline")
        require(summary["slo_goodput"]["full"]["end_ns"] == summary["simulated_time_ns"] > request["finish_ns"],
                "the run ended before the in-flight network events settled")
    elif name == "class_fair":
        require("ns-3 DWRR" in log.read_text(encoding="utf-8") and scheduling["gate_blocks"] == 0,
                "expected DWRR with endpoint gating disabled")
    elif name in ("stage_K", "stage_L"):
        require(summary["complete"] and set(scheduling["admission_status"].values()) == {"SLO_ACTIVE"},
                "expected both TP2 requests to complete after active admission")
        if name == "stage_L":
            config = read_json(output / "config_snapshot.json")["scheduling"]
            require(scheduling["relocates"] == scheduling["swaps"] == scheduling["gate_blocks"] == 0
                    and config["window_ns"] == 3_000_000, "Stage L option overrides were not respected")

    if case.prefix_cache_mode == "pd":
        prefix = summary["prefix_cache"]
        config = read_json(output / "config_snapshot.json")["scheduling"]
        require(prefix["mode"] == "pd" and prefix["p_hit_tokens"] > 0 and prefix["insertions"] > 0,
                "expected a warm GPU-local Prefill cache in pd mode")
        require(config["decode_reserve_mode"] == "dynamic_paged", "expected dynamic prompt admission")
        if "--kv-gate-mode" in case.options:
            require(config["kv_gate_mode"] == "srpt" and scheduling["pg_bytes"].get("PG3", 0) > 0,
                    "expected SRPT to send layer-ready KV on PG3")
        if config["binding_mode"] == "dynamo_ep_aware":
            require((config["dynamo_overlap_credit"], config["dynamo_overlap_decay"]) == (1.25, 0.5),
                    "Dynamo CLI settings were not applied")
        if config["binding_mode"] == "prefix_only":
            require(prefix["d_hit_tokens"] > 0, "expected prefix_only to reuse Decode KV")

    if "llm_d_topology_aware" in name:
        snapshot = read_json(output / "config_snapshot.json")
        topology = read_json(Path(read_json(case.scenario)["includes"][0]))
        leaves = {
            f"gpu:{node['id']}/gpu{index}": nic["leaf"]
            for node in topology["nodes"] for nic in node["nics"] for index in nic["gpus"]
        }
        by_rank = {(row["instance"], row["local_rank"]): leaves[row["gpu"]] for row in snapshot["layout"]["ranks"]}
        same_leaf = sum(
            by_rank[row["prefill_instance"], row["prefill_rank"]] == by_rank[row["decode_instance"], row["decode_rank"]]
            for row in summary["requests_detail"]
        )
        require(same_leaf == case.finished - int(name.endswith("_soft_spill")), "unexpected cross-leaf placement")

    return {"finished": summary["finished"], "simulated_time_ns": summary["simulated_time_ns"],
            "pg_bytes": scheduling.get("pg_bytes"), "deferrals": scheduling.get("deferrals"),
            **({"prefix_cache": prefix, "tokens": summary["tokens"]} if case.prefix_cache_mode == "pd" else {})}
