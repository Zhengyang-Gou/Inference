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

    for mode in ("llm_d_default", "dynamo_ep_aware"):
        options = ("--binding-mode", mode, "--full-telemetry", "--bandwidth-mode", "ep_priority")
        cases[f"flowsim_{mode}"] = Case(round_robin, "flowsim", options, 5)
        packet_options = (*options, "--kv-gate-mode", "p_ffls", "--kv-block-bytes", "1048576", *NS3_OPTIONS)
        cases[f"ns3_{mode}"] = Case(round_robin, "ns3", packet_options, 5)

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
               "--decode-reserve-mode", "oracle_full", "--length-estimator", "oracle")),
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
    for mode in ("llm_d_default", "dynamo_ep_aware", "min_ttft", "sglang_cache_aware"):
        options = ("--binding-mode", mode, "--bandwidth-mode", "ep_priority")
        if mode == "dynamo_ep_aware":
            options += ("--dynamo-overlap-credit", "1.25", "--dynamo-overlap-decay", "0.5")
        if mode == "sglang_cache_aware":
            # The four short prompts share a 64-token prefix. Exercise the CLI
            # override here and cover the production 1024-token floor in unit tests.
            options += ("--sglang-cache-affinity-min-matched-tokens", "64")
        if mode == "min_ttft":
            options += ("--kv-gate-mode", "srpt", "--length-estimator", "oracle")
        ns3_name = "ns3_min_ttft_srpt" if mode == "min_ttft" else f"ns3_{mode}"
        cases[ns3_name] = Case(scenario, "ns3", (*options, *NS3_OPTIONS), 4, prefix_cache_mode="pd")
        cases[f"flowsim_{mode}"] = Case(scenario, "flowsim", options, 4, prefix_cache_mode="pd")

    mixed_dir = inputs / "prefill_mixed"
    mixed = stage_m(mixed_dir, [
        (0, 512, 2, None),
        (1_000_000_000, 8192, 2, None),
        (1_000_000_001, 1024, 2, None),
        (1_000_000_002, 512, 2, None),
    ], fixed=True)
    workload_path = mixed_dir / "workload.json"
    workload = read_json(workload_path)
    workload["prefix_block_tokens"] = 512
    for row, hashes in zip(workload["requests"], ([1], list(range(10, 26)), [1, 2], [3]), strict=True):
        row["prefix_hashes"] = hashes
    write_json(workload_path, workload)
    config = read_json(mixed)
    config["run"]["ep_batching"]["prefill_tokens_per_rank"] = 2048
    write_json(mixed, config)
    cases["flowsim_prefill_mixed_chunks"] = Case(
        mixed, "flowsim", ("--prefill-tokens-per-rank", "4096", "--prefill-chunk-tokens", "1024",
                            "--decode-reserve-mode", "dynamic_paged", "--full-telemetry"),
        4, prefix_cache_mode="pd",
    )
    cases.update(build_clock_smoke_cases(inputs / "clock"))
    return cases


def build_clock_smoke_cases(inputs):
    options = ("--bandwidth-mode", "ep_priority", "--kv-block-bytes", "1048576", "--full-telemetry")
    cases = {}
    for extra in (False, True):
        arrivals = [(0, 64, 6, None), (1, 64, 4, None)]
        if extra:
            arrivals.append((70_000_000, 64, 1, None))
        folder = inputs / ("capacity_extra" if extra else "capacity")
        scenario = stage_m(folder, arrivals)
        config = read_json(scenario)
        topology, model, deployment = (read_json(Path(path)) for path in config["includes"][:3])
        placements = [entry for inst in deployment["instances"] if inst["role"] == "prefill"
                      for entry in inst["placement"]]
        prefill_gpus = {(entry["node"], gpu) for entry in placements for gpu in entry["gpus"]}
        only_slot = (placements[0]["node"], placements[0]["gpus"][0])
        capacity = 64 * model["num_layers"] * 2 * model["num_kv_heads"] * model["head_dim"] * 2
        for node in topology["nodes"]:
            for gpu in node["gpus"]:
                endpoint = node["id"], gpu["index"]
                if endpoint in prefill_gpus:
                    gpu["memory_bytes"] = capacity if endpoint == only_slot else capacity - 1
        config["includes"][0] = str(write_json(folder / "topology.json", topology))
        write_json(scenario, config)
        for mode in ("llm_d_default", "dynamo_ep_aware", "sglang_cache_aware"):
            suffix = "_extra" if extra else ""
            cases[f"flowsim_clock_capacity_{mode}{suffix}"] = Case(
                scenario, "flowsim", (*options, "--binding-mode", mode, "--kv-gate-mode", "ready"), len(arrivals),
            )

    folder = inputs / "window"
    scenario = stage_m(folder, [(0, 64, 4, None), (1_000_000, 64, 4, "clock-urgent")])
    config = read_json(scenario)
    config["includes"].append(str(write_json(folder / "urgent.json", {
        "kind": "slo", "schema_version": 1, "id": "clock-urgent", "ttft_mode": "fixed",
        "ttft_ms": 100, "handoff_itl_ms": 220, "itl_ms": 125,
    })))
    write_json(scenario, config)
    for backend, backend_options in (("flowsim", ()), ("ns3", NS3_OPTIONS)):
        cases[f"{backend}_clock_window"] = Case(
            scenario, backend, (*options, *backend_options, "--binding-mode", "window_joint",
                                "--kv-gate-mode", "p_ffls", "--window-ms", "500"), 2,
        )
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

    if name == "flowsim_prefill_mixed_chunks":
        snapshot = read_json(output / "config_snapshot.json")
        effective = snapshot["ep_batching"]
        require(effective == snapshot["scenario"]["scenario"]["run"]["ep_batching"]
                and (effective["prefill_tokens_per_rank"], effective["prefill_chunk_tokens"]) == (4096, 1024),
                "CLI Prefill budgets missing from the effective config snapshot")
        warm, long, cached, cold = summary["requests_detail"]
        require((cached["p_hit_tokens"], cached["d_hit_tokens"]) == (512, 512)
                and cached["prefill_done_ns"] == cold["prefill_done_ns"] < long["prefill_done_ns"],
                "cached and cold short requests did not finish in the long request's second wave")
        events = [json.loads(line) for line in (output / "results/event_log.jsonl").read_text().splitlines()]
        waves = [row["payload"]["members"] for row in events if row["kind"] == "batch_start"
                 and row["payload"]["phase"] == "prefill"]
        require([[(item["request"], item["rank"], item["tokens"], item["token_offset"]) for item in wave]
                 for wave in waves] == [
            [(warm["id"], 0, 512, 0)],
            [(long["id"], 0, 4096, 0)],
            [(long["id"], 0, 3072, 4096), (cached["id"], 0, 512, 512), (cold["id"], 0, 512, 0)],
            [(long["id"], 0, 1024, 7168)],
        ], "unexpected mixed Prefill waves or token offsets")
        stride = snapshot["geometry"]["bytes_per_token_layer_shard"]
        expected_writes = ((long, [(0, 4096), (4096, 3072), (7168, 1024)]),
                           (cached, [(0, 512)]), (cold, [(0, 512)]))
        for record, ranges in expected_writes:
            writes = {}
            for row in events:
                if row["kind"] == "layer_kv_ready" and row["request"] == record["request"]:
                    data = row["payload"]
                    writes.setdefault(data["layer"], []).append((data["offset_bytes"], data["bytes"]))
            require(len(writes) == snapshot["geometry"]["layers"]
                    and all(items == [(offset * stride, tokens * stride) for offset, tokens in ranges]
                            for items in writes.values()), f"incorrect layer KV ranges for {record['id']}")
        require(not summary["ledger"]["invariant_problems"], "mixed Prefill left an invalid resource ledger")

    clock_check = {}
    if "_clock_" in name:
        with (output / "results/event_log.jsonl").open() as stream:
            binds, first_kv_done = {}, None
            first = summary["requests_detail"][0]
            for line in stream:
                event = json.loads(line)
                if event["kind"] == "binding_commit":
                    binds[event["request"]] = event["sim_time_ns"]
                elif event["kind"] == "kv_transfer_complete" and event["request"] == first["request"]:
                    first_kv_done = event["sim_time_ns"]
        if "_clock_capacity_" in name:
            second = summary["requests_detail"][1]
            second_bind = binds[second["request"]]
            ledger = read_json(output / "results/ledger_audit.json")
            first_releases = [row for row in ledger if row["action"] == "release"
                              and row["owner"].endswith("/r0") and row.get("reason") == "shard transferred"]
            require(scheduling["deferrals"] > 0 and first_releases, "Prefill capacity defer/release was not exercised")
            slot = first_releases[-1]
            require(slot["free_bytes"] == sum(row["bytes"] for row in first_releases),
                    "last transferred shard did not release the full Prefill slot")
            require(second_bind == first_kv_done and second_bind < min(first["finish_ns"], 70_000_000),
                    "second request did not bind at capacity release before first completion or another arrival")
            clock_check = {"slot_release_ns": first_kv_done, "next_bind_ns": second_bind}
        else:
            last_finish = max(request["finish_ns"] for request in summary["requests_detail"])
            require(list(binds.values()) == [1_000_000, 1_000_000], "urgent arrival did not preempt the 500 ms window")
            require(last_finish == summary["simulated_time_ns"] < 500_000_000,
                    "an obsolete window or pump extended the drain")
            clock_check = {"last_finish_ns": last_finish}

    if case.prefix_cache_mode == "pd":
        prefix = summary["prefix_cache"]
        config = read_json(output / "config_snapshot.json")["scheduling"]
        require(prefix["mode"] == "pd" and prefix["p_hit_tokens"] > 0 and prefix["insertions"] > 0,
                "expected a warm GPU-local Prefill cache in pd mode")
        require(config["decode_reserve_mode"] == "dynamic_paged", "expected dynamic prompt admission")
        if "--kv-gate-mode" in case.options:
            require(config["kv_gate_mode"] == "srpt" and scheduling["pg_bytes"].get("PG3", 0) > 0,
                    "expected SRPT to send layer-ready KV on PG3")
        if config["binding_mode"] == "sglang_cache_aware":
            require(config["sglang_cache_affinity_min_matched_tokens"] == 64,
                    "SGLang CLI threshold was not applied")
        if config["binding_mode"] == "dynamo_ep_aware":
            require((config["dynamo_overlap_credit"], config["dynamo_overlap_decay"]) == (1.25, 0.5),
                    "Dynamo CLI settings were not applied")


    return {"finished": summary["finished"], "simulated_time_ns": summary["simulated_time_ns"],
            "pg_bytes": scheduling.get("pg_bytes"), "deferrals": scheduling.get("deferrals"),
            "tokens": summary["tokens"], **clock_check,
            **({"prefix_cache": prefix} if case.prefix_cache_mode == "pd" else {})}
