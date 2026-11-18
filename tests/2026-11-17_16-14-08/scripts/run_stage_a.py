#!/usr/bin/env python
"""Stage A validation harness for the inference_sim request-level simulator.

Scope of this run: configuration, identity, event contracts and the recording
foundation.  There is no execution pipeline yet, so request/flow/callback
counters are reported as not-applicable instead of being reported as zero.

The harness writes the planned case list *before* executing anything, then
records one result per case.  Exit code 0 is only used when every required case
passed; the report itself is in ``summary.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import traceback
from decimal import Decimal
from pathlib import Path

# --- import path ----------------------------------------------------------- #
# <repo>/simulation/tests/<timestamp>/scripts/run_stage_a.py
SIM_DIR = Path(__file__).resolve().parents[3]
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(SIM_DIR / "src"))

import yaml  # noqa: E402  (PyYAML is present in the simai env)

from inference_sim import config as cfg  # noqa: E402
from inference_sim.contracts import (  # noqa: E402
    MAX_BYTES,
    MAX_TIME_NS,
    Diagnostic,
    ErrorCode,
    EventClass,
    EventKind,
    IdentityKind,
    SimulationError,
    TimeoutContract,
    bytes_per_ns_from_gbps,
    instance_id,
    kv_bytes_per_token,
    ns_to_time,
    rank_id,
    request_id,
    tick_order,
    time_to_ns,
    validate_bytes,
    validate_ns,
)
from inference_sim.metrics import (  # noqa: E402
    Assertion,
    CaseStatus,
    Checklist,
    EventLog,
    PlannedCase,
    TickGuard,
    build_summary,
)
from inference_sim.metrics.runinfo import (  # noqa: E402
    CommandRecord,
    build_meta,
    collect_environment,
    isoformat,
    now_shanghai,
    write_json,
)
from inference_sim.metrics.source_manifest import (  # noqa: E402
    build_source_manifest,
    hash_file,
)

RUN_ID_PREFIX = "stage-a"

# --------------------------------------------------------------------------- #
# Planned cases (written to inputs/planned_cases.json before execution)
# --------------------------------------------------------------------------- #

CASES: list[PlannedCase] = [
    PlannedCase("A01", "six document kinds and one scenario load", params={"docs": 6, "scenario": 1}),
    PlannedCase("A02", "canonical round-trip is byte-identical", params={"files": 7}),
    PlannedCase(
        "A03",
        "missing required field is reported with its path",
        expectation="error:CONFIG_MISSING_FIELD",
        params={"model.num_layers": "removed"},
    ),
    PlannedCase(
        "A04",
        "illegal time unit is rejected",
        expectation="error:CONFIG_INVALID_UNIT",
        params={"workload.time_unit": "minute"},
    ),
    PlannedCase(
        "A05",
        "zero or negative numeric values are rejected",
        expectation="error:CONFIG_OUT_OF_RANGE",
        params={"num_layers": 0, "memory_bytes": 0, "ttft_ms": 0},
    ),
    PlannedCase(
        "A06",
        "duplicate document id inside a scenario is rejected",
        expectation="error:CONFIG_DUPLICATE_ID",
    ),
    PlannedCase(
        "A07",
        "duplicate instance id is rejected",
        expectation="error:CONFIG_DUPLICATE_ID",
    ),
    PlannedCase(
        "A08",
        "one gpu assigned to two instances is rejected",
        expectation="error:CONFIG_DUPLICATE_ID",
    ),
    PlannedCase(
        "A09",
        "unresolved model and topology references are rejected",
        expectation="error:CONFIG_UNRESOLVED_REFERENCE",
    ),
    PlannedCase(
        "A10",
        "pipeline parallelism is rejected at stage A",
        expectation="error:CONFIG_UNSUPPORTED_FEATURE",
        params={"pp": 2},
    ),
    PlannedCase(
        "A11",
        "slo KV gate mode is rejected at stage A",
        expectation="error:CONFIG_UNSUPPORTED_FEATURE",
        params={"kv_gate.mode": "slo"},
    ),
    PlannedCase(
        "A12",
        "window binding is rejected at stage A",
        expectation="error:CONFIG_UNSUPPORTED_FEATURE",
        params={"binding.mode": "window"},
    ),
    PlannedCase(
        "A13",
        "duplicate request id inside a workload is rejected",
        expectation="error:CONFIG_DUPLICATE_ID",
    ),
    PlannedCase(
        "A14",
        "negative arrival and zero output length are rejected",
        expectation="error:CONFIG_OUT_OF_RANGE",
    ),
    PlannedCase("A15", "applied defaults are recorded with path and reason"),
    PlannedCase("A16", "decimal time units convert with fixed half-up rounding"),
    PlannedCase("A17", "bandwidth/byte units are exact and 64-bit bounds are enforced"),
    PlannedCase("A18", "identity registry rejects duplicates and separates local ranks"),
    PlannedCase("A19", "same-tick order is settle, ready, decide with stable seq"),
    PlannedCase("A20", "time rollback is rejected by the event log"),
    PlannedCase("A21", "a request has at most one terminal event"),
    PlannedCase("A22", "timeout at the deadline loses to completion"),
    PlannedCase("A23", "same-tick fixpoint guard stops a zero-time loop"),
    PlannedCase("A24", "checklist accounting identities hold and duplicates are rejected"),
    PlannedCase("A25", "records resolve to input hashes and source identity"),
    PlannedCase("A26", "scenario snapshot digest is stable and value-sensitive"),
    PlannedCase("A27", "expected-failure cases are downgraded when the code differs"),
]


# --------------------------------------------------------------------------- #
# Small assertion helpers
# --------------------------------------------------------------------------- #


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(
        name=name,
        expected=expected,
        actual=actual,
        passed=expected == actual,
        detail=detail,
    )


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def capture(fn):
    """Run ``fn`` and return ``(result, SimulationError)`` without raising."""

    try:
        return fn(), None
    except SimulationError as exc:
        return None, exc


def error_codes(exc: SimulationError) -> list[str]:
    return [diagnostic.code.value for diagnostic in exc.diagnostics]


def diagnostic_paths(exc: SimulationError) -> list[str]:
    return [diagnostic.path for diagnostic in exc.diagnostics]


class Env:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.inputs = run_dir / "inputs"
        self.results = run_dir / "results"
        self.logs = run_dir / "logs"
        self.negatives = self.inputs / "negatives"
        for directory in (self.inputs, self.results, self.logs, self.negatives):
            directory.mkdir(parents=True, exist_ok=True)

        self.base_scenario_path = SIM_DIR / "configs" / "scenarios" / "stage-a-smoke.yaml"
        self.base_scenario_doc = yaml.safe_load(self.base_scenario_path.read_text(encoding="utf-8"))
        self.base_docs = self._load_base_docs()
        self.bundle = cfg.load_scenario(self.base_scenario_path, stage="A")
        self.diagnostics: dict[str, list[dict]] = {}

    def _load_base_docs(self) -> dict[str, dict]:
        docs: dict[str, dict] = {}
        for relative in self.base_scenario_doc["includes"]:
            path = (self.base_scenario_path.parent / relative).resolve()
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            docs[document["kind"]] = document
        return docs

    def variant(
        self,
        name: str,
        docs: list[dict],
        *,
        patch: dict | None = None,
        bindings: list[dict] | None = None,
        stage: str = "A",
    ) -> Path:
        """Write a scenario with the given documents and return its path."""

        directory = self.negatives / name
        directory.mkdir(parents=True, exist_ok=True)
        replaced = {document["kind"] for document in docs}
        merged = [copy.deepcopy(item) for item in self.base_docs.values() if item["kind"] not in replaced]
        merged.extend(docs)
        includes = []
        for index, document in enumerate(merged):
            file_name = f"doc{index}-{document['kind']}.json"
            write_json(directory / file_name, document)
            includes.append(file_name)
        scenario = copy.deepcopy(self.base_scenario_doc)
        scenario["id"] = f"variant-{name}"
        scenario["stage"] = stage
        scenario["includes"] = includes
        scenario["description"] = f"generated negative/edge variant: {name}"
        if patch:
            _deep_update(scenario, patch)
        if bindings is not None:
            scenario["bindings"] = bindings
        path = directory / "scenario.json"
        write_json(path, scenario)
        return path

    def record_diagnostics(self, case_id: str, exc: SimulationError) -> None:
        self.diagnostics[case_id] = [diagnostic.as_dict() for diagnostic in exc.diagnostics]


def _deep_update(target: dict, patch: dict) -> dict:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target


def doc_of(env: Env, kind: str) -> dict:
    return copy.deepcopy(env.base_docs[kind])


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_a01(env: Env):
    assertions = []
    kinds = []
    for relative in env.base_scenario_doc["includes"]:
        path = (env.base_scenario_path.parent / relative).resolve()
        document = cfg.load_config(path)
        kinds.append(document.to_document()["kind"])
    assertions.append(check("document_kinds", ["model", "topology", "deployment", "workload", "slo", "policy"], kinds))
    assertions.append(check("scenario_id", "stage-a-smoke", env.bundle.scenario.id))
    assertions.append(check("loaded_model_count", 1, len(env.bundle.models)))
    assertions.append(check("loaded_instance_count", 2, sum(len(d.instances) for d in env.bundle.deployments.values())))
    assertions.append(check("kv_bytes_per_token", 131072, env.bundle.models["llama-3.1-8b"].kv_bytes_per_token))
    assertions.append(
        check("workload_arrivals_ns", [0, 2_500_000], [env.bundle.active_workload.arrival_ns(r) for r in env.bundle.active_workload.requests])
    )
    assertions.append(check("slo_ns", [300_000_000, 60_000_000], [env.bundle.slos["interactive"].ttft_ns, env.bundle.slos["interactive"].itl_ns]))
    observed = {"kinds": kinds, "models": sorted(env.bundle.models)}
    return assertions, observed


def case_a02(env: Env):
    roundtrip_dir = env.inputs / "roundtrip"
    roundtrip_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for relative in env.base_scenario_doc["includes"]:
        files.append((env.base_scenario_path.parent / relative).resolve())
    files.append(env.base_scenario_path)
    assertions = []
    for source in files:
        document = cfg.load_config(source)
        first = cfg.dump_config(document, roundtrip_dir / f"{source.stem}.json")
        reloaded = cfg.load_config(first)
        second = cfg.dump_config(reloaded, roundtrip_dir / f"{source.stem}.again.json")
        identical = first.read_bytes() == second.read_bytes()
        assertions.append(
            _attr_check(f"roundtrip:{source.stem}", identical, f"{first.name} vs {second.name}")
        )
    assertions.append(check("files_checked", 7, len(files)))
    return assertions, {"roundtrip_dir": str(roundtrip_dir)}


def _attr_check(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def case_a03(env: Env):
    model = doc_of(env, "model")
    model.pop("num_layers")
    path = env.variant("a03-missing-field", [model, doc_of(env, "topology"), doc_of(env, "deployment")])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "missing field was accepted")], {}
    env.record_diagnostics("A03", exc)
    assertions = [
        check("code", "CONFIG_MISSING_FIELD", error_codes(exc)[0]),
        check_true("path_points_at_field", any("num_layers" in p for p in diagnostic_paths(exc)), str(diagnostic_paths(exc))),
    ]
    return assertions, {"error_codes": error_codes(exc), "paths": diagnostic_paths(exc)}


def case_a04(env: Env):
    workload = doc_of(env, "workload")
    workload["time_unit"] = "minute"
    path = env.variant("a04-illegal-unit", [workload])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    _, contract_exc = capture(lambda: time_to_ns(1.0, "minute"))
    assertions = []
    if exc is None or contract_exc is None:
        return [check_true("raised", False, "illegal unit accepted")], {}
    env.record_diagnostics("A04", exc)
    assertions.append(check("config_code", "CONFIG_INVALID_UNIT", error_codes(exc)[0]))
    assertions.append(check("contract_code", "CONFIG_INVALID_UNIT", error_codes(contract_exc)[0]))
    return assertions, {"error_codes": error_codes(exc)}


def case_a05(env: Env):
    model = doc_of(env, "model")
    model["num_layers"] = 0
    topology = doc_of(env, "topology")
    topology["nodes"][0]["gpus"][0]["memory_bytes"] = 0
    slo = doc_of(env, "slo")
    slo["ttft_ms"] = 0
    path = env.variant("a05-out-of-range", [model, topology, doc_of(env, "deployment"), doc_of(env, "workload"), slo])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "out-of-range values accepted")], {}
    env.record_diagnostics("A05", exc)
    assertions = [
        check("all_codes", ["CONFIG_OUT_OF_RANGE"] * 3, error_codes(exc)),
        check_true("three_paths", len(diagnostic_paths(exc)) == 3, str(diagnostic_paths(exc))),
    ]
    return assertions, {"error_codes": error_codes(exc), "paths": diagnostic_paths(exc)}


def case_a06(env: Env):
    model = doc_of(env, "model")
    duplicate = copy.deepcopy(model)
    path = env.variant("a06-duplicate-doc", [model, duplicate])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "duplicate document id accepted")], {}
    env.record_diagnostics("A06", exc)
    return (
        [
            check("code", "CONFIG_DUPLICATE_ID", error_codes(exc)[0]),
            check_true("mentions_llama", "llama-3.1-8b" in str(exc.diagnostics[0]), str(exc.diagnostics[0])),
        ],
        {"error_codes": error_codes(exc)},
    )


def case_a07(env: Env):
    deployment = doc_of(env, "deployment")
    deployment["instances"][1]["id"] = deployment["instances"][0]["id"]
    path = env.variant("a07-duplicate-instance", [deployment])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "duplicate instance id accepted")], {}
    env.record_diagnostics("A07", exc)
    return [check("code", "CONFIG_DUPLICATE_ID", error_codes(exc)[0])], {"error_codes": error_codes(exc)}


def case_a08(env: Env):
    deployment = doc_of(env, "deployment")
    deployment["instances"][1]["placement"] = [{"node": "node0", "gpus": [1, 2]}]
    path = env.variant("a08-gpu-overlap", [deployment])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "gpu overlap accepted")], {}
    env.record_diagnostics("A08", exc)
    return (
        [
            check("code", "CONFIG_DUPLICATE_ID", error_codes(exc)[0]),
            check_true("mentions_owner", "already owned by" in str(exc.diagnostics[0]), str(exc.diagnostics[0])),
        ],
        {"error_codes": error_codes(exc)},
    )


def case_a09(env: Env):
    deployment = doc_of(env, "deployment")
    deployment["instances"][0]["model"] = "missing-model"
    deployment["instances"][1]["topology"] = "missing-topology"
    path = env.variant("a09-unresolved", [deployment])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "unresolved references accepted")], {}
    env.record_diagnostics("A09", exc)
    assertions = [
        check("all_codes", ["CONFIG_UNRESOLVED_REFERENCE"] * 2, error_codes(exc)),
        check_true("mentions_model", any("missing-model" in p or "missing-model" in d.detail for p, d in zip(diagnostic_paths(exc), exc.diagnostics))),
        check_true("mentions_topology", any("missing-topology" in d.message or "missing-topology" in d.detail for d in exc.diagnostics)),
    ]
    return assertions, {"error_codes": error_codes(exc), "paths": diagnostic_paths(exc)}


def case_a10(env: Env):
    deployment = doc_of(env, "deployment")
    deployment["instances"][0]["parallel"]["pp"] = 2
    deployment["instances"][0]["parallel"]["tp"] = 1
    deployment["instances"][0]["placement"] = [{"node": "node0", "gpus": [0, 1]}]
    path = env.variant("a10-pp2", [deployment])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "pp=2 accepted at stage A")], {}
    env.record_diagnostics("A10", exc)
    detail = str(exc.diagnostics[0])
    return (
        [
            check("code", "CONFIG_UNSUPPORTED_FEATURE", error_codes(exc)[0]),
            check_true("names_owner_stage", "requires stage E" in detail, detail),
        ],
        {"error_codes": error_codes(exc)},
    )


def case_a11(env: Env):
    policy = doc_of(env, "policy")
    policy["kv_gate"]["mode"] = "slo"
    path = env.variant("a11-kv-slo", [policy])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "slo gate accepted at stage A")], {}
    env.record_diagnostics("A11", exc)
    detail = str(exc.diagnostics[0])
    return (
        [
            check("code", "CONFIG_UNSUPPORTED_FEATURE", error_codes(exc)[0]),
            check_true("names_owner_stage", "requires stage J" in detail, detail),
        ],
        {"error_codes": error_codes(exc)},
    )


def case_a12(env: Env):
    policy = doc_of(env, "policy")
    policy["binding"]["mode"] = "window"
    path = env.variant("a12-window", [policy])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "window binding accepted at stage A")], {}
    env.record_diagnostics("A12", exc)
    detail = str(exc.diagnostics[0])
    return (
        [
            check("code", "CONFIG_UNSUPPORTED_FEATURE", error_codes(exc)[0]),
            check_true("names_owner_stage", "requires stage K" in detail, detail),
        ],
        {"error_codes": error_codes(exc)},
    )


def case_a13(env: Env):
    workload = doc_of(env, "workload")
    workload["requests"][1]["id"] = workload["requests"][0]["id"]
    path = env.variant("a13-duplicate-request", [workload])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "duplicate request id accepted")], {}
    env.record_diagnostics("A13", exc)
    return [check("code", "CONFIG_DUPLICATE_ID", error_codes(exc)[0])], {"error_codes": error_codes(exc)}


def case_a14(env: Env):
    workload = doc_of(env, "workload")
    workload["requests"][0]["arrival"] = -1
    workload["requests"][1]["max_output_tokens"] = 0
    path = env.variant("a14-bad-request", [workload])
    _, exc = capture(lambda: cfg.load_scenario(path, stage="A"))
    if exc is None:
        return [check_true("raised", False, "invalid request values accepted")], {}
    env.record_diagnostics("A14", exc)
    return (
        [
            check("codes", ["CONFIG_OUT_OF_RANGE", "CONFIG_OUT_OF_RANGE"], error_codes(exc)),
            check_true("paths", all("requests" in p for p in diagnostic_paths(exc)), str(diagnostic_paths(exc))),
        ],
        {"error_codes": error_codes(exc)},
    )


def case_a15(env: Env):
    policy = doc_of(env, "policy")
    del policy["binding"]["window_ms"]
    del policy["binding"]["max_wait_ms"]
    del policy["kv_gate"]["block_bytes"]
    del policy["kv_gate"]["concurrency"]
    del policy["prediction"]
    path = env.variant("a15-defaults", [policy])
    bundle = cfg.load_scenario(path, stage="A")
    entries = {entry["path"].split(":", 1)[-1]: entry for entry in bundle.defaults_applied}
    assertions = [
        check("binding_window_default", 50.0, entries.get("policy.binding.window_ms", {}).get("value")),
        check("binding_wait_default", 200.0, entries.get("policy.binding.max_wait_ms", {}).get("value")),
        check("kv_block_default", 1048576, entries.get("policy.kv_gate.block_bytes", {}).get("value")),
        check("kv_concurrency_default", 4, entries.get("policy.kv_gate.concurrency", {}).get("value")),
        check("prediction_disabled_default", {"enabled": False}, entries.get("policy.prediction", {}).get("value")),
        check_true(
            "reasons_recorded",
            all(entry["reason"] for entry in bundle.defaults_applied),
            str(bundle.defaults_applied[:3]),
        ),
    ]
    return assertions, {"defaults": bundle.defaults_applied}


def case_a16(env: Env):
    assertions = [
        check("0.1ms", 100_000, time_to_ns(0.1, "ms")),
        check("2.5ms", 2_500_000, time_to_ns(2.5, "ms")),
        check("half_up_1.0000005ms", 1_000_001, time_to_ns(1.0000005, "ms")),
        check("us", 1_500, time_to_ns(1.5, "us")),
        check("s", 2_000_000_000, time_to_ns(2, "s")),
        check("inverse", Decimal("2.5"), ns_to_time(2_500_000, "ms")),
        check("int_input", 7, time_to_ns(7, "ns")),
    ]
    return assertions, {}


def case_a17(env: Env):
    assertions = [
        check("8gbps_exact", Decimal("1"), bytes_per_ns_from_gbps(8)),
        check("450gbps_exact", Decimal("56.25"), bytes_per_ns_from_gbps(450)),
        check("max_ns_allowed", MAX_TIME_NS, validate_ns(MAX_TIME_NS)),
        check("max_bytes_allowed", MAX_BYTES, validate_bytes(MAX_BYTES)),
        check("gib_bytes", 85899345920, 80 * 1024**3),
    ]
    _, ns_exc = capture(lambda: validate_ns(MAX_TIME_NS + 1))
    _, bytes_exc = capture(lambda: validate_bytes(MAX_BYTES + 1))
    _, convert_exc = capture(lambda: time_to_ns(10**12, "s"))
    assertions.append(check("ns_overflow", "CONTRACT_OVERFLOW", error_codes(ns_exc)[0] if ns_exc else None))
    assertions.append(check("bytes_overflow", "CONTRACT_OVERFLOW", error_codes(bytes_exc)[0] if bytes_exc else None))
    assertions.append(check("convert_overflow", "CONFIG_OUT_OF_RANGE", error_codes(convert_exc)[0] if convert_exc else None))
    assertions.append(check("kv_math", 2 * 32 * 8 * 128 * 2, kv_bytes_per_token(num_layers=32, num_kv_heads=8, head_dim=128, dtype="bf16")))
    return assertions, {}


def case_a18(env: Env):
    from inference_sim.contracts import IdentityRegistry

    registry = IdentityRegistry()
    r0 = request_id("r0")
    index = registry.intern(r0)
    _, duplicate_exc = capture(lambda: registry.intern(r0))
    p0_rank = rank_id(instance_id("p0"), 0)
    d0_rank = rank_id(instance_id("d0"), 0)
    registry.intern(p0_rank)
    registry.intern(d0_rank)
    assertions = [
        check("first_index", 0, index),
        check("duplicate_rejected", "CONTRACT_DUPLICATE_IDENTITY", error_codes(duplicate_exc)[0] if duplicate_exc else None),
        check_true("same_local_rank_distinct", p0_rank != d0_rank, f"{p0_rank.token} vs {d0_rank.token}"),
        check("rank_token", "rank:p0/r0", p0_rank.token),
        check("registry_size", 3, len(registry)),
        check("kind", IdentityKind.RANK, p0_rank.kind),
    ]
    return assertions, {"rank_tokens": [p0_rank.token, d0_rank.token]}


def case_a19(env: Env):
    log = EventLog(run_id="stage-a-tick-order", config_digest=env.bundle.digest)
    log.begin_run()
    request = request_id("r0")
    decide = log.append(1_000, EventKind.BINDING_COMMIT, request=request, payload={"note": "appended first on purpose"})
    ready = log.append(1_000, EventKind.REQUEST_ARRIVAL, request=request)
    settle = log.append(1_000, EventKind.TOKEN_EMIT, request=request, payload={"token_index": 0})
    ordered = tick_order([decide, ready, settle])
    assertions = [
        check("classes", [EventClass.SETTLE, EventClass.READY, EventClass.DECIDE], [item.event_class for item in ordered]),
        check("seq_order", [settle.seq, ready.seq, decide.seq], [item.seq for item in ordered]),
        check("log_preserves_append_order", [decide.seq, ready.seq, settle.seq], [item.seq for item in log.events[1:]]),
        check("tick_returns_canonical_order", [settle.seq, ready.seq, decide.seq], [item.seq for item in log.tick(1_000)]),
        check("no_violations", [], [v.as_dict() for v in log.validate()]),
    ]
    log.to_jsonl(env.results / "event_log_tick_order.jsonl")
    return assertions, {"event_log": "results/event_log_tick_order.jsonl"}


def case_a20(env: Env):
    log = EventLog(run_id="stage-a-rollback")
    log.begin_run()
    log.append(100, EventKind.REQUEST_ARRIVAL, request=request_id("r0"))
    _, exc = capture(lambda: log.append(50, EventKind.TOKEN_EMIT, request=request_id("r0")))
    assertions = [
        check("rollback_code", "CONTRACT_TIME_ROLLBACK", error_codes(exc)[0] if exc else None),
        check("log_length_after_reject", 2, len(log)),
        check("no_violations", [], [v.as_dict() for v in log.validate()]),
    ]
    return assertions, {"error_codes": error_codes(exc) if exc else []}


def case_a21(env: Env):
    log = EventLog(run_id="stage-a-terminal")
    log.begin_run()
    request = request_id("r0")
    log.append(0, EventKind.REQUEST_ARRIVAL, request=request)
    log.append(500, EventKind.TOKEN_EMIT, request=request, payload={"token_index": 0})
    log.append(1_000, EventKind.REQUEST_FINISH, request=request)
    log.append(1_000, EventKind.TIMEOUT, request=request)
    violations = log.validate()
    assertions = [
        check("violation_count", 1, len(violations)),
        check("violation_code", "CONTRACT_INVALID_EVENT", violations[0].code.value if violations else None),
        check_true("mentions_terminal", "terminal" in violations[0].message if violations else False),
        check("outcomes", {"finished": 1, "cancelled": 0, "timed_out": 1}, log.outcomes()),
    ]
    return assertions, {"violations": [v.as_dict() for v in violations]}


def case_a22(env: Env):
    request = request_id("r0")
    contract = TimeoutContract(request=request, deadline_ns=1_000_000)
    log = EventLog(run_id="stage-a-timeout")
    log.begin_run()
    finish = log.append(1_000_000, EventKind.REQUEST_FINISH, request=request)
    timeout = log.append(1_000_000, EventKind.TIMEOUT, request=request)
    ordered = tick_order([timeout, finish])
    assertions = [
        check("at_deadline_completed", "completed", contract.verdict(1_000_000)),
        check("after_deadline_expired", "timed_out", contract.verdict(1_000_001)),
        check("never_completed_expired", "timed_out", contract.verdict(None)),
        check("before_deadline_completed", "completed", contract.verdict(999_999)),
        check("finish_first_at_same_tick", finish.seq, ordered[0].seq),
        check("terminal_violation", 1, len(log.validate())),
    ]
    return assertions, {}


def case_a23(env: Env):
    guard = TickGuard(max_events_per_tick=3)
    request = request_id("r0")
    codes = []
    counts = []
    for _ in range(3):
        counts.append(guard.observe(10))
    _, exc = capture(lambda: guard.observe(10))
    if exc:
        codes = error_codes(exc)
    guard.observe(11)
    assertions = [
        check("counts", [1, 2, 3], counts),
        check("loop_code", ["CONTRACT_CAUSAL_LOOP"], codes),
        check("reset_on_new_tick", 1, guard.observe(12)),
        check("ticks_observed", 3, guard.ticks_observed),
    ]
    return assertions, {"error_codes": codes}


def case_a24(env: Env):
    plans = [
        PlannedCase("P1", "pass one"),
        PlannedCase("P2", "pass two"),
        PlannedCase("P3", "skip one"),
        PlannedCase("P4", "never runs"),
    ]
    checklist = Checklist(plans)
    checklist.record("P1", CaseStatus.PASSED, assertions=[check("x", 1, 1)])
    checklist.record("P2", CaseStatus.PASSED)
    checklist.record("P3", CaseStatus.SKIPPED, reason="dependency absent")
    summary = checklist.summary()
    _, duplicate_exc = capture(lambda: checklist.record("P1", CaseStatus.PASSED))
    _, unknown_exc = capture(lambda: checklist.record("P9", CaseStatus.PASSED))
    assertions = [
        check("counts", (4, 3, 1, 2, 0, 1), (
            summary["planned"],
            summary["executed"],
            summary["not_executed"],
            summary["passed"],
            summary["failed"],
            summary["skipped"],
        )),
        check("invariant_planned", True, summary["invariants"]["planned_equals_executed_plus_not_executed"]),
        check("invariant_executed", True, summary["invariants"]["executed_equals_passed_plus_failed_plus_skipped"]),
        check("not_executed_cases", ["P4"], summary["not_executed_cases"]),
        check("status_incomplete", "incomplete", summary["status"]),
        check("duplicate_code", "METRICS_DUPLICATE_CASE", error_codes(duplicate_exc)[0] if duplicate_exc else None),
        check("unknown_code", "METRICS_UNKNOWN_CASE", error_codes(unknown_exc)[0] if unknown_exc else None),
    ]
    return assertions, {"summary": summary}


def case_a25(env: Env):
    request = request_id("r0")
    memory = env.bundle.models["llama-3.1-8b"].kv_bytes_per_token * 128
    log = EventLog(run_id="stage-a-recording", config_digest=env.bundle.digest)
    log.begin_run(payload={"scenario": env.bundle.scenario.id, "kv_bytes_request": memory})
    arrival = log.append(0, EventKind.REQUEST_ARRIVAL, request=request)
    token = log.append(900_000, EventKind.TOKEN_EMIT, request=request, payload={"token_index": 0}, cause=arrival)
    log.append(1_800_000, EventKind.TOKEN_EMIT, request=request, payload={"token_index": 1}, cause=token)
    log.append(2_400_000, EventKind.REQUEST_FINISH, request=request, payload={"tokens": 2})
    log.end_run(2_400_000, payload={"requests_finished": 1})
    log.require_valid()

    jsonl = log.to_jsonl(env.results / "event_log_recording.jsonl")
    reloaded = EventLog.from_jsonl(jsonl, run_id="stage-a-recording", config_digest=env.bundle.digest)
    assertions = [
        check("run_start_digest", env.bundle.digest, log.events[0].payload["config_digest"]),
        check_true("jsonl_roundtrip", reloaded.to_documents() == log.to_documents(), "reloaded == in-memory"),
        check("event_count", 6, len(log)),
        check("stats_by_kind", {"run_start": 1, "request_arrival": 1, "token_emit": 2, "request_finish": 1, "run_end": 1}, log.stats()["by_kind"]),
    ]

    scenario_path = env.base_scenario_path
    expected = {"scenarios/stage-a-smoke.yaml": hash_file(scenario_path)}
    for relative, digest in env.bundle.inputs:
        expected[f"inputs/{relative}"] = digest
    actual = {}
    actual["scenarios/stage-a-smoke.yaml"] = hash_file(scenario_path)
    for relative, _ in env.bundle.inputs:
        actual[f"inputs/{relative}"] = hash_file((scenario_path.parent / relative).resolve())
    assertions.append(check("input_hashes_match_files", expected, actual))
    assertions.append(check("input_hash_count", 7, len(actual)))

    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=["simulation/src/inference_sim/config.py", "simulation/src/inference_sim/contracts.py"],
        build_options={"stage": "A", "build": "none"},
    )
    assertions.append(check("head_length", 40, len(manifest["git_head"])))
    assertions.append(check_true("source_hashes", all(len(v) == 64 for v in manifest["source_hashes"].values())))
    return assertions, {"event_log": str(jsonl), "input_hashes": actual}


def case_a26(env: Env):
    first = cfg.load_scenario(env.base_scenario_path, stage="A")
    second = cfg.load_scenario(env.base_scenario_path, stage="A")
    snapshot = first.snapshot()
    assertions = [
        check("digest_stable", first.digest, second.digest),
        check("document_groups", ["deployments", "models", "policies", "slos", "topologies", "workloads"], sorted(snapshot["documents"])),
        check("defaults_count", 2, len(snapshot["defaults_applied"])),
        check("capabilities_stage", "A", snapshot["capabilities"]["stage"]),
    ]
    write_json(env.inputs / "scenario_snapshot.json", snapshot)

    workload = doc_of(env, "workload")
    workload["requests"][0]["arrival"] = 1
    altered_path = env.variant("a26-altered", [workload])
    altered = cfg.load_scenario(altered_path, stage="A")
    assertions.append(check_true("digest_value_sensitive", altered.digest != first.digest, "changed arrival -> new digest"))
    return assertions, {"digest": first.digest, "snapshot": "inputs/scenario_snapshot.json"}


def case_a27(env: Env):
    plans = [
        PlannedCase("E1", "expects missing field", expectation="error:CONFIG_MISSING_FIELD"),
        PlannedCase("E2", "expects invalid type", expectation="error:CONFIG_INVALID_TYPE"),
    ]
    checklist = Checklist(plans)
    matched = checklist.record(
        "E1",
        CaseStatus.PASSED,
        observed={"error_codes": ["CONFIG_MISSING_FIELD"]},
    )
    mismatched = checklist.record(
        "E2",
        CaseStatus.PASSED,
        observed={"error_codes": ["CONFIG_OUT_OF_RANGE"]},
    )
    assertions = [
        check("matched_status", CaseStatus.PASSED, matched.status),
        check("mismatched_status", CaseStatus.FAILED, mismatched.status),
        check_true("mismatch_reason", "expected diagnostic CONFIG_INVALID_TYPE" in mismatched.reason, mismatched.reason),
    ]
    return assertions, {"summary": checklist.summary()}


CASE_FUNCS = {
    "A01": case_a01,
    "A02": case_a02,
    "A03": case_a03,
    "A04": case_a04,
    "A05": case_a05,
    "A06": case_a06,
    "A07": case_a07,
    "A08": case_a08,
    "A09": case_a09,
    "A10": case_a10,
    "A11": case_a11,
    "A12": case_a12,
    "A13": case_a13,
    "A14": case_a14,
    "A15": case_a15,
    "A16": case_a16,
    "A17": case_a17,
    "A18": case_a18,
    "A19": case_a19,
    "A20": case_a20,
    "A21": case_a21,
    "A22": case_a22,
    "A23": case_a23,
    "A24": case_a24,
    "A25": case_a25,
    "A26": case_a26,
    "A27": case_a27,
}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    started_at = now_shanghai()
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{isoformat(now_shanghai())}] {message}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"stage A validation start; run_dir={run_dir}")
    env = Env(run_dir)

    # The plan is fixed and persisted before any case executes.
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(env.inputs / "scenario_snapshot.json", env.bundle.snapshot())
    log(f"planned cases written: {len(CASES)}")

    checklist = Checklist(CASES)
    results_dir = env.results

    for case in CASES:
        func = CASE_FUNCS[case.case_id]
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = func(env)
        except Exception:  # noqa: BLE001 - a case failure must not kill the run
            text = traceback.format_exc()
            log(f"case {case.case_id} raised:\n{text}")
            checklist.record(
                case.case_id,
                CaseStatus.FAILED,
                reason=f"unexpected exception: {text.splitlines()[-1]}",
                observed={"traceback": text},
            )
            continue
        all_passed = bool(assertions) and all(item.passed for item in assertions)
        checklist.record(
            case.case_id,
            CaseStatus.PASSED if all_passed else CaseStatus.FAILED,
            assertions=assertions,
            observed=observed,
        )
        failed = [item.name for item in assertions if not item.passed]
        log(f"case {case.case_id} {'passed' if all_passed else 'failed'}; assertions={len(assertions)}; failed={failed}")

    checklist.write_case_documents(results_dir / "case_results.json")
    write_json(results_dir / "diagnostics.json", env.diagnostics)

    wall_clock = (now_shanghai() - started_at).total_seconds()
    case_summary = checklist.summary()

    event_log_records = 0
    for name in ("event_log_recording.jsonl", "event_log_tick_order.jsonl"):
        candidate = results_dir / name
        if candidate.is_file():
            event_log_records += sum(1 for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip())

    invariants = [
        {
            "name": "configuration_roundtrip_identity",
            "ok": checklist.results[[i.case_id for i in checklist.results].index("A02")].status is CaseStatus.PASSED
            if "A02" in [i.case_id for i in checklist.results]
            else False,
            "note": "A02 byte-identical canonical round-trip",
        },
        {
            "name": "same_tick_class_order",
            "ok": any(r.case_id == "A19" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "settle -> ready -> decide, stable seq inside a class",
        },
        {
            "name": "time_never_regresses",
            "ok": any(r.case_id == "A20" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "append with earlier timestamp is rejected",
        },
        {
            "name": "terminal_event_uniqueness",
            "ok": any(r.case_id == "A21" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "validator flags a second terminal event per request",
        },
        {
            "name": "identity_uniqueness",
            "ok": any(r.case_id == "A18" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "registry rejects duplicates; local ranks are instance-qualified",
        },
        {
            "name": "unit_conversion_exactness",
            "ok": any(r.case_id == "A17" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "decimal bandwidth and integer nanosecond conversions",
        },
        {
            "name": "records_resolve_to_inputs",
            "ok": any(r.case_id == "A25" and r.status is CaseStatus.PASSED for r in checklist.results),
            "note": "event log config digest and meta input hashes match files",
        },
        {
            "name": "request_lifecycle_counts",
            "applicable": False,
            "ok": False,
            "note": "no request execution pipeline at stage A; stage G owns request/token accounting",
        },
        {
            "name": "flow_and_callback_counts",
            "applicable": False,
            "ok": False,
            "note": "no bridge/network submission at stage A; stage B/D own flow and callback accounting",
        },
        {
            "name": "kv_and_resource_ledger",
            "applicable": False,
            "ok": False,
            "note": "no KV objects or resource transactions at stage A; stage F owns O/R/M accounting",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/config.py",
        "simulation/src/inference_sim/contracts.py",
        "simulation/src/inference_sim/metrics/__init__.py",
        "simulation/src/inference_sim/metrics/eventlog.py",
        "simulation/src/inference_sim/metrics/checklist.py",
        "simulation/src/inference_sim/metrics/runinfo.py",
        "simulation/src/inference_sim/metrics/source_manifest.py",
        "simulation/src/inference_sim/metrics/summary.py",
        "simulation/configs/models/llama-3.1-8b.yaml",
        "simulation/configs/topologies/single-node-4gpu.yaml",
        "simulation/configs/deployments/pd-4gpu.yaml",
        "simulation/configs/workloads/synthetic-2req.yaml",
        "simulation/configs/slos/interactive.yaml",
        "simulation/configs/policies/fixed-ready.yaml",
        "simulation/configs/scenarios/stage-a-smoke.yaml",
        "simulation/tests/README.md",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "A", "build": "none (pure Python, no native bridge yet)"},
        notes=["flowSim integration exists in the working tree and is recorded via git_status_porcelain"],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    input_hashes: dict[str, str] = {}
    scenario_relative = env.base_scenario_path.resolve().relative_to(REPO_DIR).as_posix()
    input_hashes[scenario_relative] = hash_file(env.base_scenario_path)
    for relative, digest in env.bundle.inputs:
        absolute = (env.base_scenario_path.parent / relative).resolve()
        input_hashes[absolute.relative_to(REPO_DIR).as_posix()] = digest
    assert len(input_hashes) == 7, input_hashes

    script_path = Path(__file__).resolve()
    command = CommandRecord(
        argv=[sys.executable, str(script_path), "--run-dir", str(run_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note=(
            "self-reported exit code of this process; logs/stdout.log is the captured "
            "stream and the independent verifier re-reads results/ from disk"
        ),
    )
    meta = build_meta(
        run_id=f"{RUN_ID_PREFIX}-{run_dir.name}",
        stage="A",
        purpose="Stage A acceptance: configuration, identities, event contracts and recording foundation",
        started_at=started_at,
        finished_at=now_shanghai(),
        workdir=str(SIM_DIR),
        environment=collect_environment(),
        commands=[command],
        source_identity={
            "git_head": manifest["git_head"],
            "dirty": bool(manifest["git_status_porcelain"]),
            "git_status_porcelain": manifest["git_status_porcelain"],
            "source_manifest": "source_manifest.json",
        },
        inputs=input_hashes,
        seed=env.bundle.scenario.seed,
        wall_clock_s=wall_clock,
        extra={
            "scenario_digest": env.bundle.digest,
            "scenario": env.bundle.scenario.id,
            "test_directory": str(run_dir),
            "timezone_note": "directory name and timestamps use Asia/Shanghai (UTC+08:00)",
        },
    )
    write_json(run_dir / "meta.json", meta)

    conclusion = (
        "Configuration, identity, unit, event and recording contracts are implemented and validated; "
        "no request execution pipeline exists at stage A."
    )
    summary = build_summary(
        status=case_summary["status"],
        stage="A",
        purpose="Stage A acceptance: configuration, identities, event contracts and recording foundation",
        checklist=case_summary,
        run={
            "simulated_time_ns": None,
            "simulated_time_note": "no runtime at stage A; event timestamps in results/ are contract samples",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(r.assertions) for r in checklist.results),
            "event_records_written": event_log_records,
            "config_documents_validated": 7,
            "negative_scenarios": len(env.diagnostics),
            "requests": "not applicable (no execution pipeline)",
            "flows": "not applicable (no bridge submission)",
            "callbacks": "not applicable (no bridge submission)",
        },
        conclusion=conclusion,
        limitations=[
            "Stage A provides contracts and recording only; request, flow, callback and KV/resource counters are not applicable yet.",
            "Templates under simulation/configs are synthetic except the model card structure; they must not be used as performance evidence.",
            "Capability gate currently admits fixed binding, ready-then-send KV, TP-only parallelism and no prediction.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "scenario_snapshot": "inputs/scenario_snapshot.json",
            "case_results": "results/case_results.json",
            "diagnostics": "results/diagnostics.json",
            "event_log": "results/event_log_recording.jsonl",
            "event_log_tick_order": "results/event_log_tick_order.jsonl",
            "log": "logs/run.log",
            "script": "scripts/run_stage_a.py",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    log(f"stage A validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']} skipped={case_summary['skipped']} not_executed={case_summary['not_executed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
