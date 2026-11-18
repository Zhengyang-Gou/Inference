#!/usr/bin/env python
"""Stage F validation harness: KV objects, capacity ledger and transactions.

Every case works on small synthetic capacities so the arithmetic is exact:

    bytes_per_token_layer_shard = 2 * (kv_heads / shards) * head_dim * dtype_bytes

The invariants under test are ``occupied + reserved + new <= capacity`` at every
step, one physical allocation per shared prefix, no release while a read is in
flight, and an audit trail in which every reservation has exactly one terminal
path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve()
SIM_DIR = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(SIM_DIR / "src"))

import yaml  # noqa: E402

from inference_sim.config import load_scenario  # noqa: E402
from inference_sim.contracts import SimulationError, kv_bytes_per_token  # noqa: E402
from inference_sim.kv import (  # noqa: E402
    ABORTED,
    READY,
    RELEASED,
    RESERVED,
    KvCatalog,
    KvGeometry,
    KvTransaction,
    plan_decode,
    plan_prefill,
)
from inference_sim.metrics import (  # noqa: E402
    Assertion,
    CaseStatus,
    Checklist,
    PlannedCase,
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
from inference_sim.resources import MemoryLedger  # noqa: E402

#: 4 layers, 8 KV heads split over 2 shards, 128 head_dim, 2-byte elements.
#: 2 * 4 * 128 * 2 = 2048 bytes per token per layer per shard.
GEOMETRY = KvGeometry(layers=4, shards=2, kv_heads=8, head_dim=128, element_bytes=2)
TOKEN_OBJECT = GEOMETRY.layer_shard_bytes(8)  # 16384
CAPACITY = 4 * TOKEN_OBJECT  # 65536

CASES: list[PlannedCase] = [
    PlannedCase("F01", "geometry matches the stage A per-token formula", params={"per_token_layer_shard": 2048}),
    PlannedCase("F02", "reservation that exactly fills a domain succeeds"),
    PlannedCase("F03", "reservation one byte over capacity is rejected unchanged"),
    PlannedCase("F04", "same-round contention: only one owner gets the last slot"),
    PlannedCase("F05", "shared prefix is one allocation with several holders"),
    PlannedCase("F06", "reservation converts to occupied without changing the total"),
    PlannedCase("F07", "rollback restores reserved bytes exactly"),
    PlannedCase("F08", "a failing transaction rolls back its earlier objects"),
    PlannedCase("F09", "release is refused while a read is in flight"),
    PlannedCase("F10", "prefill completion alone does not release source KV"),
    PlannedCase("F11", "prefill and decode budgets match the shard arithmetic"),
    PlannedCase("F12", "decode growth equals max_output_tokens - 1 tokens"),
    PlannedCase("F13", "buffer is a ledger entry, not a KV object"),
    PlannedCase("F14", "kv heads that do not divide by shards are rejected", expectation="error:KV_INVALID_OBJECT"),
    PlannedCase("F15", "duplicate object identity is rejected", expectation="error:KV_DUPLICATE_OBJECT"),
    PlannedCase("F16", "unknown domain and non-positive bytes are rejected", expectation="error:RES_INVALID"),
    PlannedCase("F17", "state machine rejects double commit and double release"),
    PlannedCase("F18", "audit trail reconciles every reservation exactly once"),
]


def check(name: str, expected, actual, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=expected, actual=actual, passed=expected == actual, detail=detail)


def check_true(name: str, condition: bool, detail: str = "") -> Assertion:
    return Assertion(name=name, expected=True, actual=bool(condition), passed=bool(condition), detail=detail)


def _capture(fn):
    try:
        return fn(), None
    except SimulationError as exc:
        return None, exc


def _codes(exc) -> list[str]:
    if exc is None:
        return []
    return [diagnostic.code.value for diagnostic in exc.diagnostics]


class Env:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.inputs = run_dir / "inputs"
        self.results = run_dir / "results"
        self.logs = run_dir / "logs"
        for directory in (self.inputs, self.results, self.results / "ledgers", self.logs):
            directory.mkdir(parents=True, exist_ok=True)
        self.model_doc = yaml.safe_load((SIM_DIR / "configs/models/llama-3.1-8b.yaml").read_text(encoding="utf-8"))
        self.diagnostics: dict[str, list[dict]] = {}

    def model(self):
        from inference_sim.config import load_document

        return load_document(self.model_doc, kind="model")

    def record_diagnostics(self, case_id: str, exc) -> None:
        self.diagnostics[case_id] = [diagnostic.as_dict() for diagnostic in exc.diagnostics]

    def write_ledger(self, case_id: str, ledger: MemoryLedger, catalog: KvCatalog | None = None) -> str:
        payload = {"ledger": ledger.snapshot(), "audit": ledger.audit()}
        if catalog is not None:
            payload["catalog"] = catalog.snapshot()
        path = self.results / "ledgers" / f"{case_id}.json"
        write_json(path, payload)
        return str(path.relative_to(self.run_dir))


def fresh(env: Env, capacity: int = CAPACITY) -> tuple[MemoryLedger, KvCatalog]:
    ledger = MemoryLedger({"mem:gpu:node0/gpu0": capacity})
    return ledger, KvCatalog(ledger, GEOMETRY)


DOMAIN = "mem:gpu:node0/gpu0"


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_f01(env: Env):
    model = env.model()
    geometry = KvGeometry.from_model(model, shards=2)
    expected_per_token = kv_bytes_per_token(
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        dtype=model.dtype,
        kv_dtype=model.kv_dtype,
    )
    local = GEOMETRY.layer_shard_bytes(1)
    assertions = [
        check("local_per_token_layer_shard", 2048, local),
        check("model_shards", 2, geometry.shards),
        check("heads_per_shard", 4, geometry.heads_per_shard),
        check("geometry_token_bytes", expected_per_token, geometry.token_bytes()),
        check("local_token_bytes", GEOMETRY.layers * GEOMETRY.shards * local, GEOMETRY.token_bytes()),
    ]
    return assertions, {"geometry": GEOMETRY.to_document(), "model_token_bytes": expected_per_token}


def case_f02(env: Env):
    ledger, catalog = fresh(env)
    objects = [
        catalog.open(instance="p0", layer=layer, shard=shard, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
        for layer in (0, 1)
        for shard in (0, 1)
    ]
    for obj in objects:
        catalog.mark_ready(obj.id)
    state = ledger.domain(DOMAIN)
    assertions = [
        check("object_bytes", TOKEN_OBJECT, objects[0].bytes),
        check("occupied", CAPACITY, state.occupied_bytes),
        check("reserved", 0, state.reserved_bytes),
        check("exactly_full", 0, state.free_bytes),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F02", ledger, catalog)}


def case_f03(env: Env):
    ledger, catalog = fresh(env)
    for layer in (0, 1):
        for shard in (0, 1):
            catalog.open(instance="p0", layer=layer, shard=shard, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    before = ledger.domain(DOMAIN).to_document()
    _, exc = _capture(
        lambda: catalog.open(instance="p0", layer=2, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    )
    after = ledger.domain(DOMAIN).to_document()
    if exc is not None:
        env.record_diagnostics("F03", exc)
    assertions = [
        check("code", ["RES_EXCEEDED"], _codes(exc)),
        check("state_unchanged", before, after),
        check("no_object_created", 4, len(catalog.objects)),
        check_true("message_has_numbers", exc is not None and "requested" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
    ]
    return assertions, {"ledger": env.write_ledger("F03", ledger, catalog), "error_codes": _codes(exc)}


def case_f04(env: Env):
    ledger, catalog = fresh(env)
    catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="p0", holder="p0")
    catalog.open(instance="p0", layer=0, shard=1, domain=DOMAIN, tokens=8, tag="p0", holder="p0")
    catalog.open(instance="p0", layer=1, shard=0, domain=DOMAIN, tokens=8, tag="p0", holder="p0")
    # Only one object still fits: the two candidates compete for it.
    winner = catalog.open(instance="d0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="d0", holder="d0")
    _, exc = _capture(
        lambda: catalog.open(instance="d0", layer=0, shard=1, domain=DOMAIN, tokens=8, tag="d0", holder="d0")
    )
    if exc is not None:
        env.record_diagnostics("F04", exc)
    state = ledger.domain(DOMAIN)
    assertions = [
        check("winner_created", RESERVED, winner.state),
        check("loser_code", ["RES_EXCEEDED"], _codes(exc)),
        check("reserved_after", CAPACITY, state.reserved_bytes),
        check("free_after", 0, state.free_bytes),
        check("objects", 4, len(catalog.objects)),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F04", ledger, catalog)}


def case_f05(env: Env):
    ledger, catalog = fresh(env)
    prefix = catalog.open(
        instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="prefix-7", kind="prefix", holder="r0"
    )
    catalog.mark_ready(prefix.id)
    occupied_one = ledger.domain(DOMAIN).occupied_bytes
    catalog.add_holder(prefix.id, "r1")
    catalog.add_holder(prefix.id, "r2")
    occupied_shared = ledger.domain(DOMAIN).occupied_bytes
    catalog.drop_holder(prefix.id, "r0")
    catalog.drop_holder(prefix.id, "r1")
    holders_left = sorted(prefix.holders)
    _, busy = _capture(lambda: catalog.release(prefix.id))
    catalog.drop_holder(prefix.id, "r2")
    catalog.release(prefix.id, reason="last holder gone")
    assertions = [
        check("one_allocation", TOKEN_OBJECT, occupied_one),
        check("still_one_allocation", occupied_one, occupied_shared),
        check("holders_left", ["r2"], holders_left),
        check("release_refused_with_holder", ["KV_INVALID_STATE"], _codes(busy)),
        check("free_after_release", CAPACITY, ledger.domain(DOMAIN).free_bytes),
        check("objects_released", RELEASED, prefix.state),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F05", ledger, catalog)}


def case_f06(env: Env):
    ledger, catalog = fresh(env)
    obj = catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    reserved_before = ledger.domain(DOMAIN).reserved_bytes
    catalog.mark_ready(obj.id)
    state = ledger.domain(DOMAIN)
    assertions = [
        check("reserved_before", TOKEN_OBJECT, reserved_before),
        check("reserved_after", 0, state.reserved_bytes),
        check("occupied_after", TOKEN_OBJECT, state.occupied_bytes),
        check("free_unchanged", CAPACITY - TOKEN_OBJECT, state.free_bytes),
        check("object_state", READY, obj.state),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F06", ledger, catalog)}


def case_f07(env: Env):
    ledger, catalog = fresh(env)
    obj = catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    reserved = ledger.domain(DOMAIN).reserved_bytes
    catalog.abort(obj.id)
    state = ledger.domain(DOMAIN)
    assertions = [
        check("reserved_before", TOKEN_OBJECT, reserved),
        check("reserved_after", 0, state.reserved_bytes),
        check("occupied_after", 0, state.occupied_bytes),
        check("object_state", ABORTED, obj.state),
        check("free_restored", CAPACITY, state.free_bytes),
    ]
    return assertions, {"ledger": env.write_ledger("F07", ledger, catalog)}


def case_f08(env: Env):
    ledger, catalog = fresh(env, capacity=3 * TOKEN_OBJECT)
    # Fill three of four slots so the third object of the transaction cannot fit.
    for shard in (0, 1):
        obj = catalog.open(instance="p0", layer=0, shard=shard, domain=DOMAIN, tokens=8, tag="fill", holder="p0")
        catalog.mark_ready(obj.id)
    baseline = ledger.domain(DOMAIN).to_document()
    transaction = KvTransaction(catalog, owner="tx")
    first = transaction.open(instance="p0", layer=1, shard=0, domain=DOMAIN, tokens=8, tag="tx")
    reserved_with_first = ledger.domain(DOMAIN).reserved_bytes
    _, exc = _capture(
        lambda: transaction.open(instance="p0", layer=1, shard=1, domain=DOMAIN, tokens=8, tag="tx")
    )
    after = ledger.domain(DOMAIN).to_document()
    if exc is not None:
        env.record_diagnostics("F08", exc)
    assertions = [
        check("code", ["RES_EXCEEDED"], _codes(exc)),
        check("rolled_back_first", ABORTED, first.state),
        check("first_reserved", TOKEN_OBJECT, reserved_with_first),
        check("reserved_restored", baseline, after),
        check("reserved_zero", 0, after["reserved_bytes"]),
        check("occupied_unchanged", 2 * TOKEN_OBJECT, after["occupied_bytes"]),
        check("transaction_state", "rolled_back", transaction.state),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F08", ledger, catalog), "error_codes": _codes(exc)}


def case_f09(env: Env):
    ledger, catalog = fresh(env)
    obj = catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    catalog.mark_ready(obj.id)
    catalog.begin_read(obj.id)
    catalog.drop_holder(obj.id, "p0")
    _, busy = _capture(lambda: catalog.release(obj.id))
    occupied_during = ledger.domain(DOMAIN).occupied_bytes
    catalog.end_read(obj.id)
    catalog.release(obj.id, reason="read finished")
    assertions = [
        check("busy_code", ["KV_READ_BUSY"], _codes(busy)),
        check("still_occupied", TOKEN_OBJECT, occupied_during),
        check("released_after", 0, ledger.domain(DOMAIN).occupied_bytes),
        check("object_state", RELEASED, obj.state),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F09", ledger, catalog), "error_codes": _codes(busy)}


def case_f10(env: Env):
    ledger, catalog = fresh(env)
    source = catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    catalog.mark_ready(source.id, received=True)
    # The transfer to decode has started: a read is in flight on the source.
    catalog.begin_read(source.id)
    # Prefill finished, but its KV must stay alive while the reader drains.
    _, premature = _capture(lambda: catalog.release(source.id))
    pending = catalog.open(instance="p0", layer=0, shard=1, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    catalog.abort(pending.id)  # never started, so it can be withdrawn
    catalog.end_read(source.id)
    catalog.drop_holder(source.id, "p0")
    catalog.release(source.id, reason="transfer drained")
    assertions = [
        check("premature_release", ["KV_READ_BUSY"], _codes(premature)),
        check("unstarted_withdrawn", ABORTED, pending.state),
        check("source_released", RELEASED, source.state),
        check("free", CAPACITY, ledger.domain(DOMAIN).free_bytes),
    ]
    return assertions, {"ledger": env.write_ledger("F10", ledger, catalog)}


def case_f11(env: Env):
    ledger, catalog = fresh(env, capacity=16 * TOKEN_OBJECT)
    prefill = plan_prefill(
        catalog, ledger, instance="p0", domain=DOMAIN, layers=[0, 1, 2, 3], tokens=8, buffer_bytes=4096, tag="r0"
    )
    decode_ledger = MemoryLedger({"mem:gpu:node0/gpu2": 8 * TOKEN_OBJECT})
    decode_catalog = KvCatalog(decode_ledger, GEOMETRY)
    decode = plan_decode(
        decode_catalog,
        decode_ledger,
        instance="d0",
        domain="mem:gpu:node0/gpu2",
        layers=[0, 1, 2, 3],
        input_tokens=8,
        max_output_tokens=3,
        buffer_bytes=2048,
        tag="r0",
        missing_layers=[2, 3],
    )
    assertions = [
        check("prefill_objects", 8, prefill.objects),
        check("prefill_kv_bytes", 4 * 2 * TOKEN_OBJECT, prefill.kv_bytes),
        check("prefill_total", 4 * 2 * TOKEN_OBJECT + 4096, prefill.total_bytes),
        check("decode_objects", 4, decode.objects),
        check("decode_layers", (2, 3), decode.layers),
        check("decode_tokens", 8 + 2, decode.input_tokens + decode.growth_tokens),
        check("decode_kv_bytes", 2 * 2 * GEOMETRY.layer_shard_bytes(10), decode.kv_bytes),
        check("decode_buffered", 2048, decode.buffer_bytes),
        check("prefill_invariants", [], ledger.check_invariant()),
        check("decode_invariants", [], decode_ledger.check_invariant()),
    ]
    return assertions, {
        "prefill": prefill.to_document(),
        "decode": decode.to_document(),
        "ledger": env.write_ledger("F11", ledger, catalog),
    }


def case_f12(env: Env):
    ledger, catalog = fresh(env)
    plan = plan_decode(
        catalog, ledger, instance="d0", domain=DOMAIN, layers=[0], input_tokens=4, max_output_tokens=6, tag="r0"
    )
    assertions = [
        check("growth_tokens", 5, plan.growth_tokens),
        check("capacity_tokens", 9, plan.input_tokens + plan.growth_tokens),
        check("object_bytes", GEOMETRY.layer_shard_bytes(9), plan.kv_bytes // GEOMETRY.shards),
        check("objects", 2, plan.objects),
    ]
    return assertions, {"plan": plan.to_document(), "ledger": env.write_ledger("F12", ledger, catalog)}


def case_f13(env: Env):
    ledger, catalog = fresh(env)
    plan = plan_prefill(
        catalog, ledger, instance="p0", domain=DOMAIN, layers=[0], tokens=4, buffer_bytes=1000, tag="r0"
    )
    state = ledger.domain(DOMAIN)
    buffer_reservations = [
        item for item in ledger.reservations.values() if item.note == "working buffer"
    ]
    assertions = [
        check("kv_objects", 2, len(catalog.objects)),
        check("buffer_reservations", 1, len(buffer_reservations)),
        check("buffer_bytes", 1000, buffer_reservations[0].bytes if buffer_reservations else None),
        check("occupied_is_kv_only", plan.kv_bytes, state.occupied_bytes),
        check("reserved_is_buffer", 1000, state.reserved_bytes),
    ]
    return assertions, {"ledger": env.write_ledger("F13", ledger, catalog)}


def case_f14(env: Env):
    _, exc = _capture(lambda: KvGeometry(layers=4, shards=3, kv_heads=8, head_dim=128, element_bytes=2))
    if exc is not None:
        env.record_diagnostics("F14", exc)
    return (
        [
            check("code", ["KV_INVALID_OBJECT"], _codes(exc)),
            check_true("message", exc is not None and "divide" in str(exc.diagnostics[0]), str(exc.diagnostics[0]) if exc else ""),
        ],
        {"error_codes": _codes(exc)},
    )


def case_f15(env: Env):
    ledger, catalog = fresh(env)
    catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    _, exc = _capture(
        lambda: catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    )
    if exc is not None:
        env.record_diagnostics("F15", exc)
    return (
        [
            check("code", ["KV_DUPLICATE_OBJECT"], _codes(exc)),
            check("objects", 1, len(catalog.objects)),
            check("reserved_once", TOKEN_OBJECT, ledger.domain(DOMAIN).reserved_bytes),
        ],
        {"error_codes": _codes(exc), "ledger": env.write_ledger("F15", ledger, catalog)},
    )


def case_f16(env: Env):
    ledger, catalog = fresh(env)
    _, domain_exc = _capture(lambda: ledger.reserve("mem:nope", 10, owner="x"))
    _, bytes_exc = _capture(lambda: ledger.reserve(DOMAIN, 0, owner="x"))
    _, object_exc = _capture(
        lambda: catalog.open(instance="p0", layer=9, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    )
    codes = _codes(domain_exc) + _codes(bytes_exc) + _codes(object_exc)
    return (
        [
            check("domain_code", ["RES_INVALID"], _codes(domain_exc)),
            check("bytes_code", ["RES_INVALID"], _codes(bytes_exc)),
            check("object_code", ["KV_INVALID_OBJECT"], _codes(object_exc)),
            check_true("all_rejected", len(codes) == 3, codes),
            check("nothing_reserved", 0, ledger.domain(DOMAIN).reserved_bytes),
        ],
        {"error_codes": codes},
    )


def case_f17(env: Env):
    ledger, catalog = fresh(env)
    obj = catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="r0", holder="p0")
    catalog.mark_ready(obj.id)
    _, commit_exc = _capture(lambda: catalog.mark_ready(obj.id))
    catalog.drop_holder(obj.id, "p0")
    catalog.release(obj.id)
    _, release_exc = _capture(lambda: catalog.release(obj.id))
    assertions = [
        check("double_commit", ["KV_INVALID_STATE"], _codes(commit_exc)),
        check("double_release", ["KV_INVALID_STATE"], _codes(release_exc)),
        check("occupied_zero", 0, ledger.domain(DOMAIN).occupied_bytes),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F17", ledger, catalog)}


def case_f18(env: Env):
    ledger, catalog = fresh(env)
    a = catalog.open(instance="p0", layer=0, shard=0, domain=DOMAIN, tokens=8, tag="a", holder="p0")
    b = catalog.open(instance="p0", layer=0, shard=1, domain=DOMAIN, tokens=8, tag="b", holder="p0")
    catalog.mark_ready(a.id)
    catalog.abort(b.id)
    for holder in ("p0",):
        catalog.drop_holder(a.id, holder)
    catalog.release(a.id)

    audit = ledger.audit()
    per_reservation: dict[str, list[str]] = {}
    for entry in audit:
        per_reservation.setdefault(entry["reservation"], []).append(entry["action"])
    expected = {
        catalog.object(a.id).reservation: ["reserve", "commit", "release"],
        catalog.object(b.id).reservation: ["reserve", "rollback"],
    }
    terminal = {
        key: actions[-1] for key, actions in per_reservation.items()
    }
    assertions = [
        check("audited_reservations", sorted(expected), sorted(per_reservation)),
        check("action_chain", expected, per_reservation),
        check_true("single_terminal", all(value in ("release", "rollback") for value in terminal.values()), terminal),
        check("occupied_zero", 0, ledger.domain(DOMAIN).occupied_bytes),
        check("reserved_zero", 0, ledger.domain(DOMAIN).reserved_bytes),
        check_true(
            "free_never_exceeded",
            all(entry["free_bytes"] >= 0 for entry in audit),
            [entry["free_bytes"] for entry in audit],
        ),
        check("invariants", [], ledger.check_invariant()),
    ]
    return assertions, {"ledger": env.write_ledger("F18", ledger, catalog), "audit": audit}


CASE_FUNCS = {
    "F01": case_f01,
    "F02": case_f02,
    "F03": case_f03,
    "F04": case_f04,
    "F05": case_f05,
    "F06": case_f06,
    "F07": case_f07,
    "F08": case_f08,
    "F09": case_f09,
    "F10": case_f10,
    "F11": case_f11,
    "F12": case_f12,
    "F13": case_f13,
    "F14": case_f14,
    "F15": case_f15,
    "F16": case_f16,
    "F17": case_f17,
    "F18": case_f18,
}


def main() -> int:
    global SIM_DIR, REPO_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--sim-dir", default=None, help="debug only: override the simulation root")
    args = parser.parse_args()
    if args.sim_dir:
        SIM_DIR = Path(args.sim_dir).resolve()
        REPO_DIR = SIM_DIR.parent
        sys.path.insert(0, str(SIM_DIR / "src"))

    run_dir = Path(args.run_dir).resolve()
    started_at = now_shanghai()
    wall_start = time.perf_counter()
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{isoformat(now_shanghai())}] {message}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"stage F validation start; run_dir={run_dir}")
    env = Env(run_dir)
    write_json(env.inputs / "planned_cases.json", [case.to_document() for case in CASES])
    write_json(
        env.inputs / "geometry.json",
        {
            "local": GEOMETRY.to_document(),
            "capacity_bytes": CAPACITY,
            "object_bytes": TOKEN_OBJECT,
            "model": env.model_doc,
        },
    )

    checklist = Checklist(CASES)
    for case in CASES:
        log(f"case {case.case_id} start: {case.title}")
        try:
            assertions, observed = CASE_FUNCS[case.case_id](env)
        except Exception:  # noqa: BLE001
            text = traceback.format_exc()
            log(f"case {case.case_id} raised:\n{text}")
            checklist.record(
                case.case_id,
                CaseStatus.FAILED,
                reason=f"unexpected exception: {text.splitlines()[-1]}",
                observed={"traceback": text},
            )
            continue
        passed = bool(assertions) and all(item.passed for item in assertions)
        checklist.record(
            case.case_id,
            CaseStatus.PASSED if passed else CaseStatus.FAILED,
            assertions=assertions,
            observed=observed,
        )
        failed = [item.name for item in assertions if not item.passed]
        log(f"case {case.case_id} {'passed' if passed else 'failed'}; assertions={len(assertions)}; failed={failed}")

    checklist.write_case_documents(env.results / "case_results.json")
    write_json(env.results / "diagnostics.json", env.diagnostics)
    case_summary = checklist.summary()
    wall_clock = time.perf_counter() - wall_start

    def passed(case_id: str) -> bool:
        return any(result.case_id == case_id and result.status is CaseStatus.PASSED for result in checklist.results)

    invariants = [
        {
            "name": "capacity_bound",
            "ok": passed("F02") and passed("F03") and passed("F04"),
            "note": "occupied + reserved + new <= capacity, enforced atomically",
        },
        {
            "name": "single_physical_accounting",
            "ok": passed("F05") and passed("F18"),
            "note": "a shared prefix is one allocation; the ledger counts it once",
        },
        {
            "name": "transaction_atomic",
            "ok": passed("F08"),
            "note": "a failing transaction rolls back every object it already reserved",
        },
        {
            "name": "in_flight_read_protection",
            "ok": passed("F09") and passed("F10"),
            "note": "release is refused while a read is in flight, even after prefill finished",
        },
        {
            "name": "state_machine",
            "ok": passed("F17") and passed("F06") and passed("F07"),
            "note": "reserved -> committed -> released or reserved -> rolled_back, nothing else",
        },
        {
            "name": "shard_arithmetic",
            "ok": passed("F01") and passed("F11") and passed("F12"),
            "note": "bytes per token per layer per shard match the model and stage A formula",
        },
        {
            "name": "request_lifecycle_counts",
            "applicable": False,
            "ok": False,
            "note": "no request state machine until stage G",
        },
        {
            "name": "flow_level_kv_transfer",
            "applicable": False,
            "ok": False,
            "note": "KV transfer flows are submitted in stage G/H; stage F only tracks objects and bytes",
        },
    ]

    source_paths = [
        "simulation/src/inference_sim/kv/__init__.py",
        "simulation/src/inference_sim/kv/catalog.py",
        "simulation/src/inference_sim/kv/budget.py",
        "simulation/src/inference_sim/resources/__init__.py",
        "simulation/src/inference_sim/resources/ledger.py",
        "simulation/src/inference_sim/contracts.py",
    ]
    manifest = build_source_manifest(
        repo=REPO_DIR,
        source_paths=source_paths,
        build_options={"stage": "F", "abi_version": 1},
        notes=[
            "stage F adds kv/ and resources/; no native code changed",
            "capacity comes from the stage C memory domains",
        ],
    )
    write_json(run_dir / "source_manifest.json", manifest)

    command = CommandRecord(
        argv=[sys.executable, str(Path(__file__).resolve()), "--run-dir", str(run_dir)],
        started_at=started_at,
        finished_at=now_shanghai(),
        exit_code=0 if case_summary["status"] == "passed" else 1,
        stdout_log="logs/stdout.log",
        note="self-reported exit code; the independent verifier re-reads results/ from disk",
    )

    meta = build_meta(
        run_id=f"stage-f-{run_dir.name}",
        stage="F",
        purpose="Stage F acceptance: KV objects, shard geometry, capacity ledger and atomic transactions",
        started_at=started_at,
        finished_at=now_shanghai(),
        workdir=str(SIM_DIR),
        environment=collect_environment(),
        commands=[command],
        source_identity={
            "git_head": manifest["git_head"],
            "dirty": bool(manifest["git_status_porcelain"]),
            "source_manifest": "source_manifest.json",
        },
        inputs={
            "simulation/configs/models/llama-3.1-8b.yaml": hash_file(SIM_DIR / "configs/models/llama-3.1-8b.yaml")
        },
        seed=None,
        wall_clock_s=wall_clock,
        extra={"test_directory": str(run_dir), "geometry": GEOMETRY.to_document(), "capacity_bytes": CAPACITY},
    )
    write_json(run_dir / "meta.json", meta)

    summary = build_summary(
        status=case_summary["status"],
        stage="F",
        purpose="Stage F acceptance: KV objects, shard geometry, capacity ledger and atomic transactions",
        checklist=case_summary,
        run={
            "simulated_time_ns": 0,
            "simulated_time_note": "stage F is a book-keeping layer; it has no clock of its own",
            "wall_clock_s": round(wall_clock, 3),
            "path": str(run_dir),
        },
        invariants=invariants,
        real_counts={
            "cases_planned": case_summary["planned"],
            "cases_executed": case_summary["executed"],
            "assertions": sum(len(item.assertions) for item in checklist.results),
            "ledger_snapshots": len(list((env.results / "ledgers").glob("*.json"))),
            "requests": "not applicable (stage G)",
            "kv_transfer_flows": "not applicable (stage G/H)",
        },
        conclusion=(
            "KV objects are sized from the model and shard layout, every byte is accounted for once by "
            "the capacity ledger, and reserve/commit/rollback/release are atomic with an auditable trail."
        ),
        limitations=[
            "No KV transfer flow is submitted here; only objects, bytes and references exist.",
            "Shared prefixes are modelled as one object with holder counts; prefix matching itself is not implemented.",
            "The ledger is in-memory only; there is no persistence or recovery.",
            "No request lifecycle, so cancellation is exercised at object level rather than request level.",
        ],
        artifacts={
            "meta": "meta.json",
            "source_manifest": "source_manifest.json",
            "planned_cases": "inputs/planned_cases.json",
            "geometry": "inputs/geometry.json",
            "case_results": "results/case_results.json",
            "diagnostics": "results/diagnostics.json",
            "ledgers": "results/ledgers/",
            "log": "logs/run.log",
        },
    )
    write_json(run_dir / "summary.json", summary)
    (run_dir / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"stage F validation finished: status={summary['status']} passed={case_summary['passed']} failed={case_summary['failed']}")
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
