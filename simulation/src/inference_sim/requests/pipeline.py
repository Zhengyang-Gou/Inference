"""Fixed P/D binding: one request end to end.

Timeline of a request::

    arrival -> binding commit -> prefill batches on P
        layer l ready  ->  KV shard transfer l (as-ready, one flow per shard)
        last layer     ->  first token
        P finished + every transfer received + handoff + D resources
                       ->  decode steps on D, one token each -> finish

The decode side never starts on a hope: it waits for all four conditions and,
if one is missing, stays in ``handoff_wait`` so the run ends as incomplete rather
than as a fabricated success.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..bridge.clock import UnifiedClock
from ..cluster import ClusterLayout
from ..communication.collectives import CommunicationManager, Operation
from ..config import InstanceConfig, ModelConfig
from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventClass,
    EventKind,
    Identity,
    SimulationError,
    batch_id,
    instance_id,
    kv_block_id,
    rank_id,
    request_id,
)
from ..execution.experts import attention_rank
from ..execution import BatchSpec, LinearComputeProfile, StageExecutor
from ..kv import KvCatalog, KvGeometry, KvObject, KvTransaction
from ..metrics.eventlog import EventLog
from ..network import KvBlock, KvStartGate
from ..resources import MemoryLedger
from .state import RequestRecord, RequestState, TERMINAL

__all__ = ["RequestSpec", "InstanceRuntime", "FixedBindingPipeline", "PipelineReport"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class RequestSpec:
    id: str
    arrival_ns: int
    prompt_tokens: int
    max_output_tokens: int
    prefill_instance: str
    decode_instance: str
    deadline_ns: int | None = None
    prefix: str | None = None


@dataclass
class InstanceRuntime:
    instance: InstanceConfig
    executor: StageExecutor
    catalog: KvCatalog
    ledger: MemoryLedger
    layers: tuple[int, ...]

    def rank_for_shard(self, shard: int, request: str | None = None) -> Identity:
        owner = attention_rank(request, self.instance.parallel.attention_ranks) if request is not None else 0
        return rank_id(instance_id(self.instance.id), self.instance.parallel.tp * owner + shard)

    def gpu_of_shard(self, shard: int, request: str | None = None) -> Identity:
        return self.executor.layout.ranks[self.rank_for_shard(shard, request)].gpu


@dataclass
class PipelineReport:
    requests: list[RequestRecord]
    events: dict[str, Any]

    @property
    def complete(self) -> bool:
        return all(record.state is RequestState.FINISHED for record in self.requests)

    def to_document(self) -> dict:
        return {
            "requests": [record.to_document() for record in self.requests],
            "complete": self.complete,
            "totals": {
                "requests": len(self.requests),
                "finished": sum(1 for r in self.requests if r.state is RequestState.FINISHED),
                "cancelled": sum(1 for r in self.requests if r.state is RequestState.CANCELLED),
                "timed_out": sum(1 for r in self.requests if r.state is RequestState.TIMED_OUT),
                "tokens": sum(r.emitted for r in self.requests),
            },
        }


class FixedBindingPipeline:
    """Drives requests through one fixed prefill instance and one decode instance."""

    def __init__(
        self,
        *,
        clock: UnifiedClock,
        layout: ClusterLayout,
        model: ModelConfig,
        geometry: KvGeometry,
        prefill: InstanceRuntime,
        decode: InstanceRuntime,
        log: EventLog | None = None,
        gate: KvStartGate | None = None,
        runtimes: Mapping[str, InstanceRuntime] | None = None,
        kv_after_prefill: bool = False,
    ) -> None:
        if kv_after_prefill and gate is not None:
            raise ValueError("whole-prefill KV transfer requires ready mode")
        self.clock = clock
        self.layout = layout
        self.model = model
        self.geometry = geometry
        self.prefill = prefill
        self.decode = decode
        self.log = log
        self.gate = gate
        self.kv_after_prefill = kv_after_prefill
        self.runtimes = dict(runtimes) if runtimes is not None else {
            prefill.instance.id: prefill, decode.instance.id: decode,
        }
        self.admissions: list[tuple[int, int, tuple[RequestSpec, ...]]] = []

        self.records: dict[str, RequestRecord] = {}
        self._prefill_batch: dict[str, str] = {}      # batch id -> request id
        self._decode_batch: dict[str, str] = {}       # batch id -> request id
        self._pending_layers: dict[str, int] = {}     # request id -> transfers outstanding
        self._kv_by_layer: dict[tuple[str, int, int], KvObject] = {}
        self._decode_objects: dict[tuple[str, int, int], KvObject] = {}
        # value: (request, transferred layers, shard, gate block id or None)
        self._transfer_ops: dict[str, tuple[str, tuple[int, ...], int, str | None]] = {}
        self._block_of: dict[str, tuple[str, int, int]] = {}
        self._prefill_tx: dict[str, KvTransaction] = {}
        self._decode_tx: dict[str, KvTransaction] = {}
        self._prefill_done: set[str] = set()
        self._decode_started: set[str] = set()
        self._finish_events: list[dict] = []
        self._violations: list[str] = []

        if gate is not None:
            gate.set_start_handler(self._on_gate_start)
        for runtime in self.runtimes.values():
            hook = self._on_prefill_layer if runtime.instance.role == "prefill" else self._on_decode_layer
            runtime.executor.add_layer_hook(hook)
        prefill.executor.manager.add_completion_listener(self._on_operation_done)

    # ------------------------------------------------------------------ #
    # Submission
    # ------------------------------------------------------------------ #

    def submit(self, spec: RequestSpec) -> RequestRecord:
        if spec.id in self.records:
            raise SimulationError(
                [_diag(ErrorCode.REQ_DUPLICATE, "request.id", "duplicate request id", spec.id)]
            )
        self._validate_spec(spec)
        record = self._record(spec)
        self.records[spec.id] = record
        self.clock.schedule_at(
            spec.arrival_ns,
            EventKind.REQUEST_ARRIVAL,
            request=record.identity,
            payload={"prompt_tokens": spec.prompt_tokens, "max_output_tokens": spec.max_output_tokens},
            callback=lambda: self._bind(record, spec),
        )
        self._schedule_deadline(record, spec)
        return record

    def _validate_spec(self, spec: RequestSpec) -> None:
        for role, name in (("prefill", spec.prefill_instance), ("decode", spec.decode_instance)):
            runtime = self.runtimes.get(name)
            if runtime is None or runtime.instance.role != role:
                raise SimulationError([
                    _diag(ErrorCode.REQ_UNKNOWN_BINDING, f"request.{role}_instance",
                          f"binding names a {role} instance the pipeline does not own", name)
                ])
            if runtime.instance.parallel.tp != self.geometry.shards:
                raise SimulationError([
                    _diag(ErrorCode.REQ_INCOMPATIBLE_LAYOUT, "request.shards",
                          "KV shards must match tensor parallelism", name)
                ])

    @staticmethod
    def _record(spec: RequestSpec) -> RequestRecord:
        return RequestRecord(
            id=spec.id, arrival_ns=spec.arrival_ns, prompt_tokens=spec.prompt_tokens,
            max_output_tokens=spec.max_output_tokens, prefill_instance=spec.prefill_instance,
            decode_instance=spec.decode_instance,
        )

    def _schedule_deadline(self, record: RequestRecord, spec: RequestSpec) -> None:
        if spec.deadline_ns is not None:
            # A plain timer: the TIMEOUT event itself is emitted by _expire, so
            # one deadline produces exactly one recorded timeout.
            self.clock.schedule_at(
                spec.deadline_ns,
                payload={"deadline_ns": spec.deadline_ns},
                callback=lambda: self._expire(record, spec.deadline_ns),
            )

    # ------------------------------------------------------------------ #
    # Prefill
    # ------------------------------------------------------------------ #

    def _bind(self, record: RequestRecord, spec: RequestSpec) -> None:
        if record.terminal:
            return
        now = self.clock.now_ns()
        record.move(RequestState.PENDING_BINDING, now)
        self.clock.schedule_at(
            now,
            EventKind.BINDING_COMMIT,
            request=record.identity,
            payload={
                "mode": "fixed",
                "prefill": record.prefill_instance,
                "decode": record.decode_instance,
            },
            callback=lambda: self._start_prefill(record, spec),
        )


    def reserve_bindings(
        self, specs: Sequence[RequestSpec], *, version: int, dispatch_ns: int,
    ) -> bool:
        """Reserve the whole window or leave all requests unbound."""
        ledger = self.prefill.ledger
        if ledger.version != version:
            return False
        now = self.clock.now_ns()
        if dispatch_ns < now:
            raise ValueError("dispatch precedes admission")
        records = {}
        for spec in specs:
            self._validate_spec(spec)
            if spec.id in self.records or spec.id in records:
                raise ValueError(f"duplicate admitted request {spec.id}")
            if spec.arrival_ns > now or (spec.deadline_ns is not None and spec.deadline_ns <= dispatch_ns):
                raise ValueError(f"invalid admission times for {spec.id}")
            records[spec.id] = self._record(spec)
        try:
            self._reserve_group(specs, shared=True, tag=f"/admit-{version}")
        except SimulationError as exc:
            if all(item.code == ErrorCode.RES_EXCEEDED for item in exc.diagnostics):
                return False
            raise
        self.admissions.append((now, dispatch_ns, tuple(specs)))
        for spec in specs:
            record = records[spec.id]
            self.records[spec.id] = record
            record.move(RequestState.PENDING_BINDING, now)
            self.clock.schedule_at(
                now, EventKind.BINDING_COMMIT, request=record.identity,
                payload={"mode": "window", "prefill": spec.prefill_instance,
                         "decode": spec.decode_instance, "dispatch_ns": dispatch_ns},
            )
            self.clock.schedule_at(
                dispatch_ns, event_class=EventClass.DECIDE,
                callback=lambda record=record, spec=spec: self._start_prefill(record, spec),
            )
            self._schedule_deadline(record, spec)
        return True

    def _reserve_group(self, specs: Sequence[RequestSpec], *, shared: bool, tag: str) -> None:
        """Prepare catalog objects before publishing any request bindings."""
        transactions = []
        prefill_txs, decode_txs, sources, destinations = {}, {}, {}, {}
        shared_sources = {}
        try:
            for spec in specs:
                prefill = self.runtimes[spec.prefill_instance]
                decode = self.runtimes[spec.decode_instance]
                owner = f"prefill:{spec.prefill_instance}:{spec.id}"
                key = (spec.prefill_instance, spec.prefix, spec.prompt_tokens, prefill.rank_for_shard(0, spec.id))
                group = shared_sources.get(key) if shared and spec.prefix else None
                if group is None:
                    tx = KvTransaction(prefill.catalog, owner=owner)
                    transactions.append(tx)
                    for layer in prefill.layers:
                        for shard in range(self.geometry.shards):
                            tx.open(instance=spec.prefill_instance, layer=layer, shard=shard,
                                    domain=self._domain(prefill, shard, spec.id), tokens=spec.prompt_tokens,
                                    tag=spec.id + tag, kind="prefix" if shared and spec.prefix else "request")
                    if shared and spec.prefix:
                        shared_sources[key] = tx
                else:
                    tx = group
                    for obj in tx.objects:
                        prefill.catalog.add_holder(obj.id, owner)
                prefill_txs[spec.id] = tx
                for obj in tx.objects:
                    sources[spec.id, obj.layer, obj.shard] = obj

                if spec.max_output_tokens > 1:
                    tx = KvTransaction(decode.catalog, owner=f"decode:{spec.decode_instance}:{spec.id}")
                    transactions.append(tx)
                    decode_txs[spec.id] = tx
                    capacity_tokens = spec.prompt_tokens + spec.max_output_tokens - 1
                    for layer in decode.layers:
                        for shard in range(self.geometry.shards):
                            obj = tx.open(instance=spec.decode_instance, layer=layer, shard=shard,
                                          domain=self._domain(decode, shard, spec.id), tokens=capacity_tokens,
                                          tag=spec.id + tag)
                            if shared:
                                destinations[spec.id, layer, shard] = obj
        except Exception:
            for tx in reversed(transactions):
                if tx.state == "open":
                    tx.rollback()
                for obj in tx.objects:
                    if obj.state == "aborted":
                        obj.holders.clear()
            raise
        self._prefill_tx.update(prefill_txs)
        self._decode_tx.update(decode_txs)
        self._kv_by_layer.update(sources)
        self._decode_objects.update(destinations)

    def _start_prefill(self, record: RequestRecord, spec: RequestSpec) -> None:
        if record.terminal:
            return
        now = self.clock.now_ns()
        record.move(RequestState.PREFILL_RUNNING, now)
        prefill = self.runtimes[record.prefill_instance]
        if record.id not in self._prefill_tx:
            self._reserve_group((spec,), shared=False, tag="")
        batch = BatchSpec(id=f"{record.id}/p", stage=0, tokens=record.prompt_tokens, phase="prefill",
                          attention_rank=attention_rank(record.id, prefill.instance.parallel.attention_ranks))
        self._prefill_batch[batch.id] = record.id
        self._pending_layers[record.id] = len(prefill.layers) * self.geometry.shards
        prefill.executor.submit_batch(batch)
        prefill.executor.begin()

    def _start_transfer(self, record_id: str, layers: tuple[int, ...], shard: int, block_id: str | None) -> None:
        record = self.records[record_id]
        prefill = self.runtimes[record.prefill_instance]
        decode = self.runtimes[record.decode_instance]
        objects = [self._kv_by_layer[record_id, layer, shard] for layer in layers]
        nbytes = sum(obj.bytes for obj in objects)
        payload = {"shard": shard, "bytes": nbytes, "source": record_id,
                   "target": decode.instance.id, "gated": block_id is not None}
        if len(layers) == 1:
            transfer_id = objects[0].id
            payload["layer"] = layers[0]
        else:
            transfer_id = f"kv:{prefill.instance.id}/all/s{shard}/{record_id}"
            payload["layers"] = list(layers)
        self.clock.schedule_at(
            self.clock.now_ns(),
            EventKind.KV_TRANSFER_START,
            request=record.identity,
            kv_block=kv_block_id(transfer_id),
            payload=payload,
        )
        operation = prefill.executor.manager.submit_point_to_point(
            src_rank=prefill.rank_for_shard(shard, record_id),
            dst_rank=decode.rank_for_shard(shard, record_id),
            bytes_=nbytes,
            kv=True,
        )
        self._transfer_ops[operation.id] = (record_id, layers, shard, block_id)

    def kv_remaining_bytes(self, record: RequestRecord) -> int:
        """Unreceived prompt KV, including layers still being produced."""
        return self._pending_layers[record.id] * self.geometry.bytes_per_token_layer_shard * record.prompt_tokens

    def _on_gate_start(self, block: KvBlock) -> None:
        record_id, layer, shard = self._block_of[block.id]
        self._start_transfer(record_id, (layer,), shard, block.id)

    def _on_prefill_layer(self, batch_id: str, layer: int, ready_ns: int) -> None:
        record_id = self._prefill_batch.get(batch_id)
        if record_id is None:
            return
        record = self.records[record_id]
        if record.terminal:
            # Cancelled or timed out: keep computing (in-flight work is not
            # truncated) but do not start new transfers or commit new layers.
            return
        prefill = self.runtimes[record.prefill_instance]
        self._prefill_tx[record_id].commit_layer(layer)
        last_layer = layer == prefill.layers[-1]
        if record.max_output_tokens > 1:
            if self.kv_after_prefill:
                if last_layer:
                    for shard in range(self.geometry.shards):
                        for ready_layer in prefill.layers:
                            prefill.catalog.begin_read(self._kv_by_layer[record_id, ready_layer, shard].id)
                        self._start_transfer(record_id, prefill.layers, shard, None)
            else:
                self._release_layer_for_transfer(record, layer, ready_ns)
        if last_layer:
            self._prefill_done.add(record_id)
            self._emit_first_token(record_id, ready_ns)

    def _release_layer_for_transfer(self, record: RequestRecord, layer: int, ready_ns: int) -> None:
        record_id = record.id
        prefill = self.runtimes[record.prefill_instance]
        decode = self.runtimes[record.decode_instance]
        for shard in range(self.geometry.shards):
            obj = self._kv_by_layer[(record_id, layer, shard)]
            prefill.catalog.begin_read(obj.id)
            if self.gate is not None:
                block_id = f"{record_id}/l{layer}/s{shard}"
                self._block_of[block_id] = (record_id, layer, shard)
                self.gate.submit(
                    KvBlock(
                        id=block_id,
                        request=record_id,
                        layer=layer,
                        shard=shard,
                        nbytes=obj.bytes,
                        hops=self.layout.fabric.hops(prefill.gpu_of_shard(shard, record_id).value,
                                                     decode.gpu_of_shard(shard, record_id).value),
                        arrival_ns=ready_ns,
                    )
                )
                continue
            self._start_transfer(record_id, (layer,), shard, None)

    def _emit_first_token(self, record_id: str, now_ns: int) -> None:
        record = self.records[record_id]
        if record.state is RequestState.PREFILL_RUNNING:
            record.prefill_done_ns = now_ns
            record.emit_token(now_ns)
            self.clock.schedule_at(
                now_ns,
                EventKind.TOKEN_EMIT,
                request=record.identity,
                payload={"token": 0, "source": "prefill"},
            )
            if record.max_output_tokens == 1:
                self._finish(record_id, now_ns)
                return
            record.move(RequestState.HANDOFF_WAIT, now_ns)
        self._maybe_start_decode(record_id, now_ns)

    # ------------------------------------------------------------------ #
    # KV arrival
    # ------------------------------------------------------------------ #

    def _on_operation_done(self, operation: Operation) -> None:
        transfer = self._transfer_ops.pop(operation.id, None)
        if transfer is None:
            if self.gate is not None and operation.op in ("ep_dispatch", "ep_combine"):
                self.gate.poll(self.clock.now_ns())
            return
        record_id, layers, shard, block_id = transfer
        now = self.clock.now_ns()
        record = self.records[record_id]
        if not record.terminal:
            self._pending_layers[record_id] -= len(layers)
        if block_id is not None and self.gate is not None:
            self.gate.complete(block_id, now)
        catalog = self.runtimes[record.prefill_instance].catalog
        for layer in layers:
            source = self._kv_by_layer[(record_id, layer, shard)]
            catalog.end_read(source.id)
            self._release_source(record, source, "layer transferred")
            if record.terminal:
                continue

            destination = self._decode_object(record_id, layer, shard)
            self._decode_tx[record_id].commit_layer(layer, received=True)
            self.clock.schedule_at(
                now,
                EventKind.KV_TRANSFER_COMPLETE,
                request=self.records[record_id].identity,
                kv_block=kv_block_id(destination.id),
                payload={"layer": layer, "shard": shard, "bytes": destination.bytes},
            )
        if record.terminal:
            return
        if self._pending_layers[record_id] == 0:
            self._maybe_start_decode(record_id, now)

    def _decode_object(self, record_id: str, layer: int, shard: int) -> KvObject:
        key = (record_id, layer, shard)
        if key not in self._decode_objects:
            decode = self.runtimes[self.records[record_id].decode_instance]
            object_id = f"kv:{decode.instance.id}/l{layer}/s{shard}/{record_id}"
            self._decode_objects[key] = decode.catalog.object(object_id)
        return self._decode_objects[key]

    # ------------------------------------------------------------------ #
    # Decode
    # ------------------------------------------------------------------ #

    def _maybe_start_decode(self, record_id: str, now_ns: int) -> None:
        record = self.records[record_id]
        if record.state is not RequestState.HANDOFF_WAIT:
            return
        if record_id not in self._prefill_done:
            return
        if self._pending_layers.get(record_id, 1) != 0:
            return
        if record_id in self._decode_started:
            return
        # Handoff information is the binding plus the received KV set; resources
        # are committed because every received object converted its reservation.
        self._decode_started.add(record_id)
        record.decode_start_ns = now_ns
        record.move(RequestState.DECODE_READY, now_ns)
        self.clock.schedule_at(
            now_ns,
            EventKind.DECODE_READY,
            request=record.identity,
            payload={
                "received_layers": len(self.runtimes[record.decode_instance].layers),
                "prefill_done": True,
                "kv_received": True,
            },
            callback=lambda: self._start_decode_step(record_id, now_ns),
        )

    def _start_decode_step(self, record_id: str, now_ns: int) -> None:
        record = self.records[record_id]
        if record.terminal:
            return
        decode = self.runtimes[record.decode_instance]
        if record.state is RequestState.DECODE_READY:
            record.move(RequestState.DECODING, now_ns)
        batch = BatchSpec(
            id=f"{record_id}/d{record.emitted}", stage=0, tokens=1, phase="decode",
            context_tokens=record.prompt_tokens + record.emitted,
            attention_rank=attention_rank(record_id, decode.instance.parallel.attention_ranks),
        )
        self._decode_batch[batch.id] = record_id
        decode.executor.submit_batch(batch)
        decode.executor.begin()

    def _on_decode_layer(self, batch_id: str, layer: int, ready_ns: int) -> None:
        record_id = self._decode_batch.get(batch_id)
        if record_id is None:
            return
        record = self.records[record_id]
        if layer != self.runtimes[record.decode_instance].layers[-1]:
            return
        if record.state is not RequestState.DECODING:
            return
        record.emit_token(ready_ns)
        index = record.emitted - 1
        self.clock.schedule_at(
            ready_ns,
            EventKind.TOKEN_EMIT,
            request=record.identity,
            payload={"token": index, "source": "decode", "layer": layer},
        )
        if record.emitted >= record.max_output_tokens:
            self._finish(record_id, ready_ns)
        else:
            self._start_decode_step(record_id, ready_ns)

    # ------------------------------------------------------------------ #
    # Terminal states
    # ------------------------------------------------------------------ #

    def _finish(self, record_id: str, now_ns: int) -> None:
        record = self.records[record_id]
        if record.terminal:
            return
        record.finish(now_ns)
        self.clock.schedule_at(
            now_ns,
            EventKind.REQUEST_FINISH,
            request=record.identity,
            payload={"tokens": record.emitted, "ttft_ns": record.ttft_ns},
        )
        self._release_decode_kv(record)
        self._release_prefill_kv(record)

    def _release_source(self, record: RequestRecord, obj: KvObject, reason: str) -> None:
        catalog = self.runtimes[record.prefill_instance].catalog
        owner = f"prefill:{record.prefill_instance}:{record.id}"
        if owner in obj.holders:
            catalog.drop_holder(obj.id, owner)
        if obj.state == "ready" and obj.reference_total == 0 and obj.reads == 0:
            catalog.release(obj.id, reason=reason)

    def _release_prefill_kv(self, record: RequestRecord) -> None:
        transaction = self._prefill_tx.get(record.id)
        if transaction is None:
            return
        for obj in transaction.objects:
            if obj.state in ("ready", "reserved"):
                self._release_source(record, obj, "request finished")

    def _release_decode_kv(self, record: RequestRecord) -> None:
        transaction = self._decode_tx.get(record.id)
        if transaction is None:
            return
        catalog = transaction.catalog
        for obj in transaction.objects:
            if obj.state == "ready":
                catalog.drop_holder(obj.id, transaction.owner)
                catalog.release(obj.id, reason="request finished")

    def _cleanup_reservations(self, record: RequestRecord) -> None:
        """Release one request's references, keeping shared and active reads."""
        if self.gate is not None:
            pending = {block.id for block in self.gate.pending}
            for block_id, (owner, layer, shard) in self._block_of.items():
                if owner == record.id and block_id in pending:
                    self.gate.cancel(block_id)
                    obj = self._kv_by_layer[owner, layer, shard]
                    self.runtimes[record.prefill_instance].catalog.end_read(obj.id)
        self._release_prefill_kv(record)
        self._release_decode_kv(record)
        prefill = self._prefill_tx.get(record.id)
        if prefill is not None and prefill.state == "open":
            if all(not obj.holders for obj in prefill.objects):
                prefill.rollback()
        decode = self._decode_tx.get(record.id)
        if decode is not None and decode.state == "open":
            decode.rollback()

    def _expire(self, record: RequestRecord, deadline_ns: int) -> None:
        if record.terminal:
            return
        now = self.clock.now_ns()
        record.timeout(now, f"deadline {deadline_ns} reached")
        self._cleanup_reservations(record)
        self.clock.schedule_at(
            now,
            EventKind.TIMEOUT,
            request=record.identity,
            payload={"deadline_ns": deadline_ns, "state": record.state.value},
        )

    def cancel(self, record_id: str, *, reason: str = "client cancel") -> bool:
        record = self.records.get(record_id)
        if record is None:
            raise SimulationError(
                [_diag(ErrorCode.REQ_UNKNOWN_BINDING, "request.id", "unknown request", record_id)]
            )
        if record.terminal:
            return False
        if record.state not in (RequestState.ARRIVED, RequestState.PENDING_BINDING):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.REQ_INVALID_TRANSITION,
                        f"request.{record_id}",
                        "cancel is only supported before prefill starts",
                        record.state.value,
                    )
                ]
            )
        now = self.clock.now_ns()
        record.cancel(now, reason)
        self._cleanup_reservations(record)
        self.clock.schedule_at(
            now,
            EventKind.REQUEST_CANCEL,
            request=record.identity,
            payload={"reason": reason, "state": record.state.value},
        )
        return True

    # ------------------------------------------------------------------ #
    # Driving and reporting
    # ------------------------------------------------------------------ #

    def run(self) -> PipelineReport:
        self.clock.drain()
        return self.report()

    def report(self) -> PipelineReport:
        return PipelineReport(
            requests=[self.records[key] for key in sorted(self.records)],
            events={"violations": list(self._violations)},
        )

    def _domain(self, runtime: InstanceRuntime, shard: int, request: str) -> str:
        return self.layout.ranks[runtime.rank_for_shard(shard, request)].memory_domain
