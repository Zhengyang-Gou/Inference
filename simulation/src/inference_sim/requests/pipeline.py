"""Fixed P/D binding: one request end to end.

Timeline of a request::

    arrival -> binding commit -> prefill batches on P
        layer l K/V written  ->  KV chunks eligible for transfer
        last layer     ->  first token
        P finished + every transfer received + handoff + D resources
                       ->  decode steps on D, one token per request -> finish

The decode side never starts on a hope: it waits for all four conditions and,
if one is missing, stays in ``handoff_wait`` so the run ends as incomplete rather
than as a fabricated success.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Mapping

from ..bridge.clock import UnifiedClock
from ..cluster import ClusterLayout
from ..communication.collectives import Operation
from ..config import EpBatchingConfig, ModelConfig
from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventClass,
    EventKind,
    SimulationError,
    batch_id,
    kv_block_id,
)
from ..execution.profile import MeasuredComputeProfile
from ..execution import BatchSpec
from ..kv import KvGeometry, KvObject, KvTransaction
from ..kv.transfer import KvTransfer, split_cached_layer_transfer, split_layer_transfer
from ..metrics.eventlog import EventLog
from .batching import EpBatchQueue
from .runtime import InstanceRuntime
from .state import RequestRecord, RequestState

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
    prefill_rank: int | None = None
    decode_rank: int | None = None
    prefix_hashes: tuple[int, ...] = ()


@dataclass
class PipelineReport:
    requests: list[RequestRecord]
    events: dict[str, Any]
    prefix_cache_enabled: bool = False

    @property
    def complete(self) -> bool:
        return all(record.state is RequestState.FINISHED for record in self.requests)

    def to_document(self) -> dict:
        return {
            "requests": [
                record.to_document(include_prefix_cache=self.prefix_cache_enabled) for record in self.requests
            ],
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
        runtimes: Mapping[str, InstanceRuntime] | None = None,
        kv_after_prefill: bool = False,
        kv_block_bytes: int | None = None,
        ep_batching: EpBatchingConfig | None = None,
        fixed_binding_label: str = "fixed",
        decode_reserve_mode: str = "oracle_full",
        prefix_cache_mode: str | None = None,
        oracle_output_length: bool = False,
    ) -> None:
        self.clock = clock
        self.layout = layout
        self.model = model
        self.geometry = geometry
        self.prefill = prefill
        self.decode = decode
        self.log = log
        self.kv_after_prefill = kv_after_prefill
        self.fixed_binding_label = fixed_binding_label
        if decode_reserve_mode not in ("oracle_full", "dynamic_paged"):
            raise ValueError(f"Unknown Decode reservation mode: {decode_reserve_mode}")
        self.decode_reserve_mode = decode_reserve_mode
        self._known_output_length = decode_reserve_mode == "oracle_full" or oracle_output_length
        self.decode_page_tokens = 16
        self._decode_growth_res: dict[str, list[str]] = {}
        self.oom_events: list[dict] = []
        if kv_block_bytes is not None and (
            not isinstance(kv_block_bytes, int) or isinstance(kv_block_bytes, bool) or kv_block_bytes <= 0
        ):
            raise ValueError("KV block size must be a positive integer number of bytes")
        self.kv_block_bytes = kv_block_bytes
        self.runtimes = dict(runtimes) if runtimes is not None else {
            prefill.instance.id: prefill, decode.instance.id: decode,
        }
        if prefix_cache_mode is None:
            prefix_cache_mode = "off"
            if any(runtime.prefix_cache for runtime in self.runtimes.values()):
                prefix_cache_mode = "p_only"
                if any(runtime.prefix_cache for runtime in self.runtimes.values() if runtime.instance.role == "decode"):
                    prefix_cache_mode = "pd"
        if prefix_cache_mode != "off" and kv_after_prefill:
            raise ValueError("prefix caching requires layer-ready KV transfers")
        self.prefix_cache_mode = prefix_cache_mode
        if ep_batching is not None and any(
            not runtime.instance.parallel.shared_attention_ep for runtime in self.runtimes.values()
        ):
            raise ValueError("EP batch limits require shared Attention/EP")
        self.ep_batching = ep_batching if ep_batching is not None else EpBatchingConfig()
        self._ep_queues = {
            name: EpBatchQueue() for name, runtime in self.runtimes.items()
            if runtime.instance.parallel.shared_attention_ep
        }

        self.records: dict[str, RequestRecord] = {}
        self._prefill_batch: dict[str, tuple[RequestRecord, BatchSpec]] = {}
        self._decode_batch: dict[str, str] = {}       # batch id -> request id
        self._decode_continuations: dict[str, list[str]] = defaultdict(list)
        self._pending_kv_bytes: dict[str, int] = {}
        self._shard_remaining: dict[tuple[str, int, int], int] = {}
        self._kv_by_layer: dict[tuple[str, int, int], KvObject] = {}
        self._decode_objects: dict[tuple[str, int, int], KvObject] = {}
        self._transfer_ops: dict[str, KvTransfer] = {}
        self._prefill_tx: dict[str, KvTransaction] = {}
        self._decode_tx: dict[str, KvTransaction] = {}
        self._prefix_hashes: dict[str, tuple[int, ...]] = {}
        self._p_pin_refs: dict[str, int] = {}
        self._p_executing_pins: set[str] = set()

        for name, runtime in self.runtimes.items():
            if runtime.instance.role == "prefill":
                runtime.executor.add_layer_hook(self._on_prefill_layer)
                if runtime.instance.parallel.ep > 1:
                    runtime.executor.add_attention_hook(self._on_prefill_kv_written)
            else:
                runtime.executor.add_layer_hook(self._on_decode_layer)
            if runtime.instance.role == "decode" or name in self._ep_queues:
                runtime.executor.add_batch_hook(lambda runtime=runtime: self._complete_batch(runtime))
        prefill.executor.manager.add_completion_listener(self._on_operation_done)

    # ------------------------------------------------------------------ #
    # Submission
    # ------------------------------------------------------------------ #

    def submit(self, spec: RequestSpec) -> RequestRecord:
        return self._schedule_arrival(spec, self._bind, validate_binding=True)

    def _schedule_arrival(self, spec: RequestSpec, arrive, *, validate_binding: bool) -> RequestRecord:
        if spec.id in self.records:
            raise SimulationError(
                [_diag(ErrorCode.REQ_DUPLICATE, "request.id", "duplicate request id", spec.id)]
            )
        if validate_binding:
            self._validate_spec(spec)
        record = self._record(spec)
        self.records[spec.id] = record
        self.clock.schedule_at(
            spec.arrival_ns,
            EventKind.REQUEST_ARRIVAL,
            request=record.identity,
            payload={"prompt_tokens": spec.prompt_tokens, "max_output_tokens": spec.max_output_tokens},
            callback=lambda: arrive(record, spec),
        )
        self._schedule_deadline(record, spec)
        return record

    def _validate_spec(self, spec: RequestSpec) -> None:
        if (spec.prefill_rank is None) != (spec.decode_rank is None):
            raise SimulationError([
                _diag(ErrorCode.REQ_UNKNOWN_BINDING, "request.ranks", "both P and D ranks must be specified together")
            ])
        for role, name, rank in (
            ("prefill", spec.prefill_instance, spec.prefill_rank),
            ("decode", spec.decode_instance, spec.decode_rank),
        ):
            runtime = self.runtimes.get(name)
            if runtime is None or runtime.instance.role != role:
                raise SimulationError([
                    _diag(ErrorCode.REQ_UNKNOWN_BINDING, f"request.{role}_instance",
                          f"binding names a {role} instance the pipeline does not own", name)
                ])
            parallel = runtime.instance.parallel
            if rank is None and parallel.attention_ranks > 1:
                raise SimulationError([
                    _diag(ErrorCode.REQ_UNKNOWN_BINDING, f"request.{role}_rank",
                          "a multi-rank Attention instance requires an explicit rank")
                ])
            if rank is not None and (
                type(rank) is not int or not 0 <= rank < parallel.attention_ranks
            ):
                raise SimulationError([
                    _diag(ErrorCode.REQ_UNKNOWN_BINDING, f"request.{role}_rank",
                          "explicit rank must exist in the selected Attention instance", str(rank))
                ])
            if parallel.tp != self.geometry.shards:
                raise SimulationError([
                    _diag(ErrorCode.REQ_INCOMPATIBLE_LAYOUT, "request.shards",
                          "KV shards must match tensor parallelism", name)
                ])

        if spec.prefill_rank is not None and self._needs_decode_before_first_token(spec):
            prefill = self.runtimes[spec.prefill_instance]
            decode = self.runtimes[spec.decode_instance]
            src = prefill.gpu_of_shard(0, selected_rank=spec.prefill_rank).value
            dst = decode.gpu_of_shard(0, selected_rank=spec.decode_rank).value
            if not self.layout.fabric.hops(src, dst):
                raise SimulationError([
                    _diag(ErrorCode.REQ_INCOMPATIBLE_LAYOUT, "request.ranks",
                          "KV source and destination ranks need a directed fabric route", f"{src} -> {dst}")
                ])

    @staticmethod
    def _record(spec: RequestSpec) -> RequestRecord:
        return RequestRecord(
            id=spec.id, arrival_ns=spec.arrival_ns, prompt_tokens=spec.prompt_tokens,
            max_output_tokens=spec.max_output_tokens, prefill_instance=spec.prefill_instance,
            decode_instance=spec.decode_instance, prefill_rank=spec.prefill_rank, decode_rank=spec.decode_rank,
        )

    def _rank_placements(self, spec: RequestSpec) -> dict:
        if spec.prefill_rank is None:
            return {}
        placements = {}
        for role, name, owner in (
            ("prefill", spec.prefill_instance, spec.prefill_rank),
            ("decode", spec.decode_instance, spec.decode_rank),
        ):
            binding = self.layout.ranks[self.runtimes[name].rank_for_shard(0, selected_rank=owner)]
            placements.update({f"{role}_rank": owner, f"{role}_node": binding.node, f"{role}_gpu": binding.gpu.value})
        return placements

    def _schedule_deadline(self, record: RequestRecord, spec: RequestSpec) -> None:
        if spec.deadline_ns is not None:
            # A plain timer: the TIMEOUT event itself is emitted by _expire, so
            # one deadline produces exactly one recorded timeout.
            self.clock.schedule_at(
                spec.deadline_ns,
                payload={"deadline_ns": spec.deadline_ns},
                callback=lambda: self._expire(record, spec.deadline_ns),
                cancel_if=lambda: record.terminal,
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
                "mode": self.fixed_binding_label,
                "prefill": record.prefill_instance,
                "decode": record.decode_instance,
                **self._rank_placements(spec),
            },
            callback=lambda: self._start_prefill(record, spec),
        )

    def _bind_placement(self, record, spec, p, d) -> None:
        spec = replace(spec, prefill_instance=p.instance, prefill_rank=p.rank,
                       decode_instance=d.instance, decode_rank=d.rank)
        record.prefill_instance = p.instance
        record.prefill_rank = p.rank
        record.decode_instance = d.instance
        record.decode_rank = d.rank
        self._bind(record, spec)

    def _pin_prefix(self, runtime: InstanceRuntime, rank: int | None, spec: RequestSpec) -> int:
        cache = runtime.prefix_cache
        if cache is None or not spec.prefix_hashes:
            return 0
        domains = [self._domain(runtime, shard, rank) for shard in range(self.geometry.shards)]
        matches = [
            cache.match_prefix(domain, spec.prefix_hashes, max_tokens=spec.prompt_tokens)
            for domain in domains
        ]
        tokens = min(tokens for tokens, _ in matches)
        if runtime.instance.role == "prefill":
            tokens = min(tokens, spec.prompt_tokens - 1)
        blocks = (tokens + cache.block_tokens - 1) // cache.block_tokens
        if blocks:
            for domain, (_, keys) in zip(domains, matches, strict=True):
                cache.pin_blocks(domain, keys[:blocks], spec.id)
        return tokens

    def _unpin_prefix(self, runtime: InstanceRuntime, rank: int | None, request_id: str) -> bool:
        cache = getattr(runtime, "prefix_cache", None)
        if cache is None:
            return False
        reclaimable = False
        for shard in range(self.geometry.shards):
            domain = self._domain(runtime, shard, rank)
            before = cache.evictable_bytes_of(domain)
            cache.unpin_blocks(domain, request_id)
            reclaimable |= cache.evictable_bytes_of(domain) > before
        return reclaimable

    def _on_binding_capacity_released(self) -> None:
        """Notify online admission after private KV or reclaimable prefix capacity is freed."""

    def _drop_prefill_pin_ref(self, record: RequestRecord) -> None:
        remaining = self._p_pin_refs[record.id] - 1
        if remaining:
            self._p_pin_refs[record.id] = remaining
        else:
            del self._p_pin_refs[record.id]
            if self._unpin_prefix(self.runtimes[record.prefill_instance], record.prefill_rank, record.id):
                self._on_binding_capacity_released()

    def _drop_prefill_execution_pin(self, record: RequestRecord) -> None:
        if record.id in self._p_executing_pins:
            self._p_executing_pins.remove(record.id)
            self._drop_prefill_pin_ref(record)

    def _open_kv(self, transaction: KvTransaction, runtime: InstanceRuntime, rank: int | None,
                 tokens: int, request_id: str) -> None:
        domains = [self._domain(runtime, shard, rank) for shard in range(self.geometry.shards)]
        if (cache := runtime.prefix_cache) is not None:
            size = len(runtime.layers) * self.geometry.layer_shard_bytes(tokens)
            for domain in domains:
                cache.evict_for(domain, size)
        for layer in runtime.layers:
            for shard, domain in enumerate(domains):
                transaction.open(instance=runtime.instance.id, layer=layer, shard=shard,
                                 domain=domain, tokens=tokens, tag=request_id)

    def _needs_decode_before_first_token(self, request: RequestSpec | RequestRecord) -> bool:
        return not self._known_output_length or request.max_output_tokens > 1

    def _reserve_kv(self, spec: RequestSpec) -> None:
        """Pin reusable blocks and reserve private KV before entering Prefill."""
        record = self.records[spec.id]
        prefill = self.runtimes[spec.prefill_instance]
        decode = self.runtimes[spec.decode_instance]
        prefill_tx = KvTransaction(prefill.catalog, owner=f"prefill:{prefill.instance.id}:{spec.id}")
        decode_tx = None
        try:
            record.p_hit_tokens = self._pin_prefix(prefill, spec.prefill_rank, spec)
            needs_decode = self._needs_decode_before_first_token(spec)
            if needs_decode:
                record.d_hit_tokens = self._pin_prefix(decode, spec.decode_rank, spec)
            self._open_kv(prefill_tx, prefill, spec.prefill_rank, spec.prompt_tokens - record.p_hit_tokens, spec.id)
            if needs_decode:
                capacity_tokens = spec.prompt_tokens - record.d_hit_tokens
                if self.decode_reserve_mode == "oracle_full":
                    capacity_tokens += spec.max_output_tokens - 1
                if capacity_tokens:
                    decode_tx = KvTransaction(decode.catalog, owner=f"decode:{decode.instance.id}:{spec.id}")
                    self._open_kv(decode_tx, decode, spec.decode_rank, capacity_tokens, spec.id)
        except Exception:
            for transaction in (decode_tx, prefill_tx):
                if transaction is None:
                    continue
                if transaction.state == "open":
                    transaction.rollback()
                for obj in transaction.objects:
                    if obj.state == "aborted":
                        obj.holders.clear()
            # This failed admission only restores its own temporary reservations and pins.
            self._unpin_prefix(prefill, spec.prefill_rank, spec.id)
            self._unpin_prefix(decode, spec.decode_rank, spec.id)
            record.p_hit_tokens = 0
            record.d_hit_tokens = 0
            raise

        if record.p_hit_tokens:
            self._p_pin_refs[spec.id] = 1
            self._p_executing_pins.add(spec.id)
        if spec.prefix_hashes and (prefill.prefix_cache is not None or decode.prefix_cache is not None):
            self._prefix_hashes[spec.id] = spec.prefix_hashes
        self._pending_kv_bytes[spec.id] = (spec.prompt_tokens - record.d_hit_tokens) * self.geometry.token_bytes()
        self._prefill_tx[spec.id] = prefill_tx
        for obj in prefill_tx.objects:
            self._kv_by_layer[spec.id, obj.layer, obj.shard] = obj
        if decode_tx is not None:
            self._decode_tx[spec.id] = decode_tx
            for obj in decode_tx.objects:
                self._decode_objects[spec.id, obj.layer, obj.shard] = obj

    def _start_prefill(self, record: RequestRecord, spec: RequestSpec) -> None:
        if record.terminal:
            return
        prefill = self.runtimes[record.prefill_instance]
        try:
            self._reserve_kv(spec)
        except SimulationError as error:
            if not self._reports_reservation_failure() or not all(
                diagnostic.code == ErrorCode.RES_EXCEEDED for diagnostic in error.diagnostics
            ):
                raise
            self._abort_oom(record, self.clock.now_ns(), error)
            return
        if record.p_hit_tokens > record.d_hit_tokens and self._needs_decode_before_first_token(record):
            stride = self.geometry.bytes_per_token_layer_shard
            for layer in prefill.layers:
                for shard in range(self.geometry.shards):
                    self._init_shard_remaining(record, layer, shard)
                    for transfer in split_cached_layer_transfer(
                        record.id, layer, shard, start_byte=record.d_hit_tokens * stride,
                        end_byte=record.p_hit_tokens * stride, block_bytes=self.kv_block_bytes,
                    ):
                        # A gated transfer owns the pin even before it reaches the network.
                        self._p_pin_refs[record.id] += 1
                        self._submit_layer_transfer(record, transfer)
        self._enqueue_prefill(prefill, record, offset=record.p_hit_tokens)

    def _reports_reservation_failure(self) -> bool:
        return self.decode_reserve_mode == "dynamic_paged"

    def _enqueue_prefill(
        self, runtime: InstanceRuntime, record: RequestRecord, *, offset: int, continuation: bool = False,
    ) -> None:
        key = f"{record.id}/p"
        batch = BatchSpec(
            id=f"{key}{offset}" if offset else key, stage=0, tokens=record.prompt_tokens - offset,
            phase="prefill", attention_rank=record.prefill_rank or 0,
            context_tokens=record.prompt_tokens if offset and not continuation else None,
            prefill_routing_key=key,
        )
        self._enqueue_batch(runtime, record, batch, continuation=continuation)

    def _enqueue_batch(
        self,
        runtime: InstanceRuntime,
        record: RequestRecord,
        batch: BatchSpec,
        *,
        continuation: bool = False,
    ) -> None:
        queue = self._ep_queues.get(runtime.instance.id)
        if queue is None:
            self._register_batch_member(runtime, record, batch)
            runtime.executor.submit_batch(batch)
            runtime.executor.begin()
            return
        queue.enqueue(record, batch, continuation=continuation)
        self._schedule_ep_batch(runtime, queue)

    def _schedule_ep_batch(self, runtime: InstanceRuntime, queue: EpBatchQueue) -> None:
        if queue.running or queue.scheduled or not queue.has_pending:
            return
        queue.scheduled = True
        self.clock.schedule_at(self.clock.now_ns(), event_class=EventClass.DECIDE,
                               callback=lambda: self._dispatch_ep_batch(runtime, queue))

    def _dispatch_ep_batch(self, runtime: InstanceRuntime, queue: EpBatchQueue) -> None:
        queue.scheduled = False
        profile = runtime.executor.profile
        moe = self.model.moe
        assert moe is not None
        expert_limit = None
        if isinstance(profile, MeasuredComputeProfile):
            ep_size = runtime.instance.parallel.ep
            expert_limit = profile.expert_table(moe.experts // ep_size, ep_size=ep_size)[-1][0]
        selected = queue.take_batch(runtime.instance, self.ep_batching, moe, expert_limit=expert_limit)
        if not selected:
            return

        queue.running = True
        queue.sequence += 1
        members = tuple(member for _, member in selected)
        batch = BatchSpec(id=f"round/{runtime.instance.id}/{queue.sequence}", stage=0,
                          tokens=sum(member.tokens for member in members), phase=members[0].phase)
        for record, member in selected:
            self._register_batch_member(runtime, record, member)

        def start() -> None:
            runtime.executor.submit_batch(batch, members=members)
            runtime.executor.begin()

        payload = {"instance": runtime.instance.id, "phase": batch.phase, "tokens": batch.tokens,
                   "requests": [record.id for record, _ in selected]}
        payload["members"] = [
            {"request": record.id, "rank": member.attention_rank, "tokens": member.tokens}
            for record, member in selected
        ]
        if batch.phase == "prefill":
            for row, member in zip(payload["members"], members):
                row["token_offset"] = member.prefill_token_offset
        self.clock.schedule_at(
            self.clock.now_ns(), EventKind.BATCH_START, batch=batch_id(batch.id),
            payload=payload, callback=start,
        )

    def _register_batch_member(self, runtime: InstanceRuntime, record: RequestRecord, batch: BatchSpec) -> None:
        now = self.clock.now_ns()
        if batch.phase == "prefill":
            self._prefill_batch[batch.id] = record, batch
            if record.state is RequestState.PENDING_BINDING:
                record.move(RequestState.PREFILL_RUNNING, now)
        else:
            if record.state is RequestState.DECODE_READY:
                record.decode_start_ns = now
                record.move(RequestState.DECODING, now)
            self._decode_batch[batch.id] = record.id

    def _complete_batch(self, runtime: InstanceRuntime) -> None:
        # All terminal-layer member callbacks have emitted tokens and released
        # completed requests' KV. Keep the EP queue closed during next-step admission.
        now = self.clock.now_ns()
        for record_id in self._decode_continuations.pop(runtime.instance.id, ()):
            self._start_decode_step(record_id, now)
        if (queue := self._ep_queues.get(runtime.instance.id)) is not None:
            queue.running = False
            self._schedule_ep_batch(runtime, queue)

    def _start_transfer(self, transfer: KvTransfer, *, priority_group: int | None = None) -> Operation:
        record = self.records[transfer.request]
        prefill = self.runtimes[record.prefill_instance]
        decode = self.runtimes[record.decode_instance]
        layers, shard = transfer.layers, transfer.shard
        payload = {**transfer.payload(), "source": record.id,
                   "target": decode.instance.id, "gated": priority_group is not None}
        if priority_group is not None:
            payload["priority_group"] = priority_group
        if len(layers) == 1:
            layer = layers[0]
            if transfer.from_prefix_cache:
                identity = f"kv:{prefill.instance.id}/l{layer}/s{shard}/{record.id}/cached"
            else:
                identity = self._kv_by_layer[record.id, layer, shard].id
            payload["layer"] = layer
        else:
            identity = f"kv:{prefill.instance.id}/all/s{shard}/{record.id}"
            payload["layers"] = list(layers)
        identity += transfer.suffix
        self.clock.schedule_at(
            self.clock.now_ns(), EventKind.KV_TRANSFER_START, request=record.identity,
            kv_block=kv_block_id(identity), payload=payload,
        )
        operation = prefill.executor.manager.submit_point_to_point(
            src_rank=prefill.rank_for_shard(shard, selected_rank=record.prefill_rank),
            dst_rank=decode.rank_for_shard(shard, selected_rank=record.decode_rank),
            bytes_=transfer.nbytes,
            kv=True,
            **({"priority_group": priority_group} if priority_group is not None else {}),
        )
        self._transfer_ops[operation.id] = transfer
        return operation

    def _submit_layer_transfer(self, record: RequestRecord, transfer: KvTransfer) -> None:
        self._start_transfer(transfer)

    def _on_transfer_completed(self, transfer: KvTransfer, operation: Operation, now_ns: int) -> None:
        pass

    def _on_first_token_emitted(self, record: RequestRecord, now_ns: int) -> None:
        pass

    def _on_decode_token_emitted(self, record: RequestRecord, now_ns: int) -> None:
        pass

    def _on_request_finished(self, record: RequestRecord, now_ns: int) -> None:
        pass

    def _on_prefill_chunk_completed(self, record: RequestRecord, remaining: int, now_ns: int) -> None:
        pass

    def _on_prefill_kv_written(self, batch_id: str, layer: int, ready_ns: int) -> None:
        active = self._prefill_batch.get(batch_id)
        if active is None or active[0].terminal:
            return
        record, member = active
        stride = self.geometry.bytes_per_token_layer_shard
        chunk_start = member.prefill_token_offset
        chunk_end = chunk_start + member.tokens
        offset = (chunk_start - record.p_hit_tokens) * stride
        nbytes = member.tokens * stride
        last_chunk = chunk_end == record.prompt_tokens
        if last_chunk:
            self._prefill_tx[record.id].commit_layer(layer)
        prefill = self.runtimes[record.prefill_instance]
        if prefill.instance.parallel.ep > 1:
            for shard in range(self.geometry.shards):
                obj = self._kv_by_layer[record.id, layer, shard]
                if not last_chunk:
                    prefill.catalog.record_prefix_write(obj.id, offset + nbytes)
                payload = {"layer": layer, "shard": shard, "bytes": nbytes}
                if member.prefill_routing_key is not None:
                    payload["offset_bytes"] = offset
                    payload["prefill_batch"] = batch_id
                self.clock.schedule_at(
                    ready_ns, EventKind.LAYER_KV_READY, request=record.identity,
                    kv_block=kv_block_id(obj.id), payload=payload,
                )
        if not self.kv_after_prefill and self._needs_decode_before_first_token(record):
            transfer_start = max(chunk_start, record.d_hit_tokens)
            if transfer_start < chunk_end:
                self._release_layer_for_transfer(
                    record, layer, offset=(transfer_start - record.p_hit_tokens) * stride,
                    nbytes=(chunk_end - transfer_start) * stride,
                )

    def _on_prefill_layer(self, batch_id: str, layer: int, ready_ns: int) -> None:
        active = self._prefill_batch.get(batch_id)
        if active is None:
            return
        record, member = active
        prefill = self.runtimes[record.prefill_instance]
        if prefill.instance.parallel.ep == 1:
            self._on_prefill_kv_written(batch_id, layer, ready_ns)
        if layer != prefill.layers[-1]:
            return
        self._prefill_batch.pop(batch_id)
        if record.terminal:
            return
        next_offset = member.prefill_token_offset + member.tokens
        if next_offset < record.prompt_tokens:
            self._on_prefill_chunk_completed(record, record.prompt_tokens - next_offset, ready_ns)
            self._enqueue_prefill(prefill, record, offset=next_offset, continuation=True)
            return
        if self.kv_after_prefill and self._needs_decode_before_first_token(record):
            for shard in range(self.geometry.shards):
                transfers = [self._kv_by_layer[record.id, layer, shard] for layer in prefill.layers]
                for obj in transfers:
                    prefill.catalog.begin_read(obj.id)
                self._submit_layer_transfer(
                    record,
                    KvTransfer(record.id, prefill.layers, shard, sum(obj.bytes for obj in transfers)),
                )
        self._emit_first_token(record.id, ready_ns)

    def _init_shard_remaining(self, record: RequestRecord, layer: int, shard: int) -> None:
        # Oracle capacity includes output KV, but only the missed prompt bytes are transferred.
        prompt_bytes = (record.prompt_tokens - record.d_hit_tokens) * self.geometry.bytes_per_token_layer_shard
        self._shard_remaining.setdefault((record.id, layer, shard), prompt_bytes)

    def _release_layer_for_transfer(
        self, record: RequestRecord, layer: int, *, offset: int, nbytes: int,
    ) -> None:
        record_id = record.id
        prefill = self.runtimes[record.prefill_instance]
        for shard in range(self.geometry.shards):
            obj = self._kv_by_layer[record_id, layer, shard]
            self._init_shard_remaining(record, layer, shard)
            for transfer in split_layer_transfer(
                record_id, obj, offset=offset, nbytes=nbytes, block_bytes=self.kv_block_bytes,
            ):
                prefill.catalog.begin_read(obj.id, offset=transfer.offset, nbytes=transfer.nbytes)
                self._submit_layer_transfer(record, transfer)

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
            self._on_first_token_emitted(record, now_ns)
            self._drop_prefill_execution_pin(record)
            if record.emitted >= record.max_output_tokens:
                self._discard_queued_kv(record)
                source = self._prefill_tx.get(record.id)
                if record.id not in self._p_pin_refs and (source is None or not any(obj.reads for obj in source.objects)):
                    self._promote_prefill_kv(record)
                self._finish(record_id, now_ns)
                return
            if not self._pending_kv_bytes[record.id]:
                self._promote_prefill_kv(record)
            record.move(RequestState.HANDOFF_WAIT, now_ns)
        self._maybe_start_decode(record_id, now_ns)

    # ------------------------------------------------------------------ #
    # KV arrival
    # ------------------------------------------------------------------ #

    def _on_operation_done(self, operation: Operation) -> None:
        transfer = self._transfer_ops.pop(operation.id, None)
        if transfer is None:
            return
        record = self.records[transfer.request]
        now = self.clock.now_ns()
        if not record.terminal:
            self._pending_kv_bytes[record.id] -= transfer.nbytes
        catalog = self.runtimes[record.prefill_instance].catalog
        if transfer.from_prefix_cache:
            self._drop_prefill_pin_ref(record)
        for layer in transfer.layers:
            key = (record.id, layer, transfer.shard)
            source = None if transfer.from_prefix_cache else self._kv_by_layer[key]
            if source is not None:
                catalog.end_read(source.id)
            if record.terminal:
                if source is not None:
                    self._release_source(record, source, "request ended")
                    if not source.reads:
                        self._kv_by_layer.pop(key)
                continue

            if self.kv_after_prefill:
                received, remaining = source.bytes, 0
            else:
                received = transfer.nbytes
                remaining = self._shard_remaining[key] - received
            destination = self._decode_objects[key]
            if remaining:
                self._shard_remaining[key] = remaining
            else:
                self._shard_remaining.pop(key, None)
                # Cached reads have no private source object to release.
                if source is not None:
                    self._release_source(record, source, "shard transferred")
                self._decode_tx[record.id].commit_layer(layer, received=True, shard=transfer.shard)
            identity = destination.id + ("/cached" if transfer.from_prefix_cache else "") + transfer.suffix
            self.clock.schedule_at(
                now, EventKind.KV_TRANSFER_COMPLETE, request=record.identity,
                kv_block=kv_block_id(identity),
                payload={**transfer.payload(), "layer": layer, "bytes": received,
                         "shard_ready": remaining == 0},
            )
        if not record.terminal and self._pending_kv_bytes[record.id] == 0:
            if record.prefill_done_ns is not None:
                self._promote_prefill_kv(record)
            self._maybe_start_decode(record.id, now)
        self._on_transfer_completed(transfer, operation, now)

    # ------------------------------------------------------------------ #
    # Decode
    # ------------------------------------------------------------------ #

    def _maybe_start_decode(self, record_id: str, now_ns: int) -> None:
        record = self.records[record_id]
        # HANDOFF_WAIT is entered at the last prefill layer. Zero pending bytes
        # means all shards were received and their reservations committed.
        if record.state is not RequestState.HANDOFF_WAIT or self._pending_kv_bytes[record_id]:
            return
        if not self._promote_decode_kv(record, now_ns):
            return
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
        if self.decode_reserve_mode == "dynamic_paged" and (record.emitted - 1) % self.decode_page_tokens == 0:
            if not self._grow_decode_kv(record, decode, now_ns):
                return
        batch = BatchSpec(
            id=f"{record_id}/d{record.emitted}", stage=0, tokens=1, phase="decode",
            context_tokens=record.prompt_tokens + record.emitted,
            attention_rank=record.decode_rank or 0,
        )
        self._enqueue_batch(decode, record, batch, continuation=record.emitted > 1)

    def _on_decode_layer(self, batch_id: str, layer: int, ready_ns: int) -> None:
        record_id = self._decode_batch.get(batch_id)
        if record_id is None:
            return
        record = self.records[record_id]
        if layer != self.runtimes[record.decode_instance].layers[-1]:
            return
        self._decode_batch.pop(batch_id)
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
        self._on_decode_token_emitted(record, ready_ns)
        if record.emitted >= record.max_output_tokens:
            self._finish(record_id, ready_ns)
        else:
            self._decode_continuations[record.decode_instance].append(record_id)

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
        if record.emitted == 1:
            self._cleanup_reservations(record)
        else:
            self._release_decode_kv(record)
            self._release_prefill_kv(record)
            self._forget_request_kv(record)
        self._on_request_finished(record, now_ns)

    def _grow_decode_kv(self, record: RequestRecord, decode: InstanceRuntime, now_ns: int) -> bool:
        # The next step writes the previous output token's KV. Allocate before
        # submitting the step, including the first step after the prompt.
        return self._reserve_decode_private(record, decode, self.decode_page_tokens, now_ns, note="decode KV page")

    def _reserve_decode_private(
        self, record: RequestRecord, decode: InstanceRuntime, tokens: int, now_ns: int, *, note: str,
    ) -> bool:
        ledger = decode.ledger
        size = tokens * len(decode.layers) * self.geometry.bytes_per_token_layer_shard
        reservations = []
        cache = getattr(decode, "prefix_cache", None)
        try:
            for shard in range(self.geometry.shards):
                domain = self._domain(decode, shard, record.decode_rank)
                if cache is not None:
                    cache.evict_for(domain, size)
                reservations.append(ledger.reserve(domain, size, record.id, note=note))
        except SimulationError as error:
            for reservation in reservations:
                ledger.rollback(reservation.id)
            if not all(diagnostic.code == ErrorCode.RES_EXCEEDED for diagnostic in error.diagnostics):
                raise
            self._abort_oom(record, now_ns, error)
            return False
        for reservation in reservations:
            ledger.commit(reservation.id)
        self._decode_growth_res.setdefault(record.id, []).extend(r.id for r in reservations)
        return True

    def _abort_oom(self, record: RequestRecord, now_ns: int, error: SimulationError) -> None:
        self.oom_events.append({
            "request": record.id, "time_ns": now_ns,
            "diagnostics": [diagnostic.as_dict() for diagnostic in error.diagnostics],
        })
        record.cancel(now_ns, ErrorCode.RES_EXCEEDED.value)
        self._cleanup_reservations(record)
        self.clock.schedule_at(
            now_ns, EventKind.REQUEST_CANCEL, request=record.identity,
            payload={"reason": record.cancel_reason, "state": record.state.value},
        )
        self._on_request_finished(record, now_ns)

    def _release_source(self, record: RequestRecord, obj: KvObject, reason: str) -> None:
        catalog = self.runtimes[record.prefill_instance].catalog
        owner = f"prefill:{record.prefill_instance}:{record.id}"
        if owner in obj.holders:
            catalog.drop_holder(obj.id, owner)
        if obj.reference_total or obj.reads:
            return
        if obj.state == "ready":
            catalog.release(obj.id, reason=reason)
        elif obj.state == "reserved":
            catalog.abort(obj.id)
        else:
            return
        self._on_binding_capacity_released()

    def _release_prefill_kv(self, record: RequestRecord) -> None:
        transaction = self._prefill_tx.get(record.id)
        if transaction is None:
            return
        for obj in transaction.objects:
            if obj.state in ("ready", "reserved"):
                self._release_source(record, obj, "request finished")

    def _promote_prefill_kv(self, record: RequestRecord) -> None:
        prefill = self.runtimes[record.prefill_instance]
        cache = prefill.prefix_cache
        if cache is None or record.id not in self._prefill_tx:
            return
        self._release_prefill_kv(record)
        transaction = self._prefill_tx.pop(record.id)
        for obj in transaction.objects:
            self._kv_by_layer.pop((record.id, obj.layer, obj.shard))
        hashes = self._prefix_hashes.get(record.id, ())
        keys = cache.chain_keys(hashes, max_tokens=record.prompt_tokens)
        for shard in range(self.geometry.shards):
            domain = self._domain(prefill, shard, record.prefill_rank)
            # A hit that was unpinned after compute may have been evicted while
            # the transfer drained. Do not recreate any missing cached ancestors.
            resident, _ = cache.match_prefix(domain, hashes, max_tokens=record.prompt_tokens)
            if resident >= record.p_hit_tokens:
                cache.insert_blocks(domain, keys)

    def _promote_decode_kv(self, record: RequestRecord, now_ns: int) -> bool:
        decode = self.runtimes[record.decode_instance]
        cache = decode.prefix_cache
        if cache is None:
            return True
        transaction = self._decode_tx.get(record.id)
        if record.d_hit_tokens == record.prompt_tokens and transaction is not None:
            # There was no transfer to commit the output-only Oracle reservation.
            transaction.commit()
        keys = cache.chain_keys(self._prefix_hashes.get(record.id, ()), max_tokens=record.prompt_tokens)
        if len(keys) <= record.d_hit_tokens // cache.block_tokens:
            return True

        # The new pinned blocks and remaining private bytes reuse the same
        # capacity, including Oracle output KV. This is not an admission wake.
        self._release_decode_objects(record.id)
        for shard in range(self.geometry.shards):
            domain = self._domain(decode, shard, record.decode_rank)
            cache.insert_blocks(domain, keys, holder_id=record.id)
        private_tokens = record.prompt_tokens - len(keys) * cache.block_tokens
        if self.decode_reserve_mode == "oracle_full":
            private_tokens += record.max_output_tokens - 1
        return not private_tokens or self._reserve_decode_private(
            record, decode, private_tokens, now_ns, note="decode private KV after prefix promotion",
        )

    def _release_decode_objects(self, record_id: str) -> bool:
        transaction = self._decode_tx.pop(record_id, None)
        if transaction is None:
            return False
        catalog = transaction.catalog
        released = False
        for obj in transaction.objects:
            if obj.state == "ready":
                catalog.drop_holder(obj.id, transaction.owner)
                catalog.release(obj.id, reason="request finished")
                released = True
            elif obj.state == "reserved":
                released = True  # Released by rollback below.
            self._decode_objects.pop((record_id, obj.layer, obj.shard))
        if transaction.state == "open":
            transaction.rollback()
            for obj in transaction.objects:
                if obj.state == "aborted":
                    obj.holders.clear()
        return released

    def _release_decode_kv(self, record: RequestRecord) -> None:
        decode = self.runtimes[record.decode_instance]
        growth = self._decode_growth_res.pop(record.id, ())
        for reservation_id in growth:
            decode.ledger.release(reservation_id, reason="request ended")
        released = self._release_decode_objects(record.id)
        unpinned = self._unpin_prefix(decode, record.decode_rank, record.id)
        if growth or released or unpinned:
            self._on_binding_capacity_released()

    def _discard_queued_kv(self, record: RequestRecord) -> None:
        pass

    def _cleanup_reservations(self, record: RequestRecord) -> None:
        """Release the request reservations and let in-flight reads settle."""
        self._discard_queued_kv(record)
        for key in tuple(self._shard_remaining):
            if key[0] == record.id:
                self._shard_remaining.pop(key)
        self._drop_prefill_execution_pin(record)
        self._release_prefill_kv(record)
        self._release_decode_kv(record)
        prefill = self._prefill_tx.get(record.id)
        if prefill is not None and prefill.state == "open":
            if all(not obj.holders and not obj.reads for obj in prefill.objects):
                prefill.rollback()
        self._forget_request_kv(record)

    def _forget_request_kv(self, record: RequestRecord) -> None:
        # Terminal requests can still have source blocks pinned by submitted reads.
        # The last completion removes those source entries.
        self._pending_kv_bytes.pop(record.id, None)
        self._prefix_hashes.pop(record.id, None)
        prefill = self._prefill_tx.pop(record.id, None)
        if prefill is not None:
            for obj in prefill.objects:
                if not obj.reads:
                    self._kv_by_layer.pop((record.id, obj.layer, obj.shard))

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

    def run(self, *, max_clock_steps: int = 1_000_000) -> PipelineReport:
        self.clock.drain(max_steps=max_clock_steps)
        return self.report()

    def report(self) -> PipelineReport:
        return PipelineReport(
            requests=[self.records[key] for key in sorted(self.records)],
            events={"violations": []},
            prefix_cache_enabled=self.prefix_cache_mode != "off",
        )

    def prefix_cache_stats(self) -> dict[str, int | float | str]:
        records = self.records.values()
        p_tokens = sum(record.p_hit_tokens for record in records)
        d_tokens = sum(record.d_hit_tokens for record in records)
        prompt_tokens = sum(record.prompt_tokens for record in records)
        decode_prompt_tokens = sum(record.prompt_tokens for record in records if record.max_output_tokens > 1)
        caches = [runtime.prefix_cache.stats() for runtime in self.runtimes.values() if runtime.prefix_cache]
        return {
            "mode": self.prefix_cache_mode,
            "p_hit_tokens": p_tokens,
            "d_hit_tokens": d_tokens,
            "p_hit_rate": p_tokens / prompt_tokens if prompt_tokens else 0.0,
            "d_hit_rate": d_tokens / decode_prompt_tokens if decode_prompt_tokens else 0.0,
            "kv_transfer_bytes_saved": d_tokens * self.geometry.token_bytes(),
            **{key: sum(cache[key] for cache in caches)
               for key in ("evictions", "evicted_bytes", "insertions", "evictable_bytes")},
        }

    def _domain(self, runtime: InstanceRuntime, shard: int, rank: int | None) -> str:
        return self.layout.ranks[runtime.rank_for_shard(shard, selected_rank=rank)].memory_domain
