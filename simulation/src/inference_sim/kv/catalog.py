"""KV objects, shard geometry, references and in-flight reads.

The catalogue owns *object facts*: which layer/shard lives where, how many bytes
it is, whether it is written yet, who references it, and whether a transfer is
currently reading it.  It deliberately does **not** keep its own occupancy
counters — every byte is accounted for exactly once by
:class:`inference_sim.resources.ledger.MemoryLedger` through a reservation id.

Two consequences that the tests rely on:

* a shared prefix object exists once; adding another holder changes only the
  reference count, never the ledger,
* a released object must have no holders and no in-flight reader; a source
  prefill finishing does not by itself make its KV releasable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError, dtype_nbytes
from ..resources.ledger import MemoryLedger

__all__ = [
    "KvGeometry",
    "RESERVED",
    "READY",
    "RELEASED",
    "ABORTED",
    "KvObject",
    "KvCatalog",
    "KvTransaction",
]

RESERVED = "reserved"
READY = "ready"
RELEASED = "released"
ABORTED = "aborted"


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class KvGeometry:
    """Per-instance KV shard layout derived from the model and the TP split."""

    layers: int
    shards: int
    kv_heads: int
    head_dim: int
    element_bytes: int

    def __post_init__(self) -> None:
        for name in ("layers", "shards", "kv_heads", "head_dim", "element_bytes"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.KV_INVALID_OBJECT,
                            f"kv.geometry.{name}",
                            "value must be a positive integer",
                            repr(value),
                        )
                    ]
                )
        if self.kv_heads % self.shards != 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_OBJECT,
                        "kv.geometry.shards",
                        "kv heads must divide evenly across shards",
                        f"heads={self.kv_heads} shards={self.shards}",
                    )
                ]
            )

    @property
    def heads_per_shard(self) -> int:
        return self.kv_heads // self.shards

    @property
    def bytes_per_token_layer_shard(self) -> int:
        # K and V, one shard, one layer, one token.
        return 2 * self.heads_per_shard * self.head_dim * self.element_bytes

    def layer_shard_bytes(self, tokens: int) -> int:
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_OBJECT,
                        "kv.geometry.tokens",
                        "token count must be a positive integer",
                        repr(tokens),
                    )
                ]
            )
        return self.bytes_per_token_layer_shard * tokens

    def token_bytes(self) -> int:
        """All layers, all shards, one token; equals the stage A formula."""

        return self.layers * self.shards * self.bytes_per_token_layer_shard

    @classmethod
    def from_model(cls, model, shards: int) -> "KvGeometry":
        return cls(
            layers=model.num_layers,
            shards=int(shards),
            kv_heads=model.num_kv_heads,
            head_dim=model.head_dim,
            element_bytes=dtype_nbytes(model.kv_dtype),
        )

    def to_document(self) -> dict:
        return {
            "layers": self.layers,
            "shards": self.shards,
            "kv_heads": self.kv_heads,
            "heads_per_shard": self.heads_per_shard,
            "head_dim": self.head_dim,
            "element_bytes": self.element_bytes,
            "bytes_per_token_layer_shard": self.bytes_per_token_layer_shard,
            "bytes_per_token": self.token_bytes(),
        }


@dataclass(slots=True)
class KvObject:
    id: str
    instance: str
    layer: int
    shard: int
    domain: str
    bytes: int
    kind: str
    tag: str
    reservation: str
    state: str = RESERVED
    holders: dict[str, int] = field(default_factory=dict)
    reads: int = 0
    received: bool = False
    written_bytes: int = 0

    @property
    def holder_count(self) -> int:
        return len(self.holders)

    @property
    def reference_total(self) -> int:
        return sum(self.holders.values())

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "instance": self.instance,
            "layer": self.layer,
            "shard": self.shard,
            "domain": self.domain,
            "bytes": self.bytes,
            "kind": self.kind,
            "tag": self.tag,
            "reservation": self.reservation,
            "state": self.state,
            "holders": dict(sorted(self.holders.items())),
            "references": self.reference_total,
            "reads": self.reads,
            "received": self.received,
        }


class KvCatalog:
    """Object facts on top of one capacity ledger."""

    def __init__(self, ledger: MemoryLedger, geometry: KvGeometry, *, retain_released: bool = True) -> None:
        self.ledger = ledger
        self.geometry = geometry
        self.retain_released = retain_released
        self._objects: dict[str, KvObject] = {}
        self._seq = 0

    @property
    def objects(self) -> Mapping[str, KvObject]:
        return {key: self._objects[key] for key in sorted(self._objects)}

    def object(self, object_id: str) -> KvObject:
        try:
            return self._objects[object_id]
        except KeyError as exc:
            raise SimulationError(
                [_diag(ErrorCode.KV_UNKNOWN_OBJECT, "kv.object", "unknown KV object", object_id)]
            ) from exc

    # ------------------------------------------------------------------ #
    # Creation
    # ------------------------------------------------------------------ #

    def open(
        self,
        *,
        instance: str,
        layer: int,
        shard: int,
        domain: str,
        tokens: int,
        tag: str,
        kind: str = "request",
        holder: str,
    ) -> KvObject:
        if kind not in ("request", "prefix"):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_OBJECT,
                        "kv.kind",
                        "unsupported KV object kind",
                        f"got {kind!r}; supported ['request', 'prefix']",
                    )
                ]
            )
        if not (0 <= layer < self.geometry.layers):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_OBJECT,
                        "kv.layer",
                        "layer index outside the model",
                        f"{layer} not in [0,{self.geometry.layers})",
                    )
                ]
            )
        if not (0 <= shard < self.geometry.shards):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_OBJECT,
                        "kv.shard",
                        "shard index outside the layout",
                        f"{shard} not in [0,{self.geometry.shards})",
                    )
                ]
            )
        if not isinstance(holder, str) or not holder:
            raise SimulationError(
                [_diag(ErrorCode.KV_INVALID_OBJECT, "kv.holder", "holder must be a non-empty string")]
            )

        object_id = f"kv:{instance}/l{layer}/s{shard}/{tag}"
        if object_id in self._objects:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_DUPLICATE_OBJECT,
                        "kv.object",
                        "duplicate KV object identity",
                        object_id,
                    )
                ]
            )
        bytes_ = self.geometry.layer_shard_bytes(tokens)
        reservation = self.ledger.reserve(
            domain, bytes_, f"kv:{object_id}", note=f"{kind}@{tag}"
        )
        obj = KvObject(
            id=object_id,
            instance=instance,
            layer=layer,
            shard=shard,
            domain=domain,
            bytes=bytes_,
            kind=kind,
            tag=tag,
            reservation=reservation.id,
            holders={holder: 1},
        )
        self._objects[object_id] = obj
        return obj

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #

    def mark_ready(self, object_id: str, *, received: bool = False) -> KvObject:
        obj = self.object(object_id)
        if obj.state != RESERVED:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "only a reserved object can become ready",
                        obj.state,
                    )
                ]
            )
        self.ledger.commit(obj.reservation)
        obj.state = READY
        obj.written_bytes = obj.bytes
        obj.received = bool(received)
        return obj

    def abort(self, object_id: str) -> KvObject:
        """Withdraw an object whose transfer never started."""

        obj = self.object(object_id)
        if obj.state != RESERVED:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "only a reserved object can be withdrawn",
                        obj.state,
                    )
                ]
            )
        if obj.reads:
            raise SimulationError([_diag(ErrorCode.KV_READ_BUSY, f"kv.{object_id}",
                                         "object still has an in-flight read", str(obj.reads))])
        self.ledger.rollback(obj.reservation)
        obj.state = ABORTED
        if not self.retain_released:
            self._objects.pop(object_id, None)
        return obj

    # ------------------------------------------------------------------ #
    # References
    # ------------------------------------------------------------------ #

    def add_holder(self, object_id: str, holder: str) -> KvObject:
        obj = self.object(object_id)
        if obj.state == RELEASED:
            raise SimulationError(
                [_diag(ErrorCode.KV_INVALID_STATE, f"kv.{object_id}", "object already released")]
            )
        if obj.kind != "prefix":
            # A request-private object has exactly one owner; sharing it would
            # silently break the "counted once" rule.
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "only a prefix object can be shared",
                        obj.kind,
                    )
                ]
            )
        obj.holders[holder] = obj.holders.get(holder, 0) + 1
        return obj

    def drop_holder(self, object_id: str, holder: str) -> KvObject:
        obj = self.object(object_id)
        count = obj.holders.get(holder, 0)
        if count <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "holder does not reference this object",
                        holder,
                    )
                ]
            )
        if count == 1:
            del obj.holders[holder]
        else:
            obj.holders[holder] = count - 1
        return obj

    # ------------------------------------------------------------------ #
    # In-flight reads
    # ------------------------------------------------------------------ #

    def record_prefix_write(self, object_id: str, end_offset: int) -> None:
        """Record the contiguous byte prefix now available for a range read."""
        obj = self.object(object_id)
        if obj.state not in (RESERVED, READY) or not 0 < end_offset <= obj.bytes:
            raise SimulationError([_diag(ErrorCode.KV_INVALID_STATE, f"kv.{object_id}",
                                         "write exceeds the available reservation", str(end_offset))])
        obj.written_bytes = max(obj.written_bytes, end_offset)

    def begin_read(self, object_id: str, *, offset: int = 0, nbytes: int | None = None) -> KvObject:
        obj = self.object(object_id)
        if nbytes is None:
            readable = obj.state == READY and offset == 0
        else:
            readable = (obj.state in (RESERVED, READY) and offset >= 0 and nbytes > 0
                        and offset + nbytes <= obj.written_bytes)
        if not readable:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "only a ready object can be read" if nbytes is None else "only written KV bytes can be read",
                        obj.state,
                    )
                ]
            )
        obj.reads += 1
        return obj

    def end_read(self, object_id: str) -> KvObject:
        obj = self.object(object_id)
        if obj.reads <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "no read is in flight",
                        obj.reads,
                    )
                ]
            )
        obj.reads -= 1
        return obj

    # ------------------------------------------------------------------ #
    # Release
    # ------------------------------------------------------------------ #

    def release(self, object_id: str, *, reason: str = "") -> KvObject:
        obj = self.object(object_id)
        if obj.state != READY:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "only a ready object can be released",
                        obj.state,
                    )
                ]
            )
        if obj.reads > 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_READ_BUSY,
                        f"kv.{object_id}",
                        "object still has an in-flight read",
                        f"reads={obj.reads}",
                    )
                ]
            )
        if obj.holders:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        f"kv.{object_id}",
                        "object still has holders",
                        sorted(obj.holders),
                    )
                ]
            )
        self.ledger.release(obj.reservation, reason=reason)
        obj.state = RELEASED
        if not self.retain_released:
            self._objects.pop(object_id, None)
        return obj

    # ------------------------------------------------------------------ #
    # Reconciliation
    # ------------------------------------------------------------------ #

    def committed_bytes(self, domain: str | None = None) -> int:
        return sum(
            obj.bytes
            for obj in self._objects.values()
            if obj.state == READY and (domain is None or obj.domain == domain)
        )

    def lease_bytes(self, domain: str | None = None) -> int:
        """Bytes held by this catalogue for both reserved and ready objects."""

        return sum(
            obj.bytes
            for obj in self._objects.values()
            if obj.state in (RESERVED, READY) and (domain is None or obj.domain == domain)
        )

    def snapshot(self) -> dict:
        return {
            "geometry": self.geometry.to_document(),
            "objects": [self._objects[key].to_document() for key in sorted(self._objects)],
            "committed_bytes": self.committed_bytes(),
        }


class KvTransaction:
    """Atomic group of KV reservations.

    Opening reserves immediately, so a failure half way must undo the earlier
    reservations; that is exactly what makes over-capacity a no-op instead of a
    partial allocation.
    """

    def __init__(self, catalog: KvCatalog, owner: str) -> None:
        self.catalog = catalog
        self.owner = owner
        self._opened: list[KvObject] = []
        self.state = "open"

    @property
    def objects(self) -> tuple[KvObject, ...]:
        return tuple(self._opened)

    @property
    def bytes(self) -> int:
        return sum(obj.bytes for obj in self._opened)

    def open(
        self,
        *,
        instance: str,
        layer: int,
        shard: int,
        domain: str,
        tokens: int,
        tag: str,
        kind: str = "request",
    ) -> KvObject:
        if self.state != "open":
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        "kv.transaction",
                        "transaction is already closed",
                        self.state,
                    )
                ]
            )
        try:
            obj = self.catalog.open(
                instance=instance,
                layer=layer,
                shard=shard,
                domain=domain,
                tokens=tokens,
                tag=tag,
                kind=kind,
                holder=self.owner,
            )
        except SimulationError:
            self.rollback()
            raise
        self._opened.append(obj)
        return obj

    def commit_layer(self, layer: int, *, received: bool = False,
                     shard: int | None = None) -> tuple[KvObject, ...]:
        """Commit one layer, or a selected shard, while other objects remain reserved.

        Prefill writes layer by layer, so its reservation must convert layer by
        layer; committing everything up front would claim bytes that have not
        been written yet.
        """

        if self.state == "rolled_back":
            # The request was cancelled or timed out; an arriving layer is moot.
            return ()
        committed: list[KvObject] = []
        for obj in self._opened:
            if obj.layer == layer and obj.state == RESERVED and (shard is None or obj.shard == shard):
                committed.append(self.catalog.mark_ready(obj.id, received=received))
        if all(obj.state != RESERVED for obj in self._opened):
            self.state = "committed"
        return tuple(committed)

    def commit(self) -> tuple[KvObject, ...]:
        if self.state != "open":
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_STATE,
                        "kv.transaction",
                        "transaction is already closed",
                        self.state,
                    )
                ]
            )
        for obj in self._opened:
            if obj.state == RESERVED:
                self.catalog.mark_ready(obj.id)
        self.state = "committed"
        return tuple(self._opened)

    def rollback(self) -> tuple[KvObject, ...]:
        for obj in reversed(self._opened):
            if obj.state == RESERVED:
                self.catalog.abort(obj.id)
        self.state = "rolled_back"
        return tuple(self._opened)

    def to_document(self) -> dict:
        return {
            "owner": self.owner,
            "state": self.state,
            "bytes": self.bytes,
            "objects": [obj.to_document() for obj in self._opened],
        }
