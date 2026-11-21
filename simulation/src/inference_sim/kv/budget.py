"""Reservation plans for the P and D roles.

Sizes come from the model and the shard layout, never from a guess::

    layer_shard_bytes(tokens) = 2 * (kv_heads / shards) * head_dim * dtype_bytes * tokens

* Prefill reserves the KV it is about to write plus a fixed working buffer.
* Decode reserves the input KV it does not already own plus the growth allowed
  by ``max_output_tokens - 1`` further tokens, plus its own buffer.

Buffers are plain ledger reservations, not KV objects: they are not addressable
KV data and must not be counted as objects in the KV directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError
from ..resources.ledger import MemoryLedger
from .catalog import KvCatalog, KvGeometry, KvTransaction

__all__ = ["ReservationPlan", "plan_prefill", "plan_decode"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class ReservationPlan:
    role: str
    instance: str
    domain: str
    layers: tuple[int, ...]
    shards: int
    input_tokens: int
    growth_tokens: int
    kv_bytes: int
    buffer_bytes: int
    objects: int

    @property
    def total_bytes(self) -> int:
        return self.kv_bytes + self.buffer_bytes

    def to_document(self) -> dict:
        return {
            "role": self.role,
            "instance": self.instance,
            "domain": self.domain,
            "layers": list(self.layers),
            "shards": self.shards,
            "input_tokens": self.input_tokens,
            "growth_tokens": self.growth_tokens,
            "kv_bytes": self.kv_bytes,
            "buffer_bytes": self.buffer_bytes,
            "objects": self.objects,
            "total_bytes": self.total_bytes,
        }


def _validate_buffer(buffer_bytes: int) -> int:
    if not isinstance(buffer_bytes, int) or isinstance(buffer_bytes, bool) or buffer_bytes < 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.RES_INVALID,
                    "kv.buffer_bytes",
                    "buffer size must be a non-negative integer",
                    repr(buffer_bytes),
                )
            ]
        )
    return buffer_bytes


def _reserve_buffer(ledger: MemoryLedger, domain: str, owner: str, buffer_bytes: int):
    if buffer_bytes == 0:
        return None
    return ledger.reserve(domain, buffer_bytes, owner=owner, note="working buffer")


def plan_prefill(
    catalog: KvCatalog,
    ledger: MemoryLedger,
    *,
    instance: str,
    domain: str,
    layers: Sequence[int],
    tokens: int,
    buffer_bytes: int = 0,
    tag: str,
) -> ReservationPlan:
    """Reserve incremental KV plus a buffer before prefill writes anything."""

    _validate_buffer(buffer_bytes)
    geometry = catalog.geometry
    if not layers:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.KV_INVALID_OBJECT,
                    "kv.prefill.layers",
                    "prefill must own at least one layer",
                )
            ]
        )
    per_layer = geometry.layer_shard_bytes(tokens)
    kv_bytes = per_layer * len(layers) * geometry.shards
    transaction = KvTransaction(catalog, owner=f"prefill:{instance}:{tag}")
    for layer in layers:
        for shard in range(geometry.shards):
            transaction.open(
                instance=instance,
                layer=layer,
                shard=shard,
                domain=domain,
                tokens=tokens,
                tag=tag,
                kind="request",
            )
    transaction.commit()
    _reserve_buffer(ledger, domain, f"prefill:{instance}:{tag}:buffer", buffer_bytes)
    return ReservationPlan(
        role="prefill",
        instance=instance,
        domain=domain,
        layers=tuple(layers),
        shards=geometry.shards,
        input_tokens=tokens,
        growth_tokens=0,
        kv_bytes=kv_bytes,
        buffer_bytes=buffer_bytes,
        objects=len(layers) * geometry.shards,
    )


def plan_decode(
    catalog: KvCatalog,
    ledger: MemoryLedger,
    *,
    instance: str,
    domain: str,
    layers: Sequence[int],
    input_tokens: int,
    max_output_tokens: int,
    buffer_bytes: int = 0,
    tag: str,
    missing_layers: Iterable[int] | None = None,
) -> ReservationPlan:
    """Reserve the input KV decode is missing plus its allowed output growth.

    ``missing_layers`` defaults to every layer, which is the honest worst case
    before any transfer has arrived.  Passing an explicit subset models "these
    layers are already present", so only the rest is reserved.
    """

    _validate_buffer(buffer_bytes)
    geometry = catalog.geometry
    if not layers:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.KV_INVALID_OBJECT,
                    "kv.decode.layers",
                    "decode must own at least one layer",
                )
            ]
        )
    if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool) or max_output_tokens < 1:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.KV_INVALID_OBJECT,
                    "kv.decode.max_output_tokens",
                    "maximum output tokens must be a positive integer",
                    repr(max_output_tokens),
                )
            ]
        )
    growth_tokens = max_output_tokens - 1

    if missing_layers is None:
        needed = tuple(layers)
    else:
        missing = set(missing_layers)
        unknown = sorted(missing - set(layers))
        if unknown:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.KV_INVALID_OBJECT,
                        "kv.decode.missing_layers",
                        "missing layers are not part of this stage",
                        missing,
                    )
                ]
            )
        needed = tuple(layer for layer in layers if layer in missing)

    transaction = KvTransaction(catalog, owner=f"decode:{instance}:{tag}")
    kv_bytes = 0
    # The input KV is held for the whole decode; the growth is the extra tokens
    # this request may still produce.
    capacity_tokens = input_tokens + growth_tokens
    for layer in needed:
        for shard in range(geometry.shards):
            obj = transaction.open(
                instance=instance,
                layer=layer,
                shard=shard,
                domain=domain,
                tokens=capacity_tokens,
                tag=tag,
                kind="request",
            )
            kv_bytes += obj.bytes
    transaction.commit()
    _reserve_buffer(ledger, domain, f"decode:{instance}:{tag}:buffer", buffer_bytes)
    return ReservationPlan(
        role="decode",
        instance=instance,
        domain=domain,
        layers=tuple(needed),
        shards=geometry.shards,
        input_tokens=input_tokens,
        growth_tokens=growth_tokens,
        kv_bytes=kv_bytes,
        buffer_bytes=buffer_bytes,
        objects=len(needed) * geometry.shards,
    )
