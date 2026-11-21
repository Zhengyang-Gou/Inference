"""KV byte ranges and network block fragmentation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .catalog import KvObject


@dataclass(frozen=True)
class KvTransfer:
    request: str
    layers: tuple[int, ...]
    shard: int
    nbytes: int
    chunk: int = 0
    chunks: int = 1
    offset: int = 0
    range_offset: int | None = None

    @property
    def suffix(self) -> str:
        suffix = "" if self.range_offset is None else f"/p{self.range_offset}"
        if self.chunks > 1:
            suffix += f"/c{self.chunk}"
        return suffix

    @property
    def id(self) -> str:
        layer = f"l{self.layers[0]}" if len(self.layers) == 1 else "all"
        return f"{self.request}/{layer}/s{self.shard}{self.suffix}"

    def payload(self) -> dict:
        payload = {"transfer_id": self.id, "shard": self.shard, "bytes": self.nbytes,
                   "chunk_index": self.chunk, "chunk_count": self.chunks, "offset_bytes": self.offset}
        if self.range_offset is not None:
            payload["range_offset_bytes"] = self.range_offset
        return payload


def split_layer_transfer(
    request: str, source: KvObject, *, offset: int, nbytes: int, block_bytes: int | None,
) -> Iterator[KvTransfer]:
    """Split one written range into network blocks while preserving shard offsets."""
    limit = block_bytes or nbytes
    chunks = (nbytes + limit - 1) // limit
    range_offset = offset if offset or nbytes != source.bytes else None
    end = offset + nbytes
    for chunk, start in enumerate(range(offset, end, limit)):
        yield KvTransfer(request, (source.layer,), source.shard, min(limit, end - start),
                         chunk=chunk, chunks=chunks, offset=start, range_offset=range_offset)
