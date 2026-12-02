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
    from_prefix_cache: bool = False

    @property
    def suffix(self) -> str:
        suffix = "" if self.range_offset is None else f"/p{self.range_offset}"
        if self.chunks > 1:
            suffix += f"/c{self.chunk}"
        return suffix

    @property
    def id(self) -> str:
        layer = f"l{self.layers[0]}" if len(self.layers) == 1 else "all"
        source = "/cached" if self.from_prefix_cache else ""
        return f"{self.request}/{layer}/s{self.shard}{source}{self.suffix}"

    def payload(self) -> dict:
        payload = {"transfer_id": self.id, "shard": self.shard, "bytes": self.nbytes,
                   "chunk_index": self.chunk, "chunk_count": self.chunks, "offset_bytes": self.offset}
        if self.range_offset is not None:
            payload["range_offset_bytes"] = self.range_offset
        if self.from_prefix_cache:
            payload["from_prefix_cache"] = True
        return payload


def split_layer_transfer(
    request: str, source: KvObject, *, offset: int, nbytes: int, block_bytes: int | None,
) -> Iterator[KvTransfer]:
    """Split one written range into network blocks while preserving shard offsets."""
    range_offset = offset if offset or nbytes != source.bytes else None
    yield from _split_range(request, source.layer, source.shard, offset, nbytes, block_bytes, range_offset)


def split_cached_layer_transfer(
    request: str, layer: int, shard: int, *, start_byte: int, end_byte: int, block_bytes: int | None,
) -> Iterator[KvTransfer]:
    """Split a cached range using prompt-relative offsets."""
    yield from _split_range(request, layer, shard, start_byte, end_byte - start_byte,
                            block_bytes, start_byte, from_prefix_cache=True)


def _split_range(
    request: str, layer: int, shard: int, offset: int, nbytes: int, block_bytes: int | None,
    range_offset: int | None, *, from_prefix_cache: bool = False,
) -> Iterator[KvTransfer]:
    if nbytes <= 0:
        return
    limit = block_bytes or nbytes
    chunks = (nbytes + limit - 1) // limit
    end = offset + nbytes
    for chunk, start in enumerate(range(offset, end, limit)):
        yield KvTransfer(request, (layer,), shard, min(limit, end - start), chunk=chunk,
                         chunks=chunks, offset=start, range_offset=range_offset,
                         from_prefix_cache=from_prefix_cache)
