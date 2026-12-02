"""Reusable, all-layer prefix blocks in GPU-local HBM."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import blake2b
from itertools import islice

from ..resources import MemoryLedger
from .catalog import KvGeometry

Key = bytes


@dataclass
class CachedBlock:
    reservation_id: str
    nbytes: int
    refcount: int = 0


class LocalPrefixCache:
    def __init__(self, ledger: MemoryLedger, geometry: KvGeometry, block_tokens: int) -> None:
        if type(block_tokens) is not int or block_tokens <= 0:
            raise ValueError("prefix block size must be a positive integer")
        self.ledger = ledger
        self.block_tokens = block_tokens
        self.block_bytes = block_tokens * geometry.token_bytes()
        self.blocks: dict[str, dict[Key, CachedBlock]] = defaultdict(dict)
        self.lru: dict[str, OrderedDict[Key, None]] = defaultdict(OrderedDict)
        self.evictable_bytes: dict[str, int] = defaultdict(int)
        self.holders: dict[tuple[str, str], list[Key]] = {}
        self.evictions = 0
        self.evicted_bytes = 0
        self.insertions = 0

    def _chain_keys(self, prefix_hashes: tuple[int, ...], max_tokens: int) -> Iterator[Key]:
        parent = bytes(16)
        for block_hash in islice(prefix_hashes, max(0, max_tokens) // self.block_tokens):
            encoded = block_hash.to_bytes(max(1, (block_hash.bit_length() + 7) // 8), "big")
            parent = blake2b(parent + encoded, digest_size=16).digest()
            yield parent

    def chain_keys(self, prefix_hashes: tuple[int, ...], *, max_tokens: int) -> tuple[Key, ...]:
        return tuple(self._chain_keys(prefix_hashes, max_tokens))

    def match_prefix(
        self, domain: str, prefix_hashes: tuple[int, ...], *, max_tokens: int,
    ) -> tuple[int, tuple[Key, ...]]:
        blocks = self.blocks.get(domain, {})
        matched = []
        for key in self._chain_keys(prefix_hashes, max_tokens):
            if key not in blocks:
                break
            matched.append(key)
        return len(matched) * self.block_tokens, tuple(matched)

    def _pin(self, domain: str, key: Key, block: CachedBlock, holder_id: str) -> None:
        if block.refcount == 0:
            del self.lru[domain][key]
            self.evictable_bytes[domain] -= block.nbytes
        block.refcount += 1
        self.holders.setdefault((domain, holder_id), []).append(key)

    def pin_blocks(self, domain: str, keys: Iterable[Key], holder_id: str) -> int:
        """Acquire one reference per key for this holder and return newly pinned tokens."""
        keys = dict.fromkeys(keys)
        blocks = self.blocks.get(domain, {})
        # Resolve the entire set before changing any reference counts.
        matches = [(key, blocks[key]) for key in keys]
        held = set(self.holders.get((domain, holder_id), ()))
        pinned = 0
        for key, block in matches:
            if key not in held:
                self._pin(domain, key, block, holder_id)
                pinned += self.block_tokens
        return pinned

    def unpin_blocks(self, domain: str, holder_id: str) -> None:
        for key in self.holders.pop((domain, holder_id), ()):
            block = self.blocks[domain][key]
            block.refcount -= 1
            if block.refcount == 0:
                self.lru[domain][key] = None
                self.evictable_bytes[domain] += block.nbytes

    def evict_for(self, domain: str, needed_bytes: int) -> int:
        """Release the oldest idle blocks until the reservation fits, if possible."""
        state = self.ledger.domain(domain)
        idle = self.lru[domain]
        freed = 0
        while idle and state.free_bytes < needed_bytes:
            key, _ = idle.popitem(last=False)
            block = self.blocks[domain].pop(key)
            self.ledger.release(block.reservation_id, reason="prefix cache evict")
            self.evictable_bytes[domain] -= block.nbytes
            self.evictions += 1
            freed += block.nbytes
        self.evicted_bytes += freed
        return freed

    def insert_blocks(self, domain: str, keys: Iterable[Key], *, holder_id: str | None = None) -> int:
        """Retain as many blocks as fit and return the number of new allocations."""
        blocks = self.blocks[domain]
        idle = self.lru[domain]
        held = set(self.holders.get((domain, holder_id), ()))
        inserted = 0
        for key in dict.fromkeys(keys):
            block = blocks.get(key)
            if block is None:
                self.evict_for(domain, self.block_bytes)
                if self.ledger.domain(domain).free_bytes < self.block_bytes:
                    continue
                reservation = self.ledger.reserve(domain, self.block_bytes, "prefix cache", note="all-layer block")
                self.ledger.commit(reservation.id)
                block = blocks[key] = CachedBlock(reservation.id, self.block_bytes)
                idle[key] = None
                self.evictable_bytes[domain] += self.block_bytes
                inserted += 1
            if holder_id is not None and key not in held:
                self._pin(domain, key, block, holder_id)
            elif key in idle:
                idle.move_to_end(key)
        self.insertions += inserted
        return inserted

    def evictable_bytes_of(self, domain: str) -> int:
        return self.evictable_bytes.get(domain, 0)

    def stats(self) -> dict[str, int]:
        return {
            "evictions": self.evictions,
            "evicted_bytes": self.evicted_bytes,
            "insertions": self.insertions,
            "evictable_bytes": sum(self.evictable_bytes.values()),
        }
