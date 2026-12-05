"""Reusable, all-layer prefix blocks in GPU-local HBM."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import islice

from ..resources import MemoryLedger
from .catalog import KvGeometry

Key = bytes


def iter_prefix_chain_keys(
    prefix_hashes: tuple[int, ...], block_tokens: int, max_tokens: int,
) -> Iterator[Key]:
    parent = bytes(16)
    for block_hash in islice(prefix_hashes, max(0, max_tokens) // block_tokens):
        encoded = block_hash.to_bytes(max(1, (block_hash.bit_length() + 7) // 8), "big")
        parent = blake2b(parent + encoded, digest_size=16).digest()
        yield parent


@dataclass
class CachedBlock:
    reservation_id: str
    nbytes: int
    refcount: int = 0
    parent: Key | None = None
    children: set[Key] = field(default_factory=set)
    pinned_descendants: int = 0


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

    def chain_keys(self, prefix_hashes: tuple[int, ...], *, max_tokens: int) -> tuple[Key, ...]:
        return tuple(iter_prefix_chain_keys(prefix_hashes, self.block_tokens, max_tokens))

    def match_prefix(
        self, domain: str, prefix_hashes: tuple[int, ...], *, max_tokens: int,
        evicted: Iterable[Key] = (),
    ) -> tuple[int, tuple[Key, ...]]:
        blocks = self.blocks.get(domain, {})
        matched = []
        for key in iter_prefix_chain_keys(prefix_hashes, self.block_tokens, max_tokens):
            if key in evicted or key not in blocks:
                break
            matched.append(key)
        return len(matched) * self.block_tokens, tuple(matched)

    def reclaimable_pin_keys(self, domain: str, keys: Iterable[Key], *, already_projected=()) -> set[Key]:
        """Find newly non-evictable keys, including ancestors of each pin."""
        blocks = self.blocks.get(domain, {})
        visited: set[Key] = set()
        charged: set[Key] = set()
        for key in keys:
            while key is not None and key not in visited:
                visited.add(key)
                block = blocks[key]
                if key not in already_projected and block.refcount == 0 and block.pinned_descendants == 0:
                    charged.add(key)
                key = block.parent
        return charged

    def _change_descendant_pins(self, domain: str, parent: Key | None, change: int) -> None:
        # An idle ancestor can be reclaimed only after every descendant can be reclaimed.
        blocks = self.blocks[domain]
        while parent is not None:
            block = blocks[parent]
            reclaimable = not (block.refcount or block.pinned_descendants)
            block.pinned_descendants += change
            now_reclaimable = not (block.refcount or block.pinned_descendants)
            self.evictable_bytes[domain] += (now_reclaimable - reclaimable) * block.nbytes
            parent = block.parent

    def _pin(self, domain: str, key: Key, block: CachedBlock, holder_id: str) -> None:
        if block.refcount == 0:
            del self.lru[domain][key]
            if not block.pinned_descendants:
                self.evictable_bytes[domain] -= block.nbytes
            self._change_descendant_pins(domain, block.parent, 1)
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
                if not block.pinned_descendants:
                    self.evictable_bytes[domain] += block.nbytes
                self._change_descendant_pins(domain, block.parent, -1)

    def evict_for(self, domain: str, needed_bytes: int) -> int:
        """Release the oldest idle leaves until the reservation fits, if possible."""
        return self._evict_for(domain, needed_bytes, protected=None)

    def eviction_candidate(self, domain: str, *, protected=None, pinned=(), evicted=()) -> Key | None:
        blocks = self.blocks.get(domain, {})
        return next((
            key for key in self.lru.get(domain, ())
            if key != protected and key not in pinned and key not in evicted
            and all(child in evicted for child in blocks[key].children)
        ), None)

    def _evict_for(self, domain: str, needed_bytes: int, *, protected: Key | None) -> int:
        state = self.ledger.domain(domain)
        idle = self.lru[domain]
        blocks = self.blocks[domain]
        freed = 0
        while idle and state.free_bytes < needed_bytes:
            key = self.eviction_candidate(domain, protected=protected)
            if key is None:
                break
            del idle[key]
            block = blocks.pop(key)
            if block.parent is not None:
                blocks[block.parent].children.remove(key)
            self.ledger.release(block.reservation_id, reason="prefix cache evict")
            self.evictable_bytes[domain] -= block.nbytes
            self.evictions += 1
            freed += block.nbytes
        self.evicted_bytes += freed
        return freed

    def insert_blocks(self, domain: str, keys: Iterable[Key], *, holder_id: str | None = None) -> int:
        """Retain a reachable prefix of the ordered chain and count new allocations."""
        blocks = self.blocks[domain]
        idle = self.lru[domain]
        held = set(self.holders.get((domain, holder_id), ()))
        inserted = 0
        parent = None
        for key in dict.fromkeys(keys):
            block = blocks.get(key)
            if block is None:
                self._evict_for(domain, self.block_bytes, protected=parent)
                if self.ledger.domain(domain).free_bytes < self.block_bytes:
                    break
                reservation = self.ledger.reserve(domain, self.block_bytes, "prefix cache", note="all-layer block")
                self.ledger.commit(reservation.id)
                block = blocks[key] = CachedBlock(reservation.id, self.block_bytes, parent=parent)
                if parent is not None:
                    blocks[parent].children.add(key)
                idle[key] = None
                self.evictable_bytes[domain] += self.block_bytes
                inserted += 1
            elif parent is not None and block.parent != parent:
                # A formerly independent entry can now be attached to its known prefix.
                ancestor = parent
                while ancestor is not None and ancestor != key:
                    ancestor = blocks[ancestor].parent
                if block.parent is not None or ancestor == key:
                    raise ValueError("inconsistent prefix chain")
                block.parent = parent
                blocks[parent].children.add(key)
                pinned = int(block.refcount > 0) + block.pinned_descendants
                if pinned:
                    self._change_descendant_pins(domain, parent, pinned)
            if holder_id is not None and key not in held:
                self._pin(domain, key, block, holder_id)
            elif key in idle:
                idle.move_to_end(key)
            parent = key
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
