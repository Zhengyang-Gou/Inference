"""FIFO KV start gate.

The gate decides only *whether a not-yet-started KV block may start now*.  It
cannot slow a flow that is already moving: flowSim keeps its fair share whatever
the controller thinks.  That is why every decision is recorded with the numbers
it was made from, and why the gate never claims to reserve bandwidth.

Order is strictly first-in-first-out: a block that does not fit holds the queue,
so the recorded start order equals the arrival order and a policy change cannot
silently reorder transfers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError
from .budget import Budget, GatePolicy, compute_budget
from .observer import NetworkObserver, PathStat

__all__ = ["PENDING", "ACTIVE", "DONE", "CANCELLED", "KvBlock", "GateDecision", "KvStartGate"]

PENDING = "pending"
ACTIVE = "active"
DONE = "done"
CANCELLED = "cancelled"


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass
class KvBlock:
    id: str
    request: str
    layer: int
    shard: int
    nbytes: int
    hops: tuple[tuple[str, str], ...]
    arrival_ns: int
    state: str = PENDING
    start_ns: int | None = None
    finish_ns: int | None = None
    seq: int = 0
    bottleneck: str | None = None

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "request": self.request,
            "layer": self.layer,
            "shard": self.shard,
            "bytes": self.nbytes,
            "hops": [f"{src}->{dst}" for src, dst in self.hops],
            "arrival_ns": self.arrival_ns,
            "state": self.state,
            "start_ns": self.start_ns,
            "finish_ns": self.finish_ns,
            "seq": self.seq,
            "bottleneck": self.bottleneck,
        }


@dataclass
class GateDecision:
    seq: int
    at_ns: int
    block: str
    bottleneck: str
    free_milli: int
    usable_bytes: int
    observed_in_flight: int
    granted_bytes: int
    available_bytes: int
    requested_bytes: int
    active_flows: int
    granted: bool
    reason: str

    def to_document(self) -> dict:
        return {
            "seq": self.seq,
            "at_ns": self.at_ns,
            "block": self.block,
            "bottleneck": self.bottleneck,
            "free_milli_bytes_per_ns": self.free_milli,
            "usable_bytes": self.usable_bytes,
            "observed_in_flight": self.observed_in_flight,
            "granted_bytes": self.granted_bytes,
            "available_bytes": self.available_bytes,
            "requested_bytes": self.requested_bytes,
            "active_flows": self.active_flows,
            "granted": self.granted,
            "reason": self.reason,
        }


class KvStartGate:
    """FIFO admission with a per-bottleneck byte budget and a concurrency cap.

    An optional *orderer* (stage J) may rank the pending queue before each
    admission pass.  The orderer only changes which pending block is at the
    head; admission, budget accounting and the "non-fitting head holds the
    queue" rule are unchanged, and a block that already started is never
    touched by it.  Without an orderer the queue is strictly FIFO, which is
    the stage H behaviour.
    """

    def __init__(
        self,
        observer: NetworkObserver,
        policy: GatePolicy,
        *,
        on_start: Callable[[KvBlock], None],
        orderer: Callable[[Sequence[KvBlock], int], Sequence[KvBlock]] | None = None,
    ) -> None:
        self.observer = observer
        self.policy = policy
        self._on_start = on_start
        self._orderer = orderer
        self._queue: list[KvBlock] = []
        self._blocks: dict[str, KvBlock] = {}
        self._granted: dict[str, int] = {}
        self._active: dict[str, int] = {}
        self._decisions: list[GateDecision] = []
        self._seq = 0
        self._decision_seq = 0
        self._polling = False

    def set_orderer(self, orderer: Callable[[Sequence[KvBlock], int], Sequence[KvBlock]]) -> None:
        """Install a ranking hook (stage J); it never admits anything itself."""

        self._orderer = orderer

    def set_start_handler(self, handler: Callable[[KvBlock], None]) -> None:
        """Install the callback that actually submits a granted block."""

        self._on_start = handler

    # ------------------------------------------------------------------ #
    # Queue
    # ------------------------------------------------------------------ #

    def submit(self, block: KvBlock) -> None:
        if block.id in self._blocks:
            raise SimulationError(
                [_diag(ErrorCode.NET_DUPLICATE_BLOCK, "network.block", "duplicate KV block", block.id)]
            )
        if block.nbytes <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_POLICY,
                        "network.block.bytes",
                        "block size must be positive",
                        repr(block.nbytes),
                    )
                ]
            )
        if not block.hops:
            raise SimulationError(
                [_diag(ErrorCode.NET_INVALID_PATH, "network.block.hops", "block has no path", block.id)]
            )
        self._seq += 1
        block.seq = self._seq
        self._blocks[block.id] = block
        self._queue.append(block)
        self.poll(block.arrival_ns)

    # ------------------------------------------------------------------ #
    # Admission
    # ------------------------------------------------------------------ #

    def poll(self, now_ns: int) -> list[KvBlock]:
        if self._polling:
            # A completion callback may be invoked from inside on_start; the
            # outer poll keeps ownership of the queue.
            return []
        self._polling = True
        started: list[KvBlock] = []
        try:
            if self._orderer is not None and self._queue:
                # Stage J: rank the pending queue; admission below is unchanged.
                self._queue = list(self._orderer(self._queue, now_ns))
            while self._queue:
                block = self._queue[0]
                path = self.observer.path(block.hops)
                budgets = [compute_budget(PathStat((hop,)), self.policy, self._granted,
                                          account_pending=len(path.hops) > 1) for hop in path.hops]
                budget = min(budgets, key=lambda item: (item.available_bytes, item.free_milli, item.bottleneck))
                active = max(self._active.get(item.bottleneck, 0) for item in budgets)
                if active + 1 > self.policy.max_concurrent_flows:
                    limited = next(item for item in budgets if self._active.get(item.bottleneck, 0) == active)
                    self._record(now_ns, block, limited, active, False, "concurrency limit")
                    break
                if block.nbytes > budget.available_bytes:
                    self._record(now_ns, block, budget, active, False, "budget exhausted")
                    break

                self._queue.pop(0)
                block.state = ACTIVE
                block.start_ns = now_ns
                block.bottleneck = budget.bottleneck
                for item in budgets:
                    key = item.bottleneck
                    self._granted[key] = self._granted.get(key, 0) + block.nbytes
                    self._active[key] = self._active.get(key, 0) + 1
                self._record(now_ns, block, budget, active + 1, True, "granted")
                started.append(block)
                self._on_start(block)
            return started
        finally:
            self._polling = False

    def _record(
        self,
        now_ns: int,
        block: KvBlock,
        budget: Budget,
        active: int,
        granted: bool,
        reason: str,
    ) -> None:
        self._decision_seq += 1
        self._decisions.append(
            GateDecision(
                seq=self._decision_seq,
                at_ns=now_ns,
                block=block.id,
                bottleneck=budget.bottleneck,
                free_milli=budget.free_milli,
                usable_bytes=budget.usable_bytes,
                observed_in_flight=budget.observed_in_flight,
                granted_bytes=budget.granted_bytes,
                available_bytes=budget.available_bytes,
                requested_bytes=block.nbytes,
                active_flows=active,
                granted=granted,
                reason=reason,
            )
        )

    # ------------------------------------------------------------------ #
    # Completion / cancel
    # ------------------------------------------------------------------ #

    def complete(self, block_id: str, now_ns: int) -> KvBlock:
        block = self._blocks.get(block_id)
        if block is None:
            raise SimulationError(
                [_diag(ErrorCode.NET_UNKNOWN_BLOCK, "network.block", "unknown KV block", block_id)]
            )
        if block.state != ACTIVE:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_UNKNOWN_BLOCK,
                        "network.block",
                        "only an active block can complete",
                        f"{block_id}: {block.state}",
                    )
                ]
            )
        for src, dst in block.hops:
            key = f"{src}->{dst}"
            self._granted[key] = self._granted[key] - block.nbytes
            self._active[key] = self._active[key] - 1
        block.state = DONE
        block.finish_ns = now_ns
        # Capacity is available again: wake the queue at this instant.
        self.poll(now_ns)
        return block

    def cancel(self, block_id: str) -> KvBlock:
        block = self._blocks.get(block_id)
        if block is None:
            raise SimulationError(
                [_diag(ErrorCode.NET_UNKNOWN_BLOCK, "network.block", "unknown KV block", block_id)]
            )
        if block.state != PENDING:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_UNKNOWN_BLOCK,
                        "network.block",
                        "only a pending block can be cancelled",
                        f"{block_id}: {block.state}",
                    )
                ]
            )
        self._queue = [item for item in self._queue if item.id != block_id]
        block.state = CANCELLED
        return block

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    @property
    def decisions(self) -> tuple[GateDecision, ...]:
        return tuple(self._decisions)

    @property
    def pending(self) -> tuple[KvBlock, ...]:
        return tuple(self._queue)

    @property
    def blocks(self) -> tuple[KvBlock, ...]:
        return tuple(self._blocks[key] for key in sorted(self._blocks))

    def granted_bytes(self) -> dict:
        return dict(sorted(self._granted.items()))

    def stats(self) -> dict:
        return {
            "submitted": len(self._blocks),
            "granted": sum(1 for block in self._blocks.values() if block.state in (ACTIVE, DONE)),
            "waiting": len(self._queue),
            "active": sum(1 for block in self._blocks.values() if block.state == ACTIVE),
            "decisions": len(self._decisions),
            "granted_bytes": self.granted_bytes(),
            "ordered": self._orderer is not None,
        }

    def to_document(self) -> dict:
        return {
            "policy": self.policy.to_document(),
            "stats": self.stats(),
            "blocks": [block.to_document() for block in self.blocks],
            "decisions": [decision.to_document() for decision in self._decisions],
        }
