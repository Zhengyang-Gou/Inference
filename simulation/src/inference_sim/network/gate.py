"""KV start gate with FIFO and per-hop budget admission.

The gate controls startup. Active flows continue sharing bandwidth according
to the network engine.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import Callable, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError
from .budget import Budget, GatePolicy, compute_budget, compute_kv_budget
from .observer import NetworkObserver, PathStat

__all__ = ["PENDING", "ACTIVE", "DONE", "CANCELLED", "KvBlock", "GateDecision", "KvStartGate"]

PENDING = "pending"
ACTIVE = "active"
DONE = "done"
CANCELLED = "cancelled"


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(slots=True)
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
    path_budgets: tuple[Budget, ...] = ()

    def to_document(self) -> dict:
        document = {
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
        if self.path_budgets:
            document["path_budgets"] = [budget.to_document() for budget in self.path_budgets]
        return document


class KvStartGate:
    """Admit pending KV while accounting for its full path.

    FIFO holds the head and enforces the configured concurrency cap.
    Installing a budget orderer enables batch admission by per-hop capacity.
    """

    def __init__(
        self,
        observer: NetworkObserver,
        policy: GatePolicy,
        *,
        on_start: Callable[[KvBlock], None],
        orderer: Callable[[Sequence[KvBlock], int], Sequence[KvBlock]] | None = None,
        collect_details: bool = True,
    ) -> None:
        self.observer = observer
        self.policy = policy
        self._on_start = on_start
        self._collect_details = collect_details
        self._decision_counts: Counter[str] = Counter()
        self._admission_passes = 0
        self._admission_total_ns = 0
        self._admission_max_ns = 0
        self._orderer = orderer
        self._budget_orderer: Callable[
            [Sequence[KvBlock], int, Mapping[tuple[str, str], Budget]], Sequence[KvBlock]
        ] | None = None
        self._ranking_state: Callable[[Mapping[str, int]], object] | None = None
        self._waiting_hops: Counter[tuple[str, str]] = Counter()
        self._waiting_requests: Counter[str] = Counter()
        self._budget_stamp: tuple[int, int] | None = None
        self._budget_cache: dict[tuple[str, str], Budget] = {}
        self._blocked_poll: tuple[tuple[int, int], object] | None = None
        self._skipped_unchanged_polls = 0
        self._granted_total: dict[str, int] = {}
        self._admission_ns: list[int] = []
        self._queue: list[KvBlock] = []
        self._blocks: dict[str, KvBlock] = {}
        self._submitted_count = 0
        self._granted_count = 0
        self._active_count = 0
        self._granted: dict[str, int] = {}
        self._active: dict[str, int] = {}
        self._decisions: list[GateDecision] = []
        self._seq = 0
        self._decision_seq = 0
        self._polling = False

    def set_orderer(self, orderer: Callable[[Sequence[KvBlock], int], Sequence[KvBlock]]) -> None:
        """Install a ranking hook (stage J); it never admits anything itself."""

        self._orderer = orderer

    def set_budget_orderer(
        self,
        orderer: Callable[
            [Sequence[KvBlock], int, Mapping[tuple[str, str], Budget]], Sequence[KvBlock]
        ],
        *,
        ranking_state: Callable[[Mapping[str, int]], object] | None = None,
    ) -> None:
        self._budget_orderer = orderer
        self._ranking_state = ranking_state
        self._waiting_hops = Counter(hop for block in self._queue for hop in block.hops)
        self._waiting_requests = Counter(block.request for block in self._queue)
        self._blocked_poll = None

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
        self._submitted_count += 1
        self._blocks[block.id] = block
        self._queue.append(block)
        if self._budget_orderer is not None:
            self._waiting_hops.update(block.hops)
            self._waiting_requests[block.request] += 1
            self._blocked_poll = None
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
            if self._budget_orderer is not None:
                return self._poll_by_budget(now_ns)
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
                self._grant(block, budget, budgets, now_ns)
                self._record(now_ns, block, budget, active + 1, True, "granted")
                started.append(block)
                self._on_start(block)
            return started
        finally:
            self._polling = False

    def _poll_by_budget(self, now_ns: int) -> list[KvBlock]:
        if not self._queue:
            return []
        started_at = perf_counter_ns()
        revision = getattr(self.observer, "network_revision", None)
        stamp = (now_ns, revision) if revision is not None else None
        if stamp is None or stamp != self._budget_stamp:
            self._budget_cache.clear()
            self._budget_stamp = stamp
        ranking_state = self._ranking_state if stamp is not None and not self._collect_details else None
        if ranking_state is not None and self._blocked_poll is not None:
            blocked_stamp, blocked_state = self._blocked_poll
            if stamp == blocked_stamp and ranking_state(self._waiting_requests) == blocked_state:
                self._skipped_unchanged_polls += 1
                return []
        self._blocked_poll = None

        budgets = {}
        cache = self._budget_cache
        uncached: list[tuple[str, str]] = []
        for hop in self._waiting_hops:
            budget = cache.get(hop)
            if budget is None:
                uncached.append(hop)
            else:
                budgets[hop] = budget
        if uncached:
            policy = self.policy
            granted_total = self._granted_total
            for hop, stat in zip(uncached, self.observer.observe_kv_batch(uncached)):
                key = f"{hop[0]}->{hop[1]}"
                budget = compute_kv_budget(key, stat, policy, granted_total.get(key, 0))
                cache[hop] = budget
                budgets[hop] = budget

        waiting, started = [], []
        blocked = 0
        collect = self._collect_details
        rejected_min_bytes: dict[tuple[tuple[str, str], ...], int] = {}
        for block in self._budget_orderer(self._queue, now_ns, budgets):
            if not collect:
                failed_size = rejected_min_bytes.get(block.hops)
                if failed_size is not None and block.nbytes >= failed_size:
                    blocked += 1
                    waiting.append(block)
                    continue
            path = tuple(budgets[hop] for hop in block.hops)
            budget = path[0]
            for item in path[1:]:
                if (item.available_bytes < budget.available_bytes
                        or (item.available_bytes == budget.available_bytes and item.bottleneck < budget.bottleneck)):
                    budget = item
            if block.nbytes > budget.available_bytes:
                if collect:
                    active = max(self._active.get(item.bottleneck, 0) for item in path)
                    self._record(now_ns, block, budget, active, False, "budget exhausted", path)
                else:
                    blocked += 1
                    prev = rejected_min_bytes.get(block.hops)
                    if prev is None or block.nbytes < prev:
                        rejected_min_bytes[block.hops] = block.nbytes
                waiting.append(block)
                continue
            active = max(self._active.get(item.bottleneck, 0) for item in path)
            self._grant(block, budget, path, now_ns)
            self._forget_waiting(block)
            for hop, item in zip(block.hops, path):
                key = item.bottleneck
                self._granted_total[key] = self._granted_total.get(key, 0) + block.nbytes
                cache.pop(hop, None)
                budgets[hop] = replace(
                    item, granted_bytes=item.granted_bytes + block.nbytes,
                    available_bytes=item.available_bytes - block.nbytes,
                )
            self._record(now_ns, block, budget, active + 1, True, "granted", path)
            started.append(block)
        self._queue = waiting
        if blocked:
            self._decision_seq += blocked
            self._decision_counts["budget exhausted"] += blocked
        if not started and ranking_state is not None and stamp is not None:
            self._blocked_poll = stamp, ranking_state(self._waiting_requests)
        elapsed = perf_counter_ns() - started_at
        if self._collect_details:
            self._admission_ns.append(elapsed)
        else:
            self._admission_passes += 1
            self._admission_total_ns += elapsed
            self._admission_max_ns = max(self._admission_max_ns, elapsed)
        for block in started:
            self._on_start(block)
        return started

    def _forget_waiting(self, block: KvBlock) -> None:
        for hop in block.hops:
            self._waiting_hops[hop] -= 1
            if not self._waiting_hops[hop]:
                del self._waiting_hops[hop]
        self._waiting_requests[block.request] -= 1
        if not self._waiting_requests[block.request]:
            del self._waiting_requests[block.request]

    def _grant(self, block: KvBlock, budget: Budget, path: Sequence[Budget], now_ns: int) -> None:
        block.state = ACTIVE
        block.start_ns = now_ns
        block.bottleneck = budget.bottleneck
        self._granted_count += 1
        self._active_count += 1
        for item in path:
            key = item.bottleneck
            self._granted[key] = self._granted.get(key, 0) + block.nbytes
            self._active[key] = self._active.get(key, 0) + 1

    def _record(
        self,
        now_ns: int,
        block: KvBlock,
        budget: Budget,
        active: int,
        granted: bool,
        reason: str,
        path_budgets: tuple[Budget, ...] = (),
    ) -> None:
        self._decision_seq += 1
        if not self._collect_details:
            self._decision_counts[reason] += 1
            return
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
                path_budgets=path_budgets,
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
        self._active_count -= 1
        if not self._collect_details:
            self._blocks.pop(block_id, None)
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
        if self._budget_orderer is not None:
            self._forget_waiting(block)
            self._blocked_poll = None
        block.state = CANCELLED
        if not self._collect_details:
            self._blocks.pop(block_id, None)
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
            "submitted": self._submitted_count,
            "granted": self._granted_count,
            "waiting": len(self._queue),
            "active": self._active_count,
            "decisions": self._decision_seq,
            "granted_bytes": self.granted_bytes(),
            "ordered": self._orderer is not None or self._budget_orderer is not None,
        }

    def to_document(self) -> dict:
        policy = self.policy.to_document()
        if self._budget_orderer is not None:
            policy["max_concurrent_flows"] = None
        document = {
            "policy": policy,
            "stats": self.stats(),
            "blocks": [block.to_document() for block in self.blocks] if self._collect_details else [],
            "decisions": [decision.to_document() for decision in self._decisions],
        }
        if not self._collect_details:
            document["decision_counts"] = dict(self._decision_counts)
            if self._budget_orderer is not None:
                document["skipped_unchanged_polls"] = self._skipped_unchanged_polls
                document["admission_passes"] = {
                    "count": self._admission_passes,
                    "total_wall_ns": self._admission_total_ns,
                    "max_wall_ns": self._admission_max_ns,
                }
        elif self._budget_orderer is not None:
            document["admission_pass_wall_ns"] = list(self._admission_ns)
        return document
