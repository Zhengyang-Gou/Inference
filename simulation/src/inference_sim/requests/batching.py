"""Batch selection for each shared Attention/EP instance."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace

from ..config import EpBatchingConfig, InstanceConfig, MoeConfig
from ..execution import BatchSpec
from ..execution.experts import max_ep_rank_factor
from .state import RequestRecord


def _expert_bound(tokens: int, moe: MoeConfig, ep_size: int) -> int:
    """Conservatively bound a chunk's assignments on the busiest expert rank."""
    if tokens == 0:
        return 0
    cycles = (tokens * moe.top_k + moe.experts - 1) // moe.experts
    base_bound = cycles * (moe.experts // ep_size)
    if getattr(moe, "routing_mode", "scattered") == "legacy_cyclic":
        return base_bound
    factor = max_ep_rank_factor(moe, ep_size) * 1.15
    return max(1, int(base_bound * factor + 0.999999))


def _max_tokens_for_expert_budget(
    rem_budget: int, moe: MoeConfig, ep_size: int, upper_tokens: int,
) -> int:
    low, high = 0, upper_tokens
    while low < high:
        mid = (low + high + 1) // 2
        if _expert_bound(mid, moe, ep_size) <= rem_budget:
            low = mid
        else:
            high = mid - 1
    return low


def _prefill_chunk(record: RequestRecord, member: BatchSpec, tokens: int) -> BatchSpec:
    context = record.prompt_tokens - member.tokens + tokens
    return replace(
        member,
        tokens=tokens,
        context_tokens=context,
        final_prefill_chunk=(context == record.prompt_tokens),
    )


@dataclass
class EpBatchQueue:
    continuations: deque[tuple[RequestRecord, BatchSpec]] = field(default_factory=deque)
    pending: deque[tuple[RequestRecord, BatchSpec]] = field(default_factory=deque)
    sequence: int = 0
    running: bool = False
    scheduled: bool = False

    def enqueue(self, record: RequestRecord, batch: BatchSpec, *, continuation: bool = False) -> None:
        if continuation:
            self.continuations.append((record, batch))
        else:
            self.pending.append((record, batch))

    @property
    def has_pending(self) -> bool:
        return bool(self.continuations or self.pending)

    def take_batch(
        self,
        instance: InstanceConfig,
        config: EpBatchingConfig,
        moe: MoeConfig,
        *,
        expert_limit: int | None = None,
    ) -> list[tuple[RequestRecord, BatchSpec]]:
        """Select one wave and leave deferred requests in order."""
        if instance.role == "prefill":
            request_limit = config.prefill_requests_per_rank
            token_budget = config.prefill_tokens_per_rank
            if token_budget is not None and expert_limit is not None:
                return self._take_bounded_prefill(
                    token_budget, request_limit, moe, instance.parallel.ep, expert_limit,
                )
        else:
            request_limit = config.decode_requests_per_rank
            token_budget = None

        selected = []
        requests_by_rank: Counter[int] = Counter()
        tokens_by_rank: Counter[int] = Counter()
        expert_budget = 0
        for bucket in (self.continuations, self.pending):
            for _ in range(len(bucket)):
                record, member = bucket.popleft()
                if record.terminal:
                    continue
                rank = member.attention_rank
                tokens = member.tokens
                if token_budget is not None:
                    tokens = min(tokens, token_budget - tokens_by_rank[rank])
                if tokens == 0 or requests_by_rank[rank] >= request_limit:
                    bucket.append((record, member))
                    continue
                if expert_limit is not None:
                    bound = _expert_bound(tokens, moe, instance.parallel.ep)
                    if selected and expert_budget + bound > expert_limit:
                        bucket.append((record, member))
                        continue
                    expert_budget += bound
                if token_budget is not None:
                    member = _prefill_chunk(record, member, tokens)
                    tokens_by_rank[rank] += tokens
                requests_by_rank[rank] += 1
                selected.append((record, member))
        return selected

    def _take_bounded_prefill(
        self, token_budget: int, request_limit: int, moe: MoeConfig, ep_size: int, expert_limit: int,
    ) -> list[tuple[RequestRecord, BatchSpec]]:
        buckets = (self.continuations, self.pending)
        entries = [
            (bucket_index, record, member)
            for bucket_index, bucket in enumerate(buckets)
            for record, member in bucket
            if not record.terminal
        ]
        if not entries:
            for bucket in buckets:
                bucket.clear()
            return []

        by_rank: dict[int, deque[int]] = defaultdict(deque)
        for index, (_, _, member) in enumerate(entries):
            by_rank[member.attention_rank].append(index)
        active_ranks = sorted(by_rank)
        rank_count = len(active_ranks)
        total_safe_tokens = _max_tokens_for_expert_budget(expert_limit, moe, ep_size, token_budget * rank_count)
        fair_cap = min(token_budget, max(1, total_safe_tokens // rank_count))

        selected: dict[int, int] = {}
        selected_requests: set[str] = set()
        partial_by_rank: dict[int, int] = {}
        requests_by_rank: Counter[int] = Counter()
        tokens_by_rank: Counter[int] = Counter()
        expert_budget = 0

        def fill_rank(rank: int, cap: int, limit: int) -> bool:
            nonlocal expert_budget
            room = cap - tokens_by_rank[rank]
            if room <= 0:
                return False
            index = partial_by_rank.get(rank)
            if index is None:
                if not by_rank[rank] or requests_by_rank[rank] >= request_limit:
                    return False
                index = by_rank[rank][0]
                if entries[index][1].id in selected_requests:
                    return False

            _, record, member = entries[index]
            previous = selected.get(index, 0)
            upper = min(member.tokens, previous + room)
            old_bound = _expert_bound(previous, moe, ep_size)
            available = limit - expert_budget + old_bound
            bound = _expert_bound(upper, moe, ep_size)
            if bound > available:
                upper = _max_tokens_for_expert_budget(available, moe, ep_size, upper)
                bound = _expert_bound(upper, moe, ep_size)
            if upper <= previous:
                return False

            if previous == 0:
                by_rank[rank].popleft()
                selected_requests.add(record.id)
                requests_by_rank[rank] += 1
            selected[index] = upper
            tokens_by_rank[rank] += upper - previous
            expert_budget += bound - old_bound
            if upper < member.tokens:
                partial_by_rank[rank] = index
            else:
                partial_by_rank.pop(rank, None)
            return True

        # Per-request rounding can cost more than bounding the combined tokens.
        # Leave room for each later active rank to start when the table allows it.
        minimum = _expert_bound(1, moe, ep_size)
        reserve = minimum if minimum * rank_count <= expert_limit else 0
        for index, rank in enumerate(active_ranks):
            limit = expert_limit - reserve * (rank_count - index - 1)
            while fill_rank(rank, fair_cap, limit):
                pass

        # Reuse any unspent quota. Extend the selected chunk in place before
        # looking at the next request from this rank.
        while True:
            progress = False
            for rank in active_ranks:
                progress |= fill_rank(rank, token_budget, expert_limit)
            if not progress:
                break

        # Reconstruct both queues from the original order. The executor still
        # receives selected continuations before selected pending requests.
        wave = []
        deferred = ([], [])
        for index, (bucket_index, record, member) in enumerate(entries):
            if index in selected:
                wave.append((record, _prefill_chunk(record, member, selected[index])))
            else:
                deferred[bucket_index].append((record, member))
        for bucket, waiting in zip(buckets, deferred):
            bucket.clear()
            bucket.extend(waiting)
        return wave
