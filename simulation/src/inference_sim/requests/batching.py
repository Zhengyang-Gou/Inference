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
        chunk_cap = None
        if instance.role == "prefill":
            request_limit = config.prefill_requests_per_rank
            token_budget = config.prefill_tokens_per_rank
            chunk_cap = config.prefill_chunk_tokens
        else:
            request_limit = config.decode_requests_per_rank
            token_budget = None

        work_conserving = chunk_cap is not None and token_budget is not None
        if expert_limit is not None and (token_budget is not None or chunk_cap is not None):
            # With only a chunk cap, the request limit gives a finite bound for
            # the expert search. It does not authorize backfill beyond the cap.
            rank_cap = token_budget if token_budget is not None else request_limit * chunk_cap
            return self._take_bounded_prefill(
                rank_cap, request_limit, moe, instance.parallel.ep, expert_limit, chunk_cap,
                work_conserving=work_conserving,
            )

        selected = []
        selected_requests = set()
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
                if chunk_cap is not None:
                    if record.id in selected_requests:
                        bucket.append((record, member))
                        continue
                    tokens = min(tokens, chunk_cap)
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
                if token_budget is not None or chunk_cap is not None:
                    tokens_by_rank[rank] += tokens
                if chunk_cap is not None:
                    selected_requests.add(record.id)
                requests_by_rank[rank] += 1
                selected.append((record, member, tokens))

        if work_conserving:
            heads = {}
            for bucket in (self.continuations, self.pending):
                for record, member in bucket:
                    heads.setdefault(member.attention_rank, record.id)
            # Rank token budgets are independent in this branch. Traversing the
            # selected members in order preserves each rank's admission order.
            for index, (record, member, tokens) in enumerate(selected):
                rank = member.attention_rank
                head = heads.get(rank)
                if head is not None and head not in selected_requests and requests_by_rank[rank] < request_limit:
                    continue
                extra = min(member.tokens - tokens, token_budget - tokens_by_rank[rank])
                selected[index] = record, member, tokens + extra
                tokens_by_rank[rank] += extra

        if token_budget is not None or chunk_cap is not None:
            return [(record, _prefill_chunk(record, member, tokens)) for record, member, tokens in selected]
        return [(record, member) for record, member, _ in selected]

    def _take_bounded_prefill(
        self, token_budget: int, request_limit: int, moe: MoeConfig, ep_size: int, expert_limit: int,
        chunk_cap: int | None = None, *, work_conserving: bool = False,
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

        def can_admit(rank: int) -> bool:
            waiting = by_rank[rank]
            return (bool(waiting) and requests_by_rank[rank] < request_limit
                    and entries[waiting[0]][1].id not in selected_requests)

        def allocate(rank: int, index: int, cap: int, limit: int, req_cap: int) -> bool:
            nonlocal expert_budget
            previous = selected.get(index, 0)
            upper = min(req_cap, previous + cap - tokens_by_rank[rank])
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
                selected_requests.add(entries[index][1].id)
                requests_by_rank[rank] += 1
            selected[index] = upper
            tokens_by_rank[rank] += upper - previous
            expert_budget += bound - old_bound
            return True

        def fill_rank(rank: int, cap: int, limit: int) -> bool:
            if tokens_by_rank[rank] >= cap:
                return False
            index = partial_by_rank.get(rank)
            if index is None:
                if not can_admit(rank):
                    return False
                index = by_rank[rank][0]
            member = entries[index][2]
            req_cap = min(member.tokens, chunk_cap) if chunk_cap is not None else member.tokens
            if not allocate(rank, index, cap, limit, req_cap):
                return False
            if selected[index] < req_cap:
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

        # Extend a partial chunk up to its request cap before starting the next
        # queued request on that rank with any remaining quota.
        while True:
            progress = False
            for rank in active_ranks:
                progress |= fill_rank(rank, token_budget, expert_limit)
            if not progress:
                break

        if work_conserving:
            refill = defaultdict(deque)
            for index, tokens in selected.items():
                member = entries[index][2]
                if tokens < member.tokens:
                    refill[member.attention_rank].append(index)
            ranks = [
                rank for rank in active_ranks
                if refill[rank] and not can_admit(rank) and tokens_by_rank[rank] < token_budget
            ]
            # Fairly water-fill remaining expert budget across eligible ranks
            # before mopping up any indivisible residual.
            while len(ranks) > 1:
                per_rank_expert = (expert_limit - expert_budget) // len(ranks)
                if per_rank_expert <= 0:
                    break
                progress = False
                next_ranks = []
                for rank in ranks:
                    rank_limit = min(expert_limit, expert_budget + per_rank_expert)
                    while refill[rank] and tokens_by_rank[rank] < token_budget:
                        index = refill[rank][0]
                        if not allocate(rank, index, token_budget, rank_limit, entries[index][2].tokens):
                            break
                        progress = True
                        if selected[index] >= entries[index][2].tokens:
                            refill[rank].popleft()
                        else:
                            break
                    if refill[rank] and tokens_by_rank[rank] < token_budget:
                        next_ranks.append(rank)
                ranks = next_ranks
                if not progress:
                    break

            queue_ranks = deque(ranks)
            while queue_ranks:
                rank = queue_ranks.popleft()
                index = refill[rank].popleft()
                allocate(rank, index, token_budget, expert_limit, entries[index][2].tokens)
                # Both remaining budgets are nonincreasing. The member just
                # examined cannot grow further in a later turn.
                if refill[rank] and tokens_by_rank[rank] < token_budget:
                    queue_ranks.append(rank)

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
