"""Batch selection for each shared Attention/EP instance."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field, replace

from ..config import EpBatchingConfig, InstanceConfig, MoeConfig
from ..execution import BatchSpec
from ..execution.experts import max_ep_rank_factor
from .state import RequestRecord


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
        """Scan the current queue once and leave deferred requests in order."""
        if instance.role == "prefill":
            request_limit = config.prefill_requests_per_rank
            token_budget = config.prefill_tokens_per_rank
        else:
            request_limit = config.decode_requests_per_rank
            token_budget = None

        selected = []
        requests_by_rank: Counter[int] = Counter()
        tokens_by_rank: Counter[int] = Counter()
        experts_per_rank = moe.experts // instance.parallel.ep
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
                    # Account for worst-layer Zipf skew + sampling margin so the busiest rank stays in-table.
                    cycles = (tokens * moe.top_k + moe.experts - 1) // moe.experts
                    base_bound = cycles * experts_per_rank
                    if getattr(moe, "routing_mode", "scattered") == "legacy_cyclic":
                        bound = base_bound
                    else:
                        factor = max_ep_rank_factor(moe, instance.parallel.ep) * 1.15
                        bound = max(1, int(base_bound * factor + 0.999999))
                    if selected and expert_budget + bound > expert_limit:
                        bucket.append((record, member))
                        continue
                    expert_budget += bound
                if token_budget is not None:
                    context = record.prompt_tokens - member.tokens + tokens
                    member = replace(
                        member,
                        tokens=tokens,
                        context_tokens=context,
                        final_prefill_chunk=(context == record.prompt_tokens),
                    )
                    tokens_by_rank[rank] += tokens
                requests_by_rank[rank] += 1
                selected.append((record, member))
        return selected
