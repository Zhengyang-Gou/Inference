"""Batch selection for each shared Attention/EP instance."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field, replace

from ..config import EpBatchingConfig, InstanceConfig, MoeConfig
from ..execution import BatchSpec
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
                    # The synthetic cycle may assign a partial extra cycle to this rank.
                    cycles = (tokens * moe.top_k + moe.experts - 1) // moe.experts
                    bound = cycles * experts_per_rank
                    if selected and expert_budget + bound > expert_limit:
                        bucket.append((record, member))
                        continue
                    expert_budget += bound
                if token_budget is not None:
                    context = record.prompt_tokens - member.tokens + tokens
                    member = replace(member, tokens=tokens, context_tokens=context)
                    tokens_by_rank[rank] += tokens
                requests_by_rank[rank] += 1
                selected.append((record, member))
        return selected
