"""Order ready KV by estimated time remaining before its handoff deadline.

The admission gate supplies one budget snapshot per directed link in a pass.
Estimates use known prompt KV, a profile-based first Decode step, and the
usable path rate after collective protection. Before the first token, its
TTFT deadline is the provisional anchor. Once emitted, its timestamp anchors
the ITL deadline. Larger TP groups use a conservative shared-path estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Mapping, Sequence

from ...bridge.clock import UnifiedClock
from ...contracts import Diagnostic, ErrorCode, EventClass, SimulationError
from ...execution.profile import MeasuredComputeProfile
from ...network import Budget, KvBlock, KvStartGate
from ...requests import FixedBindingPipeline

__all__ = ["SloOrderPolicy", "RankingRecord", "SloKvOrderer"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class SloOrderPolicy:
    """Ordering parameters; admission parameters stay in the gate policy."""

    default_ttft_limit_ns: int
    default_itl_limit_ns: int
    poll_interval_ns: int = 1_000_000
    request_limits: Mapping[str, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("default_ttft_limit_ns", "default_itl_limit_ns", "poll_interval_ns"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.NET_INVALID_POLICY,
                            f"policy.{name}",
                            "SLO ordering parameter must be a positive integer",
                            repr(value),
                        )
                    ]
                )

    def limits_of(self, request_id: str) -> tuple[int, int]:
        return self.request_limits.get(
            request_id, (self.default_ttft_limit_ns, self.default_itl_limit_ns)
        )

    def to_document(self) -> dict:
        return {
            "default_ttft_limit_ns": self.default_ttft_limit_ns,
            "default_itl_limit_ns": self.default_itl_limit_ns,
            "poll_interval_ns": self.poll_interval_ns,
            "request_limits": {
                key: list(value) for key, value in sorted(self.request_limits.items())
            },
        }


@dataclass
class RankingRecord:
    at_ns: int
    scores: list[dict]
    order: list[str]
    request_scores: dict[str, dict]
    ordering_wall_ns: int

    def to_document(self) -> dict:
        return {
            "at_ns": self.at_ns,
            "scores": self.scores,
            "order": self.order,
            "request_scores": self.request_scores,
            "ordering_wall_ns": self.ordering_wall_ns,
        }


class SloKvOrderer:
    """Rank admitted candidates by increasing estimated handoff slack."""

    def __init__(
        self,
        *,
        policy: SloOrderPolicy,
        clock: UnifiedClock,
        pipeline: FixedBindingPipeline,
        gate: KvStartGate,
        collect_details: bool = True,
    ) -> None:
        self.policy = policy
        self._clock = clock
        self._pipeline = pipeline
        self._gate = gate
        self._decode_costs: dict[tuple[str, int], int] = {}
        self.rankings: list[RankingRecord] = []
        self.polls = 0
        self._collect_details = collect_details
        self._ranked_polls = 0
        self._ordering_wall_ns = 0
        self._next_wake_ns: int | None = None
        gate.set_budget_orderer(self.order, ranking_state=self._ranking_state)

    def _ranking_state(self, requests: Mapping[str, int]) -> tuple:
        # A pending wake clears this field before polling. That pass still has
        # to schedule the next wake if the queue remains blocked.
        if len(requests) <= 1:
            return (self._next_wake_ns,)
        states = []
        for request_id in requests:
            record = self._pipeline.records[request_id]
            states.append((
                request_id, record.arrival_ns, record.first_token_ns,
                record.decode_instance, record.prompt_tokens,
                self._pipeline.kv_remaining_bytes(record), self.policy.limits_of(request_id),
            ))
        return self._next_wake_ns, tuple(states)

    def order(
        self,
        blocks: Sequence[KvBlock],
        now_ns: int,
        budgets: Mapping[tuple[str, str], Budget],
    ) -> list[KvBlock]:
        self.polls += 1
        start = perf_counter_ns()
        requests: dict[str, set[tuple[tuple[str, str], ...]]] = {}
        for block in blocks:
            requests.setdefault(block.request, set()).add(block.hops)
        views = {}
        if len(requests) > 1:
            views = {
                request: self._request_score(request, paths, now_ns, budgets)
                for request, paths in requests.items()
            }
            ordered = sorted(blocks, key=lambda block: (views[block.request]["margin_ns"], block.seq))
        else:
            ordered = list(blocks)
        if self._collect_details:
            scores = [
                {"block": block.id, "request": block.request, "margin_ns": views[block.request]["margin_ns"]}
                for block in blocks
            ] if views else []
            self.rankings.append(RankingRecord(
                at_ns=now_ns,
                scores=scores,
                order=[block.id for block in ordered],
                request_scores=views,
                ordering_wall_ns=perf_counter_ns() - start,
            ))
        else:
            self._ranked_polls += bool(views)
            self._ordering_wall_ns += perf_counter_ns() - start
        self._schedule_wake(now_ns)
        return ordered

    def _request_score(self, request_id, paths, now_ns, budgets) -> dict:
        record = self._pipeline.records[request_id]
        ttft_limit, itl_limit = self.policy.limits_of(request_id)
        first_token = record.first_token_ns
        anchor = record.arrival_ns + ttft_limit if first_token is None else first_token
        decode_ns = self._decode_cost(record.decode_instance, record.prompt_tokens)
        deadline = anchor + itl_limit - decode_ns
        remaining_bytes = self._pipeline.kv_remaining_bytes(record)
        usable_milli = min(budgets[hop].free_milli for path in paths for hop in path)
        latency_ns = max(sum(budgets[hop].latency_ns for hop in path) for path in paths)
        transfer_ns = (
            (remaining_bytes * 1000 + usable_milli - 1) // usable_milli + latency_ns
            if usable_milli > 0 else None
        )
        return {
            "margin_ns": deadline - now_ns - (transfer_ns if transfer_ns is not None else 1 << 63),
            "kv_deadline_ns": deadline,
            "kv_remaining_bytes": remaining_bytes,
            "usable_milli_bytes_per_ns": usable_milli,
            "transfer_ns": transfer_ns,
            "decode_compute_ns": decode_ns,
            "first_token_observed": first_token is not None,
        }

    def _decode_cost(self, instance_id: str, prompt_tokens: int) -> int:
        key = (instance_id, prompt_tokens)
        if key not in self._decode_costs:
            runtime = self._pipeline.runtimes[instance_id]
            profile = runtime.executor.profile
            attention = profile.segment_ns("attention", 1, phase="decode", context_tokens=prompt_tokens + 1)
            moe = self._pipeline.model.moe
            ep_size = runtime.instance.parallel.ep
            router = 0
            combine_post = 0
            if moe is not None and ep_size > 1:
                router = profile.aux_op_ns("post_norm_and_router", 1)
                combine_post = profile.aux_op_ns("ep_combine_post", 1)
            if (moe is not None and ep_size > 1
                    and isinstance(profile, MeasuredComputeProfile)):
                mlp = profile.expert_rank_ns(1, experts_per_rank=moe.experts // ep_size, ep_size=ep_size)
            else:
                mlp = profile.segment_ns("mlp", 1)
            total = len(runtime.layers) * (attention + router + mlp + combine_post)
            if runtime.layers[0] == 0:
                total += profile.aux_op_ns("embedding", 1)
            if runtime.layers[-1] == self._pipeline.model.num_layers - 1:
                total += profile.aux_op_ns("lm_head", 1)
            self._decode_costs[key] = total
        return self._decode_costs[key]

    def _schedule_wake(self, now_ns: int) -> None:
        wake_at = now_ns + self.policy.poll_interval_ns
        if self._next_wake_ns is not None and self._next_wake_ns <= wake_at:
            return
        self._next_wake_ns = wake_at
        self._clock.schedule_at(wake_at, event_class=EventClass.DECIDE, callback=self._wake)

    def _wake(self) -> None:
        self._next_wake_ns = None
        self._gate.poll(self._clock.now_ns())

    def to_document(self) -> dict:
        document = {
            "mode": "bandwidth_slack",
            "policy": self.policy.to_document(),
            "polls": self.polls,
            "rankings": [record.to_document() for record in self.rankings],
        }
        if not self._collect_details:
            document["ranked_polls"] = self._ranked_polls
            document["ordering_wall_ns"] = self._ordering_wall_ns
        return document
