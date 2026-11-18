"""Runtime KV scheduling by SLO margin (stage J).

The scheduler ranks *pending* KV blocks - blocks that have not started - and
lets the gate admit them in that order under the same byte budget and
concurrency cap stage H already enforces.  It never touches a flow that has
already started: flowSim keeps its fair share whatever the order says.

Ranking inputs are all decision-time facts:

* per-request predicted F/H/I from the stage I predictor (one shadow replay
  per poll, run on a read-only snapshot of the accepted requests),
* the request's SLO limits (per-request override, else the default),
* the waiting age of each block, for aging and the hard anti-starvation cap.

The score is::

    margin    = min(ttft_limit - F, itl_limit - H, itl_limit - I)   (+inf if N/A)
    can_meet  = margin >= 0 and the prediction finishes
    effective = margin - age_ns * aging_milli / 1000
    promoted  = age_ns >= max_wait_ns

Blocks sort by ``(promoted, can_meet, effective, request, layer, shard)``:
promoted blocks first (anti-starvation), then requests that can still meet
their SLO with the least effective margin first, then - explicitly last -
requests the prediction says can no longer meet the SLO.  Ordering is a
decision; admission stays the gate's job, so a non-fitting head still holds
the queue exactly as FIFO does.

The predictor replay uses ``strict_agreement=False``: once the SLO order has
differed from FIFO the shadow's replay drifts from the live engine, and that
drift is recorded with every ranking as the declared approximation boundary.
"""

from __future__ import annotations

import time as wall_time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ...bridge.clock import UnifiedClock
from ...contracts import Diagnostic, ErrorCode, EventClass, SimulationError
from ...network import KvBlock, KvStartGate
from ...network.observer import NetworkObserver
from ...prediction import LatencyPredictor, RequestPlan
from ...prediction.snapshot import build_snapshot
from ...requests import FixedBindingPipeline

__all__ = ["SloOrderPolicy", "RankingRecord", "SloKvOrderer"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class SloOrderPolicy:
    """Ordering parameters; admission parameters stay in the gate policy."""

    default_ttft_limit_ns: int
    default_itl_limit_ns: int
    aging_milli: int = 1000
    max_wait_ns: int = 10_000_000
    poll_interval_ns: int = 1_000_000
    request_limits: Mapping[str, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("default_ttft_limit_ns", "default_itl_limit_ns", "max_wait_ns", "poll_interval_ns"):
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
        if (
            not isinstance(self.aging_milli, int)
            or isinstance(self.aging_milli, bool)
            or not 0 <= self.aging_milli <= 1_000_000
        ):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_POLICY,
                        "policy.aging_milli",
                        "aging weight must be an integer per-mille value in [0, 1000000]",
                        repr(self.aging_milli),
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
            "aging_milli": self.aging_milli,
            "max_wait_ns": self.max_wait_ns,
            "poll_interval_ns": self.poll_interval_ns,
            "request_limits": {
                key: list(value) for key, value in sorted(self.request_limits.items())
            },
        }


@dataclass
class RankingRecord:
    """One ranking pass: inputs, scores, resulting order and predictor cost."""

    at_ns: int
    scores: list[dict]
    order: list[str]
    request_scores: dict[str, dict]
    agreement_exact: bool
    agreement_differences: list[dict]
    predictor_wall_ms: float
    note: str = ""

    def to_document(self) -> dict:
        return {
            "at_ns": self.at_ns,
            "scores": list(self.scores),
            "order": list(self.order),
            "request_scores": {key: dict(value) for key, value in self.request_scores.items()},
            "agreement_exact": self.agreement_exact,
            "agreement_differences": list(self.agreement_differences),
            "predictor_wall_ms": round(self.predictor_wall_ms, 3),
            "note": self.note,
        }


class SloKvOrderer:
    """Ranks pending gate blocks by SLO urgency; admission stays with the gate."""

    def __init__(
        self,
        *,
        policy: SloOrderPolicy,
        predictor: LatencyPredictor,
        clock: UnifiedClock,
        pipeline: FixedBindingPipeline,
        observer: NetworkObserver,
        gate: KvStartGate | None = None,
    ) -> None:
        self.policy = policy
        self._predictor = predictor
        self._clock = clock
        self._pipeline = pipeline
        self._observer = observer
        self._gate: KvStartGate | None = None
        self.rankings: list[RankingRecord] = []
        self.polls = 0
        self._next_wake_ns: int | None = None
        self._last_predictions: dict = {}
        if gate is not None:
            self.attach(gate)

    def attach(self, gate: KvStartGate) -> None:
        """Bind the gate this orderer ranks for; installs the ordering hook."""

        if self._gate is not None:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.SCHED_INVALID_STATE,
                        "scheduling.kv.gate",
                        "the orderer is already attached to a gate",
                    )
                ]
            )
        self._gate = gate
        gate.set_orderer(self.order)

    # ------------------------------------------------------------------ #
    # Ranking
    # ------------------------------------------------------------------ #

    def order(self, blocks: Sequence[KvBlock], now_ns: int) -> list[KvBlock]:
        """Return the pending blocks in admission-priority order."""

        self.polls += 1
        if not blocks:
            return list(blocks)
        started = wall_time.perf_counter()
        scores, order_ids, request_scores = self._rank(blocks, now_ns)
        elapsed = (wall_time.perf_counter() - started) * 1000.0
        predictions = self._last_predictions
        agreement_exact = all(prediction.agreement["exact"] for prediction in predictions.values())
        differences = []
        for prediction in predictions.values():
            differences.extend(prediction.agreement["differences"])
        self.rankings.append(
            RankingRecord(
                at_ns=now_ns,
                scores=scores,
                order=order_ids,
                request_scores=request_scores,
                agreement_exact=agreement_exact,
                agreement_differences=differences[:20],
                predictor_wall_ms=elapsed,
                note="ordering only; margins come from per-request prioritised shadow runs",
            )
        )
        self._schedule_wake(now_ns)
        ranked = {block.id: block for block in blocks}
        return [ranked[block_id] for block_id in order_ids]

    def _rank(self, blocks: Sequence[KvBlock], now_ns: int) -> tuple[list[dict], list[str], dict]:
        requests = sorted({block.request for block in blocks})
        self._last_predictions = {}
        predictions = {request_id: self._predict(now_ns, request_id) for request_id in requests}
        by_request: dict[str, dict] = {}
        for block in blocks:
            view = by_request.get(block.request)
            if view is None:
                view = self._request_score(block.request, predictions[block.request])
                by_request[block.request] = view
        scores: list[dict] = []
        for block in blocks:
            view = by_request[block.request]
            age_ns = now_ns - block.arrival_ns
            effective = view["margin_ns"] - age_ns * self.policy.aging_milli // 1000
            promoted = age_ns >= self.policy.max_wait_ns
            group = 0 if promoted else (1 if view["can_meet"] else 2)
            scores.append(
                {
                    "block": block.id,
                    "request": block.request,
                    "layer": block.layer,
                    "shard": block.shard,
                    "age_ns": age_ns,
                    "margin_ns": view["margin_ns"],
                    "effective_margin_ns": effective,
                    "can_meet": view["can_meet"],
                    "promoted": promoted,
                    "group": group,
                }
            )
        ordered = sorted(
            scores,
            key=lambda item: (
                item["group"],
                item["effective_margin_ns"],
                item["request"],
                item["layer"],
                item["shard"],
            ),
        )
        request_docs = {}
        for request_id, view in by_request.items():
            request_docs[request_id] = {
                "margin_ns": view["margin_ns"],
                "can_meet": view["can_meet"],
                "predicted": dict(view["predicted"]),
                "limits": dict(view["limits"]),
                "priority_prediction": True,
            }
        return scores, [item["block"] for item in ordered], request_docs

    def _request_score(self, request_id: str, prediction) -> dict:
        """Margin under this request's own prioritised shadow run.

        ``can_meet`` therefore answers "if we prioritised this request now,
        would it still meet its SLO", which a neutral FIFO replay cannot see.
        """

        item = prediction.for_request(request_id)
        ttft_limit, itl_limit = self.policy.limits_of(request_id)
        if item is None:
            # Not in the replay (cancelled or unknown): least urgent, aging only.
            return {
                "margin_ns": 1 << 62,
                "can_meet": False,
                "predicted": {"ttft_ns": None, "handoff_ns": None, "max_itl_ns": None},
                "limits": {"ttft_ns": ttft_limit, "itl_ns": itl_limit},
            }
        margins: list[int] = []
        if item.predicted_ttft_ns is not None:
            margins.append(ttft_limit - item.predicted_ttft_ns)
        if item.predicted_handoff_ns is not None:
            margins.append(itl_limit - item.predicted_handoff_ns)
        if item.predicted_max_itl_ns is not None:
            margins.append(itl_limit - item.predicted_max_itl_ns)
        margin = min(margins) if margins else (1 << 62)
        can_meet = margin >= 0 and item.final_state == "finished"
        return {
            "margin_ns": margin,
            "can_meet": can_meet,
            "predicted": {
                "ttft_ns": item.predicted_ttft_ns,
                "handoff_ns": item.predicted_handoff_ns,
                "max_itl_ns": item.predicted_max_itl_ns,
            },
            "limits": {"ttft_ns": ttft_limit, "itl_ns": itl_limit},
        }

    def _predict(self, now_ns: int, priority_request: str):
        gate = self._gate
        snapshot = build_snapshot(self._clock, self._pipeline, self._observer, gate)
        replay = [
            RequestPlan(
                id=item["id"],
                arrival_ns=item["arrival_ns"],
                prompt_tokens=item["prompt_tokens"],
                max_output_tokens=item["max_output_tokens"],
                prefill_instance=item["prefill_instance"],
                decode_instance=item["decode_instance"],
            )
            for item in snapshot["requests"] if not self._pipeline.admissions
        ]
        prediction = self._predictor.predict(
            replay=replay,
            candidates=[],
            snapshot=snapshot,
            strict_agreement=False,
            priority_request=priority_request,
            admissions=self._pipeline.admissions,
        )
        if not hasattr(self, "_last_predictions") or self._last_predictions is None:
            self._last_predictions = {}
        self._last_predictions[priority_request] = prediction
        return prediction

    # ------------------------------------------------------------------ #
    # Periodic wake
    # ------------------------------------------------------------------ #

    def _schedule_wake(self, now_ns: int) -> None:
        """Keep a timer alive while blocks wait, so aging can reorder them."""

        gate = self._gate
        if gate is None or not gate.pending:
            return
        wake_at = now_ns + self.policy.poll_interval_ns
        if self._next_wake_ns is not None and self._next_wake_ns <= wake_at:
            return
        self._next_wake_ns = wake_at
        self._clock.schedule_at(
            wake_at,
            event_class=EventClass.DECIDE,
            callback=self._wake,
        )

    def _wake(self) -> None:
        self._next_wake_ns = None
        gate = self._gate
        if gate is None:
            return
        gate.poll(self._clock.now_ns())

    # ------------------------------------------------------------------ #

    def to_document(self) -> dict:
        return {
            "policy": self.policy.to_document(),
            "polls": self.polls,
            "rankings": [record.to_document() for record in self.rankings],
        }
