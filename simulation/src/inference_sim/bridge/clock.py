"""Unified clock for Python events and the native flowSim engine.

Coordination rule (stage B)
---------------------------
At every step the clock advances to ``min(next_python_ns, next_network_ns)``:

1. the engine is advanced to that instant, which processes **all** network
   events at that instant (completion fixpoint);
2. Python events at that instant are then executed in the stage A order
   ``SETTLE -> READY -> DECIDE``, re-sorting newly created events of the same
   instant as they appear;
3. if there is no network event at that instant the engine clock is advanced
   without processing, so a Python-only instant cannot skip network work.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventClass,
    EventKind,
    Identity,
    SimulationError,
    event_class_of,
    flow_id as make_flow_id,
)
from ..metrics.eventlog import EventLog, TickGuard
from .engine import BridgeError, FlowBatchError, FlowEngine

__all__ = ["PyEvent", "StepRecord", "UnifiedClock", "INF"]

#: Sentinel used in records; no real event can be scheduled at 2^64-1 ns.
INF = (1 << 64) - 1
_MAX_TIME_NS = (1 << 63) - 1
_SETTLE_CLASS = int(EventClass.SETTLE)
_EMPTY_DICT: Mapping[str, Any] = {}


@dataclass(frozen=True, slots=True)
class PyEvent:
    time_ns: int
    event_class: EventClass
    seq: int
    kind: EventKind | None
    payload: Mapping[str, Any]
    callback: Callable[[], None] | None
    request: Identity | None = None
    flow: Identity | None = None
    batch: Identity | None = None
    layer: Identity | None = None
    kv_block: Identity | None = None
    cancel_if: Callable[[], bool] | None = None


@dataclass(frozen=True, slots=True)
class StepRecord:
    index: int
    time_ns: int
    source: str
    clock_before_ns: int
    clock_after_ns: int
    python_events: tuple[dict, ...]
    completion_count: int
    next_python_ns: int | None
    next_network_ns: int | None
    network_stats: Mapping[str, int] = field(default_factory=dict)

    def to_document(self) -> dict:
        return {
            "index": self.index,
            "time_ns": self.time_ns,
            "source": self.source,
            "clock_before_ns": self.clock_before_ns,
            "clock_after_ns": self.clock_after_ns,
            "python_events": list(self.python_events),
            "completion_count": self.completion_count,
            "next_python_ns": self.next_python_ns,
            "next_network_ns": self.next_network_ns,
            "submitted": self.network_stats.get("submitted"),
            "completed": self.network_stats.get("completed"),
            "outstanding": self.network_stats.get("outstanding"),
        }


class UnifiedClock:
    """Drives Python events and the flowSim engine on one simulated time axis."""

    def __init__(
        self,
        engine: FlowEngine,
        *,
        log: EventLog | None = None,
        max_events_per_tick: int = 100_000,
        flow_prefix: str = "flow",
        collect_details: bool = True,
    ) -> None:
        self.engine = engine
        self.collect_details = collect_details
        self.log = log
        self.max_events_per_tick = max_events_per_tick
        self._tick_guard = TickGuard(max_events_per_tick=max_events_per_tick)
        self.flow_prefix = flow_prefix
        self._heap: list[tuple[int, int, int, PyEvent]] = []
        self._seq = 0
        self._step_index = 0
        self._last_time = engine.now_ns()
        self._tick_time: int | None = None
        self._advance_network = getattr(engine, "advance_to_ns_batch", engine.advance_to_ns)
        self._step_network_until = getattr(engine, "step_until_ns_batch", None)
        self.supports_flow_batches = getattr(engine, "supports_flow_batches", False)
        self._flow_submit_records: dict[int, Any] = {}
        self._flow_identities: dict[int, Identity] = {}
        self._fast_completions = log is None and not collect_details
        # Each entry is (first_seq, [(flow_id, finish_ns), ...]) for exact SETTLE ordering.
        self._completion_batches: deque[tuple[int, list[tuple[int, int]]]] = deque()
        self.engine.set_completion_sink(self._on_flow_completed)
        if self._fast_completions and hasattr(engine, "set_completion_batch_sink"):
            engine.set_completion_batch_sink(self._on_flow_completed_batch)
        self.steps: list[StepRecord] = []
        self.violations: list[str] = []
        self._flow_completion_hooks: list[Callable[[int, int], None]] = []

    def add_flow_completion_hook(self, hook: Callable[[int, int], None]) -> None:
        self._flow_completion_hooks.append(hook)

    # ------------------------------------------------------------------ #
    # Scheduling
    # ------------------------------------------------------------------ #

    def schedule_at(
        self,
        time_ns: int,
        kind: EventKind | None = None,
        *,
        event_class: EventClass | None = None,
        payload: Mapping[str, Any] | None = None,
        callback: Callable[[], None] | None = None,
        request: Identity | None = None,
        flow: Identity | None = None,
        batch: Identity | None = None,
        layer: Identity | None = None,
        kv_block: Identity | None = None,
        now_hint: int | None = None,
        cancel_if: Callable[[], bool] | None = None,
    ) -> PyEvent:
        """Queue an event, with an optional predicate that voids it before execution."""
        if type(time_ns) is not int or time_ns < 0 or time_ns > _MAX_TIME_NS:
            if not isinstance(time_ns, int) or isinstance(time_ns, bool) or not 0 <= time_ns <= _MAX_TIME_NS:
                raise SimulationError(
                    [
                        Diagnostic(
                            code=ErrorCode.CONTRACT_INVALID_VALUE,
                            path="clock.schedule_at",
                            message="event time must be a non-negative integer",
                            detail=repr(time_ns),
                        )
                    ]
                )
        current = self._last_time if now_hint is not None else (
            self._tick_time if self._tick_time is not None else self.engine.now_ns()
        )
        if time_ns < current:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        path="clock.schedule_at",
                        message="cannot schedule an event in the past",
                        detail=f"{time_ns} < clock {current}",
                    )
                ]
            )
        if event_class is None:
            event_class = event_class_of(kind) if kind is not None else EventClass.READY
        elif kind is not None and event_class_of(kind) is not event_class:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_INVALID_EVENT,
                        path="clock.schedule_at",
                        message="explicit event class disagrees with the event kind",
                        detail=f"{event_class.name} != {event_class_of(kind).name}",
                    )
                ]
            )
        self._seq += 1
        seq = self._seq
        event = PyEvent(
            time_ns=time_ns,
            event_class=event_class,
            seq=seq,
            kind=kind,
            payload=dict(payload) if payload else _EMPTY_DICT,
            callback=callback,
            request=request,
            flow=flow,
            batch=batch,
            layer=layer,
            kv_block=kv_block,
            cancel_if=cancel_if,
        )
        heapq.heappush(self._heap, (time_ns, int(event_class), seq, event))
        return event

    def schedule_in(
        self,
        delay_ns: int,
        kind: EventKind | None = None,
        **kwargs: Any,
    ) -> PyEvent:
        if type(delay_ns) is not int or delay_ns < 0:
            if not isinstance(delay_ns, int) or isinstance(delay_ns, bool) or delay_ns < 0:
                raise SimulationError(
                    [
                        Diagnostic(
                            code=ErrorCode.CONTRACT_INVALID_VALUE,
                            path="clock.schedule_in",
                            message="delay must be a non-negative integer",
                            detail=repr(delay_ns),
                        )
                    ]
                )
        return self.schedule_at(self.now_ns() + delay_ns, kind, **kwargs)

    def submit_flow(
        self,
        flow_number: int,
        src: int,
        dst: int,
        bytes_: int,
        *,
        tag: int = 0,
        kv: bool = False,
        ep_operation: int | None = None,
        priority_group: int | None = None,
    ) -> int:
        """Submit a flow at the current clock and log it as a FLOW_SUBMIT event."""
        now = self.now_ns()
        if kv and priority_group is not None and hasattr(self.engine, "submit_kv_flow_with_pg"):
            self.engine.submit_kv_flow_with_pg(
                flow_number, src, dst, bytes_, priority_group=priority_group, tag=tag,
            )
        elif ep_operation is not None:
            self.engine.submit_flow(flow_number, src, dst, bytes_, tag=tag, kv=kv, ep_operation=ep_operation)
        elif kv:
            self.engine.submit_flow(flow_number, src, dst, bytes_, tag=tag, kv=True)
        else:
            self.engine.submit_flow(flow_number, src, dst, bytes_, tag=tag)
        if self.log is not None:
            self._log_flow_submit(now, flow_number, src, dst, bytes_, tag)
        return now

    def submit_flow_batch(
        self, flows: Sequence[tuple[int, int, int, int, int]], *,
        kv: bool = False, ep_operation: int | None = None,
    ) -> None:
        """Submit same-tick flows and log the accepted prefix in order."""
        now = self.now_ns()
        accepted = 0
        try:
            if ep_operation is None:
                self.engine.submit_flow_batch(flows, kv=kv)
            else:
                self.engine.submit_flow_batch(flows, kv=kv, ep_operation=ep_operation)
            accepted = len(flows)
        except FlowBatchError as error:
            accepted = error.accepted
            raise
        finally:
            if self.log is not None:
                for index in range(accepted):
                    self._log_flow_submit(now, *flows[index])

    def _log_flow_submit(self, now: int, flow_number: int, src: int, dst: int, bytes_: int, tag: int) -> None:
        identity = make_flow_id(f"{self.flow_prefix}-{flow_number}")
        self._flow_identities[flow_number] = identity
        record = self.log.append(
            now,
            EventKind.FLOW_SUBMIT,
            flow=identity,
            payload={"src": src, "dst": dst, "bytes": bytes_, "tag": tag},
        )
        self._flow_submit_records[flow_number] = record

    # ------------------------------------------------------------------ #
    # Engine callbacks
    # ------------------------------------------------------------------ #

    def _on_flow_completed_batch(self, batch: list[tuple[int, int]]) -> None:
        current = self._last_time
        valid = batch
        for index, (flow_number, finish_ns) in enumerate(batch):
            if finish_ns < current:
                if valid is batch:
                    valid = batch[:index]
                self.violations.append(
                    f"completion for flow {flow_number} at {finish_ns} is older than clock {current}"
                )
            elif valid is not batch:
                valid.append(batch[index])
        if not valid:
            return
        first_seq = self._seq + 1
        self._seq += len(valid)
        self._completion_batches.append((first_seq, valid))

    def _on_flow_completed(self, flow_number: int, finish_ns: int) -> None:
        """Runs inside the C++ completion callback: append only, never advance."""
        current = self._last_time
        if finish_ns < current:
            self.violations.append(
                f"completion for flow {flow_number} at {finish_ns} is older than clock {current}"
            )
            return
        if self._fast_completions:
            self._seq += 1
            self._completion_batches.append((self._seq, [(flow_number, finish_ns)]))
            return
        identity = self._flow_identities.pop(flow_number, None)
        if identity is None and self.log is not None:
            identity = make_flow_id(f"{self.flow_prefix}-{flow_number}")
        self.schedule_at(
            finish_ns,
            EventKind.FLOW_COMPLETE,
            payload={"flow_number": flow_number, "finish_ns": finish_ns},
            flow=identity,
            now_hint=current,
        )

    # ------------------------------------------------------------------ #
    # Stepping
    # ------------------------------------------------------------------ #

    def _peek_python_ns(self) -> int | None:
        heap = self._heap
        while heap:
            time_ns, _, _, event = heap[0]
            if event.cancel_if is None or not event.cancel_if():
                return time_ns
            heapq.heappop(heap)
        return None

    def _execute(self, event: PyEvent) -> dict | None:
        if event.kind is not None and self.log is not None:
            cause = (
                self._flow_submit_records.pop(event.payload.get("flow_number"), None)
                if event.kind is EventKind.FLOW_COMPLETE else None
            )
            self.log.append(
                event.time_ns,
                event.kind,
                flow=event.flow,
                request=event.request,
                batch=event.batch,
                layer=event.layer,
                kv_block=event.kv_block,
                payload=event.payload,
                cause=cause,
            )
        if event.kind is EventKind.FLOW_COMPLETE:
            flow_number = int(event.payload.get("flow_number", -1))
            for hook in self._flow_completion_hooks:
                hook(flow_number, event.time_ns)
        if event.callback is not None:
            event.callback()
        if not self.collect_details:
            return None
        return {
            "kind": event.kind.value if event.kind is not None else None,
            "event_class": event.event_class.name,
            "seq": event.seq,
            "payload": dict(event.payload),
        }

    def _drain_tick(self, time_ns: int) -> tuple[tuple[dict, ...], int | None]:
        processed: list[dict] = []
        heap = self._heap
        batches = self._completion_batches
        hooks = self._flow_completion_hooks
        tick_guard = self._tick_guard
        engine = self.engine
        advance_network = self._advance_network

        while True:
            next_network = engine.next_event_ns()
            if next_network == time_ns:
                advance_network(time_ns)
                next_network = engine.next_event_ns()

            python_due = self._peek_python_ns() == time_ns
            if batches:
                batch_seq = batches[0][0]
                if python_due and heap[0][1] == _SETTLE_CLASS and heap[0][2] < batch_seq:
                    event = heapq.heappop(heap)[3]
                    tick_guard.observe(time_ns)
                    detail = self._execute(event)
                    if detail is not None:
                        processed.append(detail)
                    continue
                _, items = batches.popleft()
                for flow_number, finish_ns in items:
                    tick_guard.observe(time_ns)
                    for hook in hooks:
                        hook(flow_number, finish_ns)
                continue

            if not python_due:
                if next_network == time_ns:
                    continue
                return tuple(processed), next_network
            event = heapq.heappop(heap)[3]
            tick_guard.observe(time_ns)
            detail = self._execute(event)
            if detail is not None:
                processed.append(detail)

    def step(self, *, _limit_ns: int = _MAX_TIME_NS) -> StepRecord | bool | None:
        """Advance to the next instant and process both sides; None when idle."""
        next_python = self._peek_python_ns()
        next_network = self.engine.next_event_ns()
        if next_python is None and next_network is None:
            return None
        if next_python is None:
            target = next_network
        elif next_network is None or next_python <= next_network:
            target = next_python
        else:
            target = next_network

        before = self._last_time if not self.collect_details else self.engine.now_ns()
        if before > target:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        path="clock.step",
                        message="next event is older than the engine clock",
                        detail=f"target {target} < clock {before}",
                    )
                ]
            )

        completions_before = self.engine.ledger.callbacks if self.collect_details else 0
        jump = self._step_network_until is not None and next_network == target and next_python != target
        if jump:
            limit = _limit_ns if next_python is None else min(_limit_ns, next_python)
            target = self._step_network_until(limit)
        else:
            self._advance_network(target)
        if not self.collect_details:
            self._last_time = target
            self._tick_time = target
            try:
                self._drain_tick(target)
            finally:
                self._tick_time = None
            self._step_index += 1
            return True

        self._last_time = target
        after = self.engine.now_ns()
        if after != target:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        path="clock.step",
                        message="engine clock disagrees with the scheduled instant",
                        detail=f"engine {after}, target {target}",
                    )
                ]
            )
        self._tick_time = target
        try:
            python_events, following_network = self._drain_tick(target)
        finally:
            self._tick_time = None
        completions = self.engine.ledger.callbacks - completions_before

        if next_python == target and (next_network == target or (jump and completions)):
            source = "both"
        elif next_network == target or (jump and next_python != target):
            source = "network"
        else:
            source = "python"

        record = StepRecord(
            index=self._step_index,
            time_ns=target,
            source=source,
            clock_before_ns=before,
            clock_after_ns=after,
            python_events=python_events,
            completion_count=completions,
            next_python_ns=self._peek_python_ns(),
            next_network_ns=following_network,
            network_stats=self._engine_counters(),
        )
        self._step_index += 1
        self.steps.append(record)
        self._last_time = target
        return record

    def _engine_counters(self) -> dict:
        try:
            raw = self.engine.stats()
        except BridgeError:  # pragma: no cover - engine destroyed mid-run
            return {}
        return {
            "submitted": raw["submitted"],
            "completed": raw["completed"],
            "outstanding": raw["outstanding"],
            "callbacks": raw["callbacks"],
        }

    def run(self, *, max_steps: int = 1_000_000) -> list[StepRecord]:
        records: list[StepRecord] = []
        collect = self.collect_details
        step = self.step
        for _ in range(max_steps):
            record = step()
            if record is None:
                return records
            if collect:
                records.append(record)
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONTRACT_CAUSAL_LOOP,
                    path="clock.run",
                    message="step budget exhausted before the queues drained",
                    detail=f"max_steps={max_steps}, pending python={self.pending_python}",
                )
            ]
        )

    def run_until_ns(self, deadline_ns: int) -> list[StepRecord]:
        """Process every event with time <= deadline, then leave the clock there."""
        if not isinstance(deadline_ns, int) or isinstance(deadline_ns, bool) or not 0 <= deadline_ns <= _MAX_TIME_NS:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_INVALID_VALUE,
                        path="clock.run_until_ns",
                        message="deadline must be a non-negative integer",
                    )
                ]
            )
        current = self.engine.now_ns()
        if deadline_ns < current:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        path="clock.run_until_ns",
                        message="deadline is older than the clock",
                        detail=f"{deadline_ns} < {current}",
                    )
                ]
            )
        records: list[StepRecord] = []
        collect = self.collect_details
        while True:
            next_python = self._peek_python_ns()
            next_network = self.engine.next_event_ns()
            candidates = [value for value in (next_python, next_network) if value is not None]
            if not candidates or min(candidates) > deadline_ns:
                if deadline_ns > self.engine.now_ns():
                    self._advance_network(deadline_ns)
                    self._last_time = deadline_ns
                return records
            if self._step_network_until is None:
                record = self.step()
            else:
                record = self.step(_limit_ns=deadline_ns)
            if record is None:  # pragma: no cover - guarded by candidates above
                return records
            if collect:
                records.append(record)

    def drain(self, *, max_steps: int = 1_000_000) -> list[StepRecord]:
        return self.run(max_steps=max_steps)

    @property
    def step_count(self) -> int:
        return self._step_index

    @property
    def pending_python(self) -> int:
        return sum(event.cancel_if is None or not event.cancel_if() for _, _, _, event in self._heap)

    def now_ns(self) -> int:
        return self.engine.now_ns() if self._tick_time is None else self._tick_time

    def step_documents(self) -> list[dict]:
        return [record.to_document() for record in self.steps]
