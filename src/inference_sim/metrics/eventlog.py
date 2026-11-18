"""Append-only event log and same-tick bookkeeping.

Design constraints from the stage A contract:

* the log stores *processing* order; ``seq`` is dense and strictly increasing,
* simulated time never moves backwards inside one log,
* a cause must exist and must precede the event it explains,
* each request has at most one terminal event,
* the log itself never advances time, never schedules and never mutates any
  other module's state.

The runtime loop (stage B onward) owns time advancement.  ``TickGuard`` is the
bounded-fixpoint guard that prevents an unbounded zero-time loop when several
events at the same timestamp keep producing each other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventKind,
    EventRecord,
    Identity,
    SimulationError,
    TERMINAL_EVENT_KINDS,
    tick_order,
    validate_ns,
)

__all__ = ["Violation", "EventLog", "TickGuard"]


@dataclass(frozen=True)
class Violation:
    code: ErrorCode
    message: str
    seq: int | None = None
    detail: str = ""

    def as_dict(self) -> dict:
        out: dict[str, Any] = {"code": self.code.value, "message": self.message}
        if self.seq is not None:
            out["seq"] = self.seq
        if self.detail:
            out["detail"] = self.detail
        return out


class EventLog:
    """Ordered, append-only event store.

    Parameters
    ----------
    run_id:
        Identifier written into every record's payload envelope.
    config_digest:
        Canonical digest of the resolved scenario; ``begin_run`` records it so a
        log can be traced back to its input without external notes.
    """

    def __init__(self, *, run_id: str, config_digest: str | None = None) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.METRICS_COUNT_MISMATCH,
                        path="eventlog.run_id",
                        message="run_id must be a non-empty string",
                    )
                ]
            )
        self.run_id = run_id
        self.config_digest = config_digest
        self._events: list[EventRecord] = []
        self._last_ns = 0

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #

    def append(
        self,
        sim_time_ns: int,
        kind: EventKind,
        *,
        payload: Mapping[str, Any] | None = None,
        cause: EventRecord | None = None,
        request: Identity | None = None,
        instance: Identity | None = None,
        flow: Identity | None = None,
        operation: Identity | None = None,
        layer: Identity | None = None,
        kv_block: Identity | None = None,
        batch: Identity | None = None,
    ) -> EventRecord:
        time_ns = validate_ns(sim_time_ns, path="event.sim_time_ns")
        if self._events and time_ns < self._last_ns:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        path="event.sim_time_ns",
                        message="simulated time moved backwards",
                        detail=f"{time_ns} < previous {self._last_ns} (seq {len(self._events) - 1})",
                    )
                ]
            )
        if cause is not None and cause.sim_time_ns > time_ns:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_INVALID_EVENT,
                        path="event.cause_seq",
                        message="cause occurs after the event it explains",
                        detail=f"cause t={cause.sim_time_ns} > event t={time_ns}",
                    )
                ]
            )
        record = EventRecord(
            seq=len(self._events),
            sim_time_ns=time_ns,
            kind=kind,
            payload=payload or {},
            request=request,
            instance=instance,
            flow=flow,
            operation=operation,
            layer=layer,
            kv_block=kv_block,
            batch=batch,
            cause_seq=None if cause is None else cause.seq,
        )
        self._events.append(record)
        self._last_ns = time_ns
        return record

    def begin_run(self, *, payload: Mapping[str, Any] | None = None) -> EventRecord:
        body: dict[str, Any] = {"run_id": self.run_id}
        if self.config_digest is not None:
            body["config_digest"] = self.config_digest
        if payload:
            body.update(payload)
        return self.append(0, EventKind.RUN_START, payload=body)

    def end_run(
        self,
        sim_time_ns: int,
        *,
        payload: Mapping[str, Any] | None = None,
        cause: EventRecord | None = None,
    ) -> EventRecord:
        body: dict[str, Any] = {"run_id": self.run_id, "event_count": len(self._events) + 1}
        if payload:
            body.update(payload)
        return self.append(sim_time_ns, EventKind.RUN_END, payload=body, cause=cause)

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #

    @property
    def events(self) -> tuple[EventRecord, ...]:
        return tuple(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)

    def filter(
        self,
        *,
        request: Identity | None = None,
        kind: EventKind | None = None,
        flow: Identity | None = None,
    ) -> list[EventRecord]:
        out = []
        for record in self._events:
            if request is not None and record.request != request:
                continue
            if kind is not None and record.kind is not kind:
                continue
            if flow is not None and record.flow != flow:
                continue
            out.append(record)
        return out

    def tick(self, sim_time_ns: int) -> list[EventRecord]:
        """Records at one timestamp in canonical same-tick processing order."""

        subset = [record for record in self._events if record.sim_time_ns == sim_time_ns]
        return tick_order(subset)

    def stats(self) -> dict:
        by_kind: dict[str, int] = {}
        for record in self._events:
            by_kind[record.kind.value] = by_kind.get(record.kind.value, 0) + 1
        requests = {record.request for record in self._events if record.request is not None}
        flows = {record.flow for record in self._events if record.flow is not None}
        return {
            "events": len(self._events),
            "by_kind": dict(sorted(by_kind.items())),
            "first_sim_time_ns": self._events[0].sim_time_ns if self._events else None,
            "last_sim_time_ns": self._events[-1].sim_time_ns if self._events else None,
            "distinct_requests": len(requests),
            "distinct_flows": len(flows),
            "terminal_events": sum(
                1 for record in self._events if record.kind in TERMINAL_EVENT_KINDS
            ),
        }

    # ------------------------------------------------------------------ #
    # Invariants
    # ------------------------------------------------------------------ #

    def validate(self) -> list[Violation]:
        """Check structural and accounting invariants; returns all violations."""

        violations: list[Violation] = []
        last_time = 0
        seen_terminal: dict[Identity, EventRecord] = {}

        for index, record in enumerate(self._events):
            if record.seq != index:
                violations.append(
                    Violation(
                        code=ErrorCode.CONTRACT_INVALID_EVENT,
                        message="event sequence is not dense",
                        seq=record.seq,
                        detail=f"expected {index}",
                    )
                )
            if index > 0 and record.sim_time_ns < last_time:
                violations.append(
                    Violation(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        message="simulated time moved backwards",
                        seq=record.seq,
                        detail=f"{record.sim_time_ns} < {last_time}",
                    )
                )
            last_time = record.sim_time_ns
            if record.cause_seq is not None:
                if record.cause_seq >= len(self._events):
                    violations.append(
                        Violation(
                            code=ErrorCode.CONTRACT_INVALID_EVENT,
                            message="cause sequence does not exist",
                            seq=record.seq,
                            detail=f"cause_seq={record.cause_seq}",
                        )
                    )
                elif record.cause_seq >= record.seq:
                    violations.append(
                        Violation(
                            code=ErrorCode.CONTRACT_INVALID_EVENT,
                            message="cause does not precede event",
                            seq=record.seq,
                            detail=f"cause_seq={record.cause_seq}",
                        )
                    )
            if record.kind in TERMINAL_EVENT_KINDS and record.request is not None:
                previous = seen_terminal.get(record.request)
                if previous is not None:
                    violations.append(
                        Violation(
                            code=ErrorCode.CONTRACT_INVALID_EVENT,
                            message="request has more than one terminal event",
                            seq=record.seq,
                            detail=(
                                f"{record.request.token}: {previous.kind.value}@{previous.seq} "
                                f"then {record.kind.value}"
                            ),
                        )
                    )
                else:
                    seen_terminal[record.request] = record
        return violations

    def require_valid(self) -> None:
        violations = self.validate()
        if violations:
            raise SimulationError(
                [
                    Diagnostic(
                        code=violation.code,
                        path="eventlog",
                        message=violation.message,
                        detail=violation.detail,
                    )
                    for violation in violations
                ],
                context=f"event log {self.run_id}",
            )

    def outcomes(self) -> dict[str, int]:
        """Terminal outcome accounting per request (mutually exclusive)."""

        counts = {"finished": 0, "cancelled": 0, "timed_out": 0}
        for record in self._events:
            if record.kind is EventKind.REQUEST_FINISH:
                counts["finished"] += 1
            elif record.kind is EventKind.REQUEST_CANCEL:
                counts["cancelled"] += 1
            elif record.kind is EventKind.TIMEOUT:
                counts["timed_out"] += 1
        return counts

    # ------------------------------------------------------------------ #
    # Serialisation
    # ------------------------------------------------------------------ #

    def to_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for record in self._events:
                handle.write(json.dumps(record.as_dict(), sort_keys=True, ensure_ascii=False))
                handle.write("\n")
        return target

    @classmethod
    def from_jsonl(cls, path: str | Path, *, run_id: str, config_digest: str | None = None) -> "EventLog":
        log = cls(run_id=run_id, config_digest=config_digest)
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                log.append_record(EventRecord.from_dict(json.loads(line)))
        return log

    def append_record(self, record: EventRecord) -> None:
        """Replay a previously serialised record (used by ``from_jsonl``)."""

        if record.seq != len(self._events):
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_INVALID_EVENT,
                        path="eventlog.replay",
                        message="replayed event sequence does not match log length",
                        detail=f"seq={record.seq}, length={len(self._events)}",
                    )
                ]
            )
        if self._events and record.sim_time_ns < self._last_ns:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_TIME_ROLLBACK,
                        path="eventlog.replay",
                        message="replayed event moves time backwards",
                    )
                ]
            )
        self._events.append(record)
        self._last_ns = record.sim_time_ns

    def to_documents(self) -> list[dict]:
        return [record.as_dict() for record in self._events]


class TickGuard:
    """Bounded fixpoint guard for one timestamp.

    A tick that keeps producing events at the same instant without advancing
    time is a modelling error (an unbounded zero-time loop); it must surface as
    a diagnostic instead of hanging the run or silently dropping work.
    """

    def __init__(self, *, max_events_per_tick: int = 100_000) -> None:
        if isinstance(max_events_per_tick, bool) or not isinstance(max_events_per_tick, int):
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_INVALID_VALUE,
                        path="tick_guard.max_events_per_tick",
                        message="limit must be an integer",
                    )
                ]
            )
        if max_events_per_tick < 1:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_INVALID_VALUE,
                        path="tick_guard.max_events_per_tick",
                        message="limit must be positive",
                        detail=f"got {max_events_per_tick}",
                    )
                ]
            )
        self.max_events_per_tick = max_events_per_tick
        self._tick: int | None = None
        self._count = 0
        self.ticks_observed = 0

    def observe(self, sim_time_ns: int) -> int:
        time_ns = validate_ns(sim_time_ns, path="tick_guard.sim_time_ns")
        if self._tick != time_ns:
            self._tick = time_ns
            self._count = 0
            self.ticks_observed += 1
        self._count += 1
        if self._count > self.max_events_per_tick:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONTRACT_CAUSAL_LOOP,
                        path="tick_guard",
                        message="same-tick event fixpoint exceeded the configured bound",
                        detail=(
                            f"t={time_ns} processed more than {self.max_events_per_tick} "
                            "events without advancing time"
                        ),
                    )
                ]
            )
        return self._count

    @property
    def current_tick_events(self) -> int:
        return self._count

    def reset(self) -> None:
        self._tick = None
        self._count = 0
