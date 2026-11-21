"""Planned/executed case accounting.

The checklist is the authoritative answer to "what actually ran".  It enforces
the two accounting identities required by ``docs/inference/validation.md``:

* ``planned = executed + not_executed``
* ``executed = passed + failed + skipped``

A case that was never recorded stays ``not_executed``; it is never counted as a
skip.  A skip is only valid for a case that entered the executor and was not
run for a stated reason.

Expected-failure cases are supported explicitly: a plan may declare
``expectation="error:CONFIG_MISSING_FIELD"`` and the recorded observation must
contain that diagnostic code, otherwise the case is downgraded to ``failed``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError

__all__ = [
    "CaseStatus",
    "PlannedCase",
    "Assertion",
    "CaseResult",
    "Checklist",
]


class CaseStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class PlannedCase:
    case_id: str
    title: str
    required: bool = True
    expectation: str = "pass"
    params: Mapping[str, Any] = field(default_factory=dict)
    tolerance: str = ""

    def to_document(self) -> dict:
        doc = {
            "case_id": self.case_id,
            "title": self.title,
            "required": self.required,
            "expectation": self.expectation,
        }
        if self.params:
            doc["params"] = dict(self.params)
        if self.tolerance:
            doc["tolerance"] = self.tolerance
        return doc

    @property
    def expected_error(self) -> str | None:
        if self.expectation.startswith("error:"):
            return self.expectation.split(":", 1)[1]
        return None


@dataclass(frozen=True)
class Assertion:
    name: str
    expected: Any
    actual: Any
    passed: bool
    detail: str = ""

    def to_document(self) -> dict:
        doc = {
            "name": self.name,
            "expected": self.expected,
            "actual": self.actual,
            "passed": self.passed,
        }
        if self.detail:
            doc["detail"] = self.detail
        return doc


@dataclass
class CaseResult:
    case_id: str
    status: CaseStatus
    assertions: tuple[Assertion, ...] = ()
    reason: str = ""
    observed: Mapping[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_document(self) -> dict:
        doc = {
            "case_id": self.case_id,
            "status": self.status.value,
            "assertions": [item.to_document() for item in self.assertions],
            "assertions_passed": sum(1 for item in self.assertions if item.passed),
            "assertions_total": len(self.assertions),
            "duration_s": round(self.duration_s, 6),
        }
        if self.reason:
            doc["reason"] = self.reason
        if self.observed:
            doc["observed"] = dict(self.observed)
        return doc


class Checklist:
    def __init__(self, planned: Sequence[PlannedCase]) -> None:
        if not planned:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.METRICS_COUNT_MISMATCH,
                        path="checklist",
                        message="checklist requires at least one planned case",
                    )
                ]
            )
        seen: set[str] = set()
        for case in planned:
            if case.case_id in seen:
                raise SimulationError(
                    [
                        Diagnostic(
                            code=ErrorCode.METRICS_DUPLICATE_CASE,
                            path="checklist",
                            message="duplicate planned case id",
                            detail=case.case_id,
                        )
                    ]
                )
            seen.add(case.case_id)
        self._planned = tuple(planned)
        self._by_id = {case.case_id: case for case in planned}
        self._results: dict[str, CaseResult] = {}

    @property
    def planned(self) -> tuple[PlannedCase, ...]:
        return self._planned

    @property
    def results(self) -> tuple[CaseResult, ...]:
        return tuple(self._results[case.case_id] for case in self._planned if case.case_id in self._results)

    def case(self, case_id: str) -> PlannedCase:
        try:
            return self._by_id[case_id]
        except KeyError as exc:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.METRICS_UNKNOWN_CASE,
                        path="checklist",
                        message="case is not part of the plan",
                        detail=case_id,
                    )
                ]
            ) from exc

    def record(
        self,
        case_id: str,
        status: CaseStatus,
        *,
        assertions: Sequence[Assertion] = (),
        reason: str = "",
        observed: Mapping[str, Any] | None = None,
        duration_s: float | None = None,
    ) -> CaseResult:
        plan = self.case(case_id)
        if case_id in self._results:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.METRICS_DUPLICATE_CASE,
                        path="checklist",
                        message="case was already recorded",
                        detail=case_id,
                    )
                ]
            )
        if not isinstance(status, CaseStatus):
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.METRICS_COUNT_MISMATCH,
                        path="checklist",
                        message="status must be a CaseStatus",
                        detail=f"got {type(status).__name__}",
                    )
                ]
            )
        observed = dict(observed or {})
        effective = status
        note = reason
        expected_error = plan.expected_error
        if expected_error is not None and status is CaseStatus.PASSED:
            codes = observed.get("error_codes") or []
            single = observed.get("error_code")
            matched = expected_error in codes or single == expected_error
            if not matched:
                effective = CaseStatus.FAILED
                note = (
                    f"expected diagnostic {expected_error} but observed "
                    f"codes={list(codes) or single!r}; {reason}".strip()
                )
        if effective is CaseStatus.PASSED and assertions and not all(a.passed for a in assertions):
            effective = CaseStatus.FAILED
            failed = [a.name for a in assertions if not a.passed]
            note = f"failed assertions: {failed}; {reason}".strip()

        result = CaseResult(
            case_id=case_id,
            status=effective,
            assertions=tuple(assertions),
            reason=note,
            observed=observed,
            duration_s=0.0 if duration_s is None else duration_s,
        )
        self._results[case_id] = result
        return result

    # ------------------------------------------------------------------ #

    def summary(self) -> dict:
        planned = len(self._planned)
        executed_results = self.results
        executed = len(executed_results)
        not_executed = planned - executed

        passed = sum(1 for item in executed_results if item.status is CaseStatus.PASSED)
        failed = sum(1 for item in executed_results if item.status is CaseStatus.FAILED)
        skipped = sum(1 for item in executed_results if item.status is CaseStatus.SKIPPED)

        required = [case for case in self._planned if case.required]
        required_ids = {case.case_id for case in required}
        required_results = [item for item in executed_results if item.case_id in required_ids]
        required_passed = sum(1 for item in required_results if item.status is CaseStatus.PASSED)
        required_failed = sum(1 for item in required_results if item.status is CaseStatus.FAILED)
        required_skipped = sum(1 for item in required_results if item.status is CaseStatus.SKIPPED)
        required_not_executed = len(required_ids) - len(required_results)

        invariants = {
            "planned_equals_executed_plus_not_executed": planned == executed + not_executed,
            "executed_equals_passed_plus_failed_plus_skipped": executed == passed + failed + skipped,
            "required_cases_executed": required_not_executed == 0,
            "no_failed_cases": failed == 0,
            "no_skipped_required_cases": required_skipped == 0,
        }
        consistent = all(invariants.values())

        if failed:
            status = "failed"
        elif not consistent:
            status = "incomplete"
        elif executed == 0:
            status = "incomplete"
        else:
            status = "passed"

        return {
            "status": status,
            "planned": planned,
            "executed": executed,
            "not_executed": not_executed,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "required": len(required_ids),
            "required_passed": required_passed,
            "required_failed": required_failed,
            "required_skipped": required_skipped,
            "required_not_executed": required_not_executed,
            "invariants": invariants,
            "consistent": consistent,
            "not_executed_cases": [
                case.case_id for case in self._planned if case.case_id not in self._results
            ],
            "failed_cases": [item.case_id for item in executed_results if item.status is CaseStatus.FAILED],
            "skipped_cases": [
                {"case_id": item.case_id, "reason": item.reason}
                for item in executed_results
                if item.status is CaseStatus.SKIPPED
            ],
        }

    def case_documents(self) -> list[dict]:
        out = []
        for case in self._planned:
            doc = case.to_document()
            result = self._results.get(case.case_id)
            doc["executed"] = result is not None
            if result is not None:
                doc["result"] = result.to_document()
            out.append(doc)
        return out

    def write_case_documents(self, path) -> None:
        import json
        from pathlib import Path

        from .runinfo import json_default

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.case_documents(), indent=2, ensure_ascii=False, default=json_default) + "\n",
            encoding="utf-8",
        )


class Timer:
    """Small helper so per-case durations are measured consistently."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._start
