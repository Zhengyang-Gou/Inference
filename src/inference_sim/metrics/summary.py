"""Summary assembly.

A summary is only allowed to claim ``passed`` when the checklist accounting is
consistent, no required case is missing, and every *applicable* invariant holds.
Invariants that cannot apply at the current stage (for example request/flow
counters before a request pipeline exists) must be declared ``applicable=false``
with a reason instead of being reported as zero and counted as a pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import json

__all__ = ["build_summary", "write_json"]


def _invariant_map(items: Sequence[Mapping[str, Any]]) -> tuple[dict, dict]:
    stored: dict[str, Any] = {}
    applicable: dict[str, bool] = {}
    for item in items:
        name = str(item["name"])
        is_applicable = bool(item.get("applicable", True))
        stored[name] = {
            "applicable": is_applicable,
            "ok": bool(item.get("ok", False)),
        }
        if item.get("value") is not None:
            stored[name]["value"] = item["value"]
        if item.get("note"):
            stored[name]["note"] = item["note"]
        applicable[name] = is_applicable
    return stored, applicable


def build_summary(
    *,
    status: str,
    stage: str,
    purpose: str,
    checklist: Mapping[str, Any],
    run: Mapping[str, Any],
    invariants: Sequence[Mapping[str, Any]],
    real_counts: Mapping[str, Any],
    conclusion: str,
    limitations: Sequence[str] = (),
    artifacts: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict:
    stored_invariants, applicable = _invariant_map(invariants)
    inconsistent = [
        name for name, flag in applicable.items() if flag and not stored_invariants[name]["ok"]
    ]
    accounting_consistent = bool(checklist.get("consistent", False))

    effective = status
    downgrade_reason = ""
    if status == "passed":
        if not accounting_consistent:
            effective = "failed"
            downgrade_reason = "checklist accounting is inconsistent"
        elif checklist.get("failed", 0) > 0:
            effective = "failed"
            downgrade_reason = "checklist reports failed cases"
        elif checklist.get("not_executed", 0) > 0:
            effective = "incomplete"
            downgrade_reason = "checklist reports planned cases that did not execute"
        elif inconsistent:
            effective = "failed"
            downgrade_reason = f"applicable invariants failed: {inconsistent}"

    doc: dict[str, Any] = {
        "status": effective,
        "stage": stage,
        "purpose": purpose,
        "checklist": dict(checklist),
        "accounting": {
            "consistent": accounting_consistent,
            "applicable_invariants_failed": inconsistent,
        },
        "invariants": stored_invariants,
        "real_counts": dict(real_counts),
        "run": dict(run),
        "conclusion": conclusion,
        "limitations": list(limitations),
        "artifacts": dict(artifacts or {}),
    }
    if downgrade_reason:
        doc["status_downgraded_from"] = status
        doc["status_downgrade_reason"] = downgrade_reason
    if extra:
        doc.update(dict(extra))
    return doc


def write_json(path: str | Path, payload: Any) -> Path:
    from .runinfo import json_default

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    return target
