"""Read-only snapshot of the real world, taken at a decision instant.

Every field here is a *past* fact or a static parameter.  The snapshot is what
the predictor replays up to and what an auditor uses to prove the prediction
could not see the future: it contains no future arrivals, no actual output
lengths of unfinished requests (only the declared maximum budget), and no
predicted or actual completion times of work that has not happened yet.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from ..bridge.clock import UnifiedClock
from ..network import KvStartGate, NetworkObserver
from ..requests import FixedBindingPipeline

__all__ = ["build_snapshot", "snapshot_digest"]

#: Fields a request view may carry.  Anything else is a future leak.
_REQUEST_FIELDS = (
    "id",
    "arrival_ns",
    "prompt_tokens",
    "max_output_tokens",
    "prefill_instance",
    "decode_instance",
    "state",
    "emitted_tokens",
    "token_ns",
    "prefill_done_ns",
    "decode_start_ns",
    "finish_ns",
)


def build_snapshot(
    clock: UnifiedClock,
    pipeline: FixedBindingPipeline,
    observer: NetworkObserver,
    gate: KvStartGate | None = None,
) -> dict:
    """Freeze the decision-time world into a JSON-safe document with a digest."""

    now_ns = clock.now_ns()
    engine_stats = observer.engine.stats()
    document: dict[str, Any] = {
        "now_ns": now_ns,
        "engine_stats": {
            key: engine_stats[key]
            for key in ("submitted", "completed", "outstanding", "callbacks")
        },
        "links": _links(observer),
        "requests": [_request_view(record) for record in _sorted_records(pipeline)],
        "gate": gate.to_document() if gate is not None else None,
    }
    document["digest"] = snapshot_digest(document)
    return document


def snapshot_digest(document: Mapping[str, Any]) -> str:
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sorted_records(pipeline: FixedBindingPipeline):
    now = pipeline.clock.now_ns()
    arrived = (record for record in pipeline.records.values()
               if record.state.value != "arrived" and record.arrival_ns <= now)
    return sorted(arrived, key=lambda record: record.id)


def _links(observer: NetworkObserver) -> list[dict]:
    links: list[dict] = []
    for link in observer.snapshot()["links"]:
        view = dict(link)
        view["src"] = link["src"]
        view["dst"] = link["dst"]
        links.append(view)
    return links


def _request_view(record) -> dict:
    view = {
        "id": record.id,
        "arrival_ns": record.arrival_ns,
        "prompt_tokens": record.prompt_tokens,
        "max_output_tokens": record.max_output_tokens,
        "prefill_instance": record.prefill_instance,
        "decode_instance": record.decode_instance,
        "state": record.state.value,
        "emitted_tokens": record.emitted,
        "token_ns": list(record.token_ns),
        "prefill_done_ns": record.prefill_done_ns,
        "decode_start_ns": record.decode_start_ns,
        "finish_ns": record.finish_ns,
    }
    extra = sorted(set(view) - set(_REQUEST_FIELDS))
    if extra:  # pragma: no cover - guard against future-field regressions
        raise AssertionError(f"request view leaked unexpected fields: {extra}")
    return view
