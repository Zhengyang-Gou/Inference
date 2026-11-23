"""Serialize request, token, event and prediction records for a simulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .runinfo import write_json

if TYPE_CHECKING:
    from ..prediction import PlanPrediction
    from ..requests import PipelineReport
    from .eventlog import EventLog


def write_request_artifacts(run_dir: Path, report: PipelineReport, log: EventLog | None) -> None:
    """Write the request and token records plus the optional detailed event log."""
    write_json(run_dir / "requests.json", report.to_document())
    with (run_dir / "tokens.jsonl").open("w", encoding="utf-8") as handle:
        for record in report.requests:
            for token_index, when in enumerate(record.token_ns):
                handle.write(
                    json.dumps(
                        {"request": record.id, "token": token_index, "emit_ns": when},
                        sort_keys=True,
                    )
                    + "\n"
                )
    if log is not None:
        with (run_dir / "results" / "event_log.jsonl").open("w", encoding="utf-8") as handle:
            for event in log.events:
                handle.write(
                    json.dumps(
                        {
                            "seq": event.seq,
                            "sim_time_ns": event.sim_time_ns,
                            "kind": event.kind.value,
                            "request": event.request.token if event.request else None,
                            "kv_block": event.kv_block.token if event.kv_block else None,
                            "batch": event.batch.token if event.batch else None,
                            "layer": event.layer.token if event.layer else None,
                            "operation": event.operation.token if event.operation else None,
                            "payload": event.as_dict()["payload"],
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )


def prediction_errors(report: PipelineReport, prediction: PlanPrediction) -> dict:
    """Compare predicted F/H/I against the finished run; N/A for the rest."""

    by_request = {item.request: item for item in prediction.requests}
    entries = []
    for record in report.requests:
        predicted = by_request.get(record.id)
        if predicted is None:
            continue
        actual_inter = record.inter_token_ns()
        actual = {
            "ttft_ns": record.ttft_ns if record.token_ns else None,
            "handoff_ns": actual_inter[0] if len(actual_inter) >= 1 else None,
            "max_itl_ns": max(actual_inter[1:]) if len(actual_inter) >= 2 else None,
        }
        row = {
            "request": record.id,
            "state": record.state.value,
            "predicted_state": predicted.final_state,
            "metrics": {},
        }
        for metric, value in actual.items():
            predicted_value = getattr(
                predicted,
                {
                    "ttft_ns": "predicted_ttft_ns",
                    "handoff_ns": "predicted_handoff_ns",
                    "max_itl_ns": "predicted_max_itl_ns",
                }[metric],
            )
            if value is None or predicted_value is None or record.state.value != "finished":
                row["metrics"][metric] = {
                    "actual_ns": value,
                    "predicted_ns": predicted_value,
                    "applicable": False,
                }
                continue
            absolute = predicted_value - value
            row["metrics"][metric] = {
                "actual_ns": value,
                "predicted_ns": predicted_value,
                "applicable": True,
                "error_ns": absolute,
                "relative": (absolute / value) if value else None,
                "within_margin": abs(absolute) <= predicted.margin_ns,
            }
        entries.append(row)
    applicable = [
        metric
        for row in entries
        for metric in row["metrics"].values()
        if metric.get("applicable")
    ]
    return {
        "requests": entries,
        "samples": len(applicable),
        "max_abs_error_ns": max((abs(m["error_ns"]) for m in applicable), default=0),
        "all_within_margin": all(m.get("within_margin", False) for m in applicable),
        "agreement": dict(prediction.agreement),
    }
