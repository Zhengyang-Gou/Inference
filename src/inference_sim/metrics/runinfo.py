"""Run metadata, environment and command recording.

``meta.json`` must let a reader answer: what was run, on which machine, in which
environment, from which source state, with which inputs and what the exit status
of every command was.  Wall-clock and simulated time are separate fields; the
simulator's notion of time never appears as a measurement of how long the
experiment took.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "SHANGHAI",
    "now_shanghai",
    "isoformat",
    "CommandRecord",
    "collect_environment",
    "build_meta",
    "write_json",
]

# ``zoneinfo`` depends on the host tz database; a fixed offset keeps the record
# correct even on minimal images.  Asia/Shanghai has no DST, so the offset is
# exact for all simulation dates.
SHANGHAI = timezone(timedelta(hours=8), name="Asia/Shanghai")


def now_shanghai() -> datetime:
    return datetime.now(tz=SHANGHAI)


def isoformat(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=SHANGHAI)
    return moment.isoformat()


@dataclass(frozen=True)
class CommandRecord:
    argv: Sequence[str]
    started_at: datetime
    finished_at: datetime
    exit_code: int | None
    stdout_log: str = ""
    stderr_log: str = ""
    note: str = ""

    def to_document(self) -> dict:
        doc = {
            "argv": list(self.argv),
            "started_at": isoformat(self.started_at),
            "finished_at": isoformat(self.finished_at),
            "exit_code": self.exit_code,
            "wall_clock_s": round((self.finished_at - self.started_at).total_seconds(), 6),
        }
        if self.stdout_log:
            doc["stdout_log"] = self.stdout_log
        if self.stderr_log:
            doc["stderr_log"] = self.stderr_log
        if self.note:
            doc["note"] = self.note
        return doc


def collect_environment() -> dict:
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
        "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
        "cwd": os.getcwd(),
        "timezone": str(SHANGHAI),
    }


def build_meta(
    *,
    run_id: str,
    stage: str,
    purpose: str,
    started_at: datetime,
    finished_at: datetime,
    workdir: str,
    environment: Mapping[str, Any],
    commands: Sequence[CommandRecord],
    source_identity: Mapping[str, Any],
    inputs: Mapping[str, str],
    seed: int | None,
    wall_clock_s: float,
    extra: Mapping[str, Any] | None = None,
) -> dict:
    if not run_id:
        raise ValueError("run_id is required")
    if finished_at < started_at:
        raise ValueError("finished_at precedes started_at")
    doc: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage,
        "purpose": purpose,
        "timezone": str(SHANGHAI),
        "started_at": isoformat(started_at),
        "finished_at": isoformat(finished_at),
        "wall_clock_s": round(wall_clock_s, 6),
        "workdir": workdir,
        "environment": dict(environment),
        "commands": [command.to_document() for command in commands],
        "source_identity": dict(source_identity),
        "inputs": dict(sorted(inputs.items())),
        "seed": seed,
        "exit_statuses": [command.exit_code for command in commands],
    }
    if extra:
        doc.update(dict(extra))
    return doc


def json_default(value: Any) -> Any:
    """Serialise the value types the recording layer legitimately produces."""

    from decimal import Decimal
    from enum import Enum

    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    token = getattr(value, "token", None)
    if isinstance(token, str):
        return token
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    return target
