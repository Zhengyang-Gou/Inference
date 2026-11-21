"""Recording primitives for inference_sim.

The metrics package *observes*; it never mutates simulation state.  Modules:

* :mod:`inference_sim.metrics.eventlog` - append-only event log with invariant
  validation and same-tick ordering helpers.
* :mod:`inference_sim.metrics.checklist` - planned/executed case accounting.
* :mod:`inference_sim.metrics.runinfo` - run metadata, environment and commands.
* :mod:`inference_sim.metrics.source_manifest` - git/source identity snapshot.
* :mod:`inference_sim.metrics.summary` - final summary assembly.

Stage A implements these foundations only.  Request/token/flow metric
aggregation belongs to stages G and L and is not present here.
"""

from .checklist import Assertion, CaseResult, CaseStatus, Checklist, PlannedCase
from .eventlog import EventLog, TickGuard, Violation
from .runinfo import write_json
from .summary import build_summary

__all__ = [
    "Assertion",
    "CaseResult",
    "CaseStatus",
    "Checklist",
    "PlannedCase",
    "EventLog",
    "TickGuard",
    "Violation",
    "build_summary",
    "write_json",
]
