"""Request performance and SLO prediction (stage I).

The prediction package answers "if we accept this candidate plan, what F/H/I
will each request see?" without touching the live simulation.  It replays the
accepted past on an isolated shadow engine and extends it with the candidates.

Module ownership stays intact: the predictor only reads immutable facts
(layout, model, profile, link parameters) plus a decision-time snapshot; it
never advances the real clock, resets the real engine or mutates ledgers.
"""

from .model import LatencyPredictor, PlanPrediction, RequestPlan, RequestPrediction
from .shadow_engine import ShadowFlowEngine
from .snapshot import build_snapshot, snapshot_digest

__all__ = [
    "LatencyPredictor",
    "PlanPrediction",
    "RequestPlan",
    "RequestPrediction",
    "ShadowFlowEngine",
    "build_snapshot",
    "snapshot_digest",
]
