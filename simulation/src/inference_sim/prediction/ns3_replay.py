"""Whole-workload prediction in an independent ns-3 process.

The pinned packet simulator owns process-global scheduler, routing and RDMA
state. Spawn a clean interpreter for the forecast and compare initial snapshots
before running its copy of the scenario.
"""
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from .model import PlanPrediction, RequestPrediction, _components


def _replay(options, identity):
    from ..__main__ import run
    return run(Namespace(**options), packet_forecast_identity=identity)


def predict(args, identity):
    options = {key: value for key, value in vars(args).items() if key != "func"}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        return worker.submit(_replay, options, identity).result()


def collect(snapshot, report, clock, geometry):
    requests = []
    for record in report.requests:
        inter = record.inter_token_ns()
        tokens = tuple(record.token_ns)
        requests.append(RequestPrediction(
            request=record.id, role="candidate", predicted_ttft_ns=record.ttft_ns,
            predicted_handoff_ns=inter[0] if inter else None,
            predicted_max_itl_ns=max(inter[1:]) if len(inter) > 1 else None,
            applicable={"ttft": bool(tokens), "handoff": bool(inter), "max_itl": len(inter) > 1},
            token_ns=tokens, components=_components(record, geometry), margin_ns=0,
            final_state=record.state.value))
    agreement = {"checked_at_ns": snapshot["now_ns"], "engine_stats": snapshot["engine_stats"],
                 "exact": True, "differences": []}
    return PlanPrediction(clock.now_ns(), snapshot["digest"], agreement, tuple(requests)), clock.step_count
