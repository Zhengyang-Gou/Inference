"""Request-level F/H/I prediction on an isolated shadow world.

The predictor does not approximate the pipeline: it *re-runs* it.  A second
``FixedBindingPipeline`` stack (real executor, communication manager, gate and
request logic) is built on a pure-Python :class:`ShadowFlowEngine` that ports
the native flowSim semantics.  The shadow run replays every request the real
run has already accepted, up to the decision instant, then cross-checks its
engine state against a read-only snapshot before extending the run with
candidate requests.

Because the shadow replays the same code paths on the same arithmetic, its
token times are predictions with the pipeline's own queueing, layer readiness,
KV/compute overlap, collective contention and decode enqueue already included -
there is no separate formula that could double count the KV transfer time.

Isolation rules enforced here:

* the real engine, clock, manager and pipeline objects are never passed in;
  only immutable facts (layout snapshot, model, profile, link parameters),
* the shadow network never mutates the real one and vice versa,
* candidate inputs carry only decision-time facts: arrival, prompt size, the
  declared maximum output budget and the binding under evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..bridge.bandwidth import BandwidthPolicy
from ..bridge.clock import UnifiedClock
from ..cluster import ClusterLayout
from ..communication import CommunicationManager, load_planner_library
from ..config import EpBatchingConfig, InstanceConfig, ModelConfig
from ..contracts import EventClass, Diagnostic, ErrorCode, SimulationError
from ..execution import ComputeProfile
from ..kv import KvGeometry
from ..network import GatePolicy, KvStartGate, NetworkObserver
from ..requests import FixedBindingPipeline, RequestSpec, build_instance_runtimes
from ..resources import MemoryLedger
from .shadow_engine import ShadowFlowEngine

if TYPE_CHECKING:
    from ..scheduling.kv.slo import SloOrderPolicy

__all__ = [
    "RequestPlan",
    "RequestPrediction",
    "PlanPrediction",
    "LatencyPredictor",
]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class RequestPlan:
    """Decision-time facts for one request the predictor may simulate."""

    id: str
    arrival_ns: int
    prompt_tokens: int
    max_output_tokens: int
    prefill_instance: str
    decode_instance: str
    prefill_rank: int | None = None
    decode_rank: int | None = None

    def spec(self) -> RequestSpec:
        return RequestSpec(
            id=self.id,
            arrival_ns=self.arrival_ns,
            prompt_tokens=self.prompt_tokens,
            max_output_tokens=self.max_output_tokens,
            prefill_instance=self.prefill_instance,
            decode_instance=self.decode_instance,
            prefill_rank=self.prefill_rank,
            decode_rank=self.decode_rank,
        )


@dataclass(frozen=True)
class RequestPrediction:
    """Predicted F/H/I for one request, with components and applicability."""

    request: str
    role: str                      # "replay" or "candidate"
    predicted_ttft_ns: int | None
    predicted_handoff_ns: int | None
    predicted_max_itl_ns: int | None
    applicable: Mapping[str, bool]
    token_ns: tuple[int, ...]
    components: Mapping[str, int | None]
    margin_ns: int
    final_state: str

    def to_document(self) -> dict:
        return {
            "request": self.request,
            "role": self.role,
            "predicted": {
                "ttft_ns": self.predicted_ttft_ns,
                "handoff_ns": self.predicted_handoff_ns,
                "max_itl_ns": self.predicted_max_itl_ns,
            },
            "applicable": dict(self.applicable),
            "token_ns": list(self.token_ns),
            "components": dict(self.components),
            "margin_ns": self.margin_ns,
            "final_state": self.final_state,
        }


@dataclass
class PlanPrediction:
    now_ns: int
    snapshot_digest: str
    agreement: Mapping[str, Any]
    requests: tuple[RequestPrediction, ...]

    def for_request(self, request_id: str) -> RequestPrediction | None:
        for prediction in self.requests:
            if prediction.request == request_id:
                return prediction
        return None

    def to_document(self) -> dict:
        return {
            "now_ns": self.now_ns,
            "snapshot_digest": self.snapshot_digest,
            "agreement": dict(self.agreement),
            "requests": [prediction.to_document() for prediction in self.requests],
        }


def _state_time(record, name: str) -> int | None:
    for state, when in record.state_log:
        if state == name:
            return when
    return None


def _components(record, geometry: KvGeometry) -> dict[str, int | None]:
    prefill_start = _state_time(record, "prefill_running")
    decode_ready = _state_time(record, "decode_ready")
    first = record.token_ns[0] if record.token_ns else None
    second = record.token_ns[1] if len(record.token_ns) > 1 else None
    last = record.token_ns[-1] if record.token_ns else None
    return {
        "prefill_queue_wait_ns": (
            None if prefill_start is None else prefill_start - record.arrival_ns
        ),
        "prefill_span_ns": (
            None if (first is None or prefill_start is None) else first - prefill_start
        ),
        "handoff_wait_ns": (
            None
            if (second is None or first is None)
            else (decode_ready if decode_ready is not None else second) - first
        ),
        "first_decode_step_ns": (
            None if (second is None or decode_ready is None) else second - decode_ready
        ),
        "decode_tail_ns": (
            None if (last is None or second is None) else last - second
        ),
        "kv_bytes_per_layer_shard": geometry.bytes_per_token_layer_shard
        * record.prompt_tokens,
    }


def _margin_ns(record, geometry: KvGeometry) -> int:
    """Declared conservative allowance: one ceil rounding per critical flow.

    Each flow completion on the critical path is quantised by ``ceil``; the
    shadow reproduces the native arithmetic, so the remaining risk is bounded
    by one nanosecond per flow.  The count below is an upper bound on the
    flows a single request waits on.
    """

    flows = geometry.layers * geometry.shards
    if record.prompt_tokens:
        flows += 2 * geometry.layers  # tensor-parallel collectives per layer
    return max(1, flows)


class _ShadowWorld:
    """A second fixed-binding pipeline stack running on the shadow engine."""

    def __init__(
        self,
        *,
        layout: ClusterLayout,
        model: ModelConfig,
        profile: ComputeProfile,
        prefill: InstanceConfig,
        decode: InstanceConfig,
        planner_library: str | Path,
        gate_policy: GatePolicy | None,
        overlap: str = "across_batches",
        priority_request: str | None = None,
        instances: Sequence[InstanceConfig] | None = None,
        kv_after_prefill: bool = False,
        kv_block_bytes: int | None = None,
        ep_batching: EpBatchingConfig | None = None,
        slo_policy: SloOrderPolicy | None = None,
        bandwidth_policy: BandwidthPolicy = BandwidthPolicy(),
    ) -> None:
        fabric = layout.fabric
        self.engine = ShadowFlowEngine(device_count=len(fabric.devices), npu_count=fabric.npu_count,
                                       bandwidth_policy=bandwidth_policy)
        fabric.start(self.engine)
        self.clock = UnifiedClock(self.engine, log=None, flow_prefix="g")
        self.manager = CommunicationManager(
            clock=self.clock, layout=layout, library_path=planner_library
        )
        domains = {name: domain.capacity_bytes for name, domain in layout.memory_domains.items()}
        self.ledger = MemoryLedger(domains)
        self.geometry = KvGeometry.from_model(model, shards=prefill.parallel.tp)
        runtimes = build_instance_runtimes(
            instances if instances is not None else (prefill, decode),
            manager=self.manager, ledger=self.ledger, geometry=self.geometry,
            model=model, profile=profile, overlap=overlap,
        )
        self.observer = NetworkObserver(self.engine, layout)
        self.gate: KvStartGate | None = None
        if gate_policy is not None:
            self.gate = KvStartGate(
                self.observer, gate_policy, on_start=lambda block: None
            )
            if priority_request is not None:
                # Static priority used only inside the shadow: rank the named
                # request's pending blocks first, everything else FIFO.
                self.gate.set_orderer(
                    lambda blocks, now: sorted(
                        blocks,
                        key=lambda block: (
                            0 if block.request == priority_request else 1,
                            block.request, block.layer, block.shard,
                        ),
                    )
                )
        self.pipeline = FixedBindingPipeline(
            clock=self.clock,
            layout=layout,
            model=model,
            geometry=self.geometry,
            prefill=runtimes[prefill.id],
            decode=runtimes[decode.id],
            log=None,
            gate=self.gate,
            runtimes=runtimes,
            kv_after_prefill=kv_after_prefill,
            kv_block_bytes=kv_block_bytes,
            ep_batching=ep_batching,
        )
        if slo_policy is not None and self.gate is not None and priority_request is None:
            from ..scheduling.kv.slo import SloKvOrderer

            SloKvOrderer(policy=slo_policy, clock=self.clock, pipeline=self.pipeline, gate=self.gate)

    def submit(self, plan: RequestPlan) -> None:
        self.pipeline.submit(plan.spec())

    def run_until(self, until_ns: int) -> None:
        self.clock.run_until_ns(until_ns)

    def drain(self) -> None:
        self.clock.drain()

    def link_observations(self) -> dict:
        return self.observer.snapshot()

    def close(self) -> None:
        self.manager.close()
        if not self.engine.destroyed:
            self.engine.destroy()


class LatencyPredictor:
    """Predicts F/H/I for a candidate plan by replaying it in isolation."""

    def __init__(
        self,
        *,
        layout: ClusterLayout,
        model: ModelConfig,
        profile: ComputeProfile,
        prefill: InstanceConfig,
        decode: InstanceConfig,
        build_dir: str | Path,
        gate_policy: GatePolicy | None = None,
        overlap: str = "across_batches",
        instances: Sequence[InstanceConfig] | None = None,
        kv_after_prefill: bool = False,
        kv_block_bytes: int | None = None,
        ep_batching: EpBatchingConfig | None = None,
        slo_policy: SloOrderPolicy | None = None,
        bandwidth_policy: BandwidthPolicy = BandwidthPolicy(),
    ) -> None:
        if prefill.model != decode.model or prefill.model != model.id:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.PRED_INVALID_CANDIDATE,
                        "prediction.instances",
                        "predictor needs one model shared by both instances",
                        f"{prefill.model}/{decode.model}/{model.id}",
                    )
                ]
            )
        if prefill.parallel.pp != 1 or decode.parallel.pp != 1:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.PRED_INVALID_CANDIDATE,
                        "prediction.instances",
                        "prediction supports pp=1 fixed binding only",
                        f"pp={prefill.parallel.pp}/{decode.parallel.pp}",
                    )
                ]
            )
        self._layout = layout
        self._model = model
        self._profile = profile
        self._prefill = prefill
        self._decode = decode
        self._instances = tuple(instances) if instances is not None else None
        self._roles = (
            {instance.id: instance.role for instance in self._instances}
            if self._instances is not None else {prefill.id: "prefill", decode.id: "decode"}
        )
        self._planner_library = load_planner_library(build_dir)
        self._gate_policy = gate_policy
        self._kv_after_prefill = kv_after_prefill
        self._kv_block_bytes = kv_block_bytes
        self._ep_batching = ep_batching
        self._slo_policy = slo_policy
        self._bandwidth_policy = bandwidth_policy
        self._overlap = overlap
        self.shadow_runs = 0
        self.wall_clock_events = 0

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #

    def predict(
        self,
        *,
        replay: Sequence[RequestPlan],
        candidates: Sequence[RequestPlan],
        snapshot: Mapping[str, Any],
        strict_agreement: bool = True,
        priority_request: str | None = None,
        admissions: Sequence[tuple[int, int, tuple[RequestSpec, ...]]] = (),
        upcoming: tuple[int, tuple[RequestSpec, ...]] | None = None,
    ) -> PlanPrediction:
        """Replay accepted requests, verify agreement, then extend with candidates.

        ``priority_request`` asks the shadow gate to put one request's pending
        blocks first (a static priority).  Stage J uses it to ask "if we
        prioritised this request now, would it still meet its SLO?" - a
        question a neutral FIFO replay cannot answer.
        """

        now_ns = int(snapshot["now_ns"])
        digest = str(snapshot.get("digest", ""))
        seen: set[str] = set()
        scheduled = tuple(spec for _, _, group in admissions for spec in group)
        prospective = upcoming[1] if upcoming is not None else ()
        for plan in (*replay, *candidates, *scheduled, *prospective):
            if plan.id in seen:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.PRED_INVALID_CANDIDATE,
                            f"prediction.request.{plan.id}",
                            "request appears twice in the plan",
                        )
                    ]
                )
            seen.add(plan.id)
            if (self._roles.get(plan.prefill_instance) != "prefill"
                    or self._roles.get(plan.decode_instance) != "decode"):
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.PRED_INVALID_CANDIDATE,
                            f"prediction.request.{plan.id}",
                            "plan names an instance the predictor does not own",
                            f"{plan.prefill_instance}/{plan.decode_instance}",
                        )
                    ]
                )

        world = _ShadowWorld(
            layout=self._layout,
            model=self._model,
            profile=self._profile,
            prefill=self._prefill,
            decode=self._decode,
            planner_library=self._planner_library,
            gate_policy=self._gate_policy,
            overlap=self._overlap,
            priority_request=priority_request,
            instances=self._instances,
            kv_after_prefill=self._kv_after_prefill,
            kv_block_bytes=self._kv_block_bytes,
            ep_batching=self._ep_batching,
            slo_policy=self._slo_policy,
            bandwidth_policy=self._bandwidth_policy,
        )
        self.shadow_runs += 1
        try:
            for plan in replay:
                world.submit(plan)
            for admitted_ns, dispatch_ns, group in admissions:
                world.clock.schedule_at(
                    admitted_ns, event_class=EventClass.DECIDE,
                    callback=lambda dispatch_ns=dispatch_ns, group=group: self._admit(world, dispatch_ns, group),
                )
            world.run_until(now_ns)
            agreement = self._agreement(world, snapshot)
            if strict_agreement and not agreement["exact"]:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.PRED_SNAPSHOT_MISMATCH,
                            "prediction.agreement",
                            "shadow replay disagrees with the observed state",
                            json.dumps(agreement["differences"], sort_keys=True),
                        )
                    ]
                )
            for plan in candidates:
                world.submit(plan)
            if upcoming is not None:
                self._admit(world, *upcoming)
            world.drain()
            return self._collect(world, digest, agreement, (*candidates, *prospective))
        finally:
            self.wall_clock_events = len(world.clock.steps)
            world.close()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    @staticmethod
    def _admit(world: _ShadowWorld, dispatch_ns: int, group: tuple[RequestSpec, ...]) -> None:
        if not world.pipeline.reserve_bindings(group, version=world.ledger.version, dispatch_ns=dispatch_ns):
            raise SimulationError([
                _diag(ErrorCode.PRED_SNAPSHOT_MISMATCH, "prediction.admission",
                      "shadow cannot reproduce the recorded reservation at decision time")
            ])

    def _agreement(self, world: _ShadowWorld, snapshot: Mapping[str, Any]) -> dict:
        expected_stats = dict(snapshot.get("engine_stats", {}))
        actual_stats = world.engine.stats()
        differences: list[dict] = []
        for key in ("submitted", "completed", "outstanding"):
            expected = expected_stats.get(key)
            actual = actual_stats.get(key)
            if expected is not None and expected != actual:
                differences.append(
                    {"kind": "engine_stats", "key": key, "expected": expected, "actual": actual}
                )
        for link in snapshot.get("links", []):
            src, dst = link["src"], link["dst"]
            shadow = world.observer.observe(src, dst)
            for key in (
                "bandwidth_milli_bytes_per_ns",
                "share_milli_bytes_per_ns",
                "in_flight_bytes",
                "active_flows",
            ):
                if link.get(key) != shadow.to_document()[key]:
                    differences.append(
                        {
                            "kind": "link",
                            "link": f"{src}->{dst}",
                            "key": key,
                            "expected": link.get(key),
                            "actual": shadow.to_document()[key],
                        }
                    )
        return {
            "checked_at_ns": world.clock.now_ns(),
            "engine_stats": actual_stats,
            "exact": not differences,
            "differences": differences,
        }

    def _collect(
        self,
        world: _ShadowWorld,
        digest: str,
        agreement: dict,
        candidates: Sequence[RequestPlan | RequestSpec],
    ) -> PlanPrediction:
        candidate_ids = {plan.id for plan in candidates}
        predictions: list[RequestPrediction] = []
        for record in sorted(world.pipeline.records.values(), key=lambda item: item.id):
            tokens = tuple(record.token_ns)
            inter = [
                tokens[index] - tokens[index - 1]
                for index in range(1, len(tokens))
            ]
            ttft = record.ttft_ns
            handoff = inter[0] if len(inter) >= 1 else None
            max_itl = max(inter[1:]) if len(inter) >= 2 else None
            predictions.append(
                RequestPrediction(
                    request=record.id,
                    role="candidate" if record.id in candidate_ids else "replay",
                    predicted_ttft_ns=ttft,
                    predicted_handoff_ns=handoff,
                    predicted_max_itl_ns=max_itl,
                    applicable={
                        "ttft": len(tokens) >= 1,
                        "handoff": len(tokens) >= 2,
                        "max_itl": len(tokens) >= 3,
                    },
                    token_ns=tokens,
                    components=_components(record, world.geometry),
                    margin_ns=_margin_ns(record, world.geometry),
                    final_state=record.state.value,
                )
            )
        return PlanPrediction(
            now_ns=world.clock.now_ns(),
            snapshot_digest=digest,
            agreement=agreement,
            requests=tuple(predictions),
        )
