"""Dependency-driven layer execution on the unified clock.

The executor is the only place that decides *when* a segment may start:

* a segment starts only after every declared dependency has completed,
* a compute segment additionally needs the stage's compute resource, which has
  capacity one (one stage owns one set of GPUs and runs one compute at a time),
* collectives are submitted to the stage D manager and complete on their own
  last flow, never on a wall-clock guess.

Overlap policy decides one thing only: whether a batch keeps the compute
resource while it waits for its own collective.  ``none`` models blocking
collectives (the GPU is parked until the AllReduce returns); ``across_batches``
releases the resource as soon as the local compute ends, so another batch may
use the GPU while the network is still working.  Dependencies inside a batch are
identical under both policies, which is why the policy can never make a batch's
own successor start before its data is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..bridge.clock import UnifiedClock
from ..cluster import ClusterLayout
from ..communication.collectives import CommunicationManager, Operation
from ..config import InstanceConfig, ModelConfig
from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventKind,
    Identity,
    SimulationError,
    batch_id,
    layer_id,
)
from .graph import (
    OVERLAP_POLICIES,
    BatchSpec,
    ExecutionPlan,
    Segment,
    SegmentKind,
    build_layer_plan,
)
from .profile import LinearComputeProfile

__all__ = ["SegmentRun", "LayerReady", "ExecutionReport", "StageExecutor"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass
class SegmentRun:
    segment_id: str
    batch: str
    kind: str
    layer: int | None
    deps: tuple[str, ...]
    start_ns: int
    end_ns: int
    compute_ns: int = 0
    operation: str | None = None
    wait_ns: int = 0

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns

    def to_document(self) -> dict:
        return {
            "segment": self.segment_id,
            "batch": self.batch,
            "kind": self.kind,
            "layer": self.layer,
            "deps": list(self.deps),
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_ns": self.duration_ns,
            "compute_ns": self.compute_ns,
            "operation": self.operation,
            "wait_ns": self.wait_ns,
        }


@dataclass
class LayerReady:
    batch: str
    layer: int
    ready_ns: int
    terminal: str

    def to_document(self) -> dict:
        return {
            "batch": self.batch,
            "layer": self.layer,
            "ready_ns": self.ready_ns,
            "terminal": self.terminal,
        }


@dataclass
class ExecutionReport:
    instance: str
    stage: int
    overlap: str
    profile: dict
    batches: list[dict]
    plans: list[dict]
    segments: list[SegmentRun]
    layers: list[LayerReady]
    operations: list[dict]

    @property
    def finish_ns(self) -> int:
        return max((run.end_ns for run in self.segments), default=0)

    @property
    def compute_ns(self) -> int:
        return sum(run.compute_ns for run in self.segments)

    @property
    def communication_ns(self) -> int:
        return sum(
            run.duration_ns for run in self.segments if run.kind in ("collective", "p2p")
        )

    def to_document(self) -> dict:
        return {
            "instance": self.instance,
            "stage": self.stage,
            "overlap": self.overlap,
            "profile": self.profile,
            "batches": list(self.batches),
            "plans": list(self.plans),
            "segments": [run.to_document() for run in self.segments],
            "layers": [layer.to_document() for layer in self.layers],
            "operations": list(self.operations),
            "totals": {
                "finish_ns": self.finish_ns,
                "compute_ns": self.compute_ns,
                "communication_ns": self.communication_ns,
                "accounted_ns": self.compute_ns + self.communication_ns,
                "segments": len(self.segments),
            },
        }


@dataclass
class _Node:
    plan_index: int
    segment: Segment
    state: str = "pending"
    start_ns: int | None = None
    end_ns: int | None = None
    operation: str | None = None
    run: SegmentRun | None = None


class StageExecutor:
    """Runs layer segments for one pipeline stage of one instance."""

    def __init__(
        self,
        *,
        clock: UnifiedClock,
        layout: ClusterLayout,
        manager: CommunicationManager,
        instance: InstanceConfig,
        model: ModelConfig,
        stage: int,
        layers: Sequence[int],
        profile: LinearComputeProfile,
        tp_size: int,
        tp_group: str | None,
        overlap: str = "none",
    ) -> None:
        if overlap not in OVERLAP_POLICIES:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_UNSUPPORTED_OVERLAP,
                        "execution.overlap",
                        "unsupported overlap policy",
                        f"got {overlap!r}; supported {list(OVERLAP_POLICIES)}",
                    )
                ]
            )
        if instance.parallel.pp != 1 and tp_size > 1 and not tp_group:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_PLAN,
                        "execution.group",
                        "tensor parallelism needs a group even inside a pipeline stage",
                        f"pp={instance.parallel.pp} tp={tp_size}",
                    )
                ]
            )
        self.clock = clock
        self.layout = layout
        self.manager = manager
        self.instance = instance
        self.model = model
        self.stage = stage
        self.layers = tuple(sorted(layers))
        self.profile = profile
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.overlap = overlap

        self._plans: list[ExecutionPlan] = []
        self._nodes: dict[str, _Node] = {}
        self._order: list[_Node] = []
        self._runs: list[SegmentRun] = []
        self._layers: list[LayerReady] = []
        self._release_on: dict[str, str] = {}
        self._compute_holder: str | None = None
        self._compute_busy = False
        self._compute_blocked = False
        self._op_nodes: dict[str, str] = {}
        self._violations: list[str] = []
        self._dispatched = False
        manager.add_completion_listener(self._on_operation_done)

    # ------------------------------------------------------------------ #
    # Planning
    # ------------------------------------------------------------------ #

    def submit_batch(
        self,
        batch: BatchSpec,
        *,
        stage_send: tuple[Identity, Identity, int] | None = None,
    ) -> ExecutionPlan:
        if batch.stage != self.stage:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_BATCH,
                        "execution.batch.stage",
                        "batch stage does not match the executor stage",
                        f"{batch.stage} != {self.stage}",
                    )
                ]
            )
        if any(plan.batch.id == batch.id for plan in self._plans):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_BATCH,
                        "execution.batch.id",
                        "duplicate batch id on this stage",
                        batch.id,
                    )
                ]
            )
        plan = build_layer_plan(
            batch=batch,
            instance=self.instance,
            model=self.model,
            layers=self.layers,
            stage=self.stage,
            group=self.tp_group,
            tp_size=self.tp_size,
            profile=self.profile,
            stage_send=stage_send,
        )
        index = len(self._plans)
        self._plans.append(plan)
        for segment in plan.segments:
            node = _Node(plan_index=index, segment=segment)
            self._nodes[segment.id] = node
            self._order.append(node)
        return plan

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #

    def _deps_done(self, node: _Node) -> bool:
        return all(self._nodes[dep].state == "done" for dep in node.segment.deps)

    def _compute_available(self) -> bool:
        return not self._compute_busy and not self._compute_blocked

    def _dispatch(self) -> None:
        while True:
            progressed = False
            for node in self._order:
                if node.state != "pending":
                    continue
                if node.segment.is_compute and not self._compute_available():
                    continue
                if not self._deps_done(node):
                    continue
                self._start(node)
                progressed = True
            if not progressed:
                return

    def _start(self, node: _Node) -> None:
        now = self.clock.now_ns()
        segment = node.segment
        node.start_ns = now
        node.state = "running"
        deps_end = [self._nodes[dep].end_ns or 0 for dep in segment.deps]
        wait_ns = now - max(deps_end) if deps_end else now

        run = SegmentRun(
            segment_id=segment.id,
            batch=self._plan_of(node).batch.id,
            kind=segment.kind.value,
            layer=segment.layer,
            deps=segment.deps,
            start_ns=now,
            end_ns=now,
            wait_ns=wait_ns,
        )
        node.run = run
        self._runs.append(run)

        if segment.is_compute:
            self._compute_busy = True
            self._compute_holder = f"{self._plan_of(node).batch.id}"
            end = now + segment.ns
            node.end_ns = None
            self.clock.schedule_at(
                end,
                EventKind.COMPUTE_COMPLETE,
                batch=batch_id(self._plan_of(node).batch.id),
                payload={
                    "batch": self._plan_of(node).batch.id,
                    "segment": segment.id,
                    "kind": segment.kind.value,
                    "layer": segment.layer,
                    "tokens": self._plan_of(node).batch.tokens,
                    "compute_ns": segment.ns,
                },
                callback=lambda: self._finish_compute(node),
            )
            return

        if segment.kind is SegmentKind.COLLECTIVE:
            operation = self.manager.submit(
                segment.group, segment.op, segment.nbytes
            )
            node.operation = operation.id
            self._op_nodes[operation.id] = segment.id
        elif segment.kind is SegmentKind.P2P:
            operation = self.manager.submit_point_to_point(
                src_rank=segment.src_rank,
                dst_rank=segment.dst_rank,
                bytes_=segment.nbytes,
            )
            node.operation = operation.id
            self._op_nodes[operation.id] = segment.id
        else:  # pragma: no cover - enum is closed
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_PLAN,
                        f"execution.{segment.id}",
                        "unknown segment kind",
                        segment.kind.value,
                    )
                ]
            )

        run.operation = node.operation

    def _plan_of(self, node: _Node) -> ExecutionPlan:
        return self._plans[node.plan_index]

    # ------------------------------------------------------------------ #
    # Completion
    # ------------------------------------------------------------------ #

    def _finish_compute(self, node: _Node) -> None:
        if node.state != "running":
            self._violations.append(f"compute {node.segment.id} completed twice")
            return
        now = self.clock.now_ns()
        node.state = "done"
        node.end_ns = now
        assert node.run is not None
        node.run.end_ns = now
        node.run.compute_ns = node.segment.ns
        self._compute_busy = False
        self._emit_layer_ready(node)
        self._after_compute(node)
        self._dispatch()

    def _emit_layer_ready(self, node: _Node) -> None:
        plan = self._plan_of(node)
        if node.segment.layer is None:
            return
        if plan.layer_terminal.get(node.segment.layer) != node.segment.id:
            return
        now = self.clock.now_ns()
        # Stage E reports that the layer's compute and its local KV writes are
        # complete.  Binding this to a concrete KV block identity is stage F's
        # job; inventing a block here would fabricate a resource that does not
        # exist yet.
        self.clock.schedule_at(
            now,
            EventKind.LAYER_READY,
            layer=layer_id(f"{plan.instance}/s{plan.stage}/l{node.segment.layer}"),
            batch=batch_id(plan.batch.id),
            payload={
                "batch": plan.batch.id,
                "layer": node.segment.layer,
                "stage": plan.stage,
                "terminal": node.segment.id,
            },
        )
        self._layers.append(
            LayerReady(
                batch=plan.batch.id,
                layer=node.segment.layer,
                ready_ns=now,
                terminal=node.segment.id,
            )
        )

    def _after_compute(self, node: _Node) -> None:
        """Decide whether the compute resource stays parked for a collective."""

        if self.overlap != "none":
            self._compute_blocked = False
            self._compute_holder = None
            return
        successor = next(
            (
                other
                for other in self._order
                if other.state == "pending"
                and node.segment.id in other.segment.deps
                and other.segment.kind in (SegmentKind.COLLECTIVE, SegmentKind.P2P)
            ),
            None,
        )
        if successor is None:
            self._compute_blocked = False
            self._compute_holder = None
            return
        self._compute_blocked = True
        self._compute_holder = self._plan_of(node).batch.id
        self._release_on[successor.segment.id] = self._plan_of(node).batch.id

    def _on_operation_done(self, operation: Operation) -> None:
        segment_id = self._op_nodes.get(operation.id)
        if segment_id is None:
            return
        node = self._nodes[segment_id]
        if node.state != "running":
            self._violations.append(f"operation {operation.id} completed without a running segment")
            return
        now = self.clock.now_ns()
        node.state = "done"
        node.end_ns = now
        if node.run is not None:
            node.run.end_ns = now
        if self._release_on.pop(segment_id, None) is not None:
            self._compute_blocked = False
            self._compute_holder = None
        self._emit_layer_ready(node)
        self._dispatch()

    # ------------------------------------------------------------------ #
    # Driver
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        self._dispatch()
        self._dispatched = True
        self.clock.drain()

    def pending(self) -> list[str]:
        return [node.segment.id for node in self._order if node.state != "done"]

    def violations(self) -> list[str]:
        return list(self._violations)

    def report(self) -> ExecutionReport:
        return ExecutionReport(
            instance=self.instance.id,
            stage=self.stage,
            overlap=self.overlap,
            profile=self.profile.to_document(),
            batches=[plan.batch.to_document() for plan in self._plans],
            plans=[plan.to_document() for plan in self._plans],
            segments=list(self._runs),
            layers=list(self._layers),
            operations=[operation.to_document() for operation in self.manager.operations],
        )
