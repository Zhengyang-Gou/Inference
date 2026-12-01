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
from heapq import heappop, heappush
from typing import Sequence

from ..bridge.clock import UnifiedClock
from ..cluster import ClusterLayout
from ..communication.collectives import CommunicationManager, Operation
from ..config import InstanceConfig, ModelConfig
from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventKind,
    EventClass,
    Identity,
    SimulationError,
    batch_id,
    dtype_nbytes,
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
from .profile import ComputeProfile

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
            run.duration_ns for run in self.segments if run.kind in ("collective", "p2p", "ep_dispatch", "ep_combine")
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
    order: int
    remaining_deps: int
    state: str = "pending"
    start_ns: int | None = None
    end_ns: int | None = None
    operation: str | None = None
    run: SegmentRun | None = None
    compute_ranks: tuple[int, ...] = ()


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
        profile: ComputeProfile,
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
        self.layers = tuple(layers)
        self.profile = profile
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.overlap = overlap
        self._record_events = clock.collect_details or clock.log is not None

        self._ready: list[tuple[int, _Node]] = []
        self._successors: dict[str, list[_Node]] = {}
        self._next_node_order = 0
        self._plans: dict[int, ExecutionPlan] = {}
        self._plan_ids: set[str] = set()
        self._segments_left: dict[int, int] = {}
        self._plan_count = 0
        self._nodes: dict[str, _Node] = {}
        self._runs: list[SegmentRun] = []
        self._layers: list[LayerReady] = []
        self._release_on: dict[str, tuple[int, ...]] = {}
        self._busy_ranks: set[int] = set()
        self._op_nodes: dict[str, str] = {}
        self._violations: list[str] = []
        self._dispatched = False
        self._layer_hooks: list = []
        self._attention_hooks: list = []
        self._batch_hooks: list = []
        manager.add_completion_listener(self._on_operation_done)

    def add_layer_hook(self, hook) -> None:
        """Register ``hook(batch_id, layer, ready_ns)`` for layer readiness.

        The hook runs inside the Python phase of a tick, so it may schedule work
        at the same instant (for example a KV transfer) but must not advance the
        clock.
        """

        self._layer_hooks.append(hook)

    def add_attention_hook(self, hook) -> None:
        """Register a callback for K/V writes completed by Attention on each rank."""
        self._attention_hooks.append(hook)

    def add_batch_hook(self, hook) -> None:
        """Register a callback after the last layer and all member callbacks finish."""
        self._batch_hooks.append(hook)

    # ------------------------------------------------------------------ #
    # Planning
    # ------------------------------------------------------------------ #

    def _validate_deployment(self) -> None:
        def fail(message: str, detail: str = "") -> None:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PLAN,
                                         "execution.deployment", message, detail)])
        from ..contracts import instance_id, gpu_id
        mapping = self.layout.instances.get(instance_id(self.instance.id))
        if mapping is None:
            fail("executor instance is absent from the layout", self.instance.id)
        if self.manager.clock is not self.clock or self.manager.layout is not self.layout:
            fail("executor, manager and layout must share the same context")
        p = self.instance.parallel
        gpus = tuple(gpu_id(e.node, gpu) for e in self.instance.placement for gpu in e.gpus)
        if (mapping.model, mapping.role, mapping.topology, mapping.tp, mapping.pp,
            mapping.ep, mapping.dp, mapping.gpus, mapping.shared_attention_ep) != (
            self.instance.model, self.instance.role, self.instance.topology, p.tp, p.pp, p.ep, p.dp,
            gpus, p.shared_attention_ep):
            fail("instance configuration differs from the validated layout")
        if self.model.id != mapping.model:
            fail("model does not belong to the executor instance")
        if (p.dp != 1 and not p.shared_attention_ep) or (p.ep > 1 and (self.model.moe is None
                                      or self.model.moe.experts % p.ep
                                      or (p.tp, p.pp) != (1, 1))):
            fail("EP/DP layer execution requires a compatible explicit MoE configuration")
        if (not isinstance(self.stage, int) or isinstance(self.stage, bool)
                or not 0 <= self.stage < p.pp):
            fail("stage outside the instance pipeline range", repr(self.stage))
        if (not isinstance(self.tp_size, int) or isinstance(self.tp_size, bool)
                or self.tp_size != mapping.tp):
            fail("TP size does not match the validated deployment", repr(self.tp_size))
        if self.model.num_layers % p.pp:
            fail("model layers are not divisible by PP")
        width = self.model.num_layers // p.pp
        if not self.layers or any(not isinstance(l, int) or isinstance(l, bool)
                or not self.stage * width <= l < (self.stage + 1) * width for l in self.layers):
            fail("layer outside the executor stage", repr(self.layers))
        if self.tp_size > 1:
            if not self.tp_group:
                fail("tensor parallelism requires a communication group")
            domain = self.layout.domain(self.tp_group)
            expected = tuple(r.rank for r in self.layout.instance_ranks(self.instance.id)
                             if r.pp == self.stage and r.ep == 0 and r.dp == 0)
            if (domain.kind != "tp" or domain.instance != mapping.instance
                    or domain.members != expected or len(domain.members) != self.tp_size):
                fail("TP communication group does not belong to this instance/stage", self.tp_group)
        elif self.tp_group is not None:
            domain = self.layout.domain(self.tp_group)
            expected = tuple(r.rank for r in self.layout.instance_ranks(self.instance.id)
                             if r.pp == self.stage and r.ep == 0 and r.dp == 0)
            if (domain.instance != mapping.instance or domain.kind != "tp"
                    or domain.members != expected or len(domain.members) != 1):
                fail("invalid singleton TP communication group", self.tp_group)

    def submit_vidur_batch(self, batch, *, batch_id_text: str | None = None,
                           stage_send=None) -> ExecutionPlan:
        """Read native Vidur Request/Batch data; request lifecycle is owned by G."""
        from .vidur_adapter import batch_spec
        return self.submit_batch(batch_spec(batch, stage=self.stage, id_text=batch_id_text),
                                 stage_send=stage_send)


    def submit_batch(
        self,
        batch: BatchSpec,
        *,
        stage_send: tuple[Identity, Identity, int] | None = None,
        members: tuple[BatchSpec, ...] = (),
    ) -> ExecutionPlan:
        self._validate_deployment()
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
        if batch.id in self._plan_ids:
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
        if (not isinstance(batch.attention_rank, int) or isinstance(batch.attention_rank, bool)
                or not 0 <= batch.attention_rank < self.instance.parallel.attention_ranks):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "batch.attention_rank",
                                         "attention rank must belong to the expert group")])
        if stage_send is not None:
            source = self.layout.ranks.get(stage_send[0])
            if source is None or source.instance.value != self.instance.id or source.pp != self.stage:
                raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PLAN, "execution.send",
                                             "send source is not owned by this stage")])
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
            members=members,
        )
        index = self._plan_count
        self._plan_count += 1
        self._plan_ids.add(batch.id)
        self._plans[index] = plan
        if not self.clock.collect_details:
            self._segments_left[index] = len(plan.segments)
        for segment in plan.segments:
            ranks = ()
            if segment.is_compute:
                if not self.instance.parallel.shared_attention_ep:
                    ranks = (0,)
                elif segment.expert_counts:
                    ranks = tuple(rank for rank, count in enumerate(segment.expert_counts) if count > 0)
                elif segment.attention_rank is not None:
                    ranks = (segment.attention_rank,)
                else:
                    ranks = (batch.attention_rank,)
            node = _Node(index, segment, self._next_node_order, len(segment.deps),
                         compute_ranks=ranks)
            self._next_node_order += 1
            self._nodes[segment.id] = node
            for dep in segment.deps:
                self._successors.setdefault(dep, []).append(node)
            if not node.remaining_deps:
                heappush(self._ready, (node.order, node))
        if self._dispatched:
            self.clock.schedule_at(self.clock.now_ns(), event_class=EventClass.DECIDE,
                                   callback=self._dispatch)
        return plan

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #

    def _release_successors(self, node: _Node) -> None:
        for successor in self._successors.pop(node.segment.id, ()):
            successor.remaining_deps -= 1
            if not successor.remaining_deps:
                heappush(self._ready, (successor.order, successor))

    def _dispatch(self) -> None:
        blocked = []
        while self._ready:
            entry = heappop(self._ready)
            _, node = entry
            if self._busy_ranks.isdisjoint(node.compute_ranks):
                self._start(node)
            else:
                # Starting other nodes in this pass cannot release a busy rank.
                blocked.append(entry)
        for entry in blocked:
            heappush(self._ready, entry)

    def _start(self, node: _Node) -> None:
        now = self.clock.now_ns()
        segment = node.segment
        node.start_ns = now
        node.state = "running"
        if self.clock.collect_details:
            deps_end = max((self._nodes[dep].end_ns or 0 for dep in segment.deps), default=0)
            node.run = SegmentRun(
                segment_id=segment.id,
                batch=self._plan_of(node).batch.id,
                kind=segment.kind.value,
                layer=segment.layer,
                deps=segment.deps,
                start_ns=now,
                end_ns=now,
                wait_ns=now - deps_end,
            )
            self._runs.append(node.run)

        if segment.kind is SegmentKind.LAYER_JOIN:
            self.clock.schedule_at(now, event_class=EventClass.SETTLE,
                                   callback=lambda: self._finish_compute(node))
            return

        if segment.is_compute:
            self._busy_ranks.update(node.compute_ranks)
            end = now + segment.ns
            node.end_ns = None
            if self._record_events:
                batch = self._plan_of(node).batch
                self.clock.schedule_at(
                    end,
                    EventKind.COMPUTE_COMPLETE,
                    batch=batch_id(batch.id),
                    payload={
                        "batch": batch.id,
                        "segment": segment.id,
                        "kind": segment.kind.value,
                        "layer": segment.layer,
                        "tokens": batch.tokens,
                        "compute_ns": segment.ns,
                    },
                    callback=lambda: self._finish_compute(node),
                )
            else:
                self.clock.schedule_at(end, EventKind.COMPUTE_COMPLETE,
                                       callback=lambda: self._finish_compute(node))
            return

        if segment.kind is SegmentKind.COLLECTIVE:
            operation = self.manager.submit(
                segment.group, segment.op, segment.nbytes
            )
            node.operation = operation.id
            self._op_nodes[operation.id] = segment.id
        elif segment.kind in (SegmentKind.EP_DISPATCH, SegmentKind.EP_COMBINE):
            batch = self._plan_of(node).batch
            suffix = "all" if self.instance.parallel.shared_attention_ep else "dp0-pp0-tp0"
            group = f"{self.instance.id}/ep/{suffix}"
            routes = segment.expert_routes or ((batch.attention_rank, segment.expert_counts),)
            operation = self.manager.submit_expert_round(
                group, segment.kind.value, routes, self.model.hidden_size * dtype_nbytes(self.model.dtype),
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

        if node.run is not None:
            node.run.operation = node.operation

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
        if node.run is not None:
            node.run.end_ns = now
            node.run.compute_ns = node.segment.ns
        self._busy_ranks.difference_update(node.compute_ranks)
        if node.segment.kind is SegmentKind.ATTENTION:
            plan = self._plan_of(node)
            for member in plan.members or (plan.batch,):
                if plan.members and member.attention_rank != node.segment.attention_rank:
                    continue
                for hook in self._attention_hooks:
                    hook(member.id, node.segment.layer, now)
        self._emit_layer_ready(node)
        self._after_compute(node)
        self._release_successors(node)
        self._discard_finished_plan(node)
        self._dispatch()

    def _emit_layer_ready(self, node: _Node) -> None:
        plan = self._plan_of(node)
        if node.segment.layer is None:
            return
        if plan.layer_terminal.get(node.segment.layer) != node.segment.id:
            return
        now = self.clock.now_ns()
        if self._record_events:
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
        else:
            self.clock.schedule_at(now, EventKind.LAYER_READY)
        if self.clock.collect_details:
            self._layers.append(
                LayerReady(
                    batch=plan.batch.id,
                    layer=node.segment.layer,
                    ready_ns=now,
                    terminal=node.segment.id,
                )
            )
        for member in plan.members or (plan.batch,):
            for hook in self._layer_hooks:
                hook(member.id, node.segment.layer, now)
        if node.segment.layer == plan.layers[-1]:
            for hook in self._batch_hooks:
                hook()

    def _after_compute(self, node: _Node) -> None:
        """Decide whether the compute resource stays parked for a collective."""

        if self.overlap != "none":
            return
        successor = next(
            (
                other
                for other in self._successors.get(node.segment.id, ())
                if other.state == "pending" and not other.segment.is_compute
            ),
            None,
        )
        if successor is not None:
            self._busy_ranks.update(node.compute_ranks)
            parked = self._release_on.get(successor.segment.id, ())
            self._release_on[successor.segment.id] = parked + node.compute_ranks

    def _on_operation_done(self, operation: Operation) -> None:
        segment_id = self._op_nodes.pop(operation.id, None)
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
        self._busy_ranks.difference_update(self._release_on.pop(segment_id, ()))
        self._emit_layer_ready(node)
        self._release_successors(node)
        self._discard_finished_plan(node)
        self._dispatch()

    def _discard_finished_plan(self, node: _Node) -> None:
        if self.clock.collect_details:
            return
        index = node.plan_index
        self._segments_left[index] -= 1
        if self._segments_left[index]:
            return
        del self._segments_left[index]
        plan = self._plans.pop(index)
        for segment in plan.segments:
            del self._nodes[segment.id]

    # ------------------------------------------------------------------ #
    # Driver
    # ------------------------------------------------------------------ #

    def begin(self) -> None:
        """Dispatch everything that is ready without draining the clock.

        Stage G submits work from inside clock callbacks, so it needs to start a
        batch and let the already running drain pick the new events up.
        """

        self._dispatch()
        self._dispatched = True

    def run(self) -> None:
        self.begin()
        self.clock.drain()

    def pending(self) -> list[str]:
        return [node.segment.id for node in self._nodes.values() if node.state != "done"]

    def violations(self) -> list[str]:
        return list(self._violations)

    def report(self) -> ExecutionReport:
        return ExecutionReport(
            instance=self.instance.id,
            stage=self.stage,
            overlap=self.overlap,
            profile=self.profile.to_document(),
            batches=[plan.batch_document() for plan in self._plans.values()],
            plans=[plan.to_document() for plan in self._plans.values()],
            segments=list(self._runs),
            layers=list(self._layers),
            operations=[operation.to_document() for operation in self.manager.operations],
        )
