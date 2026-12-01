"""Collective operations on top of the flowSim bridge.

Responsibilities
----------------
* turn one ``ClusterLayout`` communication domain into a SimCCL planning
  context (ranks, GPUs per node, group type) and validate that the domain shape
  is representable,
* plan a collective (AllReduce / AllGather / ReduceScatter / AllToAll) with
  SimCCL, then submit its point-to-point flows to the unified clock,
* allocate **globally unique** operation ids, flow numbers and native tags so
  two instances that both use SimCCL flow id 0 cannot collide,
* complete an operation only when every one of its flows finished, honouring
  SimCCL's chunk dependency chain (``parent_flow_id``) by gating submission;
  ``prev`` is recorded as data precedence but never used as a scheduling edge,
  because a ring's ``prev`` relation is cyclic and would deadlock,
* never wait for the whole network to drain: each operation completes on its
  own last flow.

SimCCL local ranks are mapped to physical GPUs through the stage C layout; the
manager keeps the mapping and never treats a local rank as a global identity.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..bridge.clock import UnifiedClock
from ..bridge.engine import FlowBatchError
from ..cluster import ClusterLayout
from ..contracts import (
    Diagnostic,
    ErrorCode,
    EventClass,
    EventKind,
    Identity,
    SimulationError,
    operation_id,
)
from .planner import OP_CODES, CollectivePlan, PlannedFlow, SimCclPlanner

__all__ = ["OperationFlow", "Operation", "CommunicationManager"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)




@dataclass(slots=True)
class OperationFlow:
    operation_id: str
    local_flow_id: int
    bytes: int
    channel_id: int
    chunk_id: int
    chunk_count: int
    src_rank: Identity
    dst_rank: Identity
    src_device: int
    dst_device: int
    src_gpu: Identity
    dst_gpu: Identity
    parents: tuple[int, ...]
    global_flow: int | None = None
    tag: int | None = None
    submit_ns: int | None = None
    finish_ns: int | None = None

    def to_document(self) -> dict:
        return {
            "operation": self.operation_id,
            "local_flow_id": self.local_flow_id,
            "global_flow": self.global_flow,
            "tag": self.tag,
            "bytes": self.bytes,
            "channel_id": self.channel_id,
            "chunk_id": self.chunk_id,
            "chunk_count": self.chunk_count,
            "src_rank": self.src_rank.token,
            "dst_rank": self.dst_rank.token,
            "src_device": self.src_device,
            "dst_device": self.dst_device,
            "src_gpu": self.src_gpu.token,
            "dst_gpu": self.dst_gpu.token,
            "parents": list(self.parents),
            "submit_ns": self.submit_ns,
            "finish_ns": self.finish_ns,
        }


@dataclass(slots=True)
class Operation:
    id: str
    identity: Identity
    group_id: str
    op: str
    bytes: int
    plan: CollectivePlan
    flows: tuple[OperationFlow, ...]
    deps: tuple[str, ...] = ()
    submit_ns: int | None = None
    finish_ns: int | None = None
    state: str = "pending"
    completed: int = 0
    submit_record: Any = None
    kv: bool = False
    ep_operation: int | None = None
    priority_group: int | None = None

    @property
    def expected(self) -> int:
        return len(self.flows)

    @property
    def algorithm_name(self) -> str:
        return self.plan.algorithm_name

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "operation": self.identity.token,
            "group": self.group_id,
            "op": self.op,
            "bytes": self.bytes,
            "algorithm": self.plan.algorithm_name,
            "protocol": self.plan.protocol_name,
            "group_type": self.plan.group_type,
            "expected_flows": self.expected,
            "completed_flows": self.completed,
            "submit_ns": self.submit_ns,
            "finish_ns": self.finish_ns,
            "state": self.state,
            "deps": list(self.deps),
            "flows": [flow.to_document() for flow in self.flows],
        }


class CommunicationManager:
    """Plans collectives with SimCCL and submits their flows to one clock."""

    def __init__(
        self,
        *,
        clock: UnifiedClock,
        layout: ClusterLayout,
        library_path: str | Path,
        gpu_type: int = 0,
        max_tag: int = (1 << 31) - 1,
        flow_start: int = 1,
    ) -> None:
        self.clock = clock
        self._classifies_ep = getattr(getattr(clock.engine, "bandwidth_policy", None), "classifies_ep", False)
        self.layout = layout
        self.library_path = Path(library_path)
        self.gpu_type = int(gpu_type)
        self.max_tag = int(max_tag)
        self._device_index: Mapping[Identity, int] = MappingProxyType(
            {gpu: layout.fabric.devices[gpu.value] for gpu in layout.gpu_owner}
        )
        self._planners: dict[str, tuple[SimCclPlanner, tuple[Identity, ...]]] = {}
        self._ep_domains: dict[str, tuple[tuple[Identity, ...], tuple[Identity, ...], tuple[int, ...]]] = {}
        self.operations: list[Operation] = []
        self._finished_operations: set[str] = set()
        self._finished_flows = 0
        self.by_id: dict[str, Operation] = {}
        self.flows: dict[int, OperationFlow] = {}
        self._waiting: dict[str, list[str]] = {}
        self._operation_seq = 0
        # Flow numbers share one namespace with any other flow submitted to the
        # same engine (for example a KV transfer), so callers can reserve a range.
        self._flow_seq = int(flow_start) - 1
        self.violations: list[str] = []
        self._completion_listeners: list[Any] = []
        clock.add_flow_completion_hook(self._on_flow_complete)

    # ------------------------------------------------------------------ #
    # Group setup
    # ------------------------------------------------------------------ #

    def _group_context(self, group_id: str) -> tuple[SimCclPlanner, tuple[Identity, ...], dict]:
        if group_id in self._planners:
            planner, members = self._planners[group_id]
            return planner, members, self._group_shape(members)
        domain = self.layout.domain(group_id)
        members = domain.members
        nodes = [self.layout.ranks[member].node for member in members]
        counts = collections.Counter(nodes)
        if len(set(counts.values())) != 1:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_UNSUPPORTED_GROUP,
                        f"communication.group.{group_id}",
                        "domain members are not evenly distributed over nodes",
                        dict(counts),
                    )
                ]
            )
        gpus_per_node = next(iter(counts.values()))
        nodes_count = len(counts)
        if nodes_count > 1 and gpus_per_node > 1:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_UNSUPPORTED_GROUP,
                        f"communication.group.{group_id}",
                        "SimCCL TP groups are intra-node; a group spanning nodes "
                        "with more than one GPU per node is not representable",
                        f"nodes={nodes_count} gpus_per_node={gpus_per_node}",
                    )
                ]
            )
        group_type = 1 if (gpus_per_node == 1 and len(members) > 1) else 0
        planner = SimCclPlanner(
            self.library_path,
            ranks=len(members),
            gpus_per_node=gpus_per_node,
            nodes=nodes_count,
            group_type=group_type,
            tp=gpus_per_node,
            dp=len(members) // gpus_per_node,
            gpu_type=self.gpu_type,
        )
        self._planners[group_id] = (planner, members)
        return planner, members, self._group_shape(members)

    def _group_shape(self, members: Sequence[Identity]) -> dict:
        nodes = [self.layout.ranks[member].node for member in members]
        counts = collections.Counter(nodes)
        gpus_per_node = next(iter(counts.values()))
        return {
            "ranks": len(members),
            "nodes": len(counts),
            "gpus_per_node": gpus_per_node,
            "group_type": 1 if (gpus_per_node == 1 and len(members) > 1) else 0,
        }

    def describe_group(self, group_id: str) -> dict:
        """Return the planner shape derived for a domain (read-only)."""

        return self._group_shape(self.layout.domain(group_id).members)

    # ------------------------------------------------------------------ #
    # Submission
    # ------------------------------------------------------------------ #

    def submit(
        self,
        group_id: str,
        op: str,
        bytes_: int,
        *,
        deps: Sequence[str] = (),
    ) -> Operation:
        if op not in OP_CODES:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_OPERATION_INVALID,
                        "communication.op",
                        "unsupported collective operation",
                        f"got {op!r}; supported {sorted(OP_CODES)}",
                    )
                ]
            )
        if not isinstance(bytes_, int) or isinstance(bytes_, bool) or bytes_ <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_OPERATION_INVALID,
                        "communication.bytes",
                        "collective size must be a positive integer",
                        repr(bytes_),
                    )
                ]
            )
        for dep in deps:
            if dep not in self.by_id and dep not in self._finished_operations:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_OPERATION_INVALID,
                            "communication.deps",
                            "dependency references an unknown operation",
                            dep,
                        )
                    ]
                )
        planner, members, shape = self._group_context(group_id)
        plan = planner.plan(op, bytes_)
        self._validate_plan(group_id, plan, len(members))

        self._operation_seq += 1
        op_id = f"{group_id}#{self._operation_seq}"
        flows: list[OperationFlow] = []
        for flow in plan.flows:
            if flow.src >= len(members) or flow.dst >= len(members):
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_OPERATION_INVALID,
                            f"communication.op.{op_id}",
                            "SimCCL flow references a rank outside the group",
                            f"src={flow.src} dst={flow.dst} ranks={len(members)}",
                        )
                    ]
                )
            src_rank = members[flow.src]
            dst_rank = members[flow.dst]
            src_gpu = self.layout.ranks[src_rank].gpu
            dst_gpu = self.layout.ranks[dst_rank].gpu
            flows.append(
                OperationFlow(
                    operation_id=op_id,
                    local_flow_id=flow.flow_id,
                    bytes=flow.bytes,
                    channel_id=flow.channel_id,
                    chunk_id=flow.chunk_id,
                    chunk_count=flow.chunk_count,
                    src_rank=src_rank,
                    dst_rank=dst_rank,
                    src_device=self._device_index[src_gpu],
                    dst_device=self._device_index[dst_gpu],
                    src_gpu=src_gpu,
                    dst_gpu=dst_gpu,
                    parents=plan.parents(flow.flow_id),
                )
            )
        operation = Operation(
            id=op_id,
            identity=operation_id(op_id),
            group_id=group_id,
            op=op,
            bytes=bytes_,
            plan=plan,
            flows=tuple(flows),
            deps=tuple(deps),
        )
        if self.clock.collect_details:
            self.operations.append(operation)
        self.by_id[op_id] = operation

        pending = [dep for dep in deps if dep not in self._finished_operations and self.by_id[dep].state != "done"]
        if pending:
            operation.state = "waiting"
            self._waiting[op_id] = pending
            return operation

        operation.state = "ready"
        now = self.clock.now_ns()
        self.clock.schedule_at(now, event_class=EventClass.DECIDE, callback=lambda: self._submit_ready(operation))
        return operation

    def _validate_plan(self, group_id: str, plan: CollectivePlan, ranks: int) -> None:
        seen: set[int] = set()
        for flow in plan.flows:
            if flow.flow_id in seen:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_OPERATION_INVALID,
                            f"communication.plan.{group_id}",
                            "SimCCL plan repeats a flow id",
                            str(flow.flow_id),
                        )
                    ]
                )
            seen.add(flow.flow_id)
            if flow.bytes == 0:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_OPERATION_INVALID,
                            f"communication.plan.{group_id}",
                            "SimCCL plan contains a zero-byte flow",
                            str(flow.flow_id),
                        )
                    ]
                )
        for parent, child in plan.edges:
            if parent not in seen or child not in seen:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_OPERATION_INVALID,
                            f"communication.plan.{group_id}",
                            "plan dependency references an unknown flow",
                            f"{parent} -> {child}",
                        )
                    ]
                )
        if plan.algorithm == 6 and (plan.group_type != 1):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_UNSUPPORTED_GROUP,
                        f"communication.plan.{group_id}",
                        "SimCCL selected PAT for an intra-node group; PAT is only "
                        "supported for multi-node single-GPU-per-node groups",
                        f"group_type={plan.group_type}",
                    )
                ]
            )

    def _allocate(self) -> tuple[int, int]:
        self._flow_seq += 1
        if self._flow_seq > self.max_tag:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_TAG_EXHAUSTED,
                        "communication.tag",
                        "native 31-bit tag space exhausted",
                        f"next={self._flow_seq} max={self.max_tag}",
                    )
                ]
            )
        return self._flow_seq, self._flow_seq

    def _submit_ready(self, operation: Operation) -> None:
        if operation.state not in ("ready", "running"):
            return
        now = self.clock.now_ns()
        if operation.submit_ns is None:
            operation.submit_ns = now
            if self.clock.log is not None:
                operation.submit_record = self.clock.log.append(
                    now,
                    EventKind.COLLECTIVE_SUBMIT,
                    operation=operation.identity,
                    payload={
                        "group": operation.group_id,
                        "op": operation.op,
                        "bytes": operation.bytes,
                        "algorithm": operation.algorithm_name,
                        "flows": operation.expected,
                    },
                )
        if operation.state == "ready":
            operation.state = "running"
        if not operation.plan.edges:
            ready = [flow for flow in operation.flows if flow.submit_ns is None]
        else:
            ready = [
                flow for flow in operation.flows
                if flow.submit_ns is None and all(
                    self._flow_by_local(operation, parent).finish_ns is not None for parent in flow.parents
                )
            ]
        if (self.clock.supports_flow_batches and len(ready) > 1
                and self._flow_seq + len(ready) <= self.max_tag):
            self._submit_flow_batch(operation, ready, now)
        else:
            for flow in ready:
                self._submit_flow(operation, flow, now)

    def _flow_by_local(self, operation: Operation, local_id: int) -> OperationFlow:
        for flow in operation.flows:
            if flow.local_flow_id == local_id:
                return flow
        raise SimulationError(
            [
                _diag(
                    ErrorCode.COMM_OPERATION_INVALID,
                    f"communication.op.{operation.id}",
                    "dependency references a flow outside the operation",
                    str(local_id),
                )
            ]
        )

    def _submit_flow(self, operation: Operation, flow: OperationFlow, now: int) -> None:
        global_flow, tag = self._allocate()
        self.clock.submit_flow(global_flow, flow.src_device, flow.dst_device, flow.bytes,
                               tag=tag, kv=operation.kv, ep_operation=operation.ep_operation,
                               **({"priority_group": operation.priority_group}
                                  if operation.priority_group is not None else {}))
        self._record_submitted(flow, global_flow, tag, now)

    def _submit_flow_batch(self, operation: Operation, flows: list[OperationFlow], now: int) -> None:
        first = self._flow_seq + 1
        specs = [(flow_id, flow.src_device, flow.dst_device, flow.bytes, flow_id)
                 for flow_id, flow in enumerate(flows, first)]
        accepted = 0
        try:
            self.clock.submit_flow_batch(specs, kv=operation.kv, ep_operation=operation.ep_operation)
            accepted = len(flows)
        except FlowBatchError as error:
            accepted = error.accepted
            raise
        finally:
            self._flow_seq += accepted
            for index in range(accepted):
                flow_id = first + index
                self._record_submitted(flows[index], flow_id, flow_id, now)

    def _record_submitted(self, flow: OperationFlow, flow_id: int, tag: int, now: int) -> None:
        flow.global_flow = flow_id
        flow.tag = tag
        flow.submit_ns = now
        self.flows[flow_id] = flow

    def add_completion_listener(self, listener: Any) -> None:
        """Register ``listener(operation)`` called when an operation completes.

        The callback runs inside the Python phase of a tick, after the operation
        is already marked done, so it may schedule new decisions but must not
        advance the clock.
        """

        self._completion_listeners.append(listener)

    def submit_expert_exchange(
        self, group_id: str, op: str, anchor: int, tokens_by_rank: Sequence[int], bytes_per_token: int,
    ) -> Operation:
        return self.submit_expert_round(group_id, op, ((anchor, tuple(tokens_by_rank)),),
                                        bytes_per_token)

    def _ep_domain_tables(self, group_id: str) -> tuple[tuple[Identity, ...], tuple[Identity, ...], tuple[int, ...]]:
        cached = self._ep_domains.get(group_id)
        if cached is not None:
            return cached
        domain = self.layout.domain(group_id)
        if domain.kind != "ep":
            raise SimulationError([_diag(ErrorCode.COMM_OPERATION_INVALID, group_id,
                                         "invalid expert exchange")])
        members = domain.members
        ranks = self.layout.ranks
        gpus = tuple(ranks[m].gpu for m in members)
        dev_idx = self._device_index
        devices = tuple(dev_idx[g] for g in gpus)
        cached = (members, gpus, devices)
        self._ep_domains[group_id] = cached
        return cached

    def submit_expert_round(
        self, group_id: str, op: str, routes: Sequence[tuple[int, tuple[int, ...]]],
        bytes_per_token: int,
    ) -> Operation:
        """Submit the routed messages for all origins as one dependency barrier."""
        members, gpus, devices = self._ep_domain_tables(group_id)
        size = len(members)
        if not routes or op not in ("ep_dispatch", "ep_combine"):
            raise SimulationError([_diag(ErrorCode.COMM_OPERATION_INVALID, group_id,
                                         "invalid expert exchange")])
        for origin, row in routes:
            if not 0 <= origin < size or len(row) != size:
                raise SimulationError([_diag(ErrorCode.COMM_OPERATION_INVALID, group_id,
                                             "invalid expert exchange")])
        self._operation_seq += 1
        op_id = f"{op}:{group_id}#{self._operation_seq}"
        collect_details = self.clock.collect_details
        is_dispatch = op == "ep_dispatch"
        max_bytes = 1 << 53
        planned = []
        flows = []
        append_flow = flows.append
        append_planned = planned.append
        total = 0
        flow_id = 0
        for origin, row in routes:
            for target, tokens in enumerate(row):
                if target == origin or not tokens:
                    continue
                if is_dispatch:
                    src, dst = origin, target
                else:
                    src, dst = target, origin
                nbytes = tokens * bytes_per_token
                if not 0 < nbytes <= max_bytes:
                    raise SimulationError([_diag(ErrorCode.COMM_OPERATION_INVALID, group_id,
                                                 "invalid expert message size", str(nbytes))])
                total += nbytes
                if collect_details:
                    append_planned(PlannedFlow(flow_id=flow_id, src=src, dst=dst, bytes=nbytes,
                                               channel_id=0, chunk_id=0, chunk_count=1))
                append_flow(OperationFlow(
                    op_id, flow_id, nbytes, 0, 0, 1, members[src], members[dst],
                    devices[src], devices[dst], gpus[src], gpus[dst], (),
                ))
                flow_id += 1
        assert flows, "the graph emits an exchange only for remote tokens"
        plan = CollectivePlan(op=op, bytes=total, flows=tuple(planned) if collect_details else (),
                              edges=(), algorithm=100, protocol=0, group_type=0)
        operation = Operation(op_id, operation_id(op_id), group_id, op, total, plan,
                              tuple(flows), state="ready",
                              ep_operation=self._operation_seq if self._classifies_ep else None)
        if collect_details:
            self.operations.append(operation)
        self.by_id[op_id] = operation
        self.clock.schedule_at(self.clock.now_ns(), event_class=EventClass.DECIDE,
                               callback=lambda: self._submit_ready(operation))
        return operation

    def submit_point_to_point(
        self,
        *,
        src_rank: Identity,
        dst_rank: Identity,
        bytes_: int,
        deps: Sequence[str] = (),
        kv: bool = False,
        priority_group: int | None = None,
    ) -> Operation:
        """Submit one pipeline activation or KV transfer as a single flow.

        SimCCL plans collectives only; a pipeline send is a point-to-point copy
        between two ranks that already exist in the layout.  It shares the same
        global flow/tag allocator as collectives so it cannot collide with them.
        """

        if not isinstance(bytes_, int) or isinstance(bytes_, bool) or bytes_ <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_OPERATION_INVALID,
                        "communication.p2p.bytes",
                        "point-to-point size must be a positive integer",
                        repr(bytes_),
                    )
                ]
            )
        if priority_group is not None and (
            not kv or type(priority_group) is not int or not 1 <= priority_group <= 7
        ):
            raise SimulationError([_diag(
                ErrorCode.COMM_OPERATION_INVALID, "communication.p2p.priority_group",
                "priority group must be an integer in 1..7 on a KV transfer", repr(priority_group),
            )])
        if src_rank == dst_rank:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.COMM_OPERATION_INVALID,
                        "communication.p2p.ranks",
                        "point-to-point endpoints must differ",
                        src_rank.token,
                    )
                ]
            )
        for rank in (src_rank, dst_rank):
            if rank not in self.layout.ranks:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_INVALID_RANK,
                            "communication.p2p.ranks",
                            "rank is not part of the layout",
                            rank.token,
                        )
                    ]
                )
        for dep in deps:
            if dep not in self.by_id and dep not in self._finished_operations:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.COMM_OPERATION_INVALID,
                            "communication.p2p.deps",
                            "dependency references an unknown operation",
                            dep,
                        )
                    ]
                )

        self._operation_seq += 1
        op_id = f"p2p:{src_rank.value}-to-{dst_rank.value}#{self._operation_seq}"
        src_gpu = self.layout.ranks[src_rank].gpu
        dst_gpu = self.layout.ranks[dst_rank].gpu
        plan = CollectivePlan(
            op="p2p",
            bytes=bytes_,
            flows=(
                PlannedFlow(
                    flow_id=0,
                    src=0,
                    dst=1,
                    bytes=bytes_,
                    channel_id=0,
                    chunk_id=0,
                    chunk_count=1,
                ),
            ),
            edges=(),
            algorithm=100,
            protocol=0,
            group_type=0,
        )
        flow = OperationFlow(
            operation_id=op_id,
            local_flow_id=0,
            bytes=bytes_,
            channel_id=0,
            chunk_id=0,
            chunk_count=1,
            src_rank=src_rank,
            dst_rank=dst_rank,
            src_device=self._device_index[src_gpu],
            dst_device=self._device_index[dst_gpu],
            src_gpu=src_gpu,
            dst_gpu=dst_gpu,
            parents=(),
        )
        operation = Operation(
            id=op_id,
            identity=operation_id(op_id),
            group_id=f"p2p:{src_rank.value}-to-{dst_rank.value}",
            op="p2p",
            bytes=bytes_,
            plan=plan,
            flows=(flow,),
            deps=tuple(deps),
            kv=kv,
            priority_group=priority_group,
        )
        if self.clock.collect_details:
            self.operations.append(operation)
        self.by_id[op_id] = operation

        pending = [dep for dep in deps if dep not in self._finished_operations and self.by_id[dep].state != "done"]
        if pending:
            operation.state = "waiting"
            self._waiting[op_id] = pending
            return operation
        operation.state = "ready"
        now = self.clock.now_ns()
        self.clock.schedule_at(
            now, event_class=EventClass.DECIDE, callback=lambda: self._submit_ready(operation)
        )
        return operation

    # ------------------------------------------------------------------ #
    # Completion
    # ------------------------------------------------------------------ #

    def _on_flow_complete(self, global_flow: int, finish_ns: int) -> None:
        flow = self.flows.get(global_flow)
        if flow is None:
            # A shared clock also carries valid KV/background producers.
            return
        if flow.finish_ns is not None:
            self.violations.append(f"flow {global_flow} completed twice")
            return
        flow.finish_ns = finish_ns
        operation = self.by_id.get(flow.operation_id)
        if operation is None:
            self.violations.append(f"flow {global_flow} is not bound to an operation")
            return
        operation.completed += 1
        expected = len(operation.flows)
        if operation.completed > expected:
            self.violations.append(f"operation {operation.id} completed too many flows")
            return
        if operation.plan.edges:
            self.clock.schedule_at(
                self.clock.now_ns(),
                event_class=EventClass.DECIDE,
                callback=lambda: self._submit_ready(operation),
            )
        if operation.completed == expected:
            operation.state = "done"
            operation.finish_ns = finish_ns
            if self.clock.log is not None:
                self.clock.log.append(
                    finish_ns,
                    EventKind.COLLECTIVE_COMPLETE,
                    operation=operation.identity,
                    payload={
                        "group": operation.group_id,
                        "op": operation.op,
                        "flows": operation.expected,
                        "algorithm": operation.algorithm_name,
                    },
                    cause=operation.submit_record,
                )
            for listener in self._completion_listeners:
                listener(operation)
            self._release_waiters(operation.id)
            if not self.clock.collect_details:
                self._finished_operations.add(operation.id)
                self._finished_flows += len(operation.flows)
                for item in operation.flows:
                    self.flows.pop(item.global_flow, None)
                self.by_id.pop(operation.id)

    def _release_waiters(self, finished_id: str) -> None:
        for op_id, deps in list(self._waiting.items()):
            if finished_id not in deps:
                continue
            remaining = [dep for dep in deps if dep not in self._finished_operations and self.by_id[dep].state != "done"]
            if remaining:
                self._waiting[op_id] = remaining
                continue
            del self._waiting[op_id]
            operation = self.by_id[op_id]
            operation.state = "ready"
            now = self.clock.now_ns()
            self.clock.schedule_at(
                now, event_class=EventClass.DECIDE, callback=lambda op=operation: self._submit_ready(op)
            )

    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        if not self.clock.collect_details:
            return {
                "operations": self._operation_seq,
                "operations_done": len(self._finished_operations),
                "operations_waiting": len(self._waiting),
                "flows_submitted": self._flow_seq,
                "flows_finished": self._finished_flows,
                "max_tag": self._flow_seq,
                "violations": list(self.violations),
            }
        states = collections.Counter(operation.state for operation in self.operations)
        submitted_flows = sum(1 for flow in self.flows.values() if flow.submit_ns is not None)
        finished_flows = sum(1 for flow in self.flows.values() if flow.finish_ns is not None)
        return {
            "operations": len(self.operations),
            "operations_done": states.get("done", 0),
            "operations_waiting": states.get("waiting", 0),
            "flows_submitted": submitted_flows,
            "flows_finished": finished_flows,
            "max_tag": max((flow.tag or 0) for flow in self.flows.values()) if self.flows else 0,
            "violations": list(self.violations),
        }

    def close(self) -> None:
        for planner, _ in self._planners.values():
            planner.destroy()
        self._planners.clear()
