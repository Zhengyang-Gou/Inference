"""Layer execution graph for one pipeline stage.

The graph is data only: it names compute segments, tensor-parallel collectives,
an optional pipeline send, and the exact dependency edges between them.  The
runner is what turns the graph into events on the unified clock.

Per layer the shape is::

    attention -> [AllReduce] -> mlp -> [AllReduce] -> (layer terminal)

Square brackets denote optional tensor-parallel steps. A shared Attention/EP
round runs Attention on each populated rank and exchanges activations across the
group. Attention completion and the layer terminal are distinct dependency points.

The plan carries no time of its own beyond the profile's pure compute duration,
and no communication duration at all: those arrive as completion events.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..config import InstanceConfig, ModelConfig
from ..contracts import (
    Diagnostic,
    ErrorCode,
    Identity,
    SimulationError,
    dtype_nbytes,
)
from .profile import INT64_MAX, ComputeProfile, MeasuredComputeProfile
from .experts import expert_token_route
from ..communication.planner import MAX_COLLECTIVE_BYTES

__all__ = [
    "SegmentKind",
    "BatchSpec",
    "Segment",
    "ExecutionPlan",
    "build_layer_plan",
    "collective_bytes",
]

#: Names accepted by ``build_layer_plan`` for the dependency policy.
OVERLAP_POLICIES = ("none", "across_batches")


class SegmentKind(str, Enum):
    EMBEDDING = "embedding"
    ATTENTION = "attention"
    MOE_ROUTER = "moe_router"
    MLP = "mlp"
    MOE_COMBINE_POST = "moe_combine_post"
    LM_HEAD = "lm_head"
    COLLECTIVE = "collective"
    P2P = "p2p"
    EP_DISPATCH = "ep_dispatch"
    EP_COMBINE = "ep_combine"
    LAYER_JOIN = "layer_join"


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class BatchSpec:
    """One batch of tokens resident on one stage."""

    id: str
    stage: int
    tokens: int
    phase: str = "prefill"
    request: Identity | None = None
    vidur_batch_id: int | None = None
    vidur_request_ids: tuple[int, ...] = ()
    vidur_num_tokens: tuple[int, ...] = ()
    attention_rank: int = 0
    context_tokens: int | None = None
    prefill_routing_key: str | None = None
    final_prefill_chunk: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise SimulationError(
                [_diag(ErrorCode.EXEC_INVALID_BATCH, "batch.id", "id must be a non-empty string")]
            )
        if not isinstance(self.stage, int) or isinstance(self.stage, bool) or self.stage < 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_BATCH,
                        "batch.stage",
                        "stage must be a non-negative integer",
                        repr(self.stage),
                    )
                ]
            )
        if not isinstance(self.tokens, int) or isinstance(self.tokens, bool) or self.tokens <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_BATCH,
                        "batch.tokens",
                        "token count must be a positive integer",
                        repr(self.tokens),
                    )
                ]
            )
        if self.context_tokens is not None and (
            not isinstance(self.context_tokens, int) or isinstance(self.context_tokens, bool)
            or self.context_tokens < self.tokens
        ):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "batch.context_tokens",
                                         "context length must be an integer at least as large as tokens")])
        if self.phase not in ("prefill", "decode"):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_BATCH,
                        "batch.phase",
                        "unsupported batch phase",
                        f"got {self.phase!r}; supported ['prefill', 'decode']",
                    )
                ]
            )

    @property
    def prefill_token_offset(self) -> int:
        if self.phase == "prefill" and self.context_tokens is not None:
            return self.context_tokens - self.tokens
        return 0

    def to_document(self) -> dict:
        document = {
            "id": self.id,
            "stage": self.stage,
            "tokens": self.tokens,
            "phase": self.phase,
        }
        if self.attention_rank:
            document["attention_rank"] = self.attention_rank
        if self.context_tokens is not None:
            document["context_tokens"] = self.context_tokens
        if self.request is not None:
            document["request"] = self.request.token
        if self.vidur_batch_id is not None:
            document["vidur"] = {"batch_id": self.vidur_batch_id,
                "request_ids": list(self.vidur_request_ids), "num_tokens": list(self.vidur_num_tokens)}
        return document


@dataclass(frozen=True)
class Segment:
    id: str
    kind: SegmentKind
    stage: int
    layer: int | None
    deps: tuple[str, ...] = ()
    ns: int = 0
    op: str = ""
    nbytes: int = 0
    group: str = ""
    src_rank: Identity | None = None
    dst_rank: Identity | None = None
    expert_counts: tuple[int, ...] = ()
    attention_rank: int | None = None
    expert_routes: tuple[tuple[int, tuple[int, ...]], ...] = ()

    @property
    def is_compute(self) -> bool:
        return self.kind in (
            SegmentKind.EMBEDDING,
            SegmentKind.ATTENTION,
            SegmentKind.MOE_ROUTER,
            SegmentKind.MLP,
            SegmentKind.MOE_COMBINE_POST,
            SegmentKind.LM_HEAD,
        )

    def to_document(self) -> dict:
        document = {
            "id": self.id,
            "kind": self.kind.value,
            "stage": self.stage,
            "layer": self.layer,
            "deps": list(self.deps),
        }
        if self.is_compute:
            document["compute_ns"] = self.ns
        if self.kind is SegmentKind.COLLECTIVE:
            document.update({"op": self.op, "bytes": self.nbytes, "group": self.group})
        if self.expert_counts:
            document["expert_tokens_by_rank"] = list(self.expert_counts)
        if self.attention_rank is not None:
            document["attention_rank"] = self.attention_rank
        if self.expert_routes:
            document["expert_routes"] = {str(src): list(row) for src, row in self.expert_routes}
        if self.kind is SegmentKind.P2P:
            document.update(
                {
                    "bytes": self.nbytes,
                    "src": self.src_rank.token if self.src_rank else None,
                    "dst": self.dst_rank.token if self.dst_rank else None,
                }
            )
        return document


@dataclass(frozen=True)
class ExecutionPlan:
    batch: BatchSpec
    instance: str
    stage: int
    layers: tuple[int, ...]
    segments: tuple[Segment, ...]
    layer_terminal: Mapping[int, str]
    tp_size: int
    hidden_size: int
    dtype: str
    members: tuple[BatchSpec, ...] = ()

    def batch_document(self) -> dict:
        document = self.batch.to_document()
        if self.members:
            document["members"] = [member.to_document() for member in self.members]
        return document

    def segment(self, segment_id: str) -> Segment:
        for segment in self.segments:
            if segment.id == segment_id:
                return segment
        raise KeyError(segment_id)

    @property
    def compute_ns(self) -> int:
        return sum(segment.ns for segment in self.segments if segment.is_compute)

    def to_document(self) -> dict:
        return {
            "batch": self.batch_document(),
            "instance": self.instance,
            "stage": self.stage,
            "layers": list(self.layers),
            "tp_size": self.tp_size,
            "hidden_size": self.hidden_size,
            "dtype": self.dtype,
            "compute_ns": self.compute_ns,
            "layer_terminal": {str(k): v for k, v in self.layer_terminal.items()},
            "segments": [segment.to_document() for segment in self.segments],
        }


def collective_bytes(hidden_size: int, tokens: int, dtype: str) -> int:
    """Payload of one tensor-parallel AllReduce at a layer boundary."""

    total = hidden_size * tokens * dtype_nbytes(dtype)
    if total <= 0 or total > INT64_MAX:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_OVERFLOW,
                    "plan.collective_bytes",
                    "activation payload is outside the supported range",
                    f"hidden={hidden_size} tokens={tokens} dtype={dtype} bytes={total}",
                )
            ]
        )
    return total


def build_layer_plan(
    *,
    batch: BatchSpec,
    instance: InstanceConfig,
    model: ModelConfig,
    layers: Sequence[int],
    stage: int,
    group: str | None,
    tp_size: int,
    profile: ComputeProfile,
    stage_send: tuple[Identity, Identity, int] | None = None,
    members: tuple[BatchSpec, ...] = (),
) -> ExecutionPlan:
    """Expand one batch into its segment DAG for a single stage."""

    if not layers:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PLAN,
                    "plan.layers",
                    "a stage must own at least one layer",
                    repr(list(layers)),
                )
            ]
        )
    if tp_size < 1:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PLAN,
                    "plan.tp",
                    "tensor-parallel size must be at least one",
                    repr(tp_size),
                )
            ]
        )
    if tp_size > 1 and not group:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PLAN,
                    "plan.group",
                    "tensor parallelism requires a communication group",
                    f"tp={tp_size}",
                )
            ]
        )
    ep_size = instance.parallel.ep
    if ep_size > 1 and (model.moe is None or model.moe.experts % ep_size or tp_size != 1
                        or not 0 <= batch.attention_rank < ep_size):
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PLAN, "plan.moe",
                                     "expert routing requires compatible model and attention rank")])
    experts_per_rank = None
    if isinstance(profile, MeasuredComputeProfile):
        if profile.model != model.id or tp_size != 1 or model.dtype != "bf16" or (
            model.moe is None or ep_size < 2
        ):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.model",
                                         "this profile covers its BF16 model at compatible EP and TP1")])
        experts_per_rank = model.moe.experts // ep_size
        profile.expert_table(experts_per_rank, ep_size=ep_size)
    ordered = tuple(sorted(layers))
    if len(set(ordered)) != len(ordered):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PLAN,
                    "plan.layers",
                    "duplicate layer index in stage",
                    repr(list(layers)),
                )
            ]
        )
    payload = collective_bytes(model.hidden_size, batch.tokens, model.dtype) if tp_size > 1 else 0
    if payload > MAX_COLLECTIVE_BYTES:
        raise SimulationError([_diag(ErrorCode.EXEC_OVERFLOW, "plan.collective_bytes",
                                     "payload exceeds supported SimCCL int32 range", str(payload))])

    by_rank: dict[int, list[BatchSpec]] = {}
    if members:
        if not instance.parallel.shared_attention_ep or stage_send is not None:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PLAN, "plan.members",
                                         "EP rounds require shared Attention/EP and one stage")])
        if (len({member.id for member in members}) != len(members)
                or sum(member.tokens for member in members) != batch.tokens
                or any((member.stage, member.phase) != (stage, batch.phase)
                       or not 0 <= member.attention_rank < ep_size for member in members)):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "plan.members",
                                         "inconsistent members in an EP round")])
        for member in members:
            by_rank.setdefault(member.attention_rank, []).append(member)

    # Attention ranks run in parallel, with one profile query per populated rank.
    populated = by_rank if members else {None: [batch]}
    attention_cost = {}
    rank_tokens: dict[int | None, int] = {}
    lm_head_tokens: dict[int | None, int] = {}
    for rank, items in populated.items():
        rank_tokens[rank] = sum(item.tokens for item in items)
        if batch.phase == "decode":
            lm_head_tokens[rank] = len(items)
        else:
            lm_head_tokens[rank] = sum(1 for item in items if item.final_prefill_chunk)
        if isinstance(profile, MeasuredComputeProfile):
            attention_cost[rank] = profile.attention_batch_ns(
                batch.phase, [(item.tokens, item.context_tokens) for item in items],
            )
        else:
            attention_cost[rank] = sum(
                profile.segment_ns("attention", item.tokens, phase=item.phase,
                                   context_tokens=item.context_tokens)
                for item in items
            )

    prefix = f"{batch.id}/s{stage}"
    segments: list[Segment] = []
    terminals: dict[int, str] = {}
    gate: tuple[str, ...] = ()

    # Optional model-entry token embedding before layer 0 (per populated rank).
    embedding_dep: dict[int | None, tuple[str, ...]] = {}
    if ordered[0] == 0:
        for rank, toks in rank_tokens.items():
            emb_ns = profile.aux_op_ns("embedding", toks)
            if emb_ns > 0:
                emb_id = f"{prefix}/l0/embedding"
                if rank is not None:
                    emb_id += f"/r{rank}"
                segments.append(Segment(emb_id, SegmentKind.EMBEDDING, stage, 0, (),
                                        ns=emb_ns, attention_rank=rank))
                embedding_dep[rank] = (emb_id,)

    moe_layers = frozenset(model.moe.layers) if ep_size > 1 else frozenset()
    routing_sources = sorted(by_rank.items()) if members else ((batch.attention_rank, (batch,)),)
    # Auxiliary profile costs depend on the rank's token count, not the layer.
    moe_aux_costs = {
        rank: (profile.aux_op_ns("post_norm_and_router", tokens),
               profile.aux_op_ns("ep_combine_post", tokens))
        for rank, tokens in rank_tokens.items()
    } if moe_layers.intersection(ordered) else {}
    for layer in ordered:
        is_moe = layer in moe_layers
        compute_routes = []
        comm_routes = []
        if is_moe:
            for rank, items in routing_sources:
                comp_rows = []
                comm_rows = []
                for item in items:
                    comp_by_rank, comm_by_rank, _ = expert_token_route(
                        model.moe, item.prefill_routing_key or item.id, layer, item.tokens, ep_size,
                        token_offset=item.prefill_token_offset if item.prefill_routing_key else 0,
                        track_active_experts=False,
                    )
                    comp_rows.append(comp_by_rank)
                    comm_rows.append(comm_by_rank)
                compute_routes.append((rank, tuple(map(sum, zip(*comp_rows)))))
                comm_routes.append((rank, tuple(map(sum, zip(*comm_rows)))))
        counts = tuple(map(sum, zip(*(row for _, row in compute_routes)))) if compute_routes else ()
        comm_counts = tuple(map(sum, zip(*(row for _, row in comm_routes)))) if comm_routes else ()
        expert_routes = tuple(comm_routes) if comm_routes else ()

        attention_ids = []
        for rank, ns in attention_cost.items():
            attention_id = f"{prefix}/l{layer}/attention"
            if rank is not None:
                attention_id += f"/r{rank}"
            attention_ids.append(attention_id)
            deps = embedding_dep.get(rank, gate) if layer == 0 else gate
            segments.append(Segment(attention_id, SegmentKind.ATTENTION, stage, layer, deps,
                                    ns=ns, attention_rank=rank))
        previous = tuple(attention_ids)

        if members and not is_moe:
            # Dense layers run locally on each Attention rank. The round's
            # next layer and output wait for the current layer on all ranks.
            dense_ids = []
            for (rank, items), attention_id in zip(by_rank.items(), attention_ids):
                dense_id = f"{prefix}/l{layer}/mlp/r{rank}"
                dense_ids.append(dense_id)
                ns = sum(profile.segment_ns("mlp", item.tokens) for item in items)
                segments.append(Segment(dense_id, SegmentKind.MLP, stage, layer, (attention_id,),
                                        ns=ns, attention_rank=rank))
            join = f"{prefix}/l{layer}/join"
            segments.append(Segment(join, SegmentKind.LAYER_JOIN, stage, layer, tuple(dense_ids)))
            previous = (join,)
        else:
            if is_moe:
                # Post-attention RMSNorm + MoE Router run locally after Attention
                # (so layer-ready KV transfer triggers immediately on ATTENTION end).
                router_ids = []
                for rank, attention_id in zip(attention_cost.keys(), attention_ids):
                    router_ns = moe_aux_costs[rank][0]
                    if router_ns > 0:
                        router_id = f"{prefix}/l{layer}/moe_router"
                        if rank is not None:
                            router_id += f"/r{rank}"
                        segments.append(Segment(router_id, SegmentKind.MOE_ROUTER, stage, layer,
                                                (attention_id,), ns=router_ns, attention_rank=rank))
                        router_ids.append(router_id)
                    else:
                        router_ids.append(attention_id)
                previous = tuple(router_ids)

            if tp_size > 1:
                first = f"{prefix}/l{layer}/ar_attn"
                segments.append(
                    Segment(
                        id=first,
                        kind=SegmentKind.COLLECTIVE,
                        stage=stage,
                        layer=layer,
                        deps=previous,
                        op="allreduce",
                        nbytes=payload,
                        group=str(group),
                    )
                )
                previous = (first,)

            remote_tokens = any(sum(row) > row[src] for src, row in comm_routes)
            if remote_tokens:
                dispatch_id = f"{prefix}/l{layer}/ep_dispatch"
                segments.append(Segment(dispatch_id, SegmentKind.EP_DISPATCH, stage, layer,
                                        previous, expert_counts=comm_counts, expert_routes=expert_routes))
                previous = (dispatch_id,)

            mlp_id = f"{prefix}/l{layer}/mlp"
            if counts and isinstance(profile, MeasuredComputeProfile):
                mlp_ns = profile.expert_batch_ns(
                    counts,
                    experts_per_rank=experts_per_rank,
                )
            else:
                mlp_ns = profile.segment_ns("mlp", max(counts) if counts else batch.tokens)
            segments.append(Segment(mlp_id, SegmentKind.MLP, stage, layer, previous,
                                    ns=mlp_ns, expert_counts=counts))
            previous = (mlp_id,)
            if remote_tokens:
                combine_id = f"{prefix}/l{layer}/ep_combine"
                segments.append(Segment(combine_id, SegmentKind.EP_COMBINE, stage, layer,
                                        previous, expert_counts=comm_counts, expert_routes=expert_routes))
                previous = (combine_id,)

            if is_moe:
                # Top-k weighted reduction + residual add on each populated rank after EP combine.
                post_ids = []
                for rank in attention_cost.keys():
                    post_ns = moe_aux_costs[rank][1]
                    if post_ns > 0:
                        post_id = f"{prefix}/l{layer}/moe_combine_post"
                        if rank is not None:
                            post_id += f"/r{rank}"
                        segments.append(Segment(post_id, SegmentKind.MOE_COMBINE_POST, stage, layer,
                                                previous, ns=post_ns, attention_rank=rank))
                        post_ids.append(post_id)
                if len(post_ids) == 1:
                    previous = (post_ids[0],)
                elif len(post_ids) > 1:
                    post_join = f"{prefix}/l{layer}/post_join"
                    segments.append(Segment(post_join, SegmentKind.LAYER_JOIN, stage, layer,
                                            tuple(post_ids)))
                    previous = (post_join,)

            if tp_size > 1:
                second = f"{prefix}/l{layer}/ar_mlp"
                segments.append(
                    Segment(
                        id=second,
                        kind=SegmentKind.COLLECTIVE,
                        stage=stage,
                        layer=layer,
                        deps=(mlp_id,),
                        op="allreduce",
                        nbytes=payload,
                        group=str(group),
                    )
                )
                previous = (second,)

        # Optional final RMSNorm + LM Head after the last model layer.
        if layer == model.num_layers - 1:
            lm_ids = []
            for rank in attention_cost.keys():
                toks = lm_head_tokens[rank]
                if toks > 0:
                    lm_ns = profile.aux_op_ns("lm_head", toks)
                    if lm_ns > 0:
                        lm_id = f"{prefix}/l{layer}/lm_head"
                        if rank is not None:
                            lm_id += f"/r{rank}"
                        segments.append(Segment(lm_id, SegmentKind.LM_HEAD, stage, layer,
                                                previous, ns=lm_ns, attention_rank=rank))
                        lm_ids.append(lm_id)
            if len(lm_ids) == 1:
                previous = (lm_ids[0],)
            elif len(lm_ids) > 1:
                lm_join = f"{prefix}/l{layer}/lm_join"
                segments.append(Segment(lm_join, SegmentKind.LAYER_JOIN, stage, layer, tuple(lm_ids)))
                previous = (lm_join,)

        terminals[layer] = previous[0]
        gate = previous

    if stage_send is not None:
        src_rank, dst_rank, send_bytes = stage_send
        if not isinstance(send_bytes, int) or isinstance(send_bytes, bool) or not 0 < send_bytes <= (1 << 53):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_PLAN,
                        "plan.send_bytes",
                        "pipeline payload must be a positive int64 byte count",
                        repr(send_bytes),
                    )
                ]
            )
        segments.append(
            Segment(
                id=f"{prefix}/send",
                kind=SegmentKind.P2P,
                stage=stage,
                layer=ordered[-1],
                deps=gate,
                nbytes=send_bytes,
                src_rank=src_rank,
                dst_rank=dst_rank,
            )
        )

    seen: set[str] = set()
    for segment in segments:
        if segment.id in seen:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_PLAN,
                        "plan.segments",
                        "duplicate segment id",
                        segment.id,
                    )
                ]
            )
        seen.add(segment.id)
    for segment in segments:
        for dep in segment.deps:
            if dep not in seen:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.EXEC_INVALID_PLAN,
                            f"plan.{segment.id}.deps",
                            "dependency references an unknown segment",
                            dep,
                        )
                    ]
                )

    return ExecutionPlan(
        batch=batch,
        instance=instance.id,
        stage=stage,
        layers=ordered,
        segments=tuple(segments),
        layer_terminal=MappingProxyType(terminals),
        tp_size=tp_size,
        hidden_size=model.hidden_size,
        dtype=model.dtype,
        members=members,
    )
