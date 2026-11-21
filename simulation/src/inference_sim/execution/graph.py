"""Layer execution graph for one pipeline stage.

The graph is data only: it names compute segments, tensor-parallel collectives,
an optional pipeline send, and the exact dependency edges between them.  The
runner is what turns the graph into events on the unified clock.

Per layer the shape is::

    attention -> [AllReduce] -> mlp -> [AllReduce] -> (layer terminal)

Square brackets mean the step exists only when the tensor-parallel size is
greater than one.  A layer becomes KV-ready exactly at its terminal segment, so
layer ``l`` is releasable while layer ``l+1`` is still computing; a stage never
waits for the whole batch before the first layer is usable.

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
from .experts import expert_token_counts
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
    ATTENTION = "attention"
    MLP = "mlp"
    COLLECTIVE = "collective"
    P2P = "p2p"
    EP_DISPATCH = "ep_dispatch"
    EP_COMBINE = "ep_combine"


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

    @property
    def is_compute(self) -> bool:
        return self.kind in (SegmentKind.ATTENTION, SegmentKind.MLP)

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
            "batch": self.batch.to_document(),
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
    if isinstance(profile, MeasuredComputeProfile) and (
        profile.model != model.id or ep_size != 32 or tp_size != 1 or model.dtype != "bf16"
    ):
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.model",
                                     "this measured profile covers its BF16 model at EP32 and TP1")])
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

    prefix = f"{batch.id}/s{stage}"
    segments: list[Segment] = []
    terminals: dict[int, str] = {}
    gate: tuple[str, ...] = ()

    attention_ns = profile.segment_ns("attention", batch.tokens,
                                      phase=batch.phase, context_tokens=batch.context_tokens)
    for layer in ordered:
        is_moe = ep_size > 1 and layer in model.moe.layers
        counts = expert_token_counts(model.moe, batch.id, layer, batch.tokens,
                                     ep_size) if is_moe else ()
        mlp_ns = profile.segment_ns("mlp", max(counts) if counts else batch.tokens)

        attention_id = f"{prefix}/l{layer}/attention"
        segments.append(
            Segment(
                id=attention_id,
                kind=SegmentKind.ATTENTION,
                stage=stage,
                layer=layer,
                deps=gate,
                ns=attention_ns,
            )
        )
        previous = attention_id

        if tp_size > 1:
            first = f"{prefix}/l{layer}/ar_attn"
            segments.append(
                Segment(
                    id=first,
                    kind=SegmentKind.COLLECTIVE,
                    stage=stage,
                    layer=layer,
                    deps=(attention_id,),
                    op="allreduce",
                    nbytes=payload,
                    group=str(group),
                )
            )
            previous = first

        remote_tokens = counts and sum(counts) - counts[batch.attention_rank]
        if remote_tokens:
            dispatch_id = f"{prefix}/l{layer}/ep_dispatch"
            segments.append(Segment(dispatch_id, SegmentKind.EP_DISPATCH, stage, layer,
                                    (previous,), expert_counts=counts))
            previous = dispatch_id

        mlp_id = f"{prefix}/l{layer}/mlp"
        segments.append(
            Segment(
                id=mlp_id,
                kind=SegmentKind.MLP,
                stage=stage,
                layer=layer,
                deps=(previous,),
                ns=mlp_ns,
                expert_counts=counts,
            )
        )
        previous = mlp_id
        if remote_tokens:
            combine_id = f"{prefix}/l{layer}/ep_combine"
            segments.append(Segment(combine_id, SegmentKind.EP_COMBINE, stage, layer,
                                    (previous,), expert_counts=counts))
            previous = combine_id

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
            previous = second

        terminals[layer] = previous
        gate = (previous,)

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
    )
