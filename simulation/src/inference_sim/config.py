"""Configuration loading, validation and canonical snapshotting.

Stage A scope
-------------
Supported document kinds:

``model``
    Architecture, dtype and KV geometry.  Used to compute per-token KV bytes.
``topology``
    Nodes, racks, GPUs (with memory capacity), optional NICs and *directed*
    links.  Endpoints are ``node``, ``node/gpuN`` or ``node/<nic-id>``.
``deployment``
    Maps P/D instances onto real GPUs of a topology and declares TP/PP/EP/DP.
``workload``
    Explicit request arrivals plus the SLO reference each request uses.
``slo``
    TTFT and ITL thresholds.
``policy``
    Binding mode, KV gate mode and prediction switch.  Values that later
    stages implement are *parseable* but rejected by the capability gate.
``scenario``
    Includes the documents above and selects the active workload, policy and
    fixed P/D bindings.

Design rules
------------
* Validation never stops at the first problem: all diagnostics are collected and
  raised together as :class:`~inference_sim.contracts.SimulationError`.
* Unknown fields are rejected.  Silently ignoring a field is how unsupported
  behaviour turns into false results.
* Defaults are applied explicitly and recorded in ``defaults_applied`` together
  with the path and reason, so a resolved scenario is reproducible.
* Canonical documents round-trip: ``dump(load(dump(load(x))))`` is byte-identical
  to ``dump(load(x))``.
* Structural parsing is separate from the *capability gate*
  (:func:`validate_capabilities`).  A document may describe a feature that a
  later stage owns; loading it under an earlier stage fails with
  ``CONFIG_UNSUPPORTED_FEATURE`` and an explicit "requires stage X" reason.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from .contracts import (
    BYTES_PER_MIB,
    Diagnostic,
    ErrorCode,
    Identity,
    IdentityKind,
    SimulationError,
    TIME_UNIT_FACTORS,
    kv_bytes_per_token,
    time_to_ns,
    validate_bytes,
)

__all__ = [
    "SCHEMA_VERSION",
    "STAGES",
    "SUPPORTED_KINDS",
    "SourceRef",
    "ModelConfig",
    "GpuConfig",
    "NodeConfig",
    "LinkConfig",
    "TopologyConfig",
    "ParallelConfig",
    "PlacementEntry",
    "InstanceConfig",
    "DeploymentConfig",
    "RequestConfig",
    "WorkloadConfig",
    "SloConfig",
    "BindingConfig",
    "PolicyConfig",
    "ScenarioConfig",
    "Capabilities",
    "STAGE_CAPABILITIES",
    "capabilities_for",
    "validate_capabilities",
    "ScenarioBundle",
    "load_config",
    "load_document",
    "load_scenario",
    "dump_config",
    "canonical_json",
    "canonical_digest",
    "file_sha256",
]

SCHEMA_VERSION = 1
STAGES = tuple("ABCDEFGHIJKLM")
SUPPORTED_KINDS = (
    "model",
    "topology",
    "deployment",
    "workload",
    "slo",
    "policy",
    "scenario",
)
_SOURCE_TYPES = ("synthetic", "public_model_card", "measured", "derived", "assumed")
_DTYPES = ("fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "int8")
KV_GATE_MODES = _GATE_MODES = ("ready", "srpt", "edf", "p_ffls")
DYNAMO_BINDING_MODES = ("dynamo_ep_aware",)
PAPER_BASELINE_BINDING_MODES = (
    "llm_d_default", "dynamo_ep_aware", "min_ttft", "sglang_cache_aware",
)
MACRO_BINDING_MODES = ("least_loaded", "window_joint", *PAPER_BASELINE_BINDING_MODES)
BINDING_MODES = _BINDING_MODES = ("fixed", "rank_round_robin", *MACRO_BINDING_MODES)

_MISSING = object()


# --------------------------------------------------------------------------- #
# Diagnostics helpers
# --------------------------------------------------------------------------- #


@dataclass
class _Ctx:
    path: str
    diagnostics: list[Diagnostic]
    defaults: list[dict]

    def child(self, suffix: str) -> "_Ctx":
        return _Ctx(f"{self.path}.{suffix}" if self.path else suffix, self.diagnostics, self.defaults)

    def index(self, suffix: str, i: int) -> "_Ctx":
        return _Ctx(f"{self.path}.{suffix}[{i}]", self.diagnostics, self.defaults)

    def error(self, code: ErrorCode, path: str, message: str, detail: str = "") -> None:
        self.diagnostics.append(Diagnostic(code=code, path=path, message=message, detail=detail))

    def default(self, path: str, value: Any, reason: str) -> None:
        self.defaults.append({"path": path, "value": value, "reason": reason})

    @property
    def failed(self) -> bool:
        return bool(self.diagnostics)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_extra(doc: Mapping[str, Any], allowed: Iterable[str], ctx: _Ctx) -> None:
    allowed_set = set(allowed)
    for key in doc:
        if key not in allowed_set:
            ctx.error(
                ErrorCode.CONFIG_INVALID_DOCUMENT,
                f"{ctx.path}.{key}",
                "unknown field",
                f"allowed fields: {sorted(allowed_set)}",
            )


def _require_object(value: Any, ctx: _Ctx) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value must be an object",
            f"got {type(value).__name__}",
        )
        return None
    return value


def _require_list(value: Any, ctx: _Ctx, *, min_len: int = 0) -> list | None:
    if not isinstance(value, list):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value must be a list",
            f"got {type(value).__name__}",
        )
        return None
    if len(value) < min_len:
        ctx.error(
            ErrorCode.CONFIG_OUT_OF_RANGE,
            ctx.path,
            "list has too few entries",
            f"got {len(value)}, minimum {min_len}",
        )
        return None
    return value


def _required(doc: Mapping[str, Any], name: str, ctx: _Ctx) -> Any:
    if name not in doc:
        ctx.error(
            ErrorCode.CONFIG_MISSING_FIELD,
            f"{ctx.path}.{name}",
            "required field is missing",
        )
        return _MISSING
    return doc[name]


def _optional(doc: Mapping[str, Any], name: str, default: Any, ctx: _Ctx, reason: str) -> Any:
    if name in doc:
        return doc[name]
    ctx.default(f"{ctx.path}.{name}", copy.deepcopy(default), reason)
    return copy.deepcopy(default)


def _string(value: Any, ctx: _Ctx, *, allow_empty: bool = False) -> str | None:
    if not isinstance(value, str):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value must be a string",
            f"got {type(value).__name__}",
        )
        return None
    if not allow_empty and not value.strip():
        ctx.error(ErrorCode.CONFIG_OUT_OF_RANGE, ctx.path, "string must not be empty")
        return None
    return value


def _integer(
    value: Any,
    ctx: _Ctx,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if not _is_int(value):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value must be an integer",
            f"got {type(value).__name__}",
        )
        return None
    if minimum is not None and value < minimum:
        ctx.error(
            ErrorCode.CONFIG_OUT_OF_RANGE,
            ctx.path,
            "value is below the allowed minimum",
            f"got {value}, minimum {minimum}",
        )
        return None
    if maximum is not None and value > maximum:
        ctx.error(
            ErrorCode.CONFIG_OUT_OF_RANGE,
            ctx.path,
            "value is above the allowed maximum",
            f"got {value}, maximum {maximum}",
        )
        return None
    return value


def _positive_number(value: Any, ctx: _Ctx, *, maximum: float | None = None) -> float | None:
    if not _is_number(value):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value must be a number",
            f"got {type(value).__name__}",
        )
        return None
    decimal_value = Decimal(str(value))
    if decimal_value <= 0:
        ctx.error(
            ErrorCode.CONFIG_OUT_OF_RANGE,
            ctx.path,
            "value must be positive",
            f"got {value!r}",
        )
        return None
    if maximum is not None and decimal_value > Decimal(str(maximum)):
        ctx.error(
            ErrorCode.CONFIG_OUT_OF_RANGE,
            ctx.path,
            "value is above the allowed maximum",
            f"got {value!r}, maximum {maximum}",
        )
        return None
    return value


def _enum(value: Any, allowed: Sequence[str], ctx: _Ctx) -> str | None:
    if not isinstance(value, str):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value must be a string",
            f"got {type(value).__name__}",
        )
        return None
    if value not in allowed:
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            ctx.path,
            "value is not one of the allowed choices",
            f"got {value!r}; allowed {list(allowed)}",
        )
        return None
    return value


def _identifier(value: Any, ctx: _Ctx, kind: str) -> str | None:
    """Validate an identifier through the shared identity grammar."""

    text = _string(value, ctx)
    if text is None:
        return None
    try:
        Identity(IdentityKind(kind), text)
    except SimulationError as exc:
        ctx.error(
            ErrorCode.CONFIG_INVALID_DOCUMENT,
            ctx.path,
            "identifier does not satisfy the identity grammar",
            str(exc.diagnostics[0]),
        )
        return None
    return text


# --------------------------------------------------------------------------- #
# Value objects
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SourceRef:
    type: str
    reference: str

    def to_document(self) -> dict:
        return {"type": self.type, "reference": self.reference}


MOE_ROUTING_MODES = ("scattered", "legacy_cyclic")
DEFAULT_MOE_ROUTING_MODE = "scattered"
DEFAULT_MOE_SKEW_ALPHA = 0.3


@dataclass(frozen=True)
class MoeConfig:
    experts: int
    top_k: int
    layers: tuple[int, ...]
    seed: int
    routing_mode: str = DEFAULT_MOE_ROUTING_MODE
    skew_alpha: float = DEFAULT_MOE_SKEW_ALPHA

    def to_document(self) -> dict:
        return {
            "experts": self.experts,
            "top_k": self.top_k,
            "layers": list(self.layers),
            "seed": self.seed,
            "routing_mode": self.routing_mode,
            "skew_alpha": self.skew_alpha,
        }


@dataclass(frozen=True)
class ModelConfig:
    id: str
    source: SourceRef
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    max_context_tokens: int
    dtype: str
    kv_dtype: str
    description: str = ""
    moe: MoeConfig | None = None

    @property
    def kv_bytes_per_token(self) -> int:
        return kv_bytes_per_token(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            kv_dtype=self.kv_dtype,
        )

    def to_document(self) -> dict:
        doc = {
            "kind": "model",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source": self.source.to_document(),
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "max_context_tokens": self.max_context_tokens,
            "dtype": self.dtype,
            "kv_dtype": self.kv_dtype,
        }
        query_projection_size = self.num_attention_heads * self.head_dim
        if query_projection_size != self.hidden_size:
            doc["query_projection_size"] = query_projection_size
        if self.moe is not None:
            doc["moe"] = self.moe.to_document()
        if self.description:
            doc["description"] = self.description
        return doc


@dataclass(frozen=True)
class GpuConfig:
    index: int
    memory_bytes: int

    def to_document(self) -> dict:
        return {"index": self.index, "memory_bytes": self.memory_bytes}


@dataclass(frozen=True)
class NicConfig:
    id: str
    gpus: tuple[int, ...]
    leaf: str
    bandwidth_gbps: float
    latency_us: float

    def ports(self, node: str) -> tuple[str, str]:
        return f"{node}/{self.id}:tx", f"{node}/{self.id}:rx"

    def to_document(self) -> dict:
        return {
            "id": self.id, "gpus": list(self.gpus), "leaf": self.leaf,
            "bandwidth_gbps": self.bandwidth_gbps, "latency_us": self.latency_us,
        }


@dataclass(frozen=True)
class NodeConfig:
    id: str
    rack: str
    gpus: tuple[GpuConfig, ...]
    nics: tuple[NicConfig, ...] = ()

    def gpu(self, index: int) -> GpuConfig:
        for item in self.gpus:
            if item.index == index:
                return item
        raise KeyError(index)

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "rack": self.rack,
            "gpus": [gpu.to_document() for gpu in self.gpus],
            **({"nics": [nic.to_document() for nic in self.nics]} if self.nics else {}),
        }


@dataclass(frozen=True)
class LinkConfig:
    src: str
    dst: str
    bandwidth_gbps: float
    latency_us: float

    def to_document(self) -> dict:
        return {
            "src": self.src,
            "dst": self.dst,
            "bandwidth_gbps": self.bandwidth_gbps,
            "latency_us": self.latency_us,
        }


@dataclass(frozen=True)
class TopologyConfig:
    id: str
    source: SourceRef
    nodes: tuple[NodeConfig, ...]
    links: tuple[LinkConfig, ...]
    description: str = ""
    switches: tuple[str, ...] = ()

    def node(self, node_id: str) -> NodeConfig:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    @property
    def fabric_switches(self) -> tuple[str, ...]:
        return self.switches + tuple(port for node in self.nodes for nic in node.nics for port in nic.ports(node.id))

    @property
    def fabric_links(self) -> tuple[LinkConfig, ...]:
        links = list(self.links)
        for node in self.nodes:
            for nic in node.nics:
                tx, rx = nic.ports(node.id)
                links.extend((
                    LinkConfig(tx, nic.leaf, nic.bandwidth_gbps, nic.latency_us),
                    LinkConfig(nic.leaf, rx, nic.bandwidth_gbps, nic.latency_us),
                ))
                for gpu in nic.gpus:
                    endpoint = f"{node.id}/gpu{gpu}"
                    # One physical NIC has a shared uplink per direction. Split
                    # its ports so a pair cannot use the NIC as an on-node switch.
                    links.extend((
                        LinkConfig(endpoint, tx, nic.bandwidth_gbps, 0),
                        LinkConfig(rx, endpoint, nic.bandwidth_gbps, 0),
                    ))
        return tuple(links)

    def link(self, src: str, dst: str) -> LinkConfig:
        for link in self.fabric_links:
            if link.src == src and link.dst == dst:
                return link
        raise KeyError((src, dst))

    @property
    def directed_link_count(self) -> int:
        return len(self.fabric_links)

    def to_document(self) -> dict:
        doc = {
            "kind": "topology",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source": self.source.to_document(),
            "nodes": [node.to_document() for node in self.nodes],
            "links": [link.to_document() for link in self.links],
        }
        if self.switches:
            doc["switches"] = list(self.switches)
        if self.description:
            doc["description"] = self.description
        return doc


@dataclass(frozen=True)
class ParallelConfig:
    tp: int
    pp: int
    ep: int
    dp: int
    shared_attention_ep: bool = False

    @property
    def world_size(self) -> int:
        dp_copies = 1 if self.shared_attention_ep else self.dp
        return self.tp * self.pp * self.ep * dp_copies

    @property
    def attention_ranks(self) -> int:
        return self.dp if self.shared_attention_ep else self.ep

    def to_document(self) -> dict:
        doc = {"tp": self.tp, "pp": self.pp, "ep": self.ep, "dp": self.dp}
        if self.shared_attention_ep:
            doc["shared_attention_ep"] = True
        return doc


@dataclass(frozen=True)
class PlacementEntry:
    node: str
    gpus: tuple[int, ...]

    def to_document(self) -> dict:
        return {"node": self.node, "gpus": list(self.gpus)}


@dataclass(frozen=True)
class InstanceConfig:
    id: str
    role: str
    model: str
    topology: str
    placement: tuple[PlacementEntry, ...]
    parallel: ParallelConfig

    @property
    def gpu_count(self) -> int:
        return sum(len(entry.gpus) for entry in self.placement)

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "role": self.role,
            "model": self.model,
            "topology": self.topology,
            "placement": [entry.to_document() for entry in self.placement],
            "parallel": self.parallel.to_document(),
        }


@dataclass(frozen=True)
class DeploymentConfig:
    id: str
    source: SourceRef
    instances: tuple[InstanceConfig, ...]
    description: str = ""

    def instance(self, instance_id: str) -> InstanceConfig:
        for item in self.instances:
            if item.id == instance_id:
                return item
        raise KeyError(instance_id)

    def to_document(self) -> dict:
        doc = {
            "kind": "deployment",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source": self.source.to_document(),
            "instances": [item.to_document() for item in self.instances],
        }
        if self.description:
            doc["description"] = self.description
        return doc


@dataclass(frozen=True)
class RequestConfig:
    id: str
    arrival: float
    prompt_tokens: int
    max_output_tokens: int
    slo: str | None
    prefix_hashes: tuple[int, ...] = ()

    def to_document(self) -> dict:
        doc = {
            "id": self.id,
            "arrival": self.arrival,
            "prompt_tokens": self.prompt_tokens,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.slo is not None:
            doc["slo"] = self.slo
        if self.prefix_hashes:
            doc["prefix_hashes"] = list(self.prefix_hashes)
        return doc


@dataclass(frozen=True)
class WorkloadConfig:
    id: str
    source: SourceRef
    seed: int
    time_unit: str
    arrival_model: str
    slo: str | None
    requests: tuple[RequestConfig, ...]
    description: str = ""
    prefix_block_tokens: int | None = None

    def arrival_ns(self, request: RequestConfig) -> int:
        return time_to_ns(request.arrival, self.time_unit, path=f"workload.{request.id}.arrival")

    def to_document(self) -> dict:
        doc = {
            "kind": "workload",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source": self.source.to_document(),
            "seed": self.seed,
            "time_unit": self.time_unit,
            "arrival_model": self.arrival_model,
            "requests": [item.to_document() for item in self.requests],
        }
        if self.slo is not None:
            doc["slo"] = self.slo
        if self.description:
            doc["description"] = self.description
        if self.prefix_block_tokens is not None:
            doc["prefix_block_tokens"] = self.prefix_block_tokens
        return doc


@dataclass(frozen=True)
class SloConfig:
    id: str
    ttft_ms: float
    itl_ms: float
    source: SourceRef
    description: str = ""
    handoff_itl_ms: float | None = None
    ttft_mode: str = "fixed"
    ttft_min_ms: float | None = None
    ttft_scale: float | None = None

    @property
    def ttft_ns(self) -> int:
        return time_to_ns(self.ttft_ms, "ms", path=f"slo.{self.id}.ttft_ms")

    @property
    def itl_ns(self) -> int:
        return time_to_ns(self.itl_ms, "ms", path=f"slo.{self.id}.itl_ms")

    @property
    def handoff_itl_ns(self) -> int:
        if self.handoff_itl_ms is None:
            return self.itl_ns
        return time_to_ns(self.handoff_itl_ms, "ms", path=f"slo.{self.id}.handoff_itl_ms")

    def to_document(self) -> dict:
        doc = {
            "kind": "slo",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source": self.source.to_document(),
            "ttft_ms": self.ttft_ms,
            "itl_ms": self.itl_ms,
        }
        if self.description:
            doc["description"] = self.description
        for field in ("handoff_itl_ms", "ttft_min_ms", "ttft_scale"):
            if (value := getattr(self, field)) is not None:
                doc[field] = value
        if self.ttft_mode != "fixed":
            doc["ttft_mode"] = self.ttft_mode
        return doc


@dataclass(frozen=True)
class BindingConfig:
    request: str
    prefill_instance: str
    decode_instance: str
    prefill_rank: int | None = None
    decode_rank: int | None = None

    def to_document(self) -> dict:
        return {
            "request": self.request,
            "prefill_instance": self.prefill_instance,
            "decode_instance": self.decode_instance,
            **({"prefill_rank": self.prefill_rank, "decode_rank": self.decode_rank}
               if self.prefill_rank is not None else {}),
        }


@dataclass(frozen=True)
class PolicyConfig:
    id: str
    binding_mode: str
    binding_window_ms: float
    binding_max_wait_ms: float
    kv_gate_mode: str
    kv_block_bytes: int
    kv_budget_window_ms: float
    kv_concurrency: int
    kv_safety_margin: float
    prediction_enabled: bool
    source: SourceRef
    description: str = ""
    kv_slo_aging_milli: int = 1000
    kv_slo_max_wait_ms: float = 10.0
    kv_slo_poll_ms: float = 1.0

    def to_document(self) -> dict:
        doc = {
            "kind": "policy",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source": self.source.to_document(),
            "binding": {
                "mode": self.binding_mode,
                "window_ms": self.binding_window_ms,
                "max_wait_ms": self.binding_max_wait_ms,
            },
            "kv_gate": {
                "mode": self.kv_gate_mode,
                "block_bytes": self.kv_block_bytes,
                "budget_window_ms": self.kv_budget_window_ms,
                "concurrency": self.kv_concurrency,
                "safety_margin": self.kv_safety_margin,
                "slo_aging_milli": self.kv_slo_aging_milli,
                "slo_max_wait_ms": self.kv_slo_max_wait_ms,
                "slo_poll_ms": self.kv_slo_poll_ms,
            },
            "prediction": {"enabled": self.prediction_enabled},
        }
        if self.description:
            doc["description"] = self.description
        return doc


@dataclass(frozen=True)
class EpBatchingConfig:
    prefill_requests_per_rank: int = 16
    decode_requests_per_rank: int = 32
    prefill_tokens_per_rank: int | None = None
    prefill_chunk_tokens: int | None = None

    def __post_init__(self) -> None:
        chunk = self.prefill_chunk_tokens
        if chunk is not None and (type(chunk) is not int or chunk < 1):
            raise ValueError("prefill_chunk_tokens must be a positive integer")
        budget = self.prefill_tokens_per_rank
        if chunk is not None and budget is not None and chunk > budget:
            raise ValueError("prefill_chunk_tokens must not exceed prefill_tokens_per_rank")

    def to_document(self) -> dict:
        doc = {
            "prefill_requests_per_rank": self.prefill_requests_per_rank,
            "decode_requests_per_rank": self.decode_requests_per_rank,
        }
        if self.prefill_tokens_per_rank is not None:
            doc["prefill_tokens_per_rank"] = self.prefill_tokens_per_rank
        if self.prefill_chunk_tokens is not None:
            doc["prefill_chunk_tokens"] = self.prefill_chunk_tokens
        return doc


@dataclass(frozen=True)
class ScenarioConfig:
    id: str
    stage: str
    seed: int
    includes: tuple[str, ...]
    workload: str
    policy: str
    bindings: tuple[BindingConfig, ...]
    drain_timeout_ms: float
    description: str = ""
    compute_profile: str | None = None
    ep_batching: EpBatchingConfig | None = None

    def to_document(self) -> dict:
        doc = {
            "kind": "scenario",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "stage": self.stage,
            "seed": self.seed,
            "includes": list(self.includes),
            "workload": self.workload,
            "policy": self.policy,
            "bindings": [item.to_document() for item in self.bindings],
            "run": {"drain_timeout_ms": self.drain_timeout_ms},
        }
        if self.compute_profile is not None:
            doc["run"]["compute_profile"] = self.compute_profile
        if self.ep_batching is not None:
            doc["run"]["ep_batching"] = self.ep_batching.to_document()
        if self.description:
            doc["description"] = self.description
        return doc


ConfigDocument = (
    ModelConfig
    | TopologyConfig
    | DeploymentConfig
    | WorkloadConfig
    | SloConfig
    | PolicyConfig
    | ScenarioConfig
)


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #


_HEADER_FIELDS = ("kind", "schema_version", "id", "source", "description")

_MODEL_FIELDS = _HEADER_FIELDS + (
    "num_layers",
    "hidden_size",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "query_projection_size",
    "vocab_size",
    "max_context_tokens",
    "dtype",
    "kv_dtype",
    "moe",
)
_TOPOLOGY_FIELDS = _HEADER_FIELDS + ("nodes", "links", "switches")
_DEPLOYMENT_FIELDS = _HEADER_FIELDS + ("instances",)
_WORKLOAD_FIELDS = _HEADER_FIELDS + (
    "seed",
    "time_unit",
    "arrival_model",
    "slo",
    "requests",
    "prefix_block_tokens",
)
_SLO_FIELDS = _HEADER_FIELDS + ("ttft_ms", "itl_ms", "handoff_itl_ms",
                                "ttft_mode", "ttft_min_ms", "ttft_scale")
_POLICY_FIELDS = _HEADER_FIELDS + ("binding", "kv_gate", "prediction")
_SCENARIO_FIELDS = ("kind", "schema_version", "id", "description", "stage") + (
    "seed",
    "includes",
    "workload",
    "policy",
    "bindings",
    "run",
)


def _parse_header(
    doc: Mapping[str, Any], ctx: _Ctx, expected_kind: str, allowed: Sequence[str]
) -> tuple[str, Any] | None:
    _reject_extra(doc, allowed, ctx)

    kind_value = _required(doc, "kind", ctx)
    if kind_value is _MISSING:
        return None
    kind = _string(kind_value, ctx)
    if kind is None:
        return None
    if kind != expected_kind:
        ctx.error(
            ErrorCode.CONFIG_INVALID_DOCUMENT,
            f"{ctx.path}.kind",
            "document kind does not match the expected kind",
            f"expected {expected_kind!r}, got {kind!r}",
        )
        return None

    version = _required(doc, "schema_version", ctx)
    if version is _MISSING:
        return None
    if not _is_int(version):
        ctx.error(
            ErrorCode.CONFIG_INVALID_TYPE,
            f"{ctx.path}.schema_version",
            "schema_version must be an integer",
            f"got {type(version).__name__}",
        )
        return None
    if version != SCHEMA_VERSION:
        ctx.error(
            ErrorCode.CONFIG_UNSUPPORTED_SCHEMA_VERSION,
            f"{ctx.path}.schema_version",
            "unsupported schema version",
            f"got {version}, supported {SCHEMA_VERSION}",
        )
        return None

    identifier = _required(doc, "id", ctx)
    if identifier is _MISSING:
        return None
    doc_id = _identifier(identifier, ctx.child("id"), "request")
    if doc_id is None:
        return None
    return doc_id, kind


def _parse_source(doc: Mapping[str, Any], ctx: _Ctx, *, required: bool) -> SourceRef | None:
    if "source" not in doc:
        if not required:
            ctx.default(f"{ctx.path}.source", {"type": "assumed", "reference": "user-authored"}, "schema default")
            return SourceRef("assumed", "user-authored")
        ctx.error(ErrorCode.CONFIG_MISSING_FIELD, f"{ctx.path}.source", "required field is missing")
        return None
    source_doc = _require_object(doc["source"], ctx.child("source"))
    if source_doc is None:
        return None
    _reject_extra(source_doc, ("type", "reference"), ctx.child("source"))
    type_value = _required(source_doc, "type", ctx.child("source"))
    reference_value = _required(source_doc, "reference", ctx.child("source"))
    if type_value is _MISSING or reference_value is _MISSING:
        return None
    source_type = _enum(type_value, _SOURCE_TYPES, ctx.child("source.type"))
    reference = _string(reference_value, ctx.child("source.reference"))
    if source_type is None or reference is None:
        return None
    return SourceRef(source_type, reference)


def _parse_description(doc: Mapping[str, Any], ctx: _Ctx) -> str:
    if "description" not in doc:
        return ""
    text = _string(doc["description"], ctx.child("description"), allow_empty=True)
    return text or ""


def parse_model(doc: Mapping[str, Any], ctx: _Ctx) -> ModelConfig | None:
    header = _parse_header(doc, ctx, "model", _MODEL_FIELDS)
    if header is None:
        return None
    model_id, _ = header
    before = len(ctx.diagnostics)

    source = _parse_source(doc, ctx, required=True)

    def int_field(name: str, minimum: int) -> int | None:
        raw = _required(doc, name, ctx)
        if raw is _MISSING:
            return None
        return _integer(raw, ctx.child(name), minimum=minimum)

    num_layers = int_field("num_layers", 1)
    hidden_size = int_field("hidden_size", 1)
    num_attention_heads = int_field("num_attention_heads", 1)
    num_kv_heads = int_field("num_kv_heads", 1)
    head_dim = int_field("head_dim", 1)
    vocab_size = int_field("vocab_size", 1)
    max_context_tokens = int_field("max_context_tokens", 1)

    dtype_raw = _required(doc, "dtype", ctx)
    dtype = None if dtype_raw is _MISSING else _enum(dtype_raw, _DTYPES, ctx.child("dtype"))
    kv_dtype_raw = _optional(doc, "kv_dtype", dtype, ctx, "defaults to dtype")
    kv_dtype = (
        None
        if kv_dtype_raw is None
        else _enum(kv_dtype_raw, _DTYPES, ctx.child("kv_dtype"))
    )

    projection_field = "query_projection_size" if "query_projection_size" in doc else "hidden_size"
    projection_size = int_field(projection_field, 1) if projection_field != "hidden_size" else hidden_size
    if None not in (num_attention_heads, head_dim, projection_size):
        if num_attention_heads * head_dim != projection_size:
            ctx.error(
                ErrorCode.CONFIG_OUT_OF_RANGE,
                f"{ctx.path}.{projection_field}",
                f"{projection_field} must equal num_attention_heads * head_dim",
                f"{projection_size} != {num_attention_heads} * {head_dim}",
            )
    if None not in (num_kv_heads, num_attention_heads):
        if num_kv_heads > num_attention_heads:
            ctx.error(
                ErrorCode.CONFIG_OUT_OF_RANGE,
                f"{ctx.path}.num_kv_heads",
                "num_kv_heads must not exceed num_attention_heads",
                f"{num_kv_heads} > {num_attention_heads}",
            )
        elif num_attention_heads % num_kv_heads != 0:
            ctx.error(
                ErrorCode.CONFIG_OUT_OF_RANGE,
                f"{ctx.path}.num_kv_heads",
                "num_attention_heads must be a multiple of num_kv_heads",
                f"{num_attention_heads} % {num_kv_heads} != 0",
            )

    moe = None
    if "moe" in doc:
        moe_ctx = ctx.child("moe")
        spec = _require_object(doc["moe"], moe_ctx)
        if spec is not None:
            _reject_extra(spec, ("experts", "top_k", "layers", "seed"), moe_ctx)
            experts = _integer(_required(spec, "experts", moe_ctx), moe_ctx.child("experts"), minimum=2)
            top_k = _integer(_required(spec, "top_k", moe_ctx), moe_ctx.child("top_k"), minimum=1)
            seed = _integer(spec.get("seed", 0), moe_ctx.child("seed"), minimum=0)
            items = _require_list(_required(spec, "layers", moe_ctx), moe_ctx.child("layers"), min_len=1)
            layers = []
            for index, value in enumerate(items or []):
                layer_ctx = moe_ctx.index("layers", index)
                layer = _integer(value, layer_ctx, minimum=0)
                if layer is not None:
                    if layer in layers or (num_layers is not None and layer >= num_layers):
                        layer_ctx.error(ErrorCode.CONFIG_OUT_OF_RANGE, layer_ctx.path,
                                        "MoE layer must be unique and within the model")
                    layers.append(layer)
            routing_mode = spec.get("routing_mode", DEFAULT_MOE_ROUTING_MODE)
            if not isinstance(routing_mode, str) or routing_mode not in MOE_ROUTING_MODES:
                moe_ctx.error(
                    ErrorCode.CONFIG_INVALID_VALUE,
                    moe_ctx.child("routing_mode").path,
                    f"routing_mode must be one of {MOE_ROUTING_MODES}",
                    repr(routing_mode),
                )
                routing_mode = DEFAULT_MOE_ROUTING_MODE
            skew_raw = spec.get("skew_alpha", DEFAULT_MOE_SKEW_ALPHA)
            if isinstance(skew_raw, bool) or not isinstance(skew_raw, (int, float)) or skew_raw < 0.0:
                moe_ctx.error(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    moe_ctx.child("skew_alpha").path,
                    "skew_alpha must be a non-negative number",
                    repr(skew_raw),
                )
                skew_alpha = DEFAULT_MOE_SKEW_ALPHA
            else:
                skew_alpha = float(skew_raw)
            if experts is not None and top_k is not None and seed is not None:
                if top_k > experts:
                    moe_ctx.error(ErrorCode.CONFIG_OUT_OF_RANGE, moe_ctx.path,
                                  "MoE top_k exceeds the expert count")
                moe = MoeConfig(
                    experts, top_k, tuple(sorted(layers)), seed,
                    routing_mode=routing_mode, skew_alpha=skew_alpha,
                )
    if len(ctx.diagnostics) != before:
        return None
    return ModelConfig(
        id=model_id,
        source=source,  # type: ignore[arg-type]
        num_layers=num_layers,  # type: ignore[arg-type]
        hidden_size=hidden_size,  # type: ignore[arg-type]
        num_attention_heads=num_attention_heads,  # type: ignore[arg-type]
        num_kv_heads=num_kv_heads,  # type: ignore[arg-type]
        head_dim=head_dim,  # type: ignore[arg-type]
        vocab_size=vocab_size,  # type: ignore[arg-type]
        max_context_tokens=max_context_tokens,  # type: ignore[arg-type]
        dtype=dtype,  # type: ignore[arg-type]
        kv_dtype=kv_dtype,  # type: ignore[arg-type]
        description=_parse_description(doc, ctx),
        moe=moe,
    )


_ENDPOINT_RE_HINT = "endpoint must be 'node', 'node/gpuN' or 'node/<nic-id>'"


def _parse_endpoint(text: str) -> tuple[str, str | None] | None:
    node, _, rest = text.partition("/")
    if not node:
        return None
    if not rest:
        return node, None
    return node, rest


def _validate_endpoint(text: str, topology_nodes: Mapping[str, NodeConfig], ctx: _Ctx, *, nic_ids: Mapping[str, set[str]] | None = None) -> str | None:
    parsed = _parse_endpoint(text)
    if parsed is None:
        ctx.error(ErrorCode.CONFIG_INVALID_DOCUMENT, ctx.path, _ENDPOINT_RE_HINT, f"got {text!r}")
        return None
    node_ref, rest = parsed
    if node_ref not in topology_nodes:
        ctx.error(
            ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
            ctx.path,
            "endpoint references an unknown node",
            f"got {text!r}, nodes {sorted(topology_nodes)}",
        )
        return None
    node = topology_nodes[node_ref]
    if rest is None:
        return text
    if rest.startswith("gpu"):
        suffix = rest[3:]
        if not suffix.isdigit():
            ctx.error(ErrorCode.CONFIG_INVALID_DOCUMENT, ctx.path, _ENDPOINT_RE_HINT, f"got {text!r}")
            return None
        index = int(suffix)
        try:
            node.gpu(index)
        except KeyError:
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                ctx.path,
                "endpoint references an unknown gpu",
                f"got {text!r}, node {node.id} gpus {[g.index for g in node.gpus]}",
            )
            return None
        return text
    if nic_ids is not None and rest not in nic_ids.get(node_ref, set()):
        ctx.error(
            ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
            ctx.path,
            "endpoint references an unknown nic",
            f"got {text!r}",
        )
        return None
    return text


def _parse_nics(raw: Any, gpus: Sequence[GpuConfig], ctx: _Ctx) -> tuple[NicConfig, ...]:
    nics = []
    ids: set[str] = set()
    assigned: set[int] = set()
    expected = {gpu.index for gpu in gpus}
    for i, raw_nic in enumerate(_require_list(raw, ctx.child("nics"), min_len=1) or ()):
        path = ctx.index("nics", i)
        doc = _require_object(raw_nic, path)
        if doc is None:
            continue
        _reject_extra(doc, ("id", "gpus", "leaf", "bandwidth_gbps", "latency_us"), path)
        name = _identifier(_required(doc, "id", path), path.child("id"), "node")
        leaf = _identifier(_required(doc, "leaf", path), path.child("leaf"), "node")
        bandwidth = _positive_number(_required(doc, "bandwidth_gbps", path), path.child("bandwidth_gbps"))
        delay = _optional(doc, "latency_us", 0.5, path, "NIC access propagation default")
        latency = 0.0 if type(delay) in (int, float) and delay == 0 else _positive_number(delay, path.child("latency_us"))
        slots = []
        for j, value in enumerate(_require_list(_required(doc, "gpus", path), path.child("gpus"), min_len=1) or ()):
            index = _integer(value, path.index("gpus", j), minimum=0)
            if index is None:
                continue
            if index not in expected or index in assigned:
                path.error(ErrorCode.CONFIG_INVALID_DOCUMENT, f"{path.path}.gpus",
                           "NIC must reference a local GPU assigned only once", str(index))
            assigned.add(index)
            slots.append(index)
        if name is not None and (name in ids or "/" in name or ":" in name):
            path.error(ErrorCode.CONFIG_INVALID_DOCUMENT, f"{path.path}.id", "invalid or duplicate NIC ID", name)
        if name is not None and leaf is not None and bandwidth is not None and latency is not None and slots:
            ids.add(name)
            nics.append(NicConfig(name, tuple(slots), leaf, bandwidth, latency))
    if assigned != expected:
        ctx.error(ErrorCode.CONFIG_INVALID_DOCUMENT, f"{ctx.path}.nics", "each GPU needs one NIC assignment",
                  f"missing GPU IDs: {sorted(expected - assigned)}")
    return tuple(nics)


def parse_topology(doc: Mapping[str, Any], ctx: _Ctx) -> TopologyConfig | None:
    header = _parse_header(doc, ctx, "topology", _TOPOLOGY_FIELDS)
    if header is None:
        return None
    topology_id, _ = header
    before = len(ctx.diagnostics)

    source = _parse_source(doc, ctx, required=True)

    nodes_raw = _required(doc, "nodes", ctx)
    nodes_error_baseline = len(ctx.diagnostics)
    nodes: list[NodeConfig] = []
    if nodes_raw is not _MISSING:
        items = _require_list(nodes_raw, ctx.child("nodes"), min_len=1)
        if items is not None:
            seen_nodes: set[str] = set()
            for i, item in enumerate(items):
                node_ctx = ctx.index("nodes", i)
                node_doc = _require_object(item, node_ctx)
                if node_doc is None:
                    continue
                _reject_extra(node_doc, ("id", "rack", "gpus", "nics"), node_ctx)
                node_identifier = _required(node_doc, "id", node_ctx)
                if node_identifier is _MISSING:
                    continue
                node_name = _identifier(node_identifier, node_ctx.child("id"), "node")
                if node_name is None:
                    continue
                if node_name in seen_nodes:
                    node_ctx.error(
                        ErrorCode.CONFIG_DUPLICATE_ID,
                        f"{node_ctx.path}.id",
                        "duplicate node id in topology",
                        node_name,
                    )
                    continue
                seen_nodes.add(node_name)
                rack_raw = _required(node_doc, "rack", node_ctx)
                rack = (
                    None
                    if rack_raw is _MISSING
                    else _identifier(rack_raw, node_ctx.child("rack"), "node")
                )
                gpus_raw = _required(node_doc, "gpus", node_ctx)
                gpus: list[GpuConfig] = []
                if gpus_raw is not _MISSING:
                    gpu_items = _require_list(gpus_raw, node_ctx.child("gpus"), min_len=1)
                    if gpu_items is not None:
                        seen_gpu: set[int] = set()
                        for j, gpu_item in enumerate(gpu_items):
                            gpu_ctx = node_ctx.index("gpus", j)
                            gpu_doc = _require_object(gpu_item, gpu_ctx)
                            if gpu_doc is None:
                                continue
                            _reject_extra(gpu_doc, ("index", "memory_bytes"), gpu_ctx)
                            index_raw = _required(gpu_doc, "index", gpu_ctx)
                            memory_raw = _required(gpu_doc, "memory_bytes", gpu_ctx)
                            if index_raw is _MISSING or memory_raw is _MISSING:
                                continue
                            index = _integer(index_raw, gpu_ctx.child("index"), minimum=0)
                            memory = _integer(memory_raw, gpu_ctx.child("memory_bytes"), minimum=1)
                            if index is None or memory is None:
                                continue
                            if index in seen_gpu:
                                gpu_ctx.error(
                                    ErrorCode.CONFIG_DUPLICATE_ID,
                                    f"{gpu_ctx.path}.index",
                                    "duplicate gpu index within node",
                                    str(index),
                                )
                                continue
                            seen_gpu.add(index)
                            try:
                                validate_bytes(memory, path=f"{gpu_ctx.path}.memory_bytes")
                            except SimulationError as exc:
                                gpu_ctx.error(
                                    ErrorCode.CONFIG_OUT_OF_RANGE,
                                    f"{gpu_ctx.path}.memory_bytes",
                                    "invalid gpu memory capacity",
                                    str(exc.diagnostics[0]),
                                )
                                continue
                            gpus.append(GpuConfig(index=index, memory_bytes=memory))
                if rack is not None and gpus:
                    nics = _parse_nics(node_doc["nics"], gpus, node_ctx) if "nics" in node_doc else ()
                    nodes.append(NodeConfig(id=node_name, rack=rack, gpus=tuple(gpus), nics=nics))

    node_map = {node.id: node for node in nodes}
    # If the node block already failed, endpoint resolution would only emit
    # cascading "unknown node/gpu" noise.  Link structure is still validated.
    nodes_usable = len(ctx.diagnostics) == nodes_error_baseline

    switches: set[str] = set()
    if "switches" in doc:
        for index, value in enumerate(_require_list(doc["switches"], ctx.child("switches")) or []):
            switch_ctx = ctx.index("switches", index)
            switch = _identifier(value, switch_ctx, "node")
            if switch is None:
                continue
            if "/" in switch or switch in node_map or switch in switches:
                switch_ctx.error(ErrorCode.CONFIG_DUPLICATE_ID, switch_ctx.path,
                                 "switch must be a distinct plain identifier", switch)
                continue
            switches.add(switch)

    nic_leaves = {nic.leaf for node in nodes for nic in node.nics}
    for leaf in sorted(nic_leaves - switches):
        ctx.error(ErrorCode.CONFIG_UNRESOLVED_REFERENCE, "topology.nodes.nics.leaf",
                  "NIC must connect to a declared switch", leaf)
    attached = {f"{node.id}/gpu{gpu}" for node in nodes for nic in node.nics for gpu in nic.gpus}

    links_raw = _optional(doc, "links", [], ctx, "schema default")
    links: list[LinkConfig] = []
    if links_raw is not None:
        items = _require_list(links_raw, ctx.child("links"))
        if items is not None:
            seen_links: set[tuple[str, str]] = set()
            for i, item in enumerate(items):
                link_ctx = ctx.index("links", i)
                link_doc = _require_object(item, link_ctx)
                if link_doc is None:
                    continue
                _reject_extra(link_doc, ("src", "dst", "bandwidth_gbps", "latency_us"), link_ctx)
                src_raw = _required(link_doc, "src", link_ctx)
                dst_raw = _required(link_doc, "dst", link_ctx)
                bw_raw = _required(link_doc, "bandwidth_gbps", link_ctx)
                lat_raw = _required(link_doc, "latency_us", link_ctx)
                if _MISSING in (src_raw, dst_raw, bw_raw, lat_raw):
                    continue
                src_text = _string(src_raw, link_ctx.child("src"))
                dst_text = _string(dst_raw, link_ctx.child("dst"))
                bandwidth = _positive_number(bw_raw, link_ctx.child("bandwidth_gbps"))
                latency = _positive_number(lat_raw, link_ctx.child("latency_us")) if lat_raw != 0 else 0.0
                if latency is None or bandwidth is None or src_text is None or dst_text is None:
                    continue
                if src_text == dst_text:
                    link_ctx.error(
                        ErrorCode.CONFIG_OUT_OF_RANGE,
                        link_ctx.path,
                        "self-loop link is not a valid network resource",
                        f"{src_text} -> {dst_text}",
                    )
                    continue
                if nodes_usable:
                    if src_text not in switches:
                        _validate_endpoint(src_text, node_map, link_ctx.child("src"))
                    if dst_text not in switches:
                        _validate_endpoint(dst_text, node_map, link_ctx.child("dst"))
                if ((src_text in attached and dst_text in nic_leaves)
                        or (dst_text in attached and src_text in nic_leaves)):
                    link_ctx.error(ErrorCode.CONFIG_INVALID_DOCUMENT, link_ctx.path,
                                   "a GPU with NIC placement must not link directly to a leaf",
                                   f"{src_text} -> {dst_text}")
                key = (src_text, dst_text)
                if key in seen_links:
                    link_ctx.error(
                        ErrorCode.CONFIG_DUPLICATE_ID,
                        link_ctx.path,
                        "duplicate directed link",
                        f"{src_text} -> {dst_text}",
                    )
                    continue
                seen_links.add(key)
                links.append(
                    LinkConfig(
                        src=src_text,
                        dst=dst_text,
                        bandwidth_gbps=bandwidth,
                        latency_us=latency,
                    )
                )

    if len(ctx.diagnostics) != before:
        return None
    return TopologyConfig(
        id=topology_id,
        source=source,  # type: ignore[arg-type]
        nodes=tuple(nodes),
        links=tuple(links),
        description=_parse_description(doc, ctx),
        switches=tuple(sorted(switches)),
    )


def parse_deployment(doc: Mapping[str, Any], ctx: _Ctx) -> DeploymentConfig | None:
    header = _parse_header(doc, ctx, "deployment", _DEPLOYMENT_FIELDS)
    if header is None:
        return None
    deployment_id, _ = header
    before = len(ctx.diagnostics)

    source = _parse_source(doc, ctx, required=True)
    instances_raw = _required(doc, "instances", ctx)
    instances: list[InstanceConfig] = []
    if instances_raw is not _MISSING:
        items = _require_list(instances_raw, ctx.child("instances"), min_len=1)
        if items is not None:
            seen: set[str] = set()
            for i, item in enumerate(items):
                inst_ctx = ctx.index("instances", i)
                inst_doc = _require_object(item, inst_ctx)
                if inst_doc is None:
                    continue
                _reject_extra(inst_doc, ("id", "role", "model", "topology", "placement", "parallel"), inst_ctx)
                ident_raw = _required(inst_doc, "id", inst_ctx)
                role_raw = _required(inst_doc, "role", inst_ctx)
                model_raw = _required(inst_doc, "model", inst_ctx)
                topology_raw = _required(inst_doc, "topology", inst_ctx)
                placement_raw = _required(inst_doc, "placement", inst_ctx)
                if _MISSING in (ident_raw, role_raw, model_raw, topology_raw, placement_raw):
                    continue
                inst_id = _identifier(ident_raw, inst_ctx.child("id"), "instance")
                if inst_id is None:
                    continue
                if inst_id in seen:
                    inst_ctx.error(
                        ErrorCode.CONFIG_DUPLICATE_ID,
                        f"{inst_ctx.path}.id",
                        "duplicate instance id in deployment",
                        inst_id,
                    )
                    continue
                seen.add(inst_id)
                role = _enum(role_raw, ("prefill", "decode"), inst_ctx.child("role"))
                model_ref = _string(model_raw, inst_ctx.child("model"))
                topology_ref = _string(topology_raw, inst_ctx.child("topology"))

                placement: list[PlacementEntry] = []
                placement_items = _require_list(placement_raw, inst_ctx.child("placement"), min_len=1)
                if placement_items is not None:
                    for j, entry in enumerate(placement_items):
                        entry_ctx = inst_ctx.index("placement", j)
                        entry_doc = _require_object(entry, entry_ctx)
                        if entry_doc is None:
                            continue
                        _reject_extra(entry_doc, ("node", "gpus"), entry_ctx)
                        node_raw = _required(entry_doc, "node", entry_ctx)
                        gpus_raw = _required(entry_doc, "gpus", entry_ctx)
                        if node_raw is _MISSING or gpus_raw is _MISSING:
                            continue
                        node_name = _identifier(node_raw, entry_ctx.child("node"), "node")
                        gpu_items = _require_list(gpus_raw, entry_ctx.child("gpus"), min_len=1)
                        indices: list[int] = []
                        if gpu_items is not None:
                            for k, gpu_value in enumerate(gpu_items):
                                index = _integer(
                                    gpu_value,
                                    entry_ctx.index("gpus", k),
                                    minimum=0,
                                )
                                if index is None:
                                    continue
                                if index in indices:
                                    entry_ctx.error(
                                        ErrorCode.CONFIG_DUPLICATE_ID,
                                        f"{entry_ctx.path}.gpus[{k}]",
                                        "duplicate gpu index in placement entry",
                                        str(index),
                                    )
                                    continue
                                indices.append(index)
                        if node_name is not None and indices:
                            placement.append(PlacementEntry(node=node_name, gpus=tuple(indices)))

                parallel_doc = _optional(
                    inst_doc,
                    "parallel",
                    {"tp": 1, "pp": 1, "ep": 1, "dp": 1},
                    inst_ctx,
                    "schema default (single-GPU parallel shape)",
                )
                parallel = None
                if parallel_doc is not None:
                    p_obj = _require_object(parallel_doc, inst_ctx.child("parallel"))
                    if p_obj is not None:
                        p_ctx = inst_ctx.child("parallel")
                        _reject_extra(p_obj, ("tp", "pp", "ep", "dp", "shared_attention_ep"), p_ctx)
                        shared = p_obj.get("shared_attention_ep", False)
                        values: dict[str, int] = {}
                        for name in ("tp", "pp", "ep", "dp"):
                            raw = _optional(p_obj, name, 1, inst_ctx.child("parallel"), "schema default")
                            value = _integer(raw, inst_ctx.child("parallel").child(name), minimum=1)
                            if value is not None:
                                values[name] = value
                        if not isinstance(shared, bool):
                            p_ctx.error(ErrorCode.CONFIG_INVALID_TYPE, f"{p_ctx.path}.shared_attention_ep",
                                        "shared_attention_ep must be a boolean")
                        elif len(values) == 4:
                            parallel = ParallelConfig(**values, shared_attention_ep=shared)
                            if shared and (parallel.tp != 1 or parallel.pp != 1 or parallel.dp != parallel.ep):
                                p_ctx.error(ErrorCode.CONFIG_OUT_OF_RANGE, p_ctx.path,
                                            "shared attention and expert ranks require TP=PP=1 and DP=EP")

                if role and model_ref and topology_ref and placement and parallel:
                    instances.append(
                        InstanceConfig(
                            id=inst_id,
                            role=role,
                            model=model_ref,
                            topology=topology_ref,
                            placement=tuple(placement),
                            parallel=parallel,
                        )
                    )

    if len(ctx.diagnostics) != before:
        return None
    return DeploymentConfig(
        id=deployment_id,
        source=source,  # type: ignore[arg-type]
        instances=tuple(instances),
        description=_parse_description(doc, ctx),
    )


def parse_workload(doc: Mapping[str, Any], ctx: _Ctx) -> WorkloadConfig | None:
    header = _parse_header(doc, ctx, "workload", _WORKLOAD_FIELDS)
    if header is None:
        return None
    workload_id, _ = header
    before = len(ctx.diagnostics)

    source = _parse_source(doc, ctx, required=True)
    seed_raw = _optional(doc, "seed", 0, ctx, "schema default")
    seed = _integer(seed_raw, ctx.child("seed"), minimum=0)
    unit_raw = _required(doc, "time_unit", ctx)
    time_unit = None if unit_raw is _MISSING else _string(unit_raw, ctx.child("time_unit"))
    if time_unit is not None and time_unit not in TIME_UNIT_FACTORS:
        ctx.error(
            ErrorCode.CONFIG_INVALID_UNIT,
            f"{ctx.path}.time_unit",
            "unsupported time unit",
            f"got {time_unit!r}; allowed {sorted(TIME_UNIT_FACTORS)}",
        )
        time_unit = None
    arrival_model_raw = _optional(doc, "arrival_model", "explicit", ctx, "schema default")
    arrival_model = (
        None
        if arrival_model_raw is None
        else _enum(arrival_model_raw, ("explicit",), ctx.child("arrival_model"))
    )
    slo = _string(doc["slo"], ctx.child("slo")) if "slo" in doc else None

    prefix_block_tokens = None
    if "prefix_block_tokens" in doc:
        prefix_block_tokens = _integer(doc["prefix_block_tokens"], ctx.child("prefix_block_tokens"), minimum=1)

    requests: list[RequestConfig] = []
    requests_raw = _required(doc, "requests", ctx)
    if requests_raw is not _MISSING:
        items = _require_list(requests_raw, ctx.child("requests"), min_len=1)
        if items is not None:
            seen: set[str] = set()
            for i, item in enumerate(items):
                req_ctx = ctx.index("requests", i)
                req_doc = _require_object(item, req_ctx)
                if req_doc is None:
                    continue
                _reject_extra(
                    req_doc, ("id", "arrival", "prompt_tokens", "max_output_tokens", "slo", "prefix_hashes"),
                    req_ctx,
                )
                ident_raw = _required(req_doc, "id", req_ctx)
                arrival_raw = _required(req_doc, "arrival", req_ctx)
                prompt_raw = _required(req_doc, "prompt_tokens", req_ctx)
                output_raw = _required(req_doc, "max_output_tokens", req_ctx)
                if _MISSING in (ident_raw, arrival_raw, prompt_raw, output_raw):
                    continue
                req_id = _identifier(ident_raw, req_ctx.child("id"), "request")
                if req_id is None:
                    continue
                if req_id in seen:
                    req_ctx.error(
                        ErrorCode.CONFIG_DUPLICATE_ID,
                        f"{req_ctx.path}.id",
                        "duplicate request id in workload",
                        req_id,
                    )
                    continue
                seen.add(req_id)
                if not _is_number(arrival_raw):
                    req_ctx.error(
                        ErrorCode.CONFIG_INVALID_TYPE,
                        f"{req_ctx.path}.arrival",
                        "arrival must be a number in the workload time unit",
                        f"got {type(arrival_raw).__name__}",
                    )
                    continue
                if Decimal(str(arrival_raw)) < 0:
                    req_ctx.error(
                        ErrorCode.CONFIG_OUT_OF_RANGE,
                        f"{req_ctx.path}.arrival",
                        "arrival must not be negative",
                        f"got {arrival_raw!r}",
                    )
                    continue
                prompt_tokens = _integer(prompt_raw, req_ctx.child("prompt_tokens"), minimum=1)
                max_output_tokens = _integer(output_raw, req_ctx.child("max_output_tokens"), minimum=1)
                if prompt_tokens is None or max_output_tokens is None:
                    continue
                req_slo_raw = _optional(req_doc, "slo", slo, req_ctx, "inherits workload slo")
                req_slo = slo
                if "slo" in req_doc:
                    req_slo = _string(req_slo_raw, req_ctx.child("slo"))
                    if req_slo is None:
                        continue
                if time_unit is not None:
                    try:
                        time_to_ns(arrival_raw, time_unit, path=f"{req_ctx.path}.arrival")
                    except SimulationError as exc:
                        req_ctx.error(
                            ErrorCode.CONFIG_OUT_OF_RANGE,
                            f"{req_ctx.path}.arrival",
                            "arrival cannot be converted to nanoseconds",
                            str(exc.diagnostics[0]),
                        )
                        continue
                prefix_hashes = []
                if "prefix_hashes" in req_doc:
                    hashes = _require_list(req_doc["prefix_hashes"], req_ctx.child("prefix_hashes"))
                    if hashes and "prefix_block_tokens" not in doc:
                        ctx.child("prefix_block_tokens").error(
                            ErrorCode.CONFIG_MISSING_FIELD, f"{ctx.path}.prefix_block_tokens",
                            "prefix_block_tokens is required when requests provide prefix_hashes",
                        )
                    for j, raw in enumerate(hashes or ()):
                        value = _integer(raw, req_ctx.index("prefix_hashes", j), minimum=0)
                        if value is not None:
                            prefix_hashes.append(value)
                requests.append(
                    RequestConfig(
                        id=req_id,
                        arrival=arrival_raw,
                        prompt_tokens=prompt_tokens,
                        max_output_tokens=max_output_tokens,
                        slo=req_slo,
                        prefix_hashes=tuple(prefix_hashes),
                    )
                )

    if len(ctx.diagnostics) != before:
        return None
    return WorkloadConfig(
        id=workload_id,
        source=source,  # type: ignore[arg-type]
        seed=seed,  # type: ignore[arg-type]
        time_unit=time_unit,  # type: ignore[arg-type]
        arrival_model=arrival_model,  # type: ignore[arg-type]
        slo=slo,
        requests=tuple(requests),
        description=_parse_description(doc, ctx),
        prefix_block_tokens=prefix_block_tokens,
    )


def parse_slo(doc: Mapping[str, Any], ctx: _Ctx) -> SloConfig | None:
    header = _parse_header(doc, ctx, "slo", _SLO_FIELDS)
    if header is None:
        return None
    slo_id, _ = header
    before = len(ctx.diagnostics)
    source = _parse_source(doc, ctx, required=False)

    ttft_raw = _required(doc, "ttft_ms", ctx)
    itl_raw = _required(doc, "itl_ms", ctx)
    ttft = None if ttft_raw is _MISSING else _positive_number(ttft_raw, ctx.child("ttft_ms"))
    itl = None if itl_raw is _MISSING else _positive_number(itl_raw, ctx.child("itl_ms"))
    if len(ctx.diagnostics) != before:
        return None
    mode = _enum(doc.get("ttft_mode", "fixed"), ("fixed", "prompt_aware"), ctx.child("ttft_mode"))
    optional = {
        field: _positive_number(doc[field], ctx.child(field))
        for field in ("handoff_itl_ms", "ttft_min_ms", "ttft_scale")
        if doc.get(field) is not None
    }
    if len(ctx.diagnostics) != before:
        return None
    return SloConfig(
        id=slo_id,
        ttft_ms=ttft,  # type: ignore[arg-type]
        itl_ms=itl,  # type: ignore[arg-type]
        ttft_mode=mode,
        **optional,
        source=source,  # type: ignore[arg-type]
        description=_parse_description(doc, ctx),
    )


def parse_policy(doc: Mapping[str, Any], ctx: _Ctx) -> PolicyConfig | None:
    header = _parse_header(doc, ctx, "policy", _POLICY_FIELDS)
    if header is None:
        return None
    policy_id, _ = header
    before = len(ctx.diagnostics)
    source = _parse_source(doc, ctx, required=False)

    # Legacy timing and budget fields still round-trip in ready-mode policy snapshots.
    binding_raw = _required(doc, "binding", ctx)
    binding_mode = None
    binding_window = None
    binding_wait = None
    if binding_raw is not _MISSING:
        binding_doc = _require_object(binding_raw, ctx.child("binding"))
        if binding_doc is not None:
            _reject_extra(binding_doc, ("mode", "window_ms", "max_wait_ms"), ctx.child("binding"))
            mode_raw = _optional(binding_doc, "mode", "fixed", ctx.child("binding"), "schema default")
            binding_mode = _enum(mode_raw, _BINDING_MODES, ctx.child("binding").child("mode"))
            window_default = 15.0 if binding_mode == "window_joint" else 50.0
            window_raw = _optional(binding_doc, "window_ms", window_default, ctx.child("binding"), "schema default")
            binding_window = _positive_number(window_raw, ctx.child("binding").child("window_ms"))
            wait_raw = _optional(binding_doc, "max_wait_ms", 200.0, ctx.child("binding"), "schema default")
            binding_wait = _positive_number(wait_raw, ctx.child("binding").child("max_wait_ms"))

    gate_raw = _required(doc, "kv_gate", ctx)
    gate_mode = None
    block_bytes = None
    budget_window = None
    concurrency = None
    safety_margin = None
    slo_aging = None
    slo_max_wait = None
    slo_poll = None
    if gate_raw is not _MISSING:
        gate_doc = _require_object(gate_raw, ctx.child("kv_gate"))
        if gate_doc is not None:
            _reject_extra(
                gate_doc,
                (
                    "mode",
                    "block_bytes",
                    "budget_window_ms",
                    "concurrency",
                    "safety_margin",
                    "slo_aging_milli",
                    "slo_max_wait_ms",
                    "slo_poll_ms",
                ),
                ctx.child("kv_gate"),
            )
            gate_ctx = ctx.child("kv_gate")
            mode_raw = _optional(gate_doc, "mode", "ready", gate_ctx, "schema default")
            gate_mode = _enum(mode_raw, _GATE_MODES, gate_ctx.child("mode"))
            block_default = BYTES_PER_MIB if gate_mode == "ready" else 2 * BYTES_PER_MIB
            block_raw = _optional(gate_doc, "block_bytes", block_default, gate_ctx,
                                  f"schema default ({block_default // BYTES_PER_MIB} MiB)")
            block_bytes = _integer(block_raw, gate_ctx.child("block_bytes"), minimum=1)
            window_raw = _optional(gate_doc, "budget_window_ms", 10.0, gate_ctx, "schema default")
            budget_window = _positive_number(window_raw, gate_ctx.child("budget_window_ms"))
            conc_raw = _optional(gate_doc, "concurrency", 4, gate_ctx, "schema default")
            concurrency = _integer(conc_raw, gate_ctx.child("concurrency"), minimum=1)
            margin_raw = _optional(gate_doc, "safety_margin", 0.2, gate_ctx, "schema default")
            if not _is_number(margin_raw):
                gate_ctx.error(
                    ErrorCode.CONFIG_INVALID_TYPE,
                    f"{gate_ctx.path}.safety_margin",
                    "safety_margin must be a number",
                    f"got {type(margin_raw).__name__}",
                )
            elif not (0 <= float(margin_raw) < 1):
                gate_ctx.error(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    f"{gate_ctx.path}.safety_margin",
                    "safety_margin must be in [0, 1)",
                    f"got {margin_raw!r}",
                )
            else:
                safety_margin = float(margin_raw)
            aging_raw = _optional(gate_doc, "slo_aging_milli", 1000, gate_ctx, "schema default")
            slo_aging = _integer(aging_raw, gate_ctx.child("slo_aging_milli"), minimum=0, maximum=1_000_000)
            slo_wait_raw = _optional(gate_doc, "slo_max_wait_ms", 10.0, gate_ctx, "schema default")
            slo_max_wait = _positive_number(slo_wait_raw, gate_ctx.child("slo_max_wait_ms"))
            slo_poll_raw = _optional(gate_doc, "slo_poll_ms", 1.0, gate_ctx, "schema default")
            slo_poll = _positive_number(slo_poll_raw, gate_ctx.child("slo_poll_ms"))

    prediction_raw = _optional(doc, "prediction", {"enabled": False}, ctx, "schema default")
    prediction_enabled = None
    if prediction_raw is not None:
        prediction_doc = _require_object(prediction_raw, ctx.child("prediction"))
        if prediction_doc is not None:
            _reject_extra(prediction_doc, ("enabled",), ctx.child("prediction"))
            enabled_raw = _optional(prediction_doc, "enabled", False, ctx.child("prediction"), "schema default")
            if not isinstance(enabled_raw, bool):
                ctx.child("prediction").error(
                    ErrorCode.CONFIG_INVALID_TYPE,
                    f"{ctx.path}.prediction.enabled",
                    "enabled must be a boolean",
                    f"got {type(enabled_raw).__name__}",
                )
            else:
                prediction_enabled = enabled_raw

    if len(ctx.diagnostics) != before:
        return None
    return PolicyConfig(
        id=policy_id,
        binding_mode=binding_mode,  # type: ignore[arg-type]
        binding_window_ms=binding_window,  # type: ignore[arg-type]
        binding_max_wait_ms=binding_wait,  # type: ignore[arg-type]
        kv_gate_mode=gate_mode,  # type: ignore[arg-type]
        kv_block_bytes=block_bytes,  # type: ignore[arg-type]
        kv_budget_window_ms=budget_window,  # type: ignore[arg-type]
        kv_concurrency=concurrency,  # type: ignore[arg-type]
        kv_safety_margin=safety_margin,  # type: ignore[arg-type]
        prediction_enabled=prediction_enabled,  # type: ignore[arg-type]
        source=source,  # type: ignore[arg-type]
        description=_parse_description(doc, ctx),
        kv_slo_aging_milli=slo_aging if slo_aging is not None else 1000,
        kv_slo_max_wait_ms=slo_max_wait if slo_max_wait is not None else 10.0,
        kv_slo_poll_ms=slo_poll if slo_poll is not None else 1.0,
    )


def _parse_ep_batching(raw, ctx: _Ctx) -> EpBatchingConfig | None:
    doc = _require_object(raw, ctx)
    if doc is None:
        return None
    defaults = EpBatchingConfig()
    fields = ("prefill_requests_per_rank", "decode_requests_per_rank",
              "prefill_tokens_per_rank", "prefill_chunk_tokens")
    _reject_extra(doc, fields, ctx)
    values = {
        name: _integer(doc[name], ctx.child(name), minimum=1) if name in doc else getattr(defaults, name)
        for name in fields
    }
    try:
        return EpBatchingConfig(**values)
    except ValueError as error:
        ctx.child("prefill_chunk_tokens").error(
            ErrorCode.CONFIG_OUT_OF_RANGE, f"{ctx.path}.prefill_chunk_tokens", str(error),
        )
        return None


def parse_scenario(doc: Mapping[str, Any], ctx: _Ctx) -> ScenarioConfig | None:
    header = _parse_header(doc, ctx, "scenario", _SCENARIO_FIELDS)
    if header is None:
        return None
    scenario_id, _ = header
    before = len(ctx.diagnostics)

    stage_raw = _required(doc, "stage", ctx)
    stage = None if stage_raw is _MISSING else _enum(stage_raw, list(STAGES), ctx.child("stage"))
    seed_raw = _optional(doc, "seed", 0, ctx, "schema default")
    seed = _integer(seed_raw, ctx.child("seed"), minimum=0)

    includes: list[str] = []
    includes_raw = _required(doc, "includes", ctx)
    if includes_raw is not _MISSING:
        items = _require_list(includes_raw, ctx.child("includes"), min_len=1)
        if items is not None:
            for i, item in enumerate(items):
                text = _string(item, ctx.index("includes", i))
                if text is not None:
                    includes.append(text)

    workload_raw = _required(doc, "workload", ctx)
    workload = None if workload_raw is _MISSING else _string(workload_raw, ctx.child("workload"))
    policy_raw = _required(doc, "policy", ctx)
    policy = None if policy_raw is _MISSING else _string(policy_raw, ctx.child("policy"))

    bindings: list[BindingConfig] = []
    bindings_raw = _optional(doc, "bindings", [], ctx, "schema default")
    if bindings_raw is not None:
        items = _require_list(bindings_raw, ctx.child("bindings"))
        if items is not None:
            seen_requests: set[str] = set()
            for i, item in enumerate(items):
                binding_ctx = ctx.index("bindings", i)
                binding_doc = _require_object(item, binding_ctx)
                if binding_doc is None:
                    continue
                _reject_extra(
                    binding_doc,
                    ("request", "prefill_instance", "decode_instance", "prefill_rank", "decode_rank"),
                    binding_ctx,
                )
                req_raw = _required(binding_doc, "request", binding_ctx)
                p_raw = _required(binding_doc, "prefill_instance", binding_ctx)
                d_raw = _required(binding_doc, "decode_instance", binding_ctx)
                if _MISSING in (req_raw, p_raw, d_raw):
                    continue
                req = _identifier(req_raw, binding_ctx.child("request"), "request")
                p_inst = _identifier(p_raw, binding_ctx.child("prefill_instance"), "instance")
                d_inst = _identifier(d_raw, binding_ctx.child("decode_instance"), "instance")
                if req is None or p_inst is None or d_inst is None:
                    continue
                if req in seen_requests:
                    binding_ctx.error(
                        ErrorCode.CONFIG_DUPLICATE_ID,
                        f"{binding_ctx.path}.request",
                        "request is bound more than once",
                        req,
                    )
                    continue
                seen_requests.add(req)
                has_ranks = "prefill_rank" in binding_doc or "decode_rank" in binding_doc
                p_rank = d_rank = None
                if has_ranks:
                    p_rank = _integer(_required(binding_doc, "prefill_rank", binding_ctx),
                                      binding_ctx.child("prefill_rank"), minimum=0)
                    d_rank = _integer(_required(binding_doc, "decode_rank", binding_ctx),
                                      binding_ctx.child("decode_rank"), minimum=0)
                bindings.append(BindingConfig(req, p_inst, d_inst, p_rank, d_rank))

    run_raw = _optional(doc, "run", {"drain_timeout_ms": 60000.0}, ctx, "schema default")
    drain_timeout = None
    compute_profile = None
    ep_batching = None
    if run_raw is not None:
        run_doc = _require_object(run_raw, ctx.child("run"))
        if run_doc is not None:
            _reject_extra(run_doc, ("drain_timeout_ms", "compute_profile", "ep_batching"),
                          ctx.child("run"))
            if "compute_profile" in run_doc:
                compute_profile = _string(run_doc["compute_profile"], ctx.child("run").child("compute_profile"))
            if "ep_batching" in run_doc:
                ep_batching = _parse_ep_batching(run_doc["ep_batching"], ctx.child("run").child("ep_batching"))
            timeout_raw = _optional(
                run_doc, "drain_timeout_ms", 60000.0, ctx.child("run"), "schema default"
            )
            drain_timeout = _positive_number(timeout_raw, ctx.child("run.drain_timeout_ms"))

    if len(ctx.diagnostics) != before:
        return None
    return ScenarioConfig(
        id=scenario_id,
        stage=stage,  # type: ignore[arg-type]
        seed=seed,  # type: ignore[arg-type]
        includes=tuple(includes),
        workload=workload,  # type: ignore[arg-type]
        policy=policy,  # type: ignore[arg-type]
        bindings=tuple(bindings),
        drain_timeout_ms=drain_timeout,  # type: ignore[arg-type]
        compute_profile=compute_profile,
        ep_batching=ep_batching,
        description=_parse_description(doc, ctx),
    )


_PARSERS = {
    "model": parse_model,
    "topology": parse_topology,
    "deployment": parse_deployment,
    "workload": parse_workload,
    "slo": parse_slo,
    "policy": parse_policy,
    "scenario": parse_scenario,
}


# --------------------------------------------------------------------------- #
# Loading, dumping and canonical form
# --------------------------------------------------------------------------- #


def _read_document(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_IO_ERROR,
                    path=str(path),
                    message="configuration file does not exist",
                )
            ]
        )
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    try:
        if suffix in (".yaml", ".yml"):
            import yaml  # local import: YAML is only needed for human-authored inputs

            data = yaml.safe_load(text)
        elif suffix == ".json":
            data = json.loads(text)
        else:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONFIG_IO_ERROR,
                        path=str(path),
                        message="unsupported configuration file extension",
                        detail=f"got {suffix!r}; use .json, .yaml or .yml",
                    )
                ]
            )
    except SimulationError:
        raise
    except Exception as exc:  # yaml/json syntax errors share one report shape
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_INVALID_DOCUMENT,
                    path=str(path),
                    message="configuration file could not be parsed",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            ]
        ) from exc
    if not isinstance(data, Mapping):
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_INVALID_DOCUMENT,
                    path=str(path),
                    message="top-level configuration value must be an object",
                    detail=f"got {type(data).__name__}",
                )
            ]
        )
    return data


def load_document(
    document: Mapping[str, Any],
    *,
    kind: str | None = None,
    path: str = "<document>",
    defaults: list[dict] | None = None,
) -> ConfigDocument:
    """Validate one in-memory document and return its typed value object.

    ``defaults`` may be supplied by a caller that wants the applied-default
    provenance list back (scenario loading does this per included file).
    """

    if not isinstance(document, Mapping):
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_INVALID_DOCUMENT,
                    path=path,
                    message="document must be an object",
                    detail=f"got {type(document).__name__}",
                )
            ]
        )
    if kind is None:
        declared = document.get("kind")
        if not isinstance(declared, str):
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONFIG_MISSING_FIELD,
                        path=f"{path}.kind",
                        message="document must declare a kind",
                    )
                ]
            )
        kind = declared
    if kind not in _PARSERS:
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_INVALID_DOCUMENT,
                    path=f"{path}.kind",
                    message="unsupported document kind",
                    detail=f"got {kind!r}; allowed {sorted(_PARSERS)}",
                )
            ]
        )
    ctx = _Ctx(path=kind, diagnostics=[], defaults=[] if defaults is None else defaults)
    parsed = _PARSERS[kind](document, ctx)
    if ctx.diagnostics or parsed is None:
        raise SimulationError(ctx.diagnostics or [Diagnostic(ErrorCode.CONFIG_INVALID_DOCUMENT, path, "document is invalid")], context=str(path))
    return parsed


def load_config(path: str | Path) -> ConfigDocument:
    """Load and validate one configuration file."""

    file_path = Path(path)
    document = _read_document(file_path)
    return load_document(document, path=str(file_path))


def canonical_json(document: Mapping[str, Any] | ConfigDocument) -> str:
    if not isinstance(document, Mapping):
        document = document.to_document()
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def canonical_digest(document: Mapping[str, Any] | ConfigDocument) -> str:
    if not isinstance(document, Mapping):
        document = document.to_document()
    payload = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dump_config(document: Mapping[str, Any] | ConfigDocument, path: str | Path) -> Path:
    """Write the canonical JSON form.  Reloading it yields the same document."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(canonical_json(document), encoding="utf-8")
    return file_path


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Capability gate
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Capabilities:
    """What the current implementation stage can actually execute.

    The gate is intentionally separate from schema validation: a document may be
    structurally valid and still describe behaviour this stage cannot honour.
    """

    stage: str
    binding_modes: tuple[str, ...] = ("fixed",)
    kv_gate_modes: tuple[str, ...] = ("ready",)
    max_pp: int = 1
    max_dp: int = 1
    max_ep: int = 1
    prediction: bool = False
    note: str = ""

    def to_document(self) -> dict:
        return {
            "stage": self.stage,
            "binding_modes": list(self.binding_modes),
            "kv_gate_modes": list(self.kv_gate_modes),
            "max_pp": self.max_pp,
            "max_dp": self.max_dp,
            "max_ep": self.max_ep,
            "prediction": self.prediction,
        }


#: Stage A owns configuration, contracts and recording only.  Every runtime
#: feature is still unimplemented, so the gate admits exactly one shape: fixed
#: binding, ready-then-send KV, no parallelism beyond TP, no prediction.
STAGE_CAPABILITIES: Mapping[str, Capabilities] = MappingProxyType(
    {
        "A": Capabilities(
            stage="A",
            binding_modes=("fixed",),
            kv_gate_modes=("ready",),
            max_pp=1,
            max_dp=1,
            max_ep=1,
            prediction=False,
            note="stage A provides configuration, contracts and recording only",
        ),
        "C": Capabilities(
            stage="C",
            binding_modes=("fixed",),
            kv_gate_modes=("ready",),
            # Stage C maps and validates deployment shapes; executing PP/EP
            # collectives still requires stages D and E.  The bounds below only
            # reject absurd shapes, they are not execution limits.
            max_pp=64,
            max_ep=64,
            max_dp=1,
            prediction=False,
            note="stage C maps deployment; stage D provides EP communication, but E has no EP layer execution",
        ),
        "D": Capabilities(
            stage="D",
            binding_modes=("fixed",),
            kv_gate_modes=("ready",),
            max_pp=64,
            max_ep=64,
            max_dp=1,
            prediction=False,
            note="stage D adds collective planning; requests and KV objects are still absent",
        ),
        "G": Capabilities(
            stage="G",
            binding_modes=("fixed",),
            kv_gate_modes=("ready",),
            max_pp=1,
            max_ep=1,
            max_dp=1,
            prediction=False,
            note="stage G runs one fixed P/D pair with pp=1",
        ),
        "H": Capabilities(
            stage="H",
            binding_modes=("fixed",),
            max_pp=1,
            max_ep=1,
            max_dp=1,
            prediction=False,
            note="stage H provides read-only network observation for fixed P/D",
        ),
        "I": Capabilities(
            stage="I",
            binding_modes=("fixed",),
            max_pp=1,
            max_ep=1,
            max_dp=1,
            prediction=True,
            note=(
                "stage I adds request F/H/I prediction on an isolated shadow engine; "
                "the shadow maintains its own simulation clock"
            ),
        ),
        "J": Capabilities(
            stage="J",
            binding_modes=("fixed",),
            max_pp=1,
            max_ep=1,
            max_dp=1,
            prediction=True,
            note="stage J supports fixed-binding execution and prediction",
        ),
        "K": Capabilities(
            stage="K", prediction=True, kv_gate_modes=_GATE_MODES,
            binding_modes=("fixed", "least_loaded", "window_joint"),
            note="stage K supports fixed P/D bindings across multiple instances",
        ),
        "L": Capabilities(
            stage="L", prediction=True, kv_gate_modes=_GATE_MODES,
            binding_modes=("fixed", "least_loaded", "window_joint"),
            note="stage L supports the fixed-binding execution and prediction baseline",
        ),
        "M": Capabilities(
            stage="M", binding_modes=_BINDING_MODES, kv_gate_modes=_GATE_MODES,
            max_ep=32, max_dp=32, prediction=True,
            note="multi-hop fabric and rank binding for TP1 MoE expert groups",
        ),
        "E": Capabilities(
            stage="E",
            binding_modes=("fixed",),
            kv_gate_modes=("ready",),
            max_pp=64,
            max_ep=1,
            max_dp=1,
            prediction=False,
            note=(
                "stage E executes layer compute on one stage per executor; "
                "multi-stage pipelining and requests require G"
            ),
        ),
    }
)


def capabilities_for(stage: str) -> Capabilities:
    try:
        return STAGE_CAPABILITIES[stage]
    except KeyError as exc:
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                    path="stage",
                    message="implementation stage has no declared capabilities",
                    detail=f"got {stage!r}; declared {sorted(STAGE_CAPABILITIES)}",
                )
            ]
        ) from exc


def validate_capabilities(
    *,
    stage: str,
    instances: Sequence[InstanceConfig],
    policy: PolicyConfig,
) -> list[Diagnostic]:
    """Reject configurations this stage cannot execute, with the owning stage."""

    caps = capabilities_for(stage)
    diagnostics: list[Diagnostic] = []

    for instance in instances:
        if instance.parallel.pp > caps.max_pp:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                    path=f"deployment.instance.{instance.id}.parallel.pp",
                    message="pipeline parallelism is not supported at this stage",
                    detail=f"pp={instance.parallel.pp} > {caps.max_pp}; requires stage E",
                )
            )
        if instance.parallel.shared_attention_ep and caps.stage != "M":
            diagnostics.append(Diagnostic(
                code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                path=f"deployment.instance.{instance.id}.parallel.shared_attention_ep",
                message="shared attention and expert ranks require stage M",
            ))
        if instance.parallel.dp > caps.max_dp:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                    path=f"deployment.instance.{instance.id}.parallel.dp",
                    message="data-parallel replicas are not supported at this stage",
                    detail=f"dp={instance.parallel.dp} > {caps.max_dp}; requires stage C/D",
                )
            )
        if instance.parallel.ep > caps.max_ep:
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                    path=f"deployment.instance.{instance.id}.parallel.ep",
                    message="expert parallelism is not supported at this stage",
                    detail=(f"ep={instance.parallel.ep} > {caps.max_ep}; "
                            + ("EP layer execution is not implemented in stage E"
                               if caps.stage == "E" else "requires stage D for EP communication")),
                )
            )

    if policy.binding_mode not in caps.binding_modes:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                path="policy.binding.mode",
                message="binding mode is not supported at this stage",
                detail=f"got {policy.binding_mode!r}; allowed {list(caps.binding_modes)}",
            )
        )
    if policy.kv_gate_mode not in caps.kv_gate_modes:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                path="policy.kv_gate.mode",
                message="KV gate mode is not supported at this stage",
                detail=f"got {policy.kv_gate_mode!r}; allowed {list(caps.kv_gate_modes)}",
            )
        )
    if policy.prediction_enabled and not caps.prediction:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                path="policy.prediction.enabled",
                message="runtime prediction is not supported at this stage",
                detail="requires stage I",
            )
        )
    return diagnostics


# --------------------------------------------------------------------------- #
# Scenario bundle
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ScenarioBundle:
    """A resolved scenario: documents, cross-checks, defaults and hashes."""

    scenario: ScenarioConfig
    models: Mapping[str, ModelConfig]
    topologies: Mapping[str, TopologyConfig]
    deployments: Mapping[str, DeploymentConfig]
    workloads: Mapping[str, WorkloadConfig]
    slos: Mapping[str, SloConfig]
    policies: Mapping[str, PolicyConfig]
    defaults_applied: tuple[dict, ...]
    inputs: tuple[tuple[str, str], ...]  # (path, sha256) in include order
    stage: str
    capabilities: Capabilities
    scenario_path: str

    def model(self, model_id: str) -> ModelConfig:
        return self.models[model_id]

    def topology(self, topology_id: str) -> TopologyConfig:
        return self.topologies[topology_id]

    def instance(self, instance_id: str) -> InstanceConfig:
        for deployment in self.deployments.values():
            for instance in deployment.instances:
                if instance.id == instance_id:
                    return instance
        raise KeyError(instance_id)

    @property
    def active_workload(self) -> WorkloadConfig:
        return self.workloads[self.scenario.workload]

    @property
    def active_policy(self) -> PolicyConfig:
        return self.policies[self.scenario.policy]

    def snapshot(self) -> dict:
        capabilities = self.capabilities
        binding_mode = self.active_policy.binding_mode
        if binding_mode in ("fixed", "rank_round_robin") and self.active_policy.kv_gate_mode == "ready":
            # Legacy ready runs include this snapshot in their event-log digest.
            capabilities = replace(
                capabilities, binding_modes=("fixed", "rank_round_robin") if self.stage == "M" else ("fixed",),
                kv_gate_modes=("ready",),
            )
        else:
            # Preserve the capability lists used by existing scenario digests.
            if self.stage == "M" and binding_mode not in PAPER_BASELINE_BINDING_MODES:
                capabilities = replace(capabilities, binding_modes=tuple(
                    mode for mode in capabilities.binding_modes if mode not in PAPER_BASELINE_BINDING_MODES
                ))
            if self.active_policy.kv_gate_mode != "srpt":
                capabilities = replace(capabilities, kv_gate_modes=tuple(
                    mode for mode in capabilities.kv_gate_modes if mode != "srpt"
                ))
        return {
            "schema_version": SCHEMA_VERSION,
            "stage": self.stage,
            "capabilities": capabilities.to_document(),
            "scenario_file": Path(self.scenario_path).name,
            "scenario": self.scenario.to_document(),
            "documents": {
                "models": [doc.to_document() for doc in self.models.values()],
                "topologies": [doc.to_document() for doc in self.topologies.values()],
                "deployments": [doc.to_document() for doc in self.deployments.values()],
                "workloads": [doc.to_document() for doc in self.workloads.values()],
                "slos": [doc.to_document() for doc in self.slos.values()],
                "policies": [doc.to_document() for doc in self.policies.values()],
            },
            "inputs": [{"path": path, "sha256": digest} for path, digest in self.inputs],
            "defaults_applied": list(self.defaults_applied),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.snapshot())


def _load_includes(
    scenario: ScenarioConfig, base_dir: Path, ctx: _Ctx
) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    """Load included documents, rejecting duplicate ``(kind, id)`` pairs."""

    groups: dict[str, dict[str, Any]] = {
        "model": {},
        "topology": {},
        "deployment": {},
        "workload": {},
        "slo": {},
        "policy": {},
    }
    inputs: list[tuple[str, str]] = []
    for include_index, relative in enumerate(scenario.includes):
        include_ctx = ctx.index("includes", include_index)
        include_path = (base_dir / relative).resolve()
        if not include_path.is_file():
            include_ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                include_ctx.path,
                "included configuration file does not exist",
                str(include_path),
            )
            continue
        try:
            raw = _read_document(include_path)
            digest = file_sha256(include_path)
            doc_defaults: list[dict] = []
            doc = load_document(raw, path=str(include_path), defaults=doc_defaults)
        except SimulationError as exc:
            for diagnostic in exc.diagnostics:
                include_ctx.error(diagnostic.code, f"{include_ctx.path}:{diagnostic.path}", diagnostic.message, diagnostic.detail)
            continue
        for entry in doc_defaults:
            patched = dict(entry)
            patched["path"] = f"{relative}:{entry['path']}"
            ctx.defaults.append(patched)
        if isinstance(doc, ScenarioConfig):
            include_ctx.error(
                ErrorCode.CONFIG_INVALID_DOCUMENT,
                include_ctx.path,
                "scenario documents cannot be nested",
                str(include_path),
            )
            continue
        group = groups[doc.to_document()["kind"]]
        if doc.id in group:
            include_ctx.error(
                ErrorCode.CONFIG_DUPLICATE_ID,
                f"{include_ctx.path}.id",
                "duplicate document id within the same kind",
                f"kind={doc.to_document()['kind']!r} id={doc.id!r}",
            )
            continue
        group[doc.id] = doc
        inputs.append((relative, digest))
    return groups, inputs


def _cross_validate(bundle: ScenarioBundle, ctx: _Ctx) -> None:
    # 1. Instance references, placement and GPU exclusivity.
    gpu_owner: dict[tuple[str, str, int], str] = {}
    for deployment in bundle.deployments.values():
        for instance in deployment.instances:
            if instance.model not in bundle.models:
                ctx.error(
                    ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                    f"deployment.{deployment.id}.instance.{instance.id}.model",
                    "instance references an unknown model",
                    f"got {instance.model!r}; loaded {sorted(bundle.models)}",
                )
            topology = bundle.topologies.get(instance.topology)
            if topology is None:
                ctx.error(
                    ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                    f"deployment.{deployment.id}.instance.{instance.id}.topology",
                    "instance references an unknown topology",
                    f"got {instance.topology!r}; loaded {sorted(bundle.topologies)}",
                )
                continue
            for entry in instance.placement:
                node = None
                for candidate in topology.nodes:
                    if candidate.id == entry.node:
                        node = candidate
                        break
                if node is None:
                    ctx.error(
                        ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                        f"deployment.{deployment.id}.instance.{instance.id}.placement",
                        "placement references an unknown node",
                        f"got {entry.node!r}; topology {topology.id}",
                    )
                    continue
                for gpu_index in entry.gpus:
                    try:
                        node.gpu(gpu_index)
                    except KeyError:
                        ctx.error(
                            ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                            f"deployment.{deployment.id}.instance.{instance.id}.placement",
                            "placement references a gpu that does not exist",
                            f"node {node.id} has {[g.index for g in node.gpus]}",
                        )
                        continue
                    owner_key = (topology.id, node.id, gpu_index)
                    if owner_key in gpu_owner:
                        ctx.error(
                            ErrorCode.CONFIG_DUPLICATE_ID,
                            f"deployment.{deployment.id}.instance.{instance.id}.placement",
                            "gpu is assigned to more than one instance",
                            f"{owner_key} already owned by {gpu_owner[owner_key]}",
                        )
                    else:
                        gpu_owner[owner_key] = instance.id
            if instance.gpu_count != instance.parallel.world_size:
                ctx.error(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    f"deployment.{deployment.id}.instance.{instance.id}.placement",
                    ("gpu count must equal the shared world size" if instance.parallel.shared_attention_ep
                     else "gpu count must equal tp*pp*ep*dp"),
                    f"gpus={instance.gpu_count}, world_size={instance.parallel.world_size}",
                )

    workload = bundle.active_workload
    if workload.slo is None and bundle.stage != "M":
        ctx.error(
            ErrorCode.CONFIG_MISSING_FIELD,
            f"workload.{workload.id}.slo",
            "workload slo is required for this stage and policy",
        )
    elif workload.slo is not None and workload.slo not in bundle.slos:
        ctx.error(
            ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
            f"workload.{workload.id}.slo",
            "workload references an unknown slo",
            f"got {workload.slo!r}; loaded {sorted(bundle.slos)}",
        )
    for request in workload.requests:
        if request.slo is not None and request.slo not in bundle.slos:
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                f"workload.{workload.id}.requests.{request.id}.slo",
                "request references an unknown slo",
                f"got {request.slo!r}; loaded {sorted(bundle.slos)}",
            )

    # 2. Bindings: roles, resolution and coverage for fixed binding.
    request_ids = {request.id for request in workload.requests}
    bound: set[str] = set()
    for binding in bundle.scenario.bindings:
        if binding.request not in request_ids:
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                f"scenario.bindings.{binding.request}",
                "binding references a request that is not in the active workload",
                f"active workload {workload.id}",
            )
        try:
            p_instance = bundle.instance(binding.prefill_instance)
        except KeyError:
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                f"scenario.bindings.{binding.request}.prefill_instance",
                "binding references an unknown instance",
                binding.prefill_instance,
            )
            p_instance = None
        try:
            d_instance = bundle.instance(binding.decode_instance)
        except KeyError:
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                f"scenario.bindings.{binding.request}.decode_instance",
                "binding references an unknown instance",
                binding.decode_instance,
            )
            d_instance = None
        if p_instance is not None and p_instance.role != "prefill":
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                f"scenario.bindings.{binding.request}.prefill_instance",
                "prefill side must reference a prefill instance",
                f"{p_instance.id} has role {p_instance.role}",
            )
        if d_instance is not None and d_instance.role != "decode":
            ctx.error(
                ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
                f"scenario.bindings.{binding.request}.decode_instance",
                "decode side must reference a decode instance",
                f"{d_instance.id} has role {d_instance.role}",
            )
        for role, instance, rank in (("prefill", p_instance, binding.prefill_rank),
                                     ("decode", d_instance, binding.decode_rank)):
            path = f"scenario.bindings.{binding.request}.{role}_rank"
            if bundle.stage == "M" and bundle.active_policy.binding_mode == "fixed" and rank is None:
                ctx.error(ErrorCode.CONFIG_MISSING_FIELD, path, "Stage M fixed binding requires explicit P and D ranks")
            if rank is not None and instance is not None and rank >= instance.parallel.attention_ranks:
                ctx.error(ErrorCode.CONFIG_OUT_OF_RANGE, path,
                          "rank must exist in the selected Attention instance", str(rank))
        bound.add(binding.request)

    if bundle.scenario.ep_batching is not None and any(
        not item.parallel.shared_attention_ep
        for deployment in bundle.deployments.values() for item in deployment.instances
    ):
        ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "scenario.run.ep_batching",
                  "EP batch limits require shared Attention/EP")

    policy = bundle.active_policy
    if policy.binding_mode == "fixed":
        missing = sorted(request_ids - bound)
        if missing:
            ctx.error(
                ErrorCode.CONFIG_MISSING_FIELD,
                "scenario.bindings",
                "fixed binding requires one binding per request",
                f"unbound requests: {missing}",
            )
    elif bound:
        ctx.error(ErrorCode.CONFIG_INVALID_DOCUMENT, "scenario.bindings",
                  f"{policy.binding_mode} requires an empty bindings list")

    # 3. Duplicate request ids across loaded workloads are allowed (one active
    #    workload per run), but ids within a workload were already checked.


def _validate_moe_run(bundle: ScenarioBundle, ctx: _Ctx) -> None:
    instances = [item for dep in bundle.deployments.values() for item in dep.instances]
    if len(bundle.topologies) != 1:
        ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "topology", "stage M requires one physical fabric")
    if bundle.active_policy.binding_mode == "rank_round_robin" and any(
        not item.parallel.shared_attention_ep for item in instances
    ):
        ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "policy.binding.mode",
                  "rank_round_robin requires shared Attention/EP in Stage M")
    roles = {item.role for item in instances}
    if roles != {"decode", "prefill"}:
        ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "deployment", "stage M requires at least one P and one D group")
    if len({item.parallel.shared_attention_ep for item in instances}) > 1:
        ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "deployment",
                  "P and D groups require the same shared_attention_ep layout")
    for item in instances:
        topology = bundle.topologies.get(item.topology)
        if topology is not None:
            without_nics = {node.id for node in topology.nodes if not node.nics}
            missing_nics = [placement.node for placement in item.placement if placement.node in without_nics]
            if missing_nics:
                ctx.error(ErrorCode.CONFIG_MISSING_FIELD, f"deployment.instance.{item.id}.placement",
                          "Stage M requires explicit node NIC placement", ", ".join(missing_nics))
        model = bundle.models.get(item.model)
        shape = item.parallel
        if (model is None or model.moe is None or shape.ep < 2 or model.moe.experts % shape.ep
                or (shape.tp, shape.pp) != (1, 1)
                or (not shape.shared_attention_ep and shape.dp != 1)):
            ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, f"deployment.instance.{item.id}",
                      "stage M requires explicit MoE, divisible experts, EP > 1 and TP=PP=1 with either "
                      "legacy DP=1 or shared DP=EP")


def load_scenario(
    path: str | Path,
    *,
    stage: str | None = "A",
    validate_supported: bool = True,
    binding_mode: str | None = None,
    kv_gate_mode: str | None = None,
    kv_block_bytes: int | None = None,
    prefill_tokens_per_rank: int | None = None,
    prefill_chunk_tokens: int | None = None,
) -> ScenarioBundle:
    """Load a scenario, its includes, run cross-checks and the capability gate."""

    scenario_path = Path(path)
    raw = _read_document(scenario_path)
    ctx = _Ctx(path="scenario", diagnostics=[], defaults=[])
    scenario = parse_scenario(raw, ctx)
    if scenario is None or ctx.diagnostics:
        raise SimulationError(ctx.diagnostics, context=str(scenario_path))

    if stage is None:
        stage = scenario.stage
    if scenario.stage != stage:
        raise SimulationError(
            [
                Diagnostic(
                    code=ErrorCode.CONFIG_UNSUPPORTED_FEATURE,
                    path="scenario.stage",
                    message="scenario targets a different implementation stage",
                    detail=f"scenario declares {scenario.stage!r}, loader runs {stage!r}",
                )
            ],
            context=str(scenario_path),
        )

    groups, inputs = _load_includes(scenario, scenario_path.parent, ctx)
    if ctx.diagnostics:
        raise SimulationError(ctx.diagnostics, context=str(scenario_path))

    if scenario.workload not in groups["workload"]:
        ctx.error(
            ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
            "scenario.workload",
            "active workload is not among the included workloads",
            f"got {scenario.workload!r}; loaded {sorted(groups['workload'])}",
        )
    if scenario.policy not in groups["policy"]:
        ctx.error(
            ErrorCode.CONFIG_UNRESOLVED_REFERENCE,
            "scenario.policy",
            "active policy is not among the included policies",
            f"got {scenario.policy!r}; loaded {sorted(groups['policy'])}",
        )
    if ctx.diagnostics:
        raise SimulationError(ctx.diagnostics, context=str(scenario_path))

    batching_overrides = {
        key: value for key, value in (("prefill_tokens_per_rank", prefill_tokens_per_rank),
                                      ("prefill_chunk_tokens", prefill_chunk_tokens)) if value is not None
    }
    if batching_overrides:
        existing = scenario.ep_batching or EpBatchingConfig()
        batching = _parse_ep_batching(existing.to_document() | batching_overrides,
                                     ctx.child("run").child("ep_batching"))
        if ctx.diagnostics:
            raise SimulationError(ctx.diagnostics, context=str(scenario_path))
        scenario = replace(scenario, ep_batching=batching)

    if binding_mode is not None and binding_mode != "fixed":
        scenario = replace(scenario, bindings=())
    if any(value is not None for value in (binding_mode, kv_gate_mode, kv_block_bytes)):
        policy = groups["policy"][scenario.policy]
        groups["policy"][scenario.policy] = replace(
            policy,
            binding_mode=policy.binding_mode if binding_mode is None else binding_mode,
            binding_window_ms=(
                15.0 if binding_mode == "window_joint" and policy.binding_mode != "window_joint"
                else policy.binding_window_ms
            ),
            kv_gate_mode=policy.kv_gate_mode if kv_gate_mode is None else kv_gate_mode,
            kv_block_bytes=(
                kv_block_bytes if kv_block_bytes is not None else
                2 * BYTES_PER_MIB if kv_gate_mode in ("edf", "p_ffls") and policy.kv_gate_mode == "ready" else
                policy.kv_block_bytes
            ),
        )

    bundle = ScenarioBundle(
        scenario=scenario,
        models=groups["model"],
        topologies=groups["topology"],
        deployments=groups["deployment"],
        workloads=groups["workload"],
        slos=groups["slo"],
        policies=groups["policy"],
        defaults_applied=tuple(ctx.defaults),
        inputs=tuple(inputs),
        stage=stage,
        capabilities=capabilities_for(stage),
        scenario_path=str(scenario_path),
    )

    _cross_validate(bundle, ctx)
    if validate_supported:
        if any(top.switches for top in bundle.topologies.values()) and stage != "M":
            ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "topology.switches",
                      "switch fabrics require stage M")
        if stage == "M":
            _validate_moe_run(bundle, ctx)
        elif any(model.moe is not None for model in bundle.models.values()):
            ctx.error(ErrorCode.CONFIG_UNSUPPORTED_FEATURE, "model.moe",
                      "explicit MoE layer execution requires stage M")
        instances = [
            instance for deployment in bundle.deployments.values() for instance in deployment.instances
        ]
        for diagnostic in validate_capabilities(
            stage=stage, instances=instances, policy=bundle.active_policy
        ):
            ctx.error(diagnostic.code, diagnostic.path, diagnostic.message, diagnostic.detail)

    if ctx.diagnostics:
        raise SimulationError(ctx.diagnostics, context=str(scenario_path))
    return bundle


# --------------------------------------------------------------------------- #
# CLI: configuration validation only (no simulation runner at stage A)
# --------------------------------------------------------------------------- #


def _cli() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m inference_sim.config",
        description="Validate inference_sim configuration documents (stage A).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="validate one or more configuration files")
    check.add_argument("paths", nargs="+")
    check.add_argument("--stage", default="A")
    check.add_argument("--snapshot", default=None, help="write the resolved scenario snapshot here")
    args = parser.parse_args()

    results = []
    ok = True
    for raw_path in args.paths:
        path = Path(raw_path)
        try:
            document = _read_document(path)
            if document.get("kind") == "scenario":
                bundle = load_scenario(path, stage=args.stage)
                entry = {
                    "path": str(path),
                    "kind": "scenario",
                    "id": bundle.scenario.id,
                    "digest": bundle.digest,
                    "documents": {
                        "models": sorted(bundle.models),
                        "topologies": sorted(bundle.topologies),
                        "deployments": sorted(bundle.deployments),
                        "workloads": sorted(bundle.workloads),
                        "slos": sorted(bundle.slos),
                        "policies": sorted(bundle.policies),
                    },
                    "defaults_applied": len(bundle.defaults_applied),
                    "ok": True,
                }
                if args.snapshot:
                    target = Path(args.snapshot)
                    dump_config(bundle.snapshot(), target)
                    entry["snapshot"] = str(target)
            else:
                parsed = load_document(document, path=str(path))
                entry = {
                    "path": str(path),
                    "kind": parsed.to_document()["kind"],
                    "id": parsed.id,
                    "digest": canonical_digest(parsed),
                    "ok": True,
                }
            results.append(entry)
        except SimulationError as exc:
            ok = False
            results.append({"path": str(path), "ok": False, "errors": exc.as_dict()})
    print(json.dumps({"ok": ok, "stage": args.stage, "results": results}, indent=2, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(_cli())
