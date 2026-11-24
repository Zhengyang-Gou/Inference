"""Deployment-to-hardware mapping for the request-level simulator (stage C).

The cluster layer answers one question for every later stage: *which physical
device executes this rank, and which directed links carry data between shards?*

Scope of this module
--------------------
* expand each deployment instance into local ranks, physical GPUs, nodes, racks
  and memory domains (one GPU memory domain per GPU),
* derive TP/PP/EP/DP/world communication domains with a separate identity and a
  separate physical placement view,
* resolve the KV transfer path for every (prefill shard -> decode shard) pair of
  a fixed binding,
* validate shape legality: ``world == tp*pp*ep*dp == len(gpus)``,
  ``num_layers % pp == 0``, ``num_kv_heads % tp == 0``, GPU range, exclusive GPU
  ownership and network reachability,
* expose an immutable, versioned snapshot.

What it deliberately does not do
--------------------------------
* It does not move instances: the layout is derived from the scenario and never
  writes back to it.
* It owns no capacity ledger (``resources/``, stage F) and no KV objects
  (``kv/``, stage F).
* Routes use directed physical links. Explicit switches can forward a route,
  while GPU endpoints cannot serve as intermediate hops.

Rank layout
-----------
Local ranks are enumerated with ``tp`` fastest, then ``ep``, then ``pp``, then
``dp``::

    local_rank = ((dp * PP + pp) * EP + ep) * TP + tp

The GPU of a rank is the n-th entry of the flattened ``placement`` list, so the
mapping to physical devices is explicit and traceable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from functools import cached_property
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .fabric import NetworkFabric
from ..config import InstanceConfig, ScenarioBundle, TopologyConfig
from ..contracts import (
    Diagnostic,
    ErrorCode,
    Identity,
    SimulationError,
    gpu_id,
    instance_id,
    rank_id,
)

__all__ = [
    "COORD_ORDER",
    "PathHop",
    "TransferPath",
    "MemoryDomain",
    "RankBinding",
    "CommunicationDomain",
    "InstanceMapping",
    "ClusterLayout",
    "build_layout",
]

#: Coordinate order inside ``RankBinding.coords``; matches the local-rank rule.
COORD_ORDER = ("dp", "pp", "ep", "tp")

_GBPS_TO_BYTES_PER_NS = Decimal("0.125")


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


def _fail(diagnostics: Sequence[Diagnostic]) -> None:
    if diagnostics:
        raise SimulationError(diagnostics)


def _flatten_gpus(instance: InstanceConfig) -> tuple[Identity, ...]:
    gpus: list[Identity] = []
    for entry in instance.placement:
        for index in entry.gpus:
            gpus.append(gpu_id(entry.node, index))
    return tuple(gpus)


def _coords(shape: tuple[int, int, int, int], local_rank: int) -> tuple[int, int, int, int]:
    """Return ``(dp, pp, ep, tp)`` for a local rank."""

    dp_count, pp_count, ep_count, tp_count = shape
    tp = local_rank % tp_count
    rest = local_rank // tp_count
    ep = rest % ep_count
    rest //= ep_count
    pp = rest % pp_count
    dp = rest // pp_count
    return (dp, pp, ep, tp)


def _local_rank(shape: tuple[int, int, int, int], coords: tuple[int, int, int, int]) -> int:
    dp_count, pp_count, ep_count, tp_count = shape
    dp, pp, ep, tp = coords
    return ((dp * pp_count + pp) * ep_count + ep) * tp_count + tp


def _bytes_per_ns(gbps: float) -> str:
    return str(Decimal(str(gbps)) * _GBPS_TO_BYTES_PER_NS)


@dataclass(frozen=True)
class PathHop:
    """One directed link on a transfer path."""

    resource: str
    src: str
    dst: str
    bandwidth_gbps: float
    latency_ns: int
    bytes_per_ns: str

    def to_document(self) -> dict:
        return {
            "resource": self.resource,
            "src": self.src,
            "dst": self.dst,
            "bandwidth_gbps": self.bandwidth_gbps,
            "latency_ns": self.latency_ns,
            "bytes_per_ns": self.bytes_per_ns,
        }


@dataclass(frozen=True)
class TransferPath:
    """Directed path between two physical GPUs."""

    src: Identity
    dst: Identity
    hops: tuple[PathHop, ...]
    latency_ns: int
    bottleneck_bytes_per_ns: str
    cross_node: bool
    cross_rack: bool

    @property
    def hop_count(self) -> int:
        return len(self.hops)

    def to_document(self) -> dict:
        return {
            "src": self.src.token,
            "dst": self.dst.token,
            "hops": [hop.to_document() for hop in self.hops],
            "hop_count": self.hop_count,
            "latency_ns": self.latency_ns,
            "bottleneck_bytes_per_ns": self.bottleneck_bytes_per_ns,
            "cross_node": self.cross_node,
            "cross_rack": self.cross_rack,
        }


@dataclass(frozen=True)
class MemoryDomain:
    """One GPU memory domain; capacity is read-only at this stage."""

    id: str
    gpu: Identity
    node: str
    rack: str
    capacity_bytes: int
    instance: Identity

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "gpu": self.gpu.token,
            "node": self.node,
            "rack": self.rack,
            "capacity_bytes": self.capacity_bytes,
            "instance": self.instance.value,
        }


@dataclass(frozen=True)
class RankBinding:
    instance: Identity
    local_rank: int
    coords: tuple[int, int, int, int]
    gpu: Identity
    node: str
    rack: str
    memory_domain: str

    @property
    def rank(self) -> Identity:
        return rank_id(self.instance, self.local_rank)

    @property
    def tp(self) -> int:
        return self.coords[3]

    @property
    def ep(self) -> int:
        return self.coords[2]

    @property
    def pp(self) -> int:
        return self.coords[1]

    @property
    def dp(self) -> int:
        return self.coords[0]

    def to_document(self) -> dict:
        return {
            "rank": self.rank.token,
            "instance": self.instance.value,
            "local_rank": self.local_rank,
            "gpu": self.gpu.token,
            "node": self.node,
            "rack": self.rack,
            "memory_domain": self.memory_domain,
            "coords": dict(zip(COORD_ORDER, self.coords)),
        }


@dataclass(frozen=True)
class CommunicationDomain:
    """Identity of a communication group plus its physical placement."""

    id: str
    instance: Identity
    kind: str
    members: tuple[Identity, ...]
    gpus: tuple[Identity, ...]
    nodes: tuple[str, ...]
    racks: tuple[str, ...]
    cross_node: bool
    cross_rack: bool
    reachable: bool
    unreachable_pairs: tuple[tuple[str, str], ...]

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "instance": self.instance.value,
            "kind": self.kind,
            "members": [member.token for member in self.members],
            "gpus": [gpu.token for gpu in self.gpus],
            "nodes": list(self.nodes),
            "racks": list(self.racks),
            "cross_node": self.cross_node,
            "cross_rack": self.cross_rack,
            "reachable": self.reachable,
            "unreachable_pairs": [list(pair) for pair in self.unreachable_pairs],
        }


@dataclass(frozen=True)
class InstanceMapping:
    instance: Identity
    role: str
    model: str
    topology: str
    world: int
    tp: int
    pp: int
    ep: int
    dp: int
    gpus: tuple[Identity, ...]
    nodes: tuple[str, ...]
    racks: tuple[str, ...]
    shared_attention_ep: bool = False

    def to_document(self) -> dict:
        parallel = {"tp": self.tp, "pp": self.pp, "ep": self.ep, "dp": self.dp}
        if self.shared_attention_ep:
            parallel["shared_attention_ep"] = True
        return {
            "instance": self.instance.value,
            "role": self.role,
            "model": self.model,
            "topology": self.topology,
            "world": self.world,
            "parallel": parallel,
            "gpus": [gpu.token for gpu in self.gpus],
            "nodes": list(self.nodes),
            "racks": list(self.racks),
        }


@dataclass(frozen=True)
class ClusterLayout:
    """Immutable, versioned deployment mapping."""

    version: int
    scenario_id: str
    bundle_digest: str
    topology_ids: tuple[str, ...]
    link_index: Mapping[str, tuple[float, int, str, str]]
    gpu_nodes: Mapping[Identity, str]
    gpu_racks: Mapping[Identity, str]
    gpu_capacity: Mapping[Identity, int]
    instances: Mapping[Identity, InstanceMapping]
    ranks: Mapping[Identity, RankBinding]
    gpu_owner: Mapping[Identity, Identity]
    domains: Mapping[str, CommunicationDomain]
    memory_domains: Mapping[str, MemoryDomain]
    transfers: tuple[tuple[str, str, int, TransferPath], ...]
    switches: tuple[str, ...] = ()

    @cached_property
    def fabric(self) -> NetworkFabric:
        return NetworkFabric(self.gpu_owner, self.switches, self.link_index)

    # ------------------------------------------------------------------ #
    # Lookups
    # ------------------------------------------------------------------ #

    def rank(self, instance: str | Identity, local_rank: int) -> RankBinding:
        target = instance_id(instance) if isinstance(instance, str) else instance
        if isinstance(local_rank, bool) or not isinstance(local_rank, int) or local_rank < 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        "cluster.rank",
                        "local rank must be a non-negative integer",
                        repr(local_rank),
                    )
                ]
            )
        try:
            return self.ranks[rank_id(target, local_rank)]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        "cluster.rank",
                        "local rank does not exist in this layout",
                        f"{target.value}/r{local_rank}",
                    )
                ]
            ) from exc

    def rank_of_gpu(self, gpu: str | Identity) -> RankBinding:
        target = _parse_gpu_token(gpu) if isinstance(gpu, str) else gpu
        try:
            owner = self.gpu_owner[target]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        "cluster.rank_of_gpu",
                        "gpu is not part of this layout",
                        target.token,
                    )
                ]
            ) from exc
        return self.ranks[owner]

    def instance_ranks(self, instance: str | Identity) -> tuple[RankBinding, ...]:
        target = instance_id(instance) if isinstance(instance, str) else instance
        try:
            mapping = self.instances[target]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        "cluster.instance_ranks",
                        "instance is not part of this layout",
                        target.value,
                    )
                ]
            ) from exc
        return tuple(self.ranks[rank_id(target, index)] for index in range(mapping.world))

    def domain(self, domain_id: str) -> CommunicationDomain:
        try:
            return self.domains[domain_id]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        "cluster.domain",
                        "communication domain does not exist",
                        domain_id,
                    )
                ]
            ) from exc

    def memory_domain(self, domain_id: str) -> MemoryDomain:
        try:
            return self.memory_domains[domain_id]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        "cluster.memory_domain",
                        "memory domain does not exist",
                        domain_id,
                    )
                ]
            ) from exc

    def transfer(self, prefill: str, decode: str, shard: int) -> TransferPath:
        for source, target, index, path in self.transfers:
            if source == prefill and target == decode and index == shard:
                return path
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CLUSTER_INVALID_REFERENCE,
                    "cluster.transfer",
                    "no KV transfer path for this instance pair and shard",
                    f"{prefill}->{decode} shard {shard}",
                )
            ]
        )

    # ------------------------------------------------------------------ #
    # Snapshot
    # ------------------------------------------------------------------ #

    def snapshot(self) -> dict:
        document = {
            "version": self.version,
            "scenario": self.scenario_id,
            "bundle_digest": self.bundle_digest,
            "topologies": list(self.topology_ids),
            "links": len(self.link_index),
            "instances": [item.to_document() for item in self.instances.values()],
            "ranks": [self.ranks[key].to_document() for key in sorted(self.ranks)],
            "domains": [self.domains[key].to_document() for key in sorted(self.domains)],
            "memory_domains": [
                self.memory_domains[key].to_document() for key in sorted(self.memory_domains)
            ],
            "kv_transfers": [
                {
                    "prefill": source,
                    "decode": target,
                    "shard": index,
                    "path": path.to_document(),
                }
                for source, target, index, path in self.transfers
            ],
        }
        digest = hashlib.sha256(
            json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        document["digest"] = digest
        return document

    @property
    def digest(self) -> str:
        return self.snapshot()["digest"]

    # ------------------------------------------------------------------ #
    # Self-check
    # ------------------------------------------------------------------ #

    def verify_invariants(self) -> list[str]:
        """Return human-readable violations; empty means internally consistent."""

        problems: list[str] = []

        if len(self.gpu_owner) != len(self.ranks):
            problems.append(
                f"gpu count {len(self.gpu_owner)} != rank count {len(self.ranks)}"
            )
        for gpu, owner in self.gpu_owner.items():
            if owner not in self.ranks:
                problems.append(f"gpu {gpu.token} owned by unknown rank {owner.token}")
        for rank, binding in self.ranks.items():
            if self.gpu_owner.get(binding.gpu) != rank:
                problems.append(f"{rank.token} does not own {binding.gpu.token}")
            if binding.memory_domain not in self.memory_domains:
                problems.append(f"{rank.token} references unknown memory domain")
            elif self.memory_domains[binding.memory_domain].gpu != binding.gpu:
                problems.append(f"{rank.token} memory domain points at another gpu")
        for instance, mapping in self.instances.items():
            indexes = sorted(
                binding.local_rank
                for binding in self.ranks.values()
                if binding.instance == instance
            )
            if indexes != list(range(mapping.world)):
                problems.append(f"{instance.value} local ranks are not contiguous")
        for domain in self.domains.values():
            for member in domain.members:
                if member not in self.ranks:
                    problems.append(f"{domain.id} references unknown member {member.token}")
            if domain.kind in ("tp", "ep") and domain.reachable is False:
                problems.append(f"{domain.id} is not fully reachable")
            if domain.kind == "tp":
                outer = {
                    (self.ranks[member].dp, self.ranks[member].pp, self.ranks[member].ep)
                    for member in domain.members
                }
                if len(outer) != 1:
                    problems.append(f"{domain.id} mixes dp/pp/ep coordinates")
            if domain.kind == "ep":
                shared = self.instances[domain.instance].shared_attention_ep
                outer = {
                    (0 if shared else self.ranks[member].dp, self.ranks[member].pp, self.ranks[member].tp)
                    for member in domain.members
                }
                if len(outer) != 1:
                    problems.append(f"{domain.id} mixes dp/pp/tp coordinates")
        for source, target, index, path in self.transfers:
            if path.src != self.ranks[rank_id(instance_id(source), self._p_rank(source, index))].gpu:
                problems.append(f"transfer {source}->{target} shard {index} source gpu mismatch")
            for hop in path.hops:
                if hop.resource not in self.link_index:
                    problems.append(f"transfer hop {hop.resource} is not a topology link")
                else:
                    bandwidth, latency, src, dst = self.link_index[hop.resource]
                    if (bandwidth, latency) != (hop.bandwidth_gbps, hop.latency_ns):
                        problems.append(f"transfer hop {hop.resource} values drift from topology")
                    if src != hop.src or dst != hop.dst:
                        problems.append(f"transfer hop {hop.resource} endpoints drift")
        return problems

    def _p_rank(self, prefill: str, shard: int) -> int:
        mapping = self.instances[instance_id(prefill)]
        pp = mapping.pp - 1
        return _local_rank((mapping.dp, mapping.pp, mapping.ep, mapping.tp), (0, pp, 0, shard))


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #


def _parse_gpu_token(token: str) -> Identity:
    node, _, suffix = token.partition("/")
    if not suffix.startswith("gpu") or not suffix[3:].isdigit():
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CLUSTER_INVALID_REFERENCE,
                    "cluster.gpu",
                    "gpu token must be 'node/gpuN'",
                    token,
                )
            ]
        )
    return gpu_id(node, int(suffix[3:]))


def _route(
    src: Identity,
    dst: Identity,
    topology_id: str,
    link_index: Mapping[str, tuple[float, int, str, str]],
    nodes: Mapping[Identity, str],
    racks: Mapping[Identity, str],
    fabric: NetworkFabric,
) -> TransferPath | None:
    """Resolve the same directed transport path used by the engines."""

    if src == dst:
        return TransferPath(
            src=src,
            dst=dst,
            hops=(),
            latency_ns=0,
            bottleneck_bytes_per_ns="0",
            cross_node=False,
            cross_rack=False,
        )
    hops = []
    for left, right in fabric.hops(src.value, dst.value):
        resource = f"link:{topology_id}:{left}->{right}"
        if resource not in link_index:
            return None
        bandwidth, latency, _, _ = link_index[resource]
        hops.append(PathHop(resource, left, right, bandwidth, latency, _bytes_per_ns(bandwidth)))
    if not hops:
        return None
    return TransferPath(
        src=src,
        dst=dst,
        hops=tuple(hops),
        latency_ns=sum(hop.latency_ns for hop in hops),
        bottleneck_bytes_per_ns=_bytes_per_ns(min(hop.bandwidth_gbps for hop in hops)),
        cross_node=nodes[src] != nodes[dst],
        cross_rack=racks[src] != racks[dst],
    )


def build_layout(bundle: ScenarioBundle, *, version: int = 1) -> ClusterLayout:
    """Derive the deployment mapping and validate it against the topology."""

    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CLUSTER_INVALID_REFERENCE,
                    "cluster.version",
                    "version must be a positive integer",
                    repr(version),
                )
            ]
        )

    diagnostics: list[Diagnostic] = []
    topology_index: dict[str, TopologyConfig] = {item.id: item for item in bundle.topologies.values()}
    gpu_nodes: dict[Identity, str] = {}
    gpu_racks: dict[Identity, str] = {}
    gpu_capacity: dict[Identity, int] = {}
    link_index: dict[str, tuple[float, int, str, str]] = {}

    for topology in topology_index.values():
        for node in topology.nodes:
            for gpu in node.gpus:
                identity = gpu_id(node.id, gpu.index)
                gpu_nodes[identity] = node.id
                gpu_racks[identity] = node.rack
                gpu_capacity[identity] = gpu.memory_bytes
        for link in topology.fabric_links:
            resource = f"link:{topology.id}:{link.src}->{link.dst}"
            latency_ns = int(
                (Decimal(str(link.latency_us)) * 1000).to_integral_value(rounding=ROUND_CEILING)
            )
            link_index[resource] = (
                float(link.bandwidth_gbps),
                latency_ns,
                link.src,
                link.dst,
            )

    ranks: dict[Identity, RankBinding] = {}
    gpu_owner: dict[Identity, Identity] = {}
    instances: dict[Identity, InstanceMapping] = {}
    memory_domains: dict[str, MemoryDomain] = {}
    domains: dict[str, CommunicationDomain] = {}

    for deployment in bundle.deployments.values():
        for instance in deployment.instances:
            instance_key = instance_id(instance.id)
            model = bundle.models.get(instance.model)
            topology = topology_index.get(instance.topology)
            if model is None or topology is None:
                # config already rejects this; keep the guard explicit
                diagnostics.append(
                    _diag(
                        ErrorCode.CLUSTER_INVALID_REFERENCE,
                        f"cluster.instance.{instance.id}",
                        "instance references an unknown model or topology",
                        f"model={instance.model!r} topology={instance.topology!r}",
                    )
                )
                continue
            shape = (
                instance.parallel.dp,
                instance.parallel.pp,
                instance.parallel.ep,
                instance.parallel.tp,
            )
            shared = instance.parallel.shared_attention_ep
            world = instance.parallel.world_size
            gpus = _flatten_gpus(instance)
            if len(gpus) != world:
                diagnostics.append(
                    _diag(
                        ErrorCode.CLUSTER_PARALLEL,
                        f"cluster.instance.{instance.id}.placement",
                        "gpu count must equal the shared world size" if shared else "gpu count must equal tp*pp*ep*dp",
                        f"gpus={len(gpus)} world={world}",
                    )
                )
                continue
            if model.num_layers % shape[1] != 0:
                diagnostics.append(
                    _diag(
                        ErrorCode.CLUSTER_PARALLEL,
                        f"cluster.instance.{instance.id}.parallel.pp",
                        "num_layers must be divisible by pp",
                        f"{model.num_layers} % {shape[1]} != 0",
                    )
                )
            if model.num_kv_heads % shape[3] != 0:
                diagnostics.append(
                    _diag(
                        ErrorCode.CLUSTER_KV_SHARDING,
                        f"cluster.instance.{instance.id}.parallel.tp",
                        "num_kv_heads must be divisible by tp",
                        f"{model.num_kv_heads} % {shape[3]} != 0",
                    )
                )

            for local_rank, gpu in enumerate(gpus):
                if gpu not in gpu_nodes:
                    diagnostics.append(
                        _diag(
                            ErrorCode.CLUSTER_INVALID_REFERENCE,
                            f"cluster.instance.{instance.id}.placement",
                            "gpu is not part of the referenced topology",
                            gpu.token,
                        )
                    )
                    continue
                owner = gpu_owner.get(gpu)
                if owner is not None:
                    diagnostics.append(
                        _diag(
                            ErrorCode.CLUSTER_UNSUPPORTED_SHARING,
                            f"cluster.instance.{instance.id}.placement",
                            "gpu is already owned by another instance; shared-gpu "
                            "deployments need an explicit resource model",
                            f"{gpu.token} owned by {owner.token}",
                        )
                    )
                    continue
                rank = rank_id(instance_key, local_rank)
                memory_id = f"mem:{gpu.value}"
                binding = RankBinding(
                    instance=instance_key,
                    local_rank=local_rank,
                    coords=(local_rank, 0, local_rank, 0) if shared else _coords(shape, local_rank),
                    gpu=gpu,
                    node=gpu_nodes[gpu],
                    rack=gpu_racks[gpu],
                    memory_domain=memory_id,
                )
                ranks[rank] = binding
                gpu_owner[gpu] = rank
                memory_domains[memory_id] = MemoryDomain(
                    id=memory_id,
                    gpu=gpu,
                    node=gpu_nodes[gpu],
                    rack=gpu_racks[gpu],
                    capacity_bytes=gpu_capacity[gpu],
                    instance=instance_key,
                )

            instances[instance_key] = InstanceMapping(
                instance=instance_key,
                role=instance.role,
                model=instance.model,
                topology=instance.topology,
                world=world,
                tp=shape[3],
                pp=shape[1],
                ep=shape[2],
                dp=shape[0],
                gpus=gpus,
                nodes=tuple(sorted({gpu_nodes[gpu] for gpu in gpus if gpu in gpu_nodes})),
                racks=tuple(sorted({gpu_racks[gpu] for gpu in gpus if gpu in gpu_nodes})),
                shared_attention_ep=shared,
            )

    switches = tuple(sorted({switch for top in topology_index.values() for switch in top.fabric_switches}))
    fabric = NetworkFabric(gpu_owner, switches, link_index)
    # Communication domains and their physical reachability.
    for instance_key, mapping in instances.items():
        shape = (mapping.dp, mapping.pp, mapping.ep, mapping.tp)
        ranks_of = {
            binding.local_rank: binding
            for binding in ranks.values()
            if binding.instance == instance_key
        }

        def make_domain(kind: str, suffix: str, indexes: Sequence[int], *, ordered_pairs: bool, forward_chain: bool = False) -> None:
            members = tuple(ranks_of[index].rank for index in indexes if index in ranks_of)
            if len(members) != len(indexes):
                return
            gpus = tuple(ranks_of[index].gpu for index in indexes)
            nodes = tuple(sorted({ranks_of[index].node for index in indexes}))
            racks = tuple(sorted({ranks_of[index].rack for index in indexes}))
            unreachable: list[tuple[str, str]] = []
            if ordered_pairs:
                for left in indexes:
                    for right in indexes:
                        if left == right:
                            continue
                        source = ranks_of[left].gpu
                        target = ranks_of[right].gpu
                        if _route(source, target, mapping.topology, link_index, gpu_nodes, gpu_racks, fabric) is None:
                            unreachable.append((source.token, target.token))
            if forward_chain:
                for position in range(len(indexes) - 1):
                    source = ranks_of[indexes[position]].gpu
                    target = ranks_of[indexes[position + 1]].gpu
                    if _route(source, target, mapping.topology, link_index, gpu_nodes, gpu_racks, fabric) is None:
                        unreachable.append((source.token, target.token))
            domain = CommunicationDomain(
                id=f"{instance_key.value}/{kind}/{suffix}",
                instance=instance_key,
                kind=kind,
                members=members,
                gpus=gpus,
                nodes=nodes,
                racks=racks,
                cross_node=len(nodes) > 1,
                cross_rack=len(racks) > 1,
                reachable=not unreachable,
                unreachable_pairs=tuple(unreachable),
            )
            domains[domain.id] = domain

        make_domain(
            "world",
            "all",
            list(range(mapping.world)),
            ordered_pairs=False,
        )
        if mapping.shared_attention_ep:
            indexes = list(range(mapping.world))
            make_domain("dp", "attention", indexes, ordered_pairs=False)
            make_domain("ep", "all", indexes, ordered_pairs=True)
            for index in indexes:
                make_domain("tp", f"dp{index}-pp0-ep{index}", (index,), ordered_pairs=False)
                make_domain("pp", f"dp{index}-ep{index}-tp0", (index,), ordered_pairs=False)
            continue

        for dp in range(mapping.dp):
            for pp in range(mapping.pp):
                for ep in range(mapping.ep):
                    indexes = [
                        _local_rank(shape, (dp, pp, ep, tp)) for tp in range(mapping.tp)
                    ]
                    make_domain(
                        "tp",
                        f"dp{dp}-pp{pp}-ep{ep}",
                        indexes,
                        ordered_pairs=True,
                    )
                for tp in range(mapping.tp):
                    indexes = [
                        _local_rank(shape, (dp, pp, ep, tp)) for ep in range(mapping.ep)
                    ]
                    make_domain(
                        "ep",
                        f"dp{dp}-pp{pp}-tp{tp}",
                        indexes,
                        ordered_pairs=True,
                    )
            for ep in range(mapping.ep):
                for tp in range(mapping.tp):
                    indexes = [
                        _local_rank(shape, (dp, pp, ep, tp)) for pp in range(mapping.pp)
                    ]
                    make_domain(
                        "pp",
                        f"dp{dp}-ep{ep}-tp{tp}",
                        indexes,
                        ordered_pairs=False,
                        forward_chain=True,
                    )

        # DP replicas are independent; no reachability requirement between them.
        for pp in range(mapping.pp):
            for ep in range(mapping.ep):
                for tp in range(mapping.tp):
                    indexes = [
                        _local_rank(shape, (dp, pp, ep, tp)) for dp in range(mapping.dp)
                    ]
                    make_domain("dp", f"pp{pp}-ep{ep}-tp{tp}", indexes, ordered_pairs=False)

    # KV shard transfers for every fixed binding.
    transfers: list[tuple[str, str, int, TransferPath]] = []
    seen_pairs: set[tuple[str, str, int | None, int | None]] = set()
    for binding in bundle.scenario.bindings:
        pair = (binding.prefill_instance, binding.decode_instance, binding.prefill_rank, binding.decode_rank)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        p_mapping = instances.get(instance_id(binding.prefill_instance))
        d_mapping = instances.get(instance_id(binding.decode_instance))
        if p_mapping is None or d_mapping is None:
            continue  # already reported as unknown references
        if p_mapping.model != d_mapping.model:
            diagnostics.append(
                _diag(
                    ErrorCode.CLUSTER_KV_SHARDING,
                    f"cluster.binding.{binding.request}",
                    "prefill and decode instances must serve the same model",
                    f"{p_mapping.model!r} != {d_mapping.model!r}",
                )
            )
            continue
        if p_mapping.tp != d_mapping.tp:
            diagnostics.append(
                _diag(
                    ErrorCode.CLUSTER_KV_SHARDING,
                    f"cluster.binding.{binding.request}",
                    "KV shard layouts are incompatible: tp must match",
                    f"prefill tp={p_mapping.tp}, decode tp={d_mapping.tp}",
                )
            )
            continue
        model = bundle.models[p_mapping.model]
        if model.num_kv_heads % p_mapping.tp != 0:
            diagnostics.append(
                _diag(
                    ErrorCode.CLUSTER_KV_SHARDING,
                    f"cluster.binding.{binding.request}",
                    "num_kv_heads must be divisible by tp for shard transfer",
                    f"{model.num_kv_heads} % {p_mapping.tp} != 0",
                )
            )
            continue
        for shard in range(p_mapping.tp):
            src_rank = rank_id(
                instance_id(binding.prefill_instance),
                binding.prefill_rank * p_mapping.tp + shard if binding.prefill_rank is not None else _local_rank(
                    (p_mapping.dp, p_mapping.pp, p_mapping.ep, p_mapping.tp),
                    (0, p_mapping.pp - 1, 0, shard),
                ),
            )
            dst_rank = rank_id(
                instance_id(binding.decode_instance),
                binding.decode_rank * d_mapping.tp + shard if binding.decode_rank is not None else _local_rank(
                    (d_mapping.dp, d_mapping.pp, d_mapping.ep, d_mapping.tp),
                    (0, 0, 0, shard),
                ),
            )
            if src_rank not in ranks or dst_rank not in ranks:
                continue
            path = _route(
                ranks[src_rank].gpu,
                ranks[dst_rank].gpu,
                p_mapping.topology,
                link_index,
                gpu_nodes,
                gpu_racks,
                fabric,
            )
            if path is None:
                diagnostics.append(
                    _diag(
                        ErrorCode.CLUSTER_UNREACHABLE,
                        f"cluster.binding.{binding.request}",
                        "no directed path between KV source and destination shards",
                        f"{ranks[src_rank].gpu.token} -> {ranks[dst_rank].gpu.token} (shard {shard})",
                    )
                )
                continue
            transfers.append((binding.prefill_instance, binding.decode_instance, shard, path))

    # Domain reachability failures become diagnostics here so a single call
    # reports every problem instead of the first one.
    for domain in domains.values():
        if domain.kind in ("tp", "ep") and not domain.reachable:
            diagnostics.append(
                _diag(
                    ErrorCode.CLUSTER_UNREACHABLE,
                    f"cluster.domain.{domain.id}",
                    "communication domain is not fully reachable",
                    f"unreachable pairs: {list(domain.unreachable_pairs)[:4]}",
                )
            )
        if domain.kind == "pp" and not domain.reachable:
            diagnostics.append(
                _diag(
                    ErrorCode.CLUSTER_UNREACHABLE,
                    f"cluster.domain.{domain.id}",
                    "pipeline stage chain is not reachable",
                    f"unreachable pairs: {list(domain.unreachable_pairs)[:4]}",
                )
            )

    if bundle.stage == "M":
        for domain in domains.values():
            if domain.kind == "ep" and not domain.reachable:
                diagnostics.append(_diag(ErrorCode.CLUSTER_UNREACHABLE, domain.id,
                                         "expert ranks require paths in both directions"))
        pairs = {(src, dst) for src, dst, _, _ in transfers}
        for src, dst in pairs:
            src_map, dst_map = instances[instance_id(src)], instances[instance_id(dst)]
            if len(src_map.gpus) != len(dst_map.gpus):
                # The explicit bindings above validate KV paths for asymmetric deployments.
                continue
            for index, (left, right) in enumerate(zip(src_map.gpus, dst_map.gpus, strict=True)):
                if not fabric.hops(left.value, right.value):
                    diagnostics.append(_diag(ErrorCode.CLUSTER_UNREACHABLE, f"cluster.kv.ep{index}",
                                             "matching attention owners need a KV path", f"{left} -> {right}"))

    _fail(diagnostics)

    return ClusterLayout(
        version=version,
        scenario_id=bundle.scenario.id,
        bundle_digest=bundle.digest,
        topology_ids=tuple(sorted(topology_index)),
        link_index=MappingProxyType(link_index),
        gpu_nodes=MappingProxyType(gpu_nodes),
        gpu_racks=MappingProxyType(gpu_racks),
        gpu_capacity=MappingProxyType(gpu_capacity),
        instances=MappingProxyType(instances),
        ranks=MappingProxyType(ranks),
        gpu_owner=MappingProxyType(gpu_owner),
        domains=MappingProxyType(domains),
        memory_domains=MappingProxyType(memory_domains),
        transfers=tuple(transfers),
        switches=switches,
    )
