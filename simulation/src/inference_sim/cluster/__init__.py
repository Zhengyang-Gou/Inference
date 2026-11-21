"""Deployment-to-hardware mapping (stage C).

``build_layout`` turns a resolved scenario into an immutable
:class:`~inference_sim.cluster.layout.ClusterLayout`: local ranks, physical
GPUs, nodes, racks, one memory domain per GPU, TP/PP/EP/DP/world communication
domains, and the KV shard transfer path for every fixed binding.

The layout is derived state: it never writes back to the scenario, owns no
capacity ledger (``resources/``, stage F) and no KV objects (``kv/``).
"""

from .layout import (
    COORD_ORDER,
    ClusterLayout,
    CommunicationDomain,
    InstanceMapping,
    MemoryDomain,
    PathHop,
    RankBinding,
    TransferPath,
    build_layout,
)

__all__ = [
    "COORD_ORDER",
    "ClusterLayout",
    "CommunicationDomain",
    "InstanceMapping",
    "MemoryDomain",
    "PathHop",
    "RankBinding",
    "TransferPath",
    "build_layout",
]
