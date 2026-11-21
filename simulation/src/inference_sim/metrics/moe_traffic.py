"""Per-flow and directed-link EP/KV measurements from one flowSim run."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, Mapping

from ..cluster.fabric import NetworkFabric
from ..communication.collectives import Operation


@dataclass
class _LinkTraffic:
    flows: list[int] = field(default_factory=lambda: [0, 0])
    path_bytes: list[int] = field(default_factory=lambda: [0, 0])
    boundaries: dict[int, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))

    def add(self, kind: int, nbytes: int, start_ns: int, finish_ns: int | None) -> None:
        self.flows[kind] += 1
        self.path_bytes[kind] += nbytes
        if finish_ns is not None and finish_ns > start_ns:
            self.boundaries[start_ns][kind] += 1
            self.boundaries[finish_ns][kind] -= 1

    def to_document(self) -> dict:
        ep_active, kv_active, ep_count, kv_count = 0, 0, 0, 0
        overlap = 0
        first_overlap = None
        last_overlap = None
        previous = 0
        for at, (ep_delta, kv_delta) in sorted(self.boundaries.items()):
            duration = at - previous
            if ep_count:
                ep_active += duration
            if kv_count:
                kv_active += duration
            if ep_count and kv_count and duration:
                overlap += duration
                if first_overlap is None:
                    first_overlap = previous
                last_overlap = at
            ep_count += ep_delta
            kv_count += kv_delta
            previous = at
        return {
            "ep_flows": self.flows[0], "kv_flows": self.flows[1],
            "ep_path_bytes": self.path_bytes[0], "kv_path_bytes": self.path_bytes[1],
            "ep_active_ns": ep_active, "kv_active_ns": kv_active,
            "overlap_ns": overlap, "first_overlap_ns": first_overlap, "last_overlap_ns": last_overlap,
        }


def write_moe_traffic(
    path: Path,
    operations: Iterable[Operation],
    fabric: NetworkFabric,
    ep_segments: Mapping[str, Mapping],
) -> dict:
    """Save native flow timestamps, modeled activation, and shared-link intervals."""
    links: dict[tuple[str, str], _LinkTraffic] = defaultdict(_LinkTraffic)
    submitted = defaultdict(int)
    completed = defaultdict(int)
    with path.open("w", encoding="utf-8") as handle:
        for operation in operations:
            kind = "kv" if operation.kv else operation.op
            if kind not in ("kv", "ep_dispatch", "ep_combine"):
                continue
            for flow in operation.flows:
                if flow.submit_ns is None:
                    continue
                hops = fabric.hops(flow.src_gpu.value, flow.dst_gpu.value)
                # flowSim activates a flow after the sum of the directed
                # link startup latencies. Both paths use the same routing.
                active_ns = flow.submit_ns + sum(fabric.links[hop][2] for hop in hops)
                row = {
                    **flow.to_document(), "kind": kind, "group": operation.group_id,
                    "hops": hops, "active_ns": active_ns,
                    **ep_segments.get(operation.id, {}),
                }
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                submitted[kind] += 1
                if flow.finish_ns is not None:
                    completed[kind] += 1
                for hop in hops:
                    links[hop].add(int(kind == "kv"), flow.bytes, active_ns, flow.finish_ns)
    return {
        "submitted_flows": dict(submitted),
        "completed_flows": dict(completed),
        "links": [{"src": src, "dst": dst, **traffic.to_document()}
                  for (src, dst), traffic in sorted(links.items())],
        "overlap_scope": "Activation-to-completion intervals of completed flows on the same directed link",
    }
