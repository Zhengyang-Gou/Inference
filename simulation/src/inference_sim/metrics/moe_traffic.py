"""Per-flow and directed-link EP/KV measurements from one flowSim run."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from ..cluster.fabric import NetworkFabric
from ..communication.collectives import Operation
from .runinfo import write_json

if TYPE_CHECKING:
    from ..requests.runtime import InstanceRuntime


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


def write_stage_m_details(
    output: Path,
    operations: Sequence[Operation],
    runtimes: Mapping[str, InstanceRuntime],
    fabric: NetworkFabric,
) -> None:
    """Record Stage M execution traces, individual flows and link totals."""
    write_json(output / "expert_exchanges.json", [
        operation.to_document()
        for operation in operations
        if operation.op in ("ep_dispatch", "ep_combine")
    ])
    execution = {name: runtime.executor.report() for name, runtime in runtimes.items()}
    write_json(output / "execution.json", {
        name: trace.to_document() for name, trace in execution.items()
    })
    ep_segments = {
        segment.operation: {"instance": name, "batch": segment.batch,
                            "layer": segment.layer, "segment": segment.segment_id}
        for name, trace in execution.items() for segment in trace.segments
        if segment.kind in ("ep_dispatch", "ep_combine")
    }
    traffic = write_moe_traffic(output / "network_flows.jsonl", operations, fabric, ep_segments)
    write_json(output / "ep_kv_link_summary.json", traffic)


class CompactTraffic:
    """Exact delivered traffic totals and periodic readings of NIC utilization."""

    def __init__(self, manager, observer, progress: Path):
        self.clock = manager.clock
        self.observer = observer
        self.fabric = manager.layout.fabric
        self.progress = progress
        self.by_route = defaultdict(lambda: [0, 0])
        self.nic_hops = tuple(hop for hop in sorted(self.fabric.links)
                              if "/nic" in hop[0] or "/nic" in hop[1])
        self.samples = dict.fromkeys(self.nic_hops, 0)
        self.saturated = dict.fromkeys(self.nic_hops, 0)
        self.peaks = dict.fromkeys(self.nic_hops, 0)
        self.next_sample_ns = 0
        self.next_progress = perf_counter()
        self.completed_operations = 0
        manager.add_completion_listener(self._record)

    def _record(self, operation):
        kind = "kv" if operation.kv else operation.op
        if kind not in ("kv", "ep_dispatch", "ep_combine"):
            return
        self.completed_operations += 1
        for flow in operation.flows:
            route = kind, flow.src_gpu.value, flow.dst_gpu.value
            counts = self.by_route[route]
            counts[0] += 1
            counts[1] += flow.bytes
        at = operation.finish_ns
        if at >= self.next_sample_ns:
            self.next_sample_ns = at + 25_000_000
            samples = self.samples
            saturated = self.saturated
            peaks = self.peaks
            for hop, stat in zip(self.nic_hops, self.observer.observe_batch(self.nic_hops)):
                utilization = stat.utilisation_milli
                samples[hop] += 1
                if utilization >= 950:
                    saturated[hop] += 1
                if utilization > peaks[hop]:
                    peaks[hop] = utilization
        wall = perf_counter()
        if wall >= self.next_progress:
            self.next_progress = wall + 20
            data = {"simulated_ns": at, "clock_steps": self.clock.step_count,
                    "completed_operations": self.completed_operations}
            pending = self.progress.with_suffix(".tmp")
            pending.write_text(json.dumps(data) + "\n")
            pending.replace(self.progress)

    def to_document(self, duration_ns):
        flows = defaultdict(int)
        links = defaultdict(lambda: defaultdict(int))
        for (kind, src, dst), (count, size) in self.by_route.items():
            flows[kind] += count
            for hop in self.fabric.hops(src, dst):
                category = "kv" if kind == "kv" else "ep"
                links[hop][f"{category}_flows"] += count
                links[hop][f"{category}_path_bytes"] += size
        records = []
        for hop in sorted(links.keys() | self.samples.keys()):
            src, dst = hop
            counters = links[hop]
            bandwidth_gbps = self.fabric.links[hop][1]
            total = counters["ep_path_bytes"] + counters["kv_path_bytes"]
            records.append({"src": src, "dst": dst, "nic_samples": self.samples.get(hop),
                            "saturated_samples": self.saturated.get(hop),
                            "max_sample_utilisation_milli": self.peaks.get(hop),
                            "mean_utilization": total * 8 / (bandwidth_gbps * duration_ns) if duration_ns else 0,
                            **counters})
        return {"completed_flows": dict(flows), "links": records, "sample_min_spacing_ns": 25_000_000,
                "sample_scope": "NIC hop share at the first completed operation after each interval"}
