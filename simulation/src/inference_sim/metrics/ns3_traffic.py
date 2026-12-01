"""Stage M packet-backend telemetry on the native QP's directed data path."""

import json
from collections import Counter, defaultdict
from time import perf_counter

from .moe_traffic import _LinkTraffic
from .runinfo import write_json


class PacketTraffic:
    def __init__(self, engine, fabric):
        self.engine = engine
        self.fabric = fabric

    def route(self, flow, kv):
        nodes, start = self.engine.flow_path(flow.global_flow)
        names = self.fabric.names
        hops = tuple((names[a], names[b]) for a, b in zip(nodes, nodes[1:]))
        plane = ("kv" if kv else "ep") if self.engine.kv_isolated_plane else "shared"
        return plane, hops, start

    def write_stage_m_details(self, output, operations, runtimes):
        write_json(output / "expert_exchanges.json", [op.to_document() for op in operations
                   if op.op in ("ep_dispatch", "ep_combine")])
        execution = {name: runtime.executor.report() for name, runtime in runtimes.items()}
        write_json(output / "execution.json", {name: trace.to_document() for name, trace in execution.items()})
        segments = {seg.operation: {"instance": name, "batch": seg.batch,
                                    "layer": seg.layer, "segment": seg.segment_id}
                    for name, trace in execution.items() for seg in trace.segments
                    if seg.kind in ("ep_dispatch", "ep_combine")}
        summary = self.write_details(output / "network_flows.jsonl", operations, segments)
        write_json(output / "ep_kv_link_summary.json", summary)

    def write_details(self, path, operations, ep_segments):
        links = defaultdict(_LinkTraffic)
        submitted, completed = Counter(), Counter()
        with path.open("w", encoding="utf-8") as output:
            for op in operations:
                kind = "kv" if op.kv else op.op
                if kind not in ("kv", "ep_dispatch", "ep_combine"):
                    continue
                for flow in op.flows:
                    if flow.submit_ns is None:
                        continue
                    plane, hops, start = self.route(flow, op.kv)
                    row = {**flow.to_document(), "kind": kind, "group": op.group_id,
                           "plane": plane, "hops": hops, "active_ns": start, **ep_segments.get(op.id, {})}
                    output.write(json.dumps(row, sort_keys=True) + "\n")
                    submitted[kind] += 1
                    if flow.finish_ns is not None:
                        completed[kind] += 1
                    for src, dst in hops:
                        links[plane, src, dst].add(int(op.kv), flow.bytes, start, flow.finish_ns)
        return {"submitted_flows": dict(submitted), "completed_flows": dict(completed),
                "links": [{"src": src, "dst": dst, "plane": plane, **stat.to_document()}
                          for (plane, src, dst), stat in sorted(links.items())],
                "overlap_scope": "QP eligibility to ACK completion on the same directed physical link"}


class CompactPacketTraffic(PacketTraffic):
    def __init__(self, manager, observer, progress):
        super().__init__(observer.engine, manager.layout.fabric)
        self.clock = manager.clock
        self.progress = progress
        self.completed_operations = 0
        self.next_progress = perf_counter()
        self.next_sample_ns = 0
        self.flows = Counter()
        self.links = defaultdict(Counter)
        self.native_paths = self.engine.enable_compact_path_stats()
        planes = ("ep", "kv") if self.engine.kv_isolated_plane else ("shared",)
        self.samples = {(plane, src, dst): [0, 0, 0] for src, dst in self.fabric.links
                        if "/nic" in src or "/nic" in dst for plane in planes}
        manager.add_completion_listener(self._record)

    def _record(self, op):
        kind = "kv" if op.kv else op.op
        tracked = kind in ("ep_dispatch", "ep_combine", "kv")
        category = "kv" if op.kv else "ep"
        if self.native_paths:
            self.engine.collect_completed_paths(
                [flow.global_flow for flow in op.flows], category if tracked else None,
            )
        if not tracked:
            return
        self.completed_operations += 1
        self.flows[kind] += len(op.flows)
        if not self.native_paths:
            for flow in op.flows:
                plane, hops, _ = self.route(flow, op.kv)
                for src, dst in hops:
                    counts = self.links[plane, src, dst]
                    counts[f"{category}_flows"] += 1
                    counts[f"{category}_path_bytes"] += flow.bytes
        if op.finish_ns >= self.next_sample_ns:
            self.next_sample_ns = op.finish_ns + 25_000_000
            devices = self.fabric.devices
            for (plane, src, dst), sample in self.samples.items():
                raw = self.engine.observe_plane(devices[src], devices[dst], kv=plane == "kv")
                utilization = 1000 if raw["share_milli_bytes_per_ns"] else 0
                sample[0] += 1
                sample[1] += utilization >= 950
                sample[2] = max(sample[2], utilization)
        if perf_counter() >= self.next_progress:
            self.next_progress = perf_counter() + 20
            data = {"simulated_ns": op.finish_ns, "clock_steps": self.clock.step_count,
                    "completed_operations": self.completed_operations}
            pending = self.progress.with_suffix(".tmp")
            pending.write_text(json.dumps(data) + "\n")
            pending.replace(self.progress)

    def to_document(self, duration_ns):
        if self.native_paths:
            names = self.fabric.names
            isolated = self.engine.kv_isolated_plane
            for src, dst, ep_count, ep_bytes, kv_count, kv_bytes in self.engine.compact_path_totals():
                if ep_count:
                    counts = self.links["ep" if isolated else "shared", names[src], names[dst]]
                    counts["ep_flows"] = ep_count
                    counts["ep_path_bytes"] = ep_bytes
                if kv_count:
                    counts = self.links["kv" if isolated else "shared", names[src], names[dst]]
                    counts["kv_flows"] = kv_count
                    counts["kv_path_bytes"] = kv_bytes
        records = []
        for key in sorted(self.samples.keys() | self.links.keys()):
            plane, src, dst = key
            counts = self.links[key]
            n, saturated, peak = self.samples.get(key, (None, None, None))
            total = counts["ep_path_bytes"] + counts["kv_path_bytes"]
            capacity = self.fabric.links[src, dst][1] * duration_ns
            records.append({"src": src, "dst": dst, "plane": plane, **counts, "nic_samples": n,
                            "saturated_samples": saturated, "max_sample_utilisation_milli": peak,
                            "mean_utilization": total * 8 / capacity if capacity else 0})
        return {"completed_flows": dict(self.flows), "links": records, "sample_min_spacing_ns": 25_000_000,
                "sample_scope": "Physical NIC transmit state at the first completed operation after each interval"}
