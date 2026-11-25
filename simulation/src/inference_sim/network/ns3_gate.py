"""FIFO admission against the RDMA port and physical plane selected for a KV flow."""

from .gate import KvStartGate
from .observer import LinkStat, NetworkObserver, PathStat


class PacketGateObserver(NetworkObserver):
    def kv_hops(self, hops, *, reserve=False):
        nodes = self.engine.kv_path(self.device_of(hops[0][0]), self.device_of(hops[-1][1]),
                                    reserve=reserve)
        names = self.layout.fabric.names
        return tuple((names[a], names[b]) for a, b in zip(nodes, nodes[1:]))

    def path(self, hops):
        stats = []
        for src, dst in self.kv_hops(hops):
            raw = self.engine.observe_plane(self.device_of(src), self.device_of(dst), kv=True)
            stats.append(LinkStat(src, dst, raw["bandwidth_milli_bytes_per_ns"],
                                  raw["share_milli_bytes_per_ns"], raw["in_flight_bytes"],
                                  raw["active_flows"], raw["latency_ns"], raw["pending_bytes"],
                                  raw["pending_flows"]))
        return PathStat(tuple(stats))


class PacketFifoGate(KvStartGate):
    def _grant(self, block, budget, path, now_ns):
        # Several grants may precede the DECIDE events that submit their QPs.
        # Claim this tuple so the later submission follows the path budgeted here.
        block.hops = self.observer.kv_hops(block.hops, reserve=True)
        super()._grant(block, budget, path, now_ns)
