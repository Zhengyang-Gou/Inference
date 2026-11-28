"""Physical device numbering and shortest-hop routes for native and shadow flows."""

from collections import defaultdict, deque


class ShortestPaths:
    def __init__(self, npu_count, edges):
        self.npu_count = npu_count
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)
        self.routes = {}
        self._dist_by_dst = {}
        for src, dst in sorted(edges):
            self.outgoing[src].append(dst)
            self.incoming[dst].append(src)

    def route(self, src, dst):
        key = (src, dst)
        cached = self.routes.get(key)
        if cached is not None:
            return cached
        built = self._route(src, dst)
        self.routes[key] = built
        return built

    def _distances_to(self, dst):
        distance = self._dist_by_dst.get(dst)
        if distance is not None:
            return distance
        distance = {dst: 0}
        queue = deque([dst])
        npu_count = self.npu_count
        incoming = self.incoming
        while queue:
            node = queue.popleft()
            next_dist = distance[node] + 1
            for previous in incoming[node]:
                if previous not in distance:
                    distance[previous] = next_dist
                    # GPUs (< npu_count) are endpoints only and never forward traffic.
                    if previous >= npu_count:
                        queue.append(previous)
        self._dist_by_dst[dst] = distance
        return distance

    def _route(self, src, dst):
        if src == dst:
            return (src,)
        if dst in self.outgoing[src]:
            return (src, dst)
        distance = self._distances_to(dst)
        if src not in distance:
            return ()
        path = [src]
        selector = src + 2 * dst
        outgoing = self.outgoing
        while path[-1] != dst:
            node = path[-1]
            target_dist = distance[node] - 1
            next_hops = [target for target in outgoing[node]
                         if distance.get(target) == target_dist]
            # Mirrors Topology::route_nodes. Same endpoints follow the same route.
            path.append(next_hops[selector % len(next_hops)])
        return tuple(path)


class NetworkFabric:
    def __init__(self, gpus, switches, links):
        gpu_names = sorted((gpu.value for gpu in gpus),
                           key=lambda name: (name.rsplit("/gpu", 1)[0], int(name.rsplit("/gpu", 1)[1])))
        self.npu_count = len(gpu_names)
        self.names = tuple(gpu_names) + tuple(sorted(switches))
        self.devices = {name: index for index, name in enumerate(self.names)}
        self.links = {(src, dst): (name, bandwidth, latency)
                      for name, (bandwidth, latency, src, dst) in links.items()
                      if src in self.devices and dst in self.devices}
        self.paths = ShortestPaths(self.npu_count,
                                   ((self.devices[src], self.devices[dst]) for src, dst in self.links))
        self._hops_cache = {}

    def hops(self, src, dst):
        key = (src, dst)
        cached = self._hops_cache.get(key)
        if cached is not None:
            return cached
        path = self.paths.route(self.devices[src], self.devices[dst])
        names = self.names
        hops = tuple((names[a], names[b]) for a, b in zip(path, path[1:]))
        self._hops_cache[key] = hops
        return hops

    def intranode_switches(self) -> tuple[int, ...]:
        neighbors = defaultdict(set)
        for src, dst in self.links:
            a, b = self.devices[src], self.devices[dst]
            neighbors[a].add(b)
            neighbors[b].add(a)

        switches = []
        for idx in range(self.npu_count, len(self.names)):
            peers = neighbors[idx]
            if "/nic" in self.names[idx] or len(peers) < 2 or max(peers) >= self.npu_count:
                continue
            servers = {self.names[gpu].rsplit("/gpu", 1)[0] for gpu in peers}
            if len(servers) == 1:
                switches.append(idx)
        return tuple(switches)

    def start(self, engine):
        for (src, dst), (_, bandwidth, latency) in self.links.items():
            engine.add_link(self.devices[src], self.devices[dst], bandwidth_gbps=bandwidth,
                            latency_us=latency / 1000, bidirectional=False)
        ns3_config = getattr(engine, "ns3_config", None)
        if ns3_config is not None and ns3_config.fast_intranode:
            engine.set_intranode_switches(self.intranode_switches())
        engine.start()
