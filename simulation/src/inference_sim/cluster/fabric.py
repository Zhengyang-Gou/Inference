"""Physical device numbering and shortest-hop routes for native and shadow flows."""

from collections import defaultdict, deque


class ShortestPaths:
    def __init__(self, npu_count, edges):
        self.npu_count = npu_count
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)
        self.routes = {}
        for src, dst in sorted(edges):
            self.outgoing[src].append(dst)
            self.incoming[dst].append(src)

    def route(self, src, dst):
        key = (src, dst)
        if key not in self.routes:
            self.routes[key] = self._route(src, dst)
        return self.routes[key]

    def _route(self, src, dst):
        if src == dst or dst in self.outgoing[src]:
            return (src,) if src == dst else (src, dst)
        distance = {dst: 0}
        queue = deque([dst])
        while queue and src not in distance:
            node = queue.popleft()
            for previous in self.incoming[node]:
                if previous not in distance and (previous >= self.npu_count or previous == src):
                    distance[previous] = distance[node] + 1
                    queue.append(previous)
        if src not in distance:
            return ()
        path = [src]
        while path[-1] != dst:
            node = path[-1]
            next_hops = [target for target in self.outgoing[node]
                         if distance.get(target) == distance[node] - 1]
            # Mirrors Topology::route_nodes. Same endpoints follow the same route.
            path.append(next_hops[(src + 2 * dst) % len(next_hops)])
        return tuple(path)


class NetworkFabric:
    def __init__(self, gpus, switches, links):
        gpu_names = sorted((gpu.value for gpu in gpus),
                           key=lambda name: (name.rsplit('/gpu', 1)[0], int(name.rsplit('/gpu', 1)[1])))
        self.npu_count = len(gpu_names)
        self.names = tuple(gpu_names) + tuple(sorted(switches))
        self.devices = {name: index for index, name in enumerate(self.names)}
        self.links = {(src, dst): (name, bandwidth, latency)
                      for name, (bandwidth, latency, src, dst) in links.items()
                      if src in self.devices and dst in self.devices}
        self.paths = ShortestPaths(self.npu_count,
                                   ((self.devices[src], self.devices[dst]) for src, dst in self.links))

    def hops(self, src, dst):
        path = self.paths.route(self.devices[src], self.devices[dst])
        return tuple((self.names[a], self.names[b]) for a, b in zip(path, path[1:]))

    def start(self, engine):
        for (src, dst), (_, bandwidth, latency) in self.links.items():
            engine.add_link(self.devices[src], self.devices[dst], bandwidth_gbps=bandwidth,
                            latency_us=latency / 1000, bidirectional=False)
        engine.start()
