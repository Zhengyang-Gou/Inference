"""Online length estimates, physical placements, and directional NIC telemetry."""

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import NormalDist

from .config import JointSchedulingConfig

def _build_length_prior(mean: float, std: float) -> tuple[int, ...]:
    dist = NormalDist(mean, std)
    return tuple(max(1, round(dist.inv_cdf((i + 0.5) / 32))) for i in range(32))


class OutputLengthEstimator:
    def __init__(self, window_samples: int = 256, *, prior_mean: float = 333.0, prior_std: float = 120.0):
        self.samples: deque[int] = deque(maxlen=window_samples)
        self._prior = _build_length_prior(prior_mean, prior_std)

    def observe(self, length: int) -> None:
        self.samples.append(length)
        self.expected_remaining.cache_clear()

    @lru_cache(maxsize=2048)
    def expected_remaining(self, emitted: int) -> int:
        samples = self.samples if len(self.samples) >= 5 else (*self.samples, *self._prior)
        tail = [length - emitted for length in samples if length > emitted]
        if len(tail) < 5:
            return max(32, max(samples) // 4)
        return round(sum(tail) / len(tail))


PortId = tuple[str, str]  # NIC (or direct-link GPU), direction


@dataclass
class PortTelemetry:
    line_rate_bytes_per_ns: float
    cap_bytes: int
    res_bw_bytes_per_ns: float = field(init=False)
    active_kv_flows: int = 0
    busy_start_ns: int | None = None
    window_busy_ns: int = 0
    window_done_bytes: int = 0
    q_urg_bytes: int = 0
    q_norm_bytes: int = 0
    q_dem_bytes: int = 0
    in_flight_bytes: int = 0
    high_blocks_since_demoted: int = 0
    last_demoted_serve_ns: int | None = None

    def __post_init__(self) -> None:
        self.res_bw_bytes_per_ns = 0.90 * self.line_rate_bytes_per_ns

    def add_backlog(self, tier: int, nbytes: int) -> None:
        if tier == 1:
            self.q_urg_bytes += nbytes
        elif tier == 2:
            self.q_norm_bytes += nbytes
        else:
            self.q_dem_bytes += nbytes

    def start(self, now: int, nbytes: int, *, sample_bw: bool = True) -> None:
        self.in_flight_bytes += nbytes
        if sample_bw:
            if self.active_kv_flows == 0:
                self.busy_start_ns = now
            self.active_kv_flows += 1

    def complete(self, now: int, nbytes: int, config: JointSchedulingConfig, *, sample_bw: bool = True) -> None:
        self.in_flight_bytes -= nbytes
        if not sample_bw:
            return
        self.active_kv_flows -= 1
        self.window_done_bytes += nbytes
        self.settle(now, config)

    def settle(self, now: int, config: JointSchedulingConfig) -> None:
        if self.busy_start_ns is None or self.window_done_bytes <= 0:
            return
        self.window_busy_ns = now - self.busy_start_ns
        if self.active_kv_flows and self.window_busy_ns < config.telemetry_window_ns:
            return
        if self.window_busy_ns > 0:
            rate = self.window_done_bytes / self.window_busy_ns
            rate = min(self.line_rate_bytes_per_ns, max(0.40 * self.line_rate_bytes_per_ns, rate))
            self.res_bw_bytes_per_ns += config.bw_ewma_alpha * (rate - self.res_bw_bytes_per_ns)
        self.window_busy_ns = self.window_done_bytes = 0
        self.busy_start_ns = now if self.active_kv_flows else None


@dataclass(frozen=True, slots=True, eq=False)
class Placement:
    """Canonical rank object owned by one SharedSchedulerState."""

    instance: str
    rank: int
    gpus: tuple[str, ...]
    domains: tuple[str, ...]

@dataclass
class PrefillRankState:
    physical_bytes: int
    capacity_bytes: int
    tokens: int = 0
    requests: int = 0
    running_until_ns: int = 0
    running_tokens: int = 0
    ttft_weight: float = 0.0


@dataclass
class DecodeRankState:
    physical_bytes: int
    capacity_bytes: int
    effective_bytes: int
    contexts: tuple[int, ...] = ()

    @property
    def active_tokens(self) -> int:
        return sum(self.contexts)

    @property
    def active_requests(self) -> int:
        return len(self.contexts)


class SharedSchedulerState:
    def __init__(self, layout, runtimes, geometry, config: JointSchedulingConfig):
        self.config = config
        self.layout = layout
        self.runtimes = runtimes
        self.length = OutputLengthEstimator(
            prior_mean=config.length_prior_mean, prior_std=config.length_prior_std,
        )
        self.token_bytes = geometry.token_bytes()
        self.shard_token_bytes = self.token_bytes // geometry.shards
        self.ports: dict[PortId, PortTelemetry] = {}
        self.prefill: dict[str, tuple[Placement, ...]] = {}
        self.decode: tuple[Placement, ...] = ()
        self.prefill_ranks: dict[Placement, PrefillRankState] = {}
        self.decode_ranks: dict[Placement, DecodeRankState] = {}
        self.forecast_backlog: dict[PortId, int] = {}
        self.routes = {}
        self.source_ports = {}
        self.reachable_decoders = {}
        for name, runtime in sorted(runtimes.items()):
            placements = []
            for rank in range(runtime.instance.parallel.attention_ranks):
                bindings = [
                    layout.ranks[runtime.rank_for_shard(shard, selected_rank=rank)]
                    for shard in range(geometry.shards)
                ]
                placements.append(Placement(name, rank, tuple(b.gpu.value for b in bindings),
                                            tuple(b.memory_domain for b in bindings)))
            if runtime.instance.role == "prefill":
                self.prefill[name] = tuple(placements)
            else:
                self.decode += tuple(placements)
        for placements in self.prefill.values():
            for p in placements:
                for d in self.decode:
                    self._add_route(p, d)
                self.reachable_decoders[p] = frozenset(d for d in self.decode if (p, d) in self.routes)
                self.source_ports[p] = tuple(sorted({
                    port for d in self.reachable_decoders[p] for port, _, _ in self.routes[p, d]
                }))
        # In the single-shard 6P2D topology, all P/D pairs are reachable and
        # each placement uses the same NIC regardless of its counterpart.
        # Equivalent Decode slots can then be priced once per Prefill rank.
        all_decoders = frozenset(self.decode)
        rates = {rate for route in self.routes.values() for _, _, rate in route}
        destinations = {
            d: {dst for p in self.reachable_decoders if (p, d) in self.routes
                for _, dst, _ in self.routes[p, d]}
            for d in self.decode
        }
        self.uniform_dest_ports = {
            d: next(iter(ports)) for d, ports in destinations.items()
        } if (
            geometry.shards == 1 and len(rates) == 1
            and all(ds == all_decoders for ds in self.reachable_decoders.values())
            and all(len(ports) == 1 for ports in destinations.values())
            and all(len(ports) == 1 for ports in self.source_ports.values())
        ) else {}
        self.prefill_group_work: dict[str, tuple[int, float, int]] = {}

    def _add_route(self, p: Placement, d: Placement) -> None:
        fabric = self.layout.fabric
        ports = []
        for src, dst in zip(p.gpus, d.gpus, strict=True):
            hops = fabric.hops(src, dst)
            if not hops:
                return
            switches = [b for _, b in hops if "/nic" in b]
            src_port = (switches[0] if switches else src, "tx")
            dst_port = (switches[-1] if switches else dst, "rx")
            rate = min(fabric.links[hop][1] for hop in hops) / 8
            ports.append((src_port, dst_port, rate))
            for port in (src_port, dst_port):
                if port not in self.ports:
                    self.ports[port] = PortTelemetry(rate, self.config.inflight_cap_bytes(rate))
                elif rate > self.ports[port].line_rate_bytes_per_ns:
                    self.ports[port] = PortTelemetry(rate, self.config.inflight_cap_bytes(rate))
        self.routes[p, d] = tuple(ports)

    def port_signals(self) -> dict[PortId, tuple[float, int, float]]:
        cfg = self.config
        forecast = self.forecast_backlog
        signals = {}
        for key, port in self.ports.items():
            offered = forecast.get(key, 0)
            if cfg.open_loop:
                backlog = pressure_bytes = port.q_urg_bytes + port.q_norm_bytes + port.q_dem_bytes
                rate = port.line_rate_bytes_per_ns
            else:
                backlog = port.q_urg_bytes + int(cfg.norm_backlog_weight * port.q_norm_bytes)
                pressure_bytes = port.q_urg_bytes + port.q_norm_bytes
                rate = port.res_bw_bytes_per_ns
            pressure = 1 + 0.5 * min(4, (pressure_bytes + offered) / (4 * port.cap_bytes))
            signals[key] = rate, backlog + offered, pressure
        return signals

    def effective_res_bw(self, port_id: PortId) -> float:
        port = self.ports[port_id]
        return port.line_rate_bytes_per_ns if self.config.open_loop else port.res_bw_bytes_per_ns

    def effective_backlog(self, port_id: PortId) -> int:
        port = self.ports[port_id]
        forecast = self.forecast_backlog.get(port_id, 0)
        if self.config.open_loop:
            return forecast + port.q_urg_bytes + port.q_norm_bytes + port.q_dem_bytes
        return forecast + port.q_urg_bytes + int(self.config.norm_backlog_weight * port.q_norm_bytes)

    def pressure(self, port_id: PortId) -> float:
        port = self.ports[port_id]
        if self.config.open_loop:
            backlog = port.q_urg_bytes + port.q_norm_bytes + port.q_dem_bytes
        else:
            backlog = port.q_urg_bytes + port.q_norm_bytes
        backlog += self.forecast_backlog.get(port_id, 0)
        return 1 + 0.5 * min(4, backlog / (4 * port.cap_bytes))

    def reconcile(self, prefill_work, decode_work, now_ns: int) -> None:
        self.forecast_backlog.clear()
        self.prefill_ranks = {}
        self.decode_ranks = {}
        for name, placements in self.prefill.items():
            group_tokens = 0
            group_weight = 0.0
            group_running_until = 0
            for p in placements:
                used, capacity = self._physical(p)
                tokens, requests, running_until, running_tokens, ttft_weight = prefill_work.get(p, (0, 0, 0, 0, 0.0))
                self.prefill_ranks[p] = PrefillRankState(
                    used, capacity, tokens, requests, running_until, running_tokens, ttft_weight,
                )
                group_tokens += tokens
                group_weight += ttft_weight
                group_running_until = max(group_running_until, running_until)
            self.prefill_group_work[name] = group_tokens, group_weight, group_running_until
        for d in self.decode:
            used, capacity = self._physical(d)
            contexts, growth = decode_work.get(d, ((), 0))
            self.decode_ranks[d] = DecodeRankState(used, capacity, used + growth, tuple(contexts))

    @property
    def prefix_cache_enabled(self) -> bool:
        return any(getattr(runtime, "prefix_cache", None) is not None for runtime in self.runtimes.values())

    def _prefix_hit_tokens(self, placement: Placement, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> int:
        cache = getattr(self.runtimes[placement.instance], "prefix_cache", None)
        if cache is None or not prefix_hashes:
            return 0
        return min(cache.match_prefix(domain, prefix_hashes, max_tokens=prompt_tokens)[0]
                   for domain in placement.domains)

    def prefill_hit_tokens(self, p: Placement, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> int:
        return min(self._prefix_hit_tokens(p, prefix_hashes, prompt_tokens), prompt_tokens - 1)

    def decode_hit_tokens(self, d: Placement, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> int:
        return min(self._prefix_hit_tokens(d, prefix_hashes, prompt_tokens), prompt_tokens)

    def _physical(self, placement: Placement) -> tuple[int, int]:
        runtime = self.runtimes[placement.instance]
        domains = tuple(runtime.ledger.domain(domain) for domain in placement.domains)
        cache = getattr(runtime, "prefix_cache", None)
        # Idle cache can be reclaimed by any new reservation on this GPU.
        used = max(d.occupied_bytes + d.reserved_bytes - (cache.evictable_bytes_of(d.domain) if cache else 0)
                   for d in domains)
        return used, min(d.capacity_bytes for d in domains)
