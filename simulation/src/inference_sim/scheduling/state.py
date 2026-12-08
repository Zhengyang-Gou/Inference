"""Online length estimates, physical placements, and directional NIC telemetry."""

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import NormalDist

from ..kv.prefix_cache import iter_prefix_chain_keys
from .config import JointSchedulingConfig


@lru_cache(maxsize=4096)
def _cached_chain_keys(prefix_hashes: tuple[int, ...], block_tokens: int, blocks: int) -> tuple[bytes, ...]:
    return tuple(iter_prefix_chain_keys(prefix_hashes, block_tokens, blocks * block_tokens))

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
    bw_samples: int = 0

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
            self.bw_samples += 1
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
    running_requests: int = 0
    queued_items: tuple[tuple[int, int, int | None], ...] = ()
    running_exact: bool = False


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


@dataclass
class _PrefixProjection:
    free_bytes: int
    pinned: set = field(default_factory=set)
    evicted: set = field(default_factory=set)
    charged_bytes: int = 0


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
        self._prefix_projection: dict[tuple[str, str], _PrefixProjection] = {}
        self._prefix_undo: list[list[tuple]] = []
        self.min_active_itl_guard_ns = float("inf")
        self._itl_guard_undo: list[float] = []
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
        self.all_decoders_reachable: bool = all(
            ds == all_decoders for ds in self.reachable_decoders.values()
        )
        self.prefix_evict_epoch: int = 0
        self.prefill_group_work: dict[str, tuple[int, float, int]] = {}
        self.prefill_group_roles: dict[str, tuple[int, int, int]] = {}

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
                signals[key] = port.line_rate_bytes_per_ns, offered, 1.0
                continue
            backlog = port.q_urg_bytes + int(cfg.norm_backlog_weight * port.q_norm_bytes)
            pressure_bytes = port.q_urg_bytes + port.q_norm_bytes
            pressure = 1 + 0.5 * min(4, (pressure_bytes + offered) / (4 * port.cap_bytes))
            signals[key] = port.res_bw_bytes_per_ns, backlog + offered, pressure
        return signals

    def effective_res_bw(self, port_id: PortId) -> float:
        port = self.ports[port_id]
        return port.line_rate_bytes_per_ns if self.config.open_loop else port.res_bw_bytes_per_ns

    def effective_backlog(self, port_id: PortId) -> int:
        port = self.ports[port_id]
        forecast = self.forecast_backlog.get(port_id, 0)
        if self.config.open_loop:
            return forecast
        return forecast + port.q_urg_bytes + int(self.config.norm_backlog_weight * port.q_norm_bytes)

    def pressure(self, port_id: PortId) -> float:
        port = self.ports[port_id]
        if self.config.open_loop:
            return 1.0
        backlog = port.q_urg_bytes + port.q_norm_bytes + self.forecast_backlog.get(port_id, 0)
        return 1 + 0.5 * min(4, backlog / (4 * port.cap_bytes))

    def project_itl_guard(self, guard_ns: int, sign: int) -> None:
        if sign > 0:
            self._itl_guard_undo.append(self.min_active_itl_guard_ns)
            self.min_active_itl_guard_ns = min(self.min_active_itl_guard_ns, guard_ns)
        else:
            self.min_active_itl_guard_ns = self._itl_guard_undo.pop()

    def reconcile(self, prefill_work, decode_work, now_ns: int, *, min_itl_guard_ns=float("inf"), prefill_roles=None) -> None:
        self.forecast_backlog.clear()
        self._prefix_projection.clear()
        self._prefix_undo.clear()
        self.prefix_evict_epoch += 1
        self.min_active_itl_guard_ns = min_itl_guard_ns
        self._itl_guard_undo.clear()
        self.prefill_ranks = {}
        self.decode_ranks = {}
        for name, placements in self.prefill.items():
            group_tokens = 0
            group_weight = 0.0
            group_running_until = 0
            for p in placements:
                used, capacity = self._physical(p)
                entry = prefill_work.get(p)
                queued_items = ()
                running_exact = False
                if entry is None:
                    tokens = requests = running_until = running_tokens = running_requests = 0
                    ttft_weight = 0.0
                elif len(entry) == 5:
                    tokens, requests, running_until, running_tokens, ttft_weight = entry
                    running_requests = 0
                elif len(entry) == 6:
                    tokens, requests, running_until, running_tokens, ttft_weight, running_requests = entry
                else:
                    (tokens, requests, running_until, running_tokens, ttft_weight,
                     running_requests, queued_items, running_exact) = entry
                self.prefill_ranks[p] = PrefillRankState(
                    used, capacity, tokens, requests, running_until, running_tokens,
                    ttft_weight, running_requests, queued_items, running_exact,
                )
                group_tokens += tokens
                group_weight += ttft_weight
                group_running_until = max(group_running_until, running_until)
            self.prefill_group_work[name] = group_tokens, group_weight, group_running_until
            role = prefill_roles.get(name, (0, 0, 0)) if prefill_roles else (0, 0, 0)
            self.prefill_group_roles[name] = (role[0], 0, role[1]) if len(role) == 2 else role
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
        block_tokens = getattr(cache, "block_tokens", None)
        blocks_by_domain = getattr(cache, "blocks", None)
        if block_tokens is None or blocks_by_domain is None:
            return min(
                cache.match_prefix(domain, prefix_hashes, max_tokens=prompt_tokens,
                                   evicted=projection.evicted if projection else ())[0]
                for domain in placement.domains
                for projection in (self._prefix_projection.get((placement.instance, domain)),)
            )
        max_blocks = prompt_tokens // block_tokens
        if max_blocks <= 0:
            return 0
        keys = _cached_chain_keys(prefix_hashes, block_tokens, max_blocks)
        if not keys:
            return 0
        first_key = keys[0]
        best = len(keys)
        inst = placement.instance
        for domain in placement.domains:
            domain_blocks = blocks_by_domain.get(domain)
            if not domain_blocks or first_key not in domain_blocks:
                return 0
            projection = self._prefix_projection.get((inst, domain))
            evicted = projection.evicted if projection else ()
            if evicted:
                if first_key in evicted:
                    return 0
                matched = 1
                for idx in range(1, best):
                    key = keys[idx]
                    if key in evicted or key not in domain_blocks:
                        break
                    matched += 1
            else:
                matched = 1
                for idx in range(1, best):
                    if keys[idx] not in domain_blocks:
                        break
                    matched += 1
            if matched < best:
                best = matched
        return best * block_tokens

    def prefill_hit_map(self, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> dict[Placement, int]:
        if not prefix_hashes:
            return {p: 0 for p in self.prefill_ranks}
        max_hit = prompt_tokens - 1
        hits: dict[Placement, int] = {}
        key_cache: dict[int, tuple[tuple[int, ...], int]] = {}
        proj_map = self._prefix_projection
        for inst, placements in self.prefill.items():
            cache = getattr(self.runtimes[inst], "prefix_cache", None)
            if cache is None:
                for p in placements:
                    hits[p] = 0
                continue
            block_tokens = getattr(cache, "block_tokens", None)
            blocks_by_domain = getattr(cache, "blocks", None)
            if block_tokens is None or blocks_by_domain is None:
                for p in placements:
                    hits[p] = self.prefill_hit_tokens(p, prefix_hashes, prompt_tokens)
                continue
            entry = key_cache.get(block_tokens)
            if entry is None:
                max_blocks = prompt_tokens // block_tokens
                keys = _cached_chain_keys(prefix_hashes, block_tokens, max_blocks) if max_blocks > 0 else ()
                entry = (keys, len(keys))
                key_cache[block_tokens] = entry
            keys, n_keys = entry
            if n_keys <= 0:
                for p in placements:
                    hits[p] = 0
                continue
            first_key = keys[0]
            for p in placements:
                best = n_keys
                for domain in p.domains:
                    domain_blocks = blocks_by_domain.get(domain)
                    if not domain_blocks or first_key not in domain_blocks:
                        best = 0
                        break
                    projection = proj_map.get((inst, domain))
                    evicted = projection.evicted if projection else ()
                    if evicted:
                        if first_key in evicted:
                            best = 0
                            break
                        matched = 1
                        for idx in range(1, best):
                            key = keys[idx]
                            if key in evicted or key not in domain_blocks:
                                break
                            matched += 1
                    else:
                        matched = 1
                        for idx in range(1, best):
                            if keys[idx] not in domain_blocks:
                                break
                            matched += 1
                    if matched < best:
                        best = matched
                tok = best * block_tokens
                hits[p] = tok if tok < max_hit else max_hit
        return hits

    def prefill_cache_hit_tokens(self, p: Placement, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> int:
        return self._prefix_hit_tokens(p, prefix_hashes, prompt_tokens)

    def prefill_hit_tokens(self, p: Placement, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> int:
        return min(self.prefill_cache_hit_tokens(p, prefix_hashes, prompt_tokens), prompt_tokens - 1)

    def decode_hit_tokens(self, d: Placement, prefix_hashes: tuple[int, ...], prompt_tokens: int) -> int:
        return min(self._prefix_hit_tokens(d, prefix_hashes, prompt_tokens), prompt_tokens)

    def _pin_projection(self, placement, prefix_hashes, hit_tokens):
        runtime = self.runtimes[placement.instance]
        cache = getattr(runtime, "prefix_cache", None)
        if cache is None:
            return
        # P can deliberately recompute the last token of a fully cached prompt,
        # even though it retains the full block containing that token.
        blocks = (hit_tokens + cache.block_tokens - 1) // cache.block_tokens
        keys = _cached_chain_keys(prefix_hashes, cache.block_tokens, blocks)
        for domain in placement.domains:
            projection = self._prefix_projection.get((placement.instance, domain))
            pin_keys = cache.reclaimable_pin_keys(domain, keys, already_projected=projection.pinned if projection else ())
            yield runtime, cache, domain, projection, pin_keys

    def prompt_increment(self, placement, prefix_hashes, prompt_tokens, hit_tokens) -> int:
        private_bytes = (prompt_tokens - hit_tokens) * self.shard_token_bytes
        if not hit_tokens:
            return private_bytes

        if len(placement.domains) == 1:
            for _, cache, domain, _, pin_keys in self._pin_projection(placement, prefix_hashes, hit_tokens):
                if pin_keys:
                    domain_blocks = cache.blocks[domain]
                    return private_bytes + sum(domain_blocks[key].nbytes for key in pin_keys)
            return private_bytes

        # The rank's pressure is the maximum over its shard domains. Add the
        # exact change in that maximum rather than the maximum pin charge twice.
        current = []
        after_pin = []
        for runtime, cache, domain, projection, pin_keys in self._pin_projection(placement, prefix_hashes, hit_tokens):
            ledger = runtime.ledger.domain(domain)
            used = ledger.occupied_bytes + ledger.reserved_bytes - cache.evictable_bytes_of(domain)
            used += projection.charged_bytes if projection else 0
            current.append(used)
            after_pin.append(used + sum(cache.blocks[domain][key].nbytes for key in pin_keys))
        return private_bytes + (max(after_pin) - max(current) if current else 0)

    def project_prompts(self, request, p, d, p_hit, d_hit, sign):
        """Apply or roll back real cache pin/evict order without touching HBM."""
        if sign < 0:
            any_evicted = False
            for projection, free, pinned, evicted, charged in reversed(self._prefix_undo.pop()):
                projection.free_bytes = free
                projection.pinned.difference_update(pinned)
                if evicted:
                    projection.evicted.difference_update(evicted)
                    any_evicted = True
                projection.charged_bytes = charged
            if any_evicted:
                self.prefix_evict_epoch += 1
            return
        undo = []
        for placement, hit in ((p, p_hit), (d, d_hit)):
            private_bytes = (request.prompt_tokens - hit) * self.shard_token_bytes
            for runtime, cache, domain, projection, pinned in self._pin_projection(placement, request.prefix_hashes, hit):
                if projection is None:
                    projection = _PrefixProjection(runtime.ledger.domain(domain).free_bytes)
                    self._prefix_projection[placement.instance, domain] = projection
                evicted = set()
                undo.append((projection, projection.free_bytes, pinned, evicted, projection.charged_bytes))
                projection.pinned.update(pinned)
                projection.charged_bytes += private_bytes + sum(cache.blocks[domain][key].nbytes for key in pinned)
                while projection.free_bytes < private_bytes:
                    key = cache.eviction_candidate(domain, pinned=projection.pinned, evicted=projection.evicted)
                    assert key is not None, "prompt projection exceeded physical capacity"
                    projection.evicted.add(key)
                    evicted.add(key)
                    self.prefix_evict_epoch += 1
                    projection.free_bytes += cache.blocks[domain][key].nbytes
                projection.free_bytes -= private_bytes
        self._prefix_undo.append(undo)

    def _physical(self, placement: Placement) -> tuple[int, int]:
        runtime = self.runtimes[placement.instance]
        domains = tuple(runtime.ledger.domain(domain) for domain in placement.domains)
        cache = getattr(runtime, "prefix_cache", None)
        # Idle cache can be reclaimed by any new reservation on this GPU.
        used = max(d.occupied_bytes + d.reserved_bytes - (cache.evictable_bytes_of(d.domain) if cache else 0)
                   for d in domains)
        return used, min(d.capacity_bytes for d in domains)
