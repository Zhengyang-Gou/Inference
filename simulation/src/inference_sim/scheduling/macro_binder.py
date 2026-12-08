"""Shared immediate admission, least-loaded placement, and window scheduling."""

from dataclasses import dataclass, field
from itertools import chain
from time import perf_counter_ns

from .config import SloSpec
from .state import Placement


@dataclass(frozen=True)
class PendingRequest:
    id: str
    arrival_ns: int
    prompt_tokens: int
    reserve_tokens: int
    ttft_budget_ns: int
    admit_max_ns: int
    slo: SloSpec
    prefix_hashes: tuple[int, ...] = ()


@dataclass(frozen=True)
class BindDecision:
    request: PendingRequest
    prefill: Placement
    decode: Placement
    p_done_ns: int
    ttft_ns: int
    handoff_ns: int
    decode_step_ns: int
    cost: float
    meets_slo: bool
    demoted: bool = False
    p_hit_tokens: int = 0
    d_hit_tokens: int = 0
    is_heavy: bool = False


@dataclass
class WindowBindResult:
    admitted: list[BindDecision] = field(default_factory=list)
    deferred: list[PendingRequest] = field(default_factory=list)
    demoted_admitted: list[BindDecision] = field(default_factory=list)
    solve_wall_ns: int = 0
    relocates: int = 0
    swaps: int = 0
    retry_ns: int | None = None
    has_unevaluated: bool = False
    capacity_blocked: bool = False


def _update(state, decision: BindDecision, sign: int, *, forecast: bool) -> None:
    req = decision.request
    p, d = decision.prefill, decision.decode
    pref, dec = state.prefill_ranks[p], state.decode_ranks[d]
    p_miss = req.prompt_tokens - decision.p_hit_tokens
    d_miss = req.prompt_tokens - decision.d_hit_tokens
    if sign < 0:
        state.project_prompts(req, p, d, decision.p_hit_tokens, decision.d_hit_tokens, sign)
    p_bytes = state.prompt_increment(p, req.prefix_hashes, req.prompt_tokens, decision.p_hit_tokens)
    d_bytes = state.prompt_increment(d, req.prefix_hashes, req.prompt_tokens, decision.d_hit_tokens)
    if sign > 0:
        state.project_prompts(req, p, d, decision.p_hit_tokens, decision.d_hit_tokens, sign)
    pref.physical_bytes += sign * p_bytes
    pref.tokens += sign * p_miss
    pref.requests += sign
    if p_miss > 0:
        if sign > 0:
            hr = None
            if not decision.demoted:
                margin = req.ttft_budget_ns - decision.ttft_ns
                if margin > 0:
                    hr = margin
            pref.queued_items = (*pref.queued_items, (p_miss, decision.p_hit_tokens, hr))
        elif pref.queued_items:
            pref.queued_items = pref.queued_items[:-1]
    weight = sign / req.ttft_budget_ns
    pref.ttft_weight += weight
    tokens, total_weight, until = state.prefill_group_work[p.instance]
    state.prefill_group_work[p.instance] = tokens + sign * p_miss, total_weight + weight, until
    if hasattr(state, "prefill_group_roles") and p.instance in state.prefill_group_roles:
        role = state.prefill_group_roles[p.instance]
        if len(role) == 2:
            short_c, long_c, dem_c = role[0], 0, role[1]
        else:
            short_c, long_c, dem_c = role
        if decision.demoted:
            state.prefill_group_roles[p.instance] = short_c, long_c, max(0, dem_c + sign)
        elif decision.is_heavy:
            state.prefill_group_roles[p.instance] = short_c, max(0, long_c + sign), dem_c
        else:
            state.prefill_group_roles[p.instance] = max(0, short_c + sign), long_c, dem_c
    dec.physical_bytes += sign * d_bytes
    growth = (req.reserve_tokens - req.prompt_tokens) * state.shard_token_bytes
    dec.effective_bytes += sign * (d_bytes + growth)
    if forecast:
        state.project_itl_guard(req.slo.itl_ns - state.config.itl_guard_margin_ns, sign)
    if sign > 0:
        dec.contexts = (*dec.contexts, req.prompt_tokens)
    else:
        assert dec.contexts and dec.contexts[-1] == req.prompt_tokens
        dec.contexts = dec.contexts[:-1]
    if forecast and d_miss and (not decision.demoted or state.config.open_loop):
        prompt = d_miss * state.shard_token_bytes
        if not state.config.open_loop:
            prompt = int(prompt * state.config.norm_backlog_weight)
        for src, dst, _ in state.routes[p, d]:
            for port in (src, dst):
                state.forecast_backlog[port] = state.forecast_backlog.get(port, 0) + sign * prompt


def _is_long_active(req: PendingRequest) -> bool:
    return req.slo.ttft_mode != "fixed" and req.ttft_budget_ns > req.slo.ttft_min_ns


def _unpack_role(role) -> tuple[int, int, int]:
    if len(role) == 2:
        return role[0], 0, role[1]
    return role


def _penalty(ratio: float, eps: float) -> float:
    return ratio**2 / (1 - ratio + eps) if ratio < 1 else 1e6 + 1e3 * (ratio - 1)


def _fits_prompt(rank, size):
    return rank.physical_bytes + size <= rank.capacity_bytes


def _prompt_option(state, placement, req, *, prefill):
    match = state.prefill_hit_tokens if prefill else state.decode_hit_tokens
    hit = match(placement, req.prefix_hashes, req.prompt_tokens) if req.prefix_hashes else 0
    return hit, state.prompt_increment(placement, req.prefix_hashes, req.prompt_tokens, hit)


class ImmediateBinder:
    predict_network_congestion = True

    def bind_window(self, now_ns, pending_requests, state, predictor) -> WindowBindResult:
        start = perf_counter_ns()
        result = WindowBindResult()
        for req in pending_requests:
            pair = self._select_pair(req, state, now_ns=now_ns, predictor=predictor)
            if pair is None:
                result.deferred.append(req)
                result.capacity_blocked = True
                continue
            p, d = pair
            p_hit = state.prefill_hit_tokens(p, req.prefix_hashes, req.prompt_tokens) if req.prefix_hashes else 0
            d_hit = state.decode_hit_tokens(d, req.prefix_hashes, req.prompt_tokens) if req.prefix_hashes else 0
            p_start, p_done, ttft, _ = predictor.predict_prefill(state, p, req, now_ns, p_hit_tokens=p_hit)
            step = predictor.predict_decode_step_ns(state.decode_ranks, d, req.prompt_tokens)
            route = state.routes[p, d]
            handoff_options = {}
            if not self.predict_network_congestion:
                handoff_options["signals"] = {
                    port: (state.ports[port].line_rate_bytes_per_ns, 0, 1.0)
                    for src, dst, _ in route for port in (src, dst)
                }
            _, handoff, _ = predictor.predict_handoff_ns(
                state, p_start, p_done, route, (req.prompt_tokens - d_hit) * state.token_bytes,
                step, now_ns, cached_bytes=max(0, p_hit - d_hit) * state.token_bytes, **handoff_options,
            )
            decision = BindDecision(req, p, d, p_done, ttft, handoff, step, 0, True,
                                    p_hit_tokens=p_hit, d_hit_tokens=d_hit)
            result.admitted.append(decision)
            _update(state, decision, 1, forecast=False)
        result.solve_wall_ns = perf_counter_ns() - start
        return result


class LeastLoadedBinder(ImmediateBinder):
    @staticmethod
    def _select_pair(req, state, *, now_ns=None, predictor=None):
        loads = {p: item.tokens + item.running_tokens for p, item in state.prefill_ranks.items()}
        group_loads = {instance: sum(loads[p] for p in ranks) for instance, ranks in state.prefill.items()}
        ps = sorted(state.prefill_ranks, key=lambda p: (
            group_loads[p.instance],
            loads[p],
            state.prefill_ranks[p].requests,
            p.instance, p.rank,
        ))
        ds = sorted(state.decode, key=lambda d: (state.decode_ranks[d].effective_bytes, d.instance, d.rank))
        ds = [d for d in ds if _fits_prompt(state.decode_ranks[d], _prompt_option(state, d, req, prefill=False)[1])]
        return next((
            (p, d) for p in ps if _fits_prompt(state.prefill_ranks[p], _prompt_option(state, p, req, prefill=True)[1])
            for d in ds if (p, d) in state.routes
        ), None)


class WindowJointBinder:
    @staticmethod
    def _latest_admission(req, now, state, predictor, p_hits=None):
        if (now <= req.admit_max_ns or now > req.arrival_ns + req.ttft_budget_ns
                or not req.prefix_hashes or not state.prefix_cache_enabled):
            return req.admit_max_ns
        latest = req.admit_max_ns
        hits = p_hits if p_hits is not None else (
            state.prefill_hit_map(req.prefix_hashes, req.prompt_tokens)
            if hasattr(state, "prefill_hit_map") else None
        )
        for p, rank in state.prefill_ranks.items():
            if req.prompt_tokens * state.shard_token_bytes > rank.capacity_bytes or not state.reachable_decoders[p]:
                continue
            hit = hits[p] if hits is not None else state.prefill_hit_tokens(p, req.prefix_hashes, req.prompt_tokens)
            if hit:
                solo = predictor.prefill_remaining_ns(p.instance, req.prompt_tokens - hit, hit)
                latest = max(latest, req.arrival_ns + req.ttft_budget_ns - solo)
        return latest

    @staticmethod
    def _itl_guard(state, req):
        return min(state.min_active_itl_guard_ns, req.slo.itl_ns - state.config.itl_guard_margin_ns)

    def bind_window(self, now_ns, pending_requests, state, predictor, *, exhaustive=False) -> WindowBindResult:
        start = perf_counter_ns()
        result = WindowBindResult()
        cfg = state.config
        prefix_on = state.prefix_cache_enabled
        has_hit_map = prefix_on and hasattr(state, "prefill_hit_map")
        p_hit_table = {}
        p_hit_epoch = getattr(state, "prefix_evict_epoch", 0)

        def get_p_hits(req):
            nonlocal p_hit_epoch
            if not prefix_on or not req.prefix_hashes:
                return None
            cur_epoch = getattr(state, "prefix_evict_epoch", 0)
            if cur_epoch != p_hit_epoch:
                p_hit_table.clear()
                p_hit_epoch = cur_epoch
            hits = p_hit_table.get(req.id)
            if hits is None:
                if has_hit_map:
                    hits = state.prefill_hit_map(req.prefix_hashes, req.prompt_tokens)
                else:
                    hits = {p: state.prefill_hit_tokens(p, req.prefix_hashes, req.prompt_tokens)
                            for p in state.prefill_ranks}
                p_hit_table[req.id] = hits
            return hits

        active, expired = [], []
        deadlines = {}
        for req in pending_requests:
            if (prefix_on and req.prefix_hashes
                    and req.admit_max_ns < now_ns <= req.arrival_ns + req.ttft_budget_ns):
                latest = self._latest_admission(req, now_ns, state, predictor, p_hits=get_p_hits(req))
            else:
                latest = req.admit_max_ns
            if now_ns <= latest:
                deadlines[req.id] = latest
                active.append(req)
            else:
                expired.append(req)
        eff_tokens = {}
        if prefix_on and len(active) > 1:
            for req in active:
                hits = get_p_hits(req)
                if hits is not None:
                    best_hit = max(hits.values(), default=0)
                    eff_tokens[req.id] = max(1, req.prompt_tokens - best_hit)
                else:
                    eff_tokens[req.id] = req.prompt_tokens
        else:
            for req in active:
                eff_tokens[req.id] = req.prompt_tokens
        active.sort(key=lambda req: (
            max(deadlines[req.id] - now_ns, 1_000_000) * (eff_tokens[req.id] / 4096) ** cfg.utility_size_exp,
            req.arrival_ns, req.id,
        ))
        expired.sort(key=lambda req: (
            now_ns - req.arrival_ns < cfg.starve_mult * req.ttft_budget_ns, req.arrival_ns, req.id,
        ))

        # Bound per-window evaluation count to keep solve latency O(1) under heavy overload.
        active_limit = len(active) if exhaustive else cfg.max_window_active_eval
        expired_limit = len(expired) if exhaustive else cfg.max_window_expired_eval
        active_eval, active_tail = active[:active_limit], active[active_limit:]
        expired_eval, expired_tail = expired[:expired_limit], expired[expired_limit:]
        result.has_unevaluated = bool(active_tail or expired_tail)

        def defer(req):
            result.deferred.append(req)
            if req.id in deadlines:
                retry = min(now_ns + cfg.window_ns, deadlines[req.id] + 1)
                result.retry_ns = retry if result.retry_ns is None else min(result.retry_ns, retry)

        # Existing load can already be past every evaluated request's guard.
        base_step = predictor.predict_decode_step_ns(state.decode_ranks)
        if not exhaustive and all(
            base_step > self._itl_guard(state, req) for req in (*active_eval, *expired_eval)
        ):
            for req in (*active, *expired):
                defer(req)
            result.solve_wall_ns = perf_counter_ns() - start
            return result

        # Cache read-only port signals, base decode snapshot & pre-sorted prefill ranks while state is unchanged.
        cache = {"dirty": True, "signals": None, "decode_snap": None, "p_snap": None}

        def get_cache():
            if cache["dirty"]:
                sigs = state.port_signals()
                cache["signals"] = sigs
                cache["decode_snap"] = predictor.decode_base_snapshot(state.decode_ranks)
                p_snap = {}
                p_ranks = state.prefill_ranks
                src_ports = state.source_ports
                for iid, placements in state.prefill.items():
                    scored = []
                    min_free = None
                    for cand in placements:
                        r = p_ranks[cand]
                        free_b = r.capacity_bytes - r.physical_bytes
                        if min_free is None or free_b < min_free:
                            min_free = free_b
                        ports = src_ports[cand]
                        bl = sigs[ports[0]][1] if len(ports) == 1 else min(sigs[src][1] for src in ports)
                        scored.append(((r.tokens + r.running_tokens, bl, r.requests), cand))
                    scored.sort(key=lambda item: item[0])
                    p_snap[iid] = (tuple(scored), min_free if min_free is not None else 0)
                cache["p_snap"] = p_snap
                cache["dirty"] = False
            return cache["signals"], cache["decode_snap"], cache["p_snap"]

        for req in active_eval:
            signals, decode_snap, p_snap = get_cache()
            decision = self._best(
                req, now_ns, state, predictor, signals=signals, decode_snap=decode_snap,
                p_hits=get_p_hits(req), p_snap=p_snap,
            )
            if decision is None:
                result.capacity_blocked |= self._last_capacity_blocked
                defer(req)
                continue
            result.admitted.append(decision)
            _update(state, decision, 1, forecast=True)
            cache["dirty"] = True
            p_hit_table.clear()
        for req in active_tail:
            defer(req)

        if len(result.admitted) > 1:
            self._improve(now_ns, result, state, predictor)
            cache["dirty"] = True

        for req in expired_eval:
            signals, decode_snap, p_snap = get_cache()
            starving = now_ns - req.arrival_ns >= cfg.starve_mult * req.ttft_budget_ns
            decision = self._best(
                req, now_ns, state, predictor, demoted=True, starving=starving,
                signals=signals, decode_snap=decode_snap,
                p_hits=get_p_hits(req), p_snap=p_snap,
            )
            if decision is None:
                result.capacity_blocked |= self._last_capacity_blocked
                if self._last_guard_blocked:
                    retry = now_ns + cfg.window_ns
                    result.retry_ns = retry if result.retry_ns is None else min(result.retry_ns, retry)
                result.deferred.append(req)
                continue
            result.demoted_admitted.append(decision)
            _update(state, decision, 1, forecast=True)
            cache["dirty"] = True
        result.deferred.extend(expired_tail)
        result.solve_wall_ns = perf_counter_ns() - start
        return result

    _last_capacity_blocked: bool = False
    _last_guard_blocked: bool = False

    @staticmethod
    def _demoted_prefill_tiers(state, starving: bool) -> list[list[str]]:
        roles = getattr(state, "prefill_group_roles", {})
        inst_ids = sorted(state.prefill.keys(), reverse=True)
        # Strictly cap non-starving demoted lanes and per-lane queue depth so a single
        # heavy lane never snowballs 30-40+ queued requests and evicts hot prefix caches.
        max_demoted_lanes = max(1, len(inst_ids) // 3)
        dem_packed = []
        long_packed = []
        idle_clean = []
        light_non_short = []
        fallback_all = []
        dem_lane_count = 0
        for inst_id in inst_ids:
            short_c, long_c, dem_c = _unpack_role(roles.get(inst_id, (0, 0, 0)))
            placements = state.prefill[inst_id]
            depth_cap = 2 * len(placements)
            inst_reqs = sum(state.prefill_ranks[p].requests for p in placements)
            has_free_rank = any(state.prefill_ranks[p].tokens == 0 for p in placements)
            if short_c == 0 and dem_c > 0:
                dem_lane_count += 1
                if has_free_rank and inst_reqs < depth_cap:
                    dem_packed.append(inst_id)
                elif inst_reqs < depth_cap:
                    light_non_short.append(inst_id)
                else:
                    fallback_all.append(inst_id)
            elif short_c == 0 and long_c > 0:
                if has_free_rank and inst_reqs < depth_cap:
                    long_packed.append(inst_id)
                elif inst_reqs < depth_cap:
                    light_non_short.append(inst_id)
                else:
                    fallback_all.append(inst_id)
            elif short_c == 0:
                if state.prefill_group_work[inst_id][0] == 0:
                    idle_clean.append(inst_id)
                elif inst_reqs < depth_cap:
                    light_non_short.append(inst_id)
                else:
                    fallback_all.append(inst_id)
            else:
                fallback_all.append(inst_id)
        tiers: list[list[str]] = []
        if dem_packed:
            tiers.append(dem_packed)
        room = max_demoted_lanes - dem_lane_count
        if not starving:
            if room > 0:
                if long_packed:
                    tiers.append(long_packed[:room])
                if idle_clean:
                    tiers.append(idle_clean[:1])
            return tiers
        if long_packed:
            tiers.append(long_packed)
        if idle_clean:
            tiers.append(idle_clean[:1])
        if light_non_short:
            tiers.append(light_non_short)
        # Once heavy lanes exceed depth_cap, let starving balance across ALL remaining lanes
        # by real completion time + prefix cache hit + HBM pressure + externality!
        if fallback_all:
            tiers.append(fallback_all)
        return tiers

    @staticmethod
    def _active_prefill_tiers(state, req, predictor=None, p_hits=None) -> tuple[list[list[str]], bool]:
        inst_keys = state.prefill.keys()
        roles = getattr(state, "prefill_group_roles", None)
        has_solo = predictor is not None and hasattr(predictor, "prefill_remaining_ns")
        if len(state.prefill) < 3 or not roles:
            scale = req.slo.ttft_scale
            is_heavy = (
                req.slo.ttft_mode != "fixed"
                and (predictor.prefill_remaining_ns(next(iter(inst_keys)), req.prompt_tokens, 0) * scale > req.slo.ttft_min_ns
                     if has_solo else req.ttft_budget_ns > req.slo.ttft_min_ns)
            )
            return [list(inst_keys)], is_heavy

        # Compute effective post-cache solo compute per instance so prefix-cached prompts
        # with short miss compute keep full cache locality instead of being misclassified as monsters!
        solo_by_inst = {}
        hit_by_inst = {}
        if req.slo.ttft_mode == "fixed":
            is_heavy_overall = False
        elif has_solo:
            min_solo = None
            for iid, placements in state.prefill.items():
                h_max = 0
                if p_hits is not None:
                    for p in placements:
                        h = p_hits[p]
                        if h > h_max:
                            h_max = h
                hit_by_inst[iid] = h_max
                s_ns = predictor.prefill_remaining_ns(iid, req.prompt_tokens - h_max, h_max)
                solo_by_inst[iid] = s_ns
                if min_solo is None or s_ns < min_solo:
                    min_solo = s_ns
            is_heavy_overall = (min_solo is not None and min_solo * req.slo.ttft_scale > req.slo.ttft_min_ns)
        else:
            is_heavy_overall = req.ttft_budget_ns > req.slo.ttft_min_ns

        if is_heavy_overall:
            # Genuine multi-wave heavy monster (> ttft_min_ns even on warmest instance):
            # pack onto heavy/non-short lanes from the high-index end (prefill5 -> prefill4).
            inst_ids = sorted(inst_keys, reverse=True)
            heavy_no_short, idle_lanes, short_lanes = [], [], []
            for iid in inst_ids:
                short_c, long_c, dem_c = _unpack_role(roles.get(iid, (0, 0, 0)))
                if short_c == 0 and (long_c > 0 or dem_c > 0):
                    heavy_no_short.append(iid)
                elif short_c == 0:
                    idle_lanes.append(iid)
                else:
                    short_lanes.append(iid)
            return [t for t in (heavy_no_short, idle_lanes, short_lanes) if t], True

        # Short or warm-cached short-miss request: prefer clean lanes (prefill0 -> ...)
        # AND any warm lane whose prefix hit keeps compute <= ttft_min_ns (never waste big cache hits!).
        inst_ids = sorted(inst_keys)
        clean_or_warm, heavy_lanes = [], []
        for iid in inst_ids:
            _, long_c, dem_c = _unpack_role(roles.get(iid, (0, 0, 0)))
            is_warm_short = (hit_by_inst.get(iid, 0) > 0 and solo_by_inst.get(iid, 0) * req.slo.ttft_scale <= req.slo.ttft_min_ns)
            if (long_c == 0 and dem_c == 0) or is_warm_short:
                clean_or_warm.append(iid)
            else:
                heavy_lanes.append(iid)
        return [t for t in (clean_or_warm, heavy_lanes) if t], False

    def _eval_decode_candidates(self, req, state, predictor, signals, decode_snap):
        growth = (req.reserve_tokens - req.prompt_tokens) * state.shard_token_bytes
        cfg = state.config
        itl_guard = self._itl_guard(state, req)
        safe_fraction = 1 - cfg.mem_safety_margin
        eligible = {}
        for d, rank in state.decode_ranks.items():
            d_hit, size = _prompt_option(state, d, req, prefill=False)
            memory = size + growth
            capacity = rank.capacity_bytes * safe_fraction
            if rank.effective_bytes + memory <= capacity:
                eligible[d] = capacity, memory, d_hit
        if not eligible:
            self._last_capacity_blocked = True
            return None
        decode_options = predictor.decode_options(
            state.decode_ranks, req.prompt_tokens, base_snapshot=decode_snap,
        )
        ds = []
        for d, (capacity, memory, d_hit) in eligible.items():
            rank = state.decode_ranks[d]
            step = decode_options[d]
            if step > itl_guard:
                continue
            u = rank.effective_bytes / capacity
            next_u = u + memory / capacity
            mem = next_u / (1 - next_u + cfg.mem_barrier_eps) - u / (1 - u + cfg.mem_barrier_eps)
            cnt = len(rank.contexts)
            cnt_pen = cfg.decode_count_weight * ((cnt + 1) ** 2 - cnt ** 2) / 100.0
            ds.append((d, step, cfg.weights[3] * mem + cnt_pen, d_hit))
        if not ds:
            return ()
        if state.uniform_dest_ports:
            representatives = {}
            for d, step, mem_cost, d_hit in ds:
                key = step, mem_cost, d_hit, signals[state.uniform_dest_ports[d]]
                representatives.setdefault(key, (d, step, mem_cost, d_hit))
            ds = tuple(representatives.values())
        return ds

    def _best(self, req, now, state, predictor, *, demoted=False, starving=False,
              signals=None, decode_snap=None, p_hits=None, p_snap=None):
        self._last_capacity_blocked = False
        self._last_guard_blocked = False
        if demoted:
            tiers = self._demoted_prefill_tiers(state, starving)
            if not tiers:
                self._last_guard_blocked = True
                return None
            is_heavy_req = False
        else:
            tiers, is_heavy_req = self._active_prefill_tiers(state, req, predictor, p_hits)

        cfg = state.config
        growth = (req.reserve_tokens - req.prompt_tokens) * state.shard_token_bytes
        safe_fraction = 1 - cfg.mem_safety_margin
        for rank in state.decode_ranks.values():
            if rank.effective_bytes + growth <= rank.capacity_bytes * safe_fraction:
                break
        else:
            self._last_capacity_blocked = True
            return None

        if signals is None:
            signals = state.port_signals()

        all_decoders_reachable = getattr(state, "all_decoders_reachable", False)
        ds = None
        destinations = None
        if not all_decoders_reachable:
            ds = self._eval_decode_candidates(req, state, predictor, signals, decode_snap)
            if not ds:
                return None
            destinations = frozenset(d for d, *_ in ds)

        w1, w2, w3, _, w5 = cfg.weights
        handoff_limit = req.slo.handoff_ns
        max_p_bytes = (req.prompt_tokens + 256) * state.shard_token_bytes
        has_impact = hasattr(predictor, "predict_prefill_with_impact")
        has_solo_lb = has_impact and hasattr(predictor, "prefill_remaining_ns")
        req_deadline = req.arrival_ns + req.ttft_budget_ns
        p_ranks = state.prefill_ranks
        p_group_work = state.prefill_group_work
        any_prefill_fit = False
        best = None
        best_cost = float("inf")

        for tier_insts in tiers:
            for inst_id in tier_insts:
                inst_start_lb = max(now, p_group_work[inst_id][2]) if has_solo_lb else 0
                cold = None
                warm = None
                fallback = ()
                # O(1) cold-instance fast path when pre-sorted epoch snapshot is available and all ranks fit HBM
                if p_snap is not None and all_decoders_reachable:
                    scored, min_free = p_snap[inst_id]
                    if scored and max_p_bytes <= min_free:
                        any_prefill_fit = True
                        if p_hits is None:
                            # Entirely cold request: best rank is scored[0], zero per-rank scan!
                            if has_solo_lb and not demoted:
                                if inst_start_lb + predictor.prefill_remaining_ns(inst_id, req.prompt_tokens, 0) > req_deadline:
                                    continue
                            cold = (scored[0][1], 0)
                        else:
                            cold_score, cold_cand = scored[0]
                            cold_hit = p_hits[cold_cand]
                            cold = (cold_cand, cold_hit)
                            warm_hit = cold_hit
                            warm_cand = None
                            extra = []
                            for sc, cand in scored[1:]:
                                h = p_hits[cand]
                                if h > cold_hit:
                                    extra.append((cand, h))
                                    if h > warm_hit:
                                        warm_hit = h
                                        warm_cand = cand
                            if warm_cand is not None:
                                warm = (warm_cand, warm_hit)
                                if not demoted and len(extra) > 1:
                                    fallback = tuple(opt for opt in extra if opt != warm)
                            elif has_solo_lb and not demoted:
                                # No rank on this instance has a better hit than cold_hit: quick LB prune!
                                if inst_start_lb + predictor.prefill_remaining_ns(
                                    inst_id, req.prompt_tokens - cold_hit, cold_hit
                                ) > req_deadline:
                                    continue
                if cold is None:
                    placements = state.prefill[inst_id]
                    cold_key = (float("inf"), 0, 0)
                    warm_key = (0, *cold_key)
                    feasible = []
                    for candidate in placements:
                        if destinations is not None:
                            if state.reachable_decoders[candidate].isdisjoint(destinations):
                                continue
                        elif not state.reachable_decoders[candidate]:
                            continue
                        rank = p_ranks[candidate]
                        if p_hits is not None:
                            p_hit = p_hits[candidate]
                        else:
                            p_hit = (state.prefill_hit_tokens(candidate, req.prefix_hashes, req.prompt_tokens)
                                     if req.prefix_hashes else 0)
                        if rank.physical_bytes + max_p_bytes > rank.capacity_bytes:
                            size = state.prompt_increment(candidate, req.prefix_hashes, req.prompt_tokens, p_hit)
                            if not _fits_prompt(rank, size):
                                continue
                        any_prefill_fit = True
                        feasible.append((candidate, p_hit))
                        ports = state.source_ports[candidate]
                        backlog = signals[ports[0]][1] if len(ports) == 1 else min(signals[src][1] for src in ports)
                        score = rank.tokens + rank.running_tokens, backlog, rank.requests
                        if score < cold_key:
                            cold, cold_key = (candidate, p_hit), score
                        hit_key = (-p_hit, *score)
                        if p_hit and hit_key < warm_key:
                            warm, warm_key = (candidate, p_hit), hit_key
                    if cold is None:
                        continue
                    cold_p_hit = cold[1]
                    cold_load = cold_key[0]
                    fast_set = (cold,) if warm is None or warm == cold else (cold, warm)
                    fallback = () if demoted else tuple(
                        option for option in feasible
                        if option not in fast_set and (
                            option[1] > cold_p_hit
                            or (p_ranks[option[0]].tokens + p_ranks[option[0]].running_tokens) < cold_load
                        )
                    )
                fast = (cold,) if warm is None or warm == cold else (cold, warm)
                candidates_iter = fast if not fallback else chain(fast, fallback)
                group_has_solution = False
                pf_cache = {}
                seen_p_sigs = set()
                for index, (p, p_hit) in enumerate(candidates_iter):
                    if index == len(fast) and group_has_solution:
                        break
                    if has_solo_lb and not demoted:
                        solo_lb = predictor.prefill_remaining_ns(inst_id, req.prompt_tokens - p_hit, p_hit)
                        if inst_start_lb + solo_lb > req_deadline:
                            continue
                    pr = p_ranks[p]
                    pf_sig = (
                        p_hit, pr.tokens, pr.requests, pr.running_tokens,
                        pr.running_requests, pr.running_until_ns, pr.ttft_weight,
                        pr.queued_items,
                    )
                    cached = pf_cache.get(pf_sig)
                    if cached is None:
                        if has_impact:
                            cached = predictor.predict_prefill_with_impact(
                                state, p, req, now, p_hit_tokens=p_hit,
                            )
                        else:
                            s0, d0, t0, e0 = predictor.predict_prefill(state, p, req, now, p_hit_tokens=p_hit)
                            cached = (s0, d0, t0, e0, False)
                        pf_cache[pf_sig] = cached
                    start, done, ttft, ext, breaches = cached
                    if breaches and not starving:
                        self._last_guard_blocked = True
                        continue
                    if not demoted and ttft > req.ttft_budget_ns:
                        continue
                    # Lazily evaluate Decode candidates ONLY once at least one Prefill placement succeeds!
                    if ds is None:
                        ds = self._eval_decode_candidates(req, state, predictor, signals, decode_snap)
                        if not ds:
                            return None
                    ports = state.source_ports[p]
                    src_sig = signals[ports[0]] if len(ports) == 1 else tuple(signals[src] for src in ports)
                    full_sig = (pf_sig, src_sig, state.reachable_decoders[p])
                    if index >= len(fast) and full_sig in seen_p_sigs:
                        continue
                    seen_p_sigs.add(full_sig)
                    p_cost = w3 * ext
                    if demoted:
                        # Prevent inverted externality on deeply queued ranks (where ext -> 0):
                        # penalize remaining completion time so demoted/starving requests balance
                        # across shallow queues and naturally exploit warm prefix caches.
                        p_cost += w1 * max(0, done - now) / req.ttft_budget_ns
                    else:
                        p_cost += w1 * _penalty(ttft / req.ttft_budget_ns, cfg.slo_barrier_eps)
                    if pr.capacity_bytes > 0:
                        p_u = pr.physical_bytes / pr.capacity_bytes
                        p_add = (req.prompt_tokens - p_hit) * state.shard_token_bytes / pr.capacity_bytes
                        p_nu = p_u + p_add
                        if p_nu > 0.999:
                            p_nu = 0.999
                        p_mem = p_nu / (1 - p_nu + cfg.mem_barrier_eps) - p_u / (1 - p_u + cfg.mem_barrier_eps)
                        p_cost += cfg.weights[3] * p_mem
                    equivalent = set()
                    for d, step, mem_cost, d_hit in ds:
                        route = state.routes.get((p, d))
                        if route is None:
                            continue
                        if len(route) == 1 and not state.uniform_dest_ports:
                            src, dst, rate = route[0]
                            signature = (step, mem_cost, d_hit, rate, signals[src], signals[dst])
                            if signature in equivalent:
                                continue
                            equivalent.add(signature)
                        _, handoff, net = predictor.predict_handoff_ns(
                            state, start, done, route, (req.prompt_tokens - d_hit) * state.token_bytes,
                            step, now, signals=signals, cached_bytes=max(0, p_hit - d_hit) * state.token_bytes,
                        )
                        if not demoted and handoff > handoff_limit:
                            continue
                        cost = p_cost + mem_cost + w5 * net / handoff_limit**2
                        if not demoted:
                            cost += w2 * _penalty(handoff / handoff_limit, cfg.slo_barrier_eps)
                        group_has_solution = True
                        if cost < best_cost:
                            best_cost = cost
                            best = (d, done, ttft, handoff, step, p, p_hit, d_hit)
            if best is not None:
                break
        if best is None:
            if not any_prefill_fit and not self._last_guard_blocked:
                self._last_capacity_blocked = True
            return None
        d, done, ttft, handoff, step, p, p_hit, d_hit = best
        if not demoted and req.slo.ttft_mode != "fixed":
            is_heavy_final = (
                predictor.prefill_remaining_ns(p.instance, req.prompt_tokens - p_hit, p_hit) * req.slo.ttft_scale > req.slo.ttft_min_ns
                if has_solo_lb else is_heavy_req
            )
        else:
            is_heavy_final = False
        return BindDecision(req, p, d, done, ttft, handoff, step, best_cost,
                            ttft <= req.ttft_budget_ns and handoff <= handoff_limit,
                            demoted, p_hit, d_hit, is_heavy_final)

    @staticmethod
    def _price(req, p, d, now, state, predictor, prefill=None, step=None, *, demoted=False,
               signals=None, decode_snap=None):
        route = state.routes.get((p, d))
        if route is None:
            return None
        cfg = state.config
        pr, dr = state.prefill_ranks[p], state.decode_ranks[d]
        capacity = dr.capacity_bytes * (1 - cfg.mem_safety_margin)
        p_hit, p_bytes = _prompt_option(state, p, req, prefill=True)
        d_hit, d_bytes = _prompt_option(state, d, req, prefill=False)
        increment = d_bytes + (req.reserve_tokens - req.prompt_tokens) * state.shard_token_bytes
        if dr.effective_bytes + increment > capacity or not _fits_prompt(pr, p_bytes):
            return None
        if step is None:
            if decode_snap is not None and hasattr(predictor, "predict_decode_step_for_rank"):
                step = predictor.predict_decode_step_for_rank(
                    state.decode_ranks, d, req.prompt_tokens, base_snapshot=decode_snap,
                )
            else:
                step = predictor.predict_decode_step_ns(state.decode_ranks, d, req.prompt_tokens)
        if step > WindowJointBinder._itl_guard(state, req):
            return None
        breaches = False
        if prefill is None:
            if hasattr(predictor, "predict_prefill_with_impact"):
                p_start, p_done, ttft, ext, breaches = predictor.predict_prefill_with_impact(
                    state, p, req, now, p_hit_tokens=p_hit,
                )
            else:
                p_start, p_done, ttft, ext = predictor.predict_prefill(state, p, req, now, p_hit_tokens=p_hit)
        else:
            p_start, p_done, ttft, ext = prefill
        if breaches and not demoted:
            return None
        _, handoff, net = predictor.predict_handoff_ns(
            state, p_start, p_done, route, (req.prompt_tokens - d_hit) * state.token_bytes, step, now,
            signals=signals, cached_bytes=max(0, p_hit - d_hit) * state.token_bytes,
        )
        u = dr.effective_bytes / capacity
        new_u = u + increment / capacity
        mem = new_u / (1 - new_u + cfg.mem_barrier_eps) - u / (1 - u + cfg.mem_barrier_eps)
        cnt = len(dr.contexts)
        cnt_pen = cfg.decode_count_weight * ((cnt + 1) ** 2 - cnt ** 2) / 100.0
        w1, w2, w3, w4, w5 = cfg.weights
        p_mem = 0.0
        if pr.capacity_bytes > 0:
            p_u = pr.physical_bytes / pr.capacity_bytes
            p_nu = min(0.999, p_u + p_bytes / pr.capacity_bytes)
            p_mem = p_nu / (1 - p_nu + cfg.mem_barrier_eps) - p_u / (1 - p_u + cfg.mem_barrier_eps)
        cost = w3 * ext + w4 * (mem + p_mem) + cnt_pen + w5 * net / req.slo.handoff_ns**2
        if demoted:
            cost += w1 * max(0, p_done - now) / req.ttft_budget_ns
        else:
            for ratio, weight in ((ttft / req.ttft_budget_ns, w1), (handoff / req.slo.handoff_ns, w2)):
                cost += weight * _penalty(ratio, cfg.slo_barrier_eps)
        is_heavy = (
            not demoted and req.slo.ttft_mode != "fixed"
            and (predictor.prefill_remaining_ns(p.instance, req.prompt_tokens - p_hit, p_hit) * req.slo.ttft_scale > req.slo.ttft_min_ns
                 if hasattr(predictor, "prefill_remaining_ns") else req.ttft_budget_ns > req.slo.ttft_min_ns)
        )
        return BindDecision(req, p, d, p_done, ttft, handoff, step, cost,
                            ttft <= req.ttft_budget_ns and handoff <= req.slo.handoff_ns,
                            demoted, p_hit, d_hit, is_heavy)

    @staticmethod
    def _objective(plan):
        return -sum(decision.meets_slo for decision in plan), sum(decision.cost for decision in plan)

    def _improve(self, now, result, state, predictor):
        plan = result.admitted

        def undo(plan):
            for decision in reversed(plan):
                _update(state, decision, -1, forecast=True)

        def replay(changes):
            first = min(changes)
            candidate = plan[:first]
            for original in candidate:
                _update(state, original, 1, forecast=True)
            for index in range(first, len(plan)):
                old = plan[index]
                p, d = changes.get(index, (old.prefill, old.decode))
                snap = predictor.decode_base_snapshot(state.decode_ranks) if hasattr(predictor, "decode_base_snapshot") else None
                decision = self._price(old.request, p, d, now, state, predictor, decode_snap=snap)
                if decision is None:
                    undo(candidate)
                    return None
                candidate.append(decision)
                _update(state, decision, 1, forecast=True)
            undo(candidate)
            return candidate

        for _ in range(state.config.local_search_rounds):
            undo(plan)
            best = plan
            kind = None
            objective = self._objective(plan)
            # Focus each round on the admission with the largest predicted
            # penalty. Reprice the full window before accepting any move.
            i = max(range(len(plan)), key=lambda index: plan[index].cost)
            decision = plan[i]
            for alternative in self._relocations(decision, state):
                trial = replay({i: alternative})
                if trial is not None and self._objective(trial) < objective:
                    best, objective, kind = trial, self._objective(trial), "relocate"
            # Bound swap partner neighborhood to keep _improve strictly sub-millisecond
            # even when a burst window admits up to max_window_active_eval requests.
            others = [j for j in range(len(plan)) if j != i]
            if len(others) > 4:
                others.sort(key=lambda idx: plan[idx].cost)
                others = [*others[:2], *others[-2:]]
            for j in others:
                other = plan[j]
                first, second = decision, other
                moves = []
                if first.decode != second.decode:
                    moves.append({i: (first.prefill, second.decode), j: (second.prefill, first.decode)})
                if (first.prefill != second.prefill
                        and (len(state.prefill) < 3
                             or first.prefill.instance == second.prefill.instance
                             or first.is_heavy == second.is_heavy)):
                    moves.append({i: (second.prefill, first.decode), j: (first.prefill, second.decode)})
                for swap in moves:
                    trial = replay(swap)
                    if trial is not None and self._objective(trial) < objective:
                        best, objective, kind = trial, self._objective(trial), "swap"
            plan = best
            for decision in plan:
                _update(state, decision, 1, forecast=True)
            if kind is None:
                break
            result.relocates += kind == "relocate"
            result.swaps += kind == "swap"
        result.admitted = plan

    @staticmethod
    def _relocations(decision, state):
        p, d = decision.prefill, decision.decode
        other_ds = [rank for rank in state.reachable_decoders[p] if rank != d]
        seen_d = set()
        if other_ds:
            by_mem = min(other_ds, key=lambda rank: (state.decode_ranks[rank].effective_bytes, rank.instance, rank.rank))
            seen_d.add(by_mem)
            yield p, by_mem
            by_net = min(
                other_ds,
                key=lambda rank: (
                    max(state.effective_backlog(dst) for _, dst, _ in state.routes[p, rank]),
                    state.decode_ranks[rank].effective_bytes,
                    rank.instance, rank.rank,
                ),
            )
            if by_net not in seen_d:
                seen_d.add(by_net)
                yield p, by_net
        roles = getattr(state, "prefill_group_roles", None)
        is_long = decision.is_heavy
        def _same_lane_class(inst_id):
            if len(state.prefill) < 3 or not roles:
                return True
            short_c, long_c, dem_c = _unpack_role(roles.get(inst_id, (0, 0, 0)))
            return (short_c == 0) if is_long else (long_c == 0 and dem_c == 0)
        other_p = min((rank for rank in state.prefill_ranks
                       if rank.instance != p.instance and d in state.reachable_decoders[rank]
                       and _same_lane_class(rank.instance)),
                      key=lambda rank: (state.prefill_ranks[rank].tokens,
                                        min(state.effective_backlog(port) for port in state.source_ports[rank])),
                      default=None)
        if other_p is not None:
            yield other_p, d
        req = decision.request
        if not req.prefix_hashes or not state.prefix_cache_enabled:
            return
        growth = (req.reserve_tokens - req.prompt_tokens) * state.shard_token_bytes
        safe_fraction = 1 - state.config.mem_safety_margin
        decode_hits = []
        for rank in other_ds:
            hit, size = _prompt_option(state, rank, req, prefill=False)
            memory = state.decode_ranks[rank]
            if hit and memory.effective_bytes + size + growth <= memory.capacity_bytes * safe_fraction:
                decode_hits.append((-hit, rank.instance, rank.rank, rank))
        if decode_hits:
            best_d = min(decode_hits)[-1]
            if best_d not in seen_d:
                yield p, best_d
        prefill_hits = []
        for rank, memory in state.prefill_ranks.items():
            if rank == p or d not in state.reachable_decoders[rank]:
                continue
            hit, size = _prompt_option(state, rank, req, prefill=True)
            if hit and _fits_prompt(memory, size):
                prefill_hits.append((-hit, rank.instance, rank.rank, rank))
        if prefill_hits:
            best_p = min(prefill_hits)[-1]
            if best_p != other_p:
                yield best_p, d
