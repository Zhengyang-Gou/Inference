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
    weight = sign / req.ttft_budget_ns
    pref.ttft_weight += weight
    tokens, total_weight, until = state.prefill_group_work[p.instance]
    state.prefill_group_work[p.instance] = tokens + sign * p_miss, total_weight + weight, until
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
    def _latest_admission(req, now, state, predictor):
        if now <= req.admit_max_ns or not req.prefix_hashes or not state.prefix_cache_enabled:
            return req.admit_max_ns
        latest = req.admit_max_ns
        for p, rank in state.prefill_ranks.items():
            if req.prompt_tokens * state.shard_token_bytes > rank.capacity_bytes or not state.reachable_decoders[p]:
                continue
            hit = state.prefill_hit_tokens(p, req.prefix_hashes, req.prompt_tokens)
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
        active, expired = [], []
        deadlines = {}
        for req in pending_requests:
            latest = self._latest_admission(req, now_ns, state, predictor)
            if now_ns <= latest:
                deadlines[req.id] = latest
                active.append(req)
            else:
                expired.append(req)
        active.sort(key=lambda req: (
            max(deadlines[req.id] - now_ns, 1_000_000) * (req.prompt_tokens / 4096) ** cfg.utility_size_exp,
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

        # Cache read-only port signals & base decode snapshot while state is unchanged.
        cache = {"dirty": True, "signals": None, "decode_snap": None}

        def get_cache():
            if cache["dirty"]:
                cache["signals"] = state.port_signals()
                cache["decode_snap"] = predictor.decode_base_snapshot(state.decode_ranks)
                cache["dirty"] = False
            return cache["signals"], cache["decode_snap"]

        for req in active_eval:
            signals, decode_snap = get_cache()
            decision = self._best(req, now_ns, state, predictor, signals=signals, decode_snap=decode_snap)
            if decision is None:
                defer(req)
                continue
            result.admitted.append(decision)
            _update(state, decision, 1, forecast=True)
            cache["dirty"] = True
        for req in active_tail:
            defer(req)

        if len(result.admitted) > 1:
            self._improve(now_ns, result, state, predictor)
            cache["dirty"] = True

        for req in expired_eval:
            signals, decode_snap = get_cache()
            decision = self._best(
                req, now_ns, state, predictor, demoted=True, signals=signals, decode_snap=decode_snap,
            )
            if decision is None:
                result.deferred.append(req)
                continue
            result.demoted_admitted.append(decision)
            _update(state, decision, 1, forecast=True)
            cache["dirty"] = True
        result.deferred.extend(expired_tail)
        result.solve_wall_ns = perf_counter_ns() - start
        return result

    def _best(self, req, now, state, predictor, *, demoted=False, signals=None, decode_snap=None):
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
            # Balance active decode request count across ranks to prevent EP16 straggler skew.
            cnt = len(rank.contexts)
            cnt_pen = cfg.decode_count_weight * ((cnt + 1) ** 2 - cnt ** 2) / 100.0
            ds.append((d, step, cfg.weights[3] * mem + cnt_pen, d_hit))
        if not ds:
            return None
        if signals is None:
            signals = state.port_signals()
        if state.uniform_dest_ports:
            representatives = {}
            for d, step, mem_cost, d_hit in ds:
                key = step, mem_cost, d_hit, signals[state.uniform_dest_ports[d]]
                representatives.setdefault(key, (d, step, mem_cost, d_hit))
            ds = tuple(representatives.values())
        destinations = frozenset(d for d, *_ in ds)
        best = None
        best_cost = float("inf")
        w1, w2, w3, _, w5 = cfg.weights
        handoff_limit = req.slo.handoff_ns
        for placements in state.prefill.values():
            cold, warm = None, None
            cold_key = (float("inf"), 0, 0)
            warm_key = (0, *cold_key)
            feasible = []
            for candidate in placements:
                rank = state.prefill_ranks[candidate]
                p_hit, size = _prompt_option(state, candidate, req, prefill=True)
                if not _fits_prompt(rank, size) or state.reachable_decoders[candidate].isdisjoint(destinations):
                    continue
                feasible.append((candidate, p_hit))
                ports = state.source_ports[candidate]
                backlog = signals[ports[0]][1] if len(ports) == 1 else min(signals[src][1] for src in ports)
                score = backlog, rank.tokens, rank.requests
                if score < cold_key:
                    cold, cold_key = (candidate, p_hit), score
                hit_key = (-p_hit, *score)
                if p_hit and hit_key < warm_key:
                    warm, warm_key = (candidate, p_hit), hit_key
            if cold is None:
                continue
            fast = (cold,) if warm is None or warm == cold else (cold, warm)
            fallback = () if demoted else (option for option in feasible if option not in fast)
            group_has_solution = False
            for index, (p, p_hit) in enumerate(chain(fast, fallback)):
                if index == len(fast) and group_has_solution:
                    break
                start, done, ttft, ext = predictor.predict_prefill(state, p, req, now, p_hit_tokens=p_hit)
                if not demoted and ttft > req.ttft_budget_ns:
                    continue
                p_cost = w3 * ext
                if not demoted:
                    p_cost += w1 * _penalty(ttft / req.ttft_budget_ns, cfg.slo_barrier_eps)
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
        if best is None:
            return None
        d, done, ttft, handoff, step, p, p_hit, d_hit = best
        return BindDecision(req, p, d, done, ttft, handoff, step, best_cost,
                            ttft <= req.ttft_budget_ns and handoff <= handoff_limit, demoted, p_hit, d_hit)

    @staticmethod
    def _price(req, p, d, now, state, predictor, prefill=None, step=None, *, demoted=False):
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
            step = predictor.predict_decode_step_ns(state.decode_ranks, d, req.prompt_tokens)
        if step > WindowJointBinder._itl_guard(state, req):
            return None
        if prefill is None:
            prefill = predictor.predict_prefill(state, p, req, now, p_hit_tokens=p_hit)
        p_start, p_done, ttft, ext = prefill
        _, handoff, net = predictor.predict_handoff_ns(
            state, p_start, p_done, route, (req.prompt_tokens - d_hit) * state.token_bytes, step, now,
            cached_bytes=max(0, p_hit - d_hit) * state.token_bytes,
        )
        u = dr.effective_bytes / capacity
        new_u = u + increment / capacity
        mem = new_u / (1 - new_u + cfg.mem_barrier_eps) - u / (1 - u + cfg.mem_barrier_eps)
        cnt = len(dr.contexts)
        cnt_pen = cfg.decode_count_weight * ((cnt + 1) ** 2 - cnt ** 2) / 100.0
        w1, w2, w3, w4, w5 = cfg.weights
        cost = w3 * ext + w4 * mem + cnt_pen + w5 * net / req.slo.handoff_ns**2
        if not demoted:
            for ratio, weight in ((ttft / req.ttft_budget_ns, w1), (handoff / req.slo.handoff_ns, w2)):
                cost += weight * _penalty(ratio, cfg.slo_barrier_eps)
        return BindDecision(req, p, d, p_done, ttft, handoff, step, cost,
                            ttft <= req.ttft_budget_ns and handoff <= req.slo.handoff_ns, demoted, p_hit, d_hit)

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
                decision = self._price(old.request, p, d, now, state, predictor)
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
            for j, other in enumerate(plan):
                if i == j:
                    continue
                first, second = decision, other
                moves = []
                if first.decode != second.decode:
                    moves.append({i: (first.prefill, second.decode), j: (second.prefill, first.decode)})
                if first.prefill != second.prefill:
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
        other_p = min((rank for rank in state.prefill_ranks
                       if rank.instance != p.instance and d in state.reachable_decoders[rank]),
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
