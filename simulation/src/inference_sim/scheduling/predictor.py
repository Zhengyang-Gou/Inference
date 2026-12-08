"""Cached compute estimates and a fluid approximation of layered KV delivery."""

from functools import lru_cache
from math import ceil

from ..contracts import dtype_nbytes
from ..execution.experts import max_ep_rank_factor
from ..execution.profile import MeasuredComputeProfile
from ..requests.batching import _max_tokens_for_expert_budget


class AnalyticalPredictor:
    def __init__(self, profile, layout, instances, model, ep_batching):
        self.profile = profile
        self.model = model
        self.ep_batching = ep_batching
        self.measured = isinstance(profile, MeasuredComputeProfile)
        self._decode_mean = self.measured and profile.decode_batch_context == "mean"
        self.moe = model.moe
        self.instances = {instance.id: instance for instance in instances}
        self.prefill_instance = next(i.id for i in instances if i.role == "prefill")
        self._ep_network = {}
        self._ep_cross_ratio = {}
        self._prefill_caps = {}
        self._prefill_wave_caps = {}
        self._prefill_total_safe_tokens = {}
        self._equivalent_prefill = {}
        chunk_cap = ep_batching.prefill_chunk_tokens if ep_batching else None
        rank_budget = ep_batching.prefill_tokens_per_rank if ep_batching else None
        self._prefill_work_conserving = chunk_cap is not None and rank_budget is not None
        fabric = layout.fabric
        for instance in instances:
            ep = instance.parallel.ep
            ranks = layout.instance_ranks(instance.id)
            routes = [
                fabric.hops(src.gpu.value, dst.gpu.value)
                for src in ranks for dst in ranks if src != dst
            ] if ep > 1 else []
            # The EP exchange is paced by sender/receiver injection. Prefer
            # cross-node routes for a group that spans multiple servers.
            all_paths = [path for path in routes if path]
            cross_paths = [path for path in all_paths if any("/nic" in node for hop in path for node in hop)]
            paths = cross_paths or all_paths
            if paths:
                bandwidth = min(min(fabric.links[hop][1] for hop in path) for path in paths) / 8
                latency = max(sum(fabric.links[hop][2] for hop in path) for path in paths)
                self._ep_network[instance.id] = bandwidth, latency
                # Only cross-node peers traverse the NIC; intra-node peers use high-speed local fabric.
                self._ep_cross_ratio[instance.id] = (
                    len(cross_paths) / len(all_paths) if cross_paths and all_paths else 1.0
                )
            cap = rank_budget
            if cap is None and chunk_cap is not None:
                cap = chunk_cap * ep_batching.prefill_requests_per_rank
            if cap and self.measured and self.moe is not None and ep > 1:
                table = profile.expert_table(self.moe.experts // ep, ep_size=ep)
                limit = table[-1][0]
                self._prefill_total_safe_tokens[instance.id] = max(
                    1, _max_tokens_for_expert_budget(limit, self.moe, ep, cap * ep),
                )
                cap = max(1, _max_tokens_for_expert_budget(limit, self.moe, ep, cap))
            self._prefill_wave_caps[instance.id] = cap
            self._prefill_caps[instance.id] = min(cap, chunk_cap) if chunk_cap is not None else cap
        equivalents = {}
        for instance in instances:
            if instance.role == "prefill":
                solo_cap = self._solo_prefill_cap(instance.id)
                key = (instance.parallel, solo_cap, self._ep_network.get(instance.id))
                self._equivalent_prefill[instance.id] = equivalents.setdefault(key, instance.id)

    @lru_cache(maxsize=8192)
    def _attention(self, phase: str, contexts: tuple[tuple[int, int], ...]) -> int:
        if self.measured:
            return self.profile.attention_batch_ns(phase, contexts)
        return sum(self.profile.segment_ns("attention", tokens, phase=phase, context_tokens=context)
                   for tokens, context in contexts)

    @lru_cache(maxsize=4096)
    def _aux_op(self, name: str, tokens: int) -> int:
        return self.profile.aux_op_ns(name, tokens)

    @lru_cache(maxsize=16384)
    def _single_prefill_attn(self, tokens: int, ctx_bucket: int) -> int:
        ctx = max(tokens, ctx_bucket)
        if self.measured:
            return self.profile.attention_batch_ns("prefill", ((tokens, ctx),))
        return self.profile.segment_ns("attention", tokens, phase="prefill", context_tokens=ctx)

    def prefill_running_wave_ns(self, instance: str, rank_members: dict) -> int:
        if not rank_members:
            return 0
        max_attn = 0
        total_tokens = 0
        busiest_tokens = 0
        for items in rank_members.values():
            attn = self._attention("prefill", tuple(items))
            if attn > max_attn:
                max_attn = attn
            toks = sum(t for t, _ in items)
            total_tokens += toks
            if toks > busiest_tokens:
                busiest_tokens = toks
        return (
            self.model.num_layers * max_attn
            + self._layer_tail(instance, total_tokens, busiest_tokens)
            + self._aux_op("embedding", busiest_tokens)
            + self._aux_op("lm_head", 1)
        )

    @lru_cache(maxsize=4096)
    def _layer_tail(self, instance: str, total_tokens: int, rank_tokens: int) -> int:
        profile, model, moe = self.profile, self.model, self.moe
        ep = self.instances[instance].parallel.ep
        if moe is None or ep == 1:
            return model.num_layers * profile.segment_ns("mlp", rank_tokens)
        assignments = ceil(total_tokens * moe.top_k / ep * max_ep_rank_factor(moe, ep))
        if self.measured:
            local = moe.experts // ep
            assignments = min(assignments, profile.expert_table(local, ep_size=ep)[-1][0])
            expert = profile.expert_batch_ns((assignments,) * ep, experts_per_rank=local)
        else:
            expert = profile.segment_ns("mlp", assignments)
        dense = profile.segment_ns("mlp", rank_tokens) if len(moe.layers) < model.num_layers else 0
        aux = profile.aux_op_ns("post_norm_and_router", rank_tokens)
        aux += profile.aux_op_ns("ep_combine_post", rank_tokens)
        network = 0
        if instance in self._ep_network:
            rate, latency = self._ep_network[instance]
            # Estimate distinct remote ranks reached per token. The exchange
            # and its return each carry one activation per reached rank.
            fanout = (ep - 1) * (1 - (1 - 1 / ep) ** moe.top_k) * self._ep_cross_ratio.get(instance, 1.0)
            volume = max(rank_tokens, total_tokens / ep) * fanout * model.hidden_size * dtype_nbytes(model.dtype)
            network = 2 * ceil(volume / rate + latency)
        return len(moe.layers) * (expert + aux + network) + (model.num_layers - len(moe.layers)) * dense

    def prefill_base_ns(self, prompt_tokens: int) -> int:
        return self.prefill_remaining_ns(self.prefill_instance, prompt_tokens, 0)

    def prefill_remaining_ns(self, instance: str, remaining: int, prefix: int) -> int:
        return self._prefill_ns(self._equivalent_prefill[instance], remaining, prefix)

    def _solo_prefill_cap(self, instance: str) -> int | None:
        if self._prefill_work_conserving:
            return self._prefill_wave_caps[instance]
        return self._prefill_caps[instance]

    @lru_cache(maxsize=8192)
    def _prefill_ns(self, instance: str, remaining: int, prefix: int) -> int:
        if remaining <= 0:
            return 0
        cap = self._solo_prefill_cap(instance) or remaining
        return self._aux_op("lm_head", 1) + self._prefill_steps_ns(instance, remaining, prefix, cap)

    def _prefill_steps_ns(self, instance: str, remaining: int, prefix: int, cap: int) -> int:
        ns = 0
        while remaining:
            tokens = min(cap, remaining)
            prefix += tokens
            ns += self.model.num_layers * self._attention("prefill", ((tokens, prefix),))
            ns += self._layer_tail(instance, tokens, tokens) + self.profile.aux_op_ns("embedding", tokens)
            remaining -= tokens
        return ns

    def prefill_baseline_done_ns(self, instance: str, rank_queues: dict, start_ns: int) -> dict[str, int]:
        if not rank_queues or self.ep_batching is None or self.ep_batching.prefill_chunk_tokens is None:
            return {}
        cap = self._prefill_caps[instance]
        wave_cap = self._prefill_wave_caps[instance]
        req_limit = self.ep_batching.prefill_requests_per_rank
        total_safe = self._prefill_total_safe_tokens.get(instance)
        work_conserving = self._prefill_work_conserving
        num_layers = self.model.num_layers
        layer_tail = self._layer_tail
        aux_op = self._aux_op
        lm_head = aux_op("lm_head", 1)

        queues = [[(rem, off, rid) for rem, off, rid in items] for items in rank_queues.values() if items]
        done_ns: dict[str, int] = {}
        t = start_ns
        for _ in range(32):
            active = [q for q in queues if q]
            if not active:
                break
            eff_cap = self._waterfill_cap(active, wave_cap, total_safe)
            sum_tok = 0
            max_tok = 0
            max_attn = 0
            next_queues = []
            finished_this_wave = []
            for q in active:
                nq, tok, attn, done_ids = self._step_baseline_wave(
                    q, cap, eff_cap, req_limit, work_conserving,
                )
                sum_tok += tok
                if tok > max_tok:
                    max_tok = tok
                if attn > max_attn:
                    max_attn = attn
                if done_ids:
                    finished_this_wave.extend(done_ids)
                if nq:
                    next_queues.append(nq)
            t += num_layers * max_attn + layer_tail(instance, sum_tok, max_tok) + aux_op("embedding", max_tok)
            for rid in finished_this_wave:
                done_ns[rid] = t + lm_head
            queues = next_queues
        return done_ns

    @staticmethod
    def _waterfill_cap(active_queues, wave_cap: int, total_safe: int | None) -> int:
        if total_safe is None or len(active_queues) * wave_cap <= total_safe:
            return wave_cap
        demands = [min(wave_cap, sum(it[0] for it in q)) for q in active_queues]
        if sum(demands) <= total_safe:
            return wave_cap
        rem_safe = total_safe
        big = demands
        while big:
            share = max(1, rem_safe // len(big))
            next_big = []
            shrunk = False
            for d in big:
                if d <= share:
                    rem_safe -= d
                    shrunk = True
                else:
                    next_big.append(d)
            if not shrunk:
                return min(wave_cap, share)
            big = next_big
        return wave_cap

    def _step_baseline_wave(self, queue, chunk_cap, budget, req_limit, work_conserving):
        used = 0
        alloc = []
        unadmitted = False
        for idx in range(len(queue)):
            if len(alloc) >= req_limit or used >= budget:
                unadmitted = True
                break
            rem = queue[idx][0]
            take = rem if rem < chunk_cap else chunk_cap
            room = budget - used
            if take > room:
                take = room
            alloc.append(take)
            used += take
        if work_conserving and used < budget and (not unadmitted or len(alloc) >= req_limit):
            for idx in range(len(alloc)):
                extra = queue[idx][0] - alloc[idx]
                if extra > 0:
                    room = budget - used
                    if extra > room:
                        extra = room
                    alloc[idx] += extra
                    used += extra
                    if used >= budget:
                        break
        attn_total = 0
        single_attn = self._single_prefill_attn
        next_q = []
        done_ids = []
        for idx, item in enumerate(queue):
            if idx < len(alloc):
                t = alloc[idx]
                rem, off, rid = item
                end_ctx = off + t
                ctx_b = ((end_ctx + 31) >> 6) << 6
                attn_total += single_attn(t, ctx_b)
                new_rem = rem - t
                if new_rem > 0:
                    next_q.append((new_rem, end_ctx, rid))
                else:
                    done_ids.append(rid)
            else:
                next_q.append(item)
        return next_q, used, attn_total, done_ids

    def predict_prefill(
        self, state, p, req, now_ns: int, *, p_hit_tokens: int = 0,
    ) -> tuple[int, int, int, float]:
        start, done, ttft, ext, _ = self.predict_prefill_with_impact(
            state, p, req, now_ns, p_hit_tokens=p_hit_tokens,
        )
        return start, done, ttft, ext

    def predict_prefill_with_impact(
        self, state, p, req, now_ns: int, *, p_hit_tokens: int = 0,
    ) -> tuple[int, int, int, float, bool]:
        work = state.prefill_ranks[p]
        ranks = state.prefill[p.instance]
        group_tokens, group_weight, running_until = state.prefill_group_work[p.instance]
        if self.ep_batching is not None and self.ep_batching.prefill_chunk_tokens is not None:
            peers = tuple(state.prefill_ranks[rank] for rank in ranks if rank != p)
            if not work.running_exact:
                running_loads = (work.running_tokens, *(peer.running_tokens for peer in peers))
                busiest = max(running_loads)
                if busiest and running_until > now_ns:
                    running_until += (self._layer_tail(p.instance, sum(running_loads), busiest)
                                      - self._layer_tail(p.instance, busiest, busiest))
            start_ns = max(now_ns, running_until)
            if work.running_exact or work.queued_items or any(peer.queued_items for peer in peers):
                return self._simulate_chunked_prefill(
                    p.instance, req, p_hit_tokens, work, peers, group_weight, start_ns,
                )
            start, done, ttft, ext = self._predict_chunked_prefill(
                p.instance, req, p_hit_tokens, work, peers, group_weight, start_ns,
            )
            return start, done, ttft, ext, False
        # Pending work on other ranks can run in parallel, while EP ties a
        # wave to the busiest participating rank.
        queued_tokens = max(work.tokens, ceil(group_tokens / len(ranks)))
        own_ns = self.prefill_remaining_ns(p.instance, req.prompt_tokens - p_hit_tokens, p_hit_tokens)
        queued_ns = self.prefill_remaining_ns(p.instance, queued_tokens, 0) if queued_tokens else 0
        start = max(now_ns, running_until) + queued_ns
        done = start + own_ns
        # Intra-instance EP8 couples all 8 ranks per step; weight peer short-request impact more strongly.
        ext = own_ns * (work.ttft_weight + 0.5 * (group_weight - work.ttft_weight))
        return start, done, done - req.arrival_ns, ext, False

    def _step_rank_wave(self, queue, chunk_cap, budget, req_limit, work_conserving):
        n = len(queue)
        if n == 1:
            rem, off, is_cand, hr = queue[0]
            cap = budget if work_conserving else (chunk_cap if chunk_cap < budget else budget)
            t = rem if rem < cap else cap
            end_ctx = off + t
            a = self._single_prefill_attn(t, ((end_ctx + 31) >> 6) << 6)
            new_rem = rem - t
            next_q = [[new_rem, end_ctx, is_cand, hr]] if new_rem > 0 else []
            return next_q, t, a, (t if is_cand else 0), (a if is_cand else 0), hr
        used = 0
        alloc = []
        unadmitted = False
        for idx in range(n):
            if len(alloc) >= req_limit or used >= budget:
                unadmitted = True
                break
            rem = queue[idx][0]
            take = rem if rem < chunk_cap else chunk_cap
            room = budget - used
            if take > room:
                take = room
            alloc.append(take)
            used += take
        if work_conserving and used < budget and (not unadmitted or len(alloc) >= req_limit):
            for idx in range(len(alloc)):
                extra = queue[idx][0] - alloc[idx]
                if extra > 0:
                    room = budget - used
                    if extra > room:
                        extra = room
                    alloc[idx] += extra
                    used += extra
                    if used >= budget:
                        break
        attn_total = 0
        cand_tok = 0
        cand_attn = 0
        single_attn = self._single_prefill_attn
        next_q = []
        min_hr_active = None
        for idx, item in enumerate(queue):
            rem, off, is_cand, hr = item
            if hr is not None and (min_hr_active is None or hr < min_hr_active):
                min_hr_active = hr
            if idx < len(alloc):
                t = alloc[idx]
                end_ctx = off + t
                ctx_b = ((end_ctx + 31) >> 6) << 6
                a = single_attn(t, ctx_b)
                attn_total += a
                if is_cand:
                    cand_tok += t
                    cand_attn += a
                new_rem = rem - t
                if new_rem > 0:
                    next_q.append([new_rem, end_ctx, is_cand, hr])
            else:
                next_q.append(item)
        return next_q, used, attn_total, cand_tok, cand_attn, min_hr_active

    def _simulate_chunked_prefill(self, instance, req, prefix, work, peers, group_weight, start):
        remaining = req.prompt_tokens - prefix
        if remaining <= 0:
            return start, start, start - req.arrival_ns, 0.0, False
        peer_queues = [
            [[item[0], item[1], False, item[2] if len(item) > 2 else None] for item in peer.queued_items]
            for peer in peers if peer.queued_items
        ]
        if not work.queued_items and not peer_queues:
            own_ns = self.prefill_remaining_ns(instance, remaining, prefix)
            done = start + own_ns
            return start, done, done - req.arrival_ns, 0.0, False

        cap = self._prefill_caps[instance]
        wave_cap = self._prefill_wave_caps[instance]
        req_limit = self.ep_batching.prefill_requests_per_rank
        total_safe = self._prefill_total_safe_tokens.get(instance)
        work_conserving = self._prefill_work_conserving
        num_layers = self.model.num_layers
        layer_tail = self._layer_tail
        aux_op = self._aux_op

        self_q = [[item[0], item[1], False, item[2] if len(item) > 2 else None] for item in work.queued_items]
        self_q.append([remaining, prefix, True, None])
        t = start
        cand_start = None
        cand_rem = remaining
        cand_off = prefix
        same_rank_delay = 0
        peer_delay = 0
        breaches_inflight = False

        for _ in range(32):
            if cand_rem <= 0:
                break
            active_peers = [q for q in peer_queues if q]
            eff_cap = self._waterfill_cap([self_q, *active_peers], wave_cap, total_safe)

            self_had_older = len(self_q) > 1 or not self_q[0][2]
            self_q, tok0, attn0, cand_tok, cand_attn, self_min_hr = self._step_rank_wave(
                self_q, cap, eff_cap, req_limit, work_conserving,
            )
            if cand_tok > 0:
                if cand_start is None:
                    cand_start = t
                cand_rem -= cand_tok
                cand_off += cand_tok

            sum_tok = tok0
            max_tok = tok0
            max_attn = attn0
            max_peer_tok = 0
            max_peer_attn = 0
            peer_min_hr = None
            next_peers = []
            for pq in active_peers:
                nq, ptok, pattn, _, _, phr = self._step_rank_wave(
                    pq, cap, eff_cap, req_limit, work_conserving,
                )
                sum_tok += ptok
                if ptok > max_tok:
                    max_tok = ptok
                if pattn > max_attn:
                    max_attn = pattn
                if ptok > max_peer_tok:
                    max_peer_tok = ptok
                if pattn > max_peer_attn:
                    max_peer_attn = pattn
                if phr is not None and (peer_min_hr is None or phr < peer_min_hr):
                    peer_min_hr = phr
                if nq:
                    next_peers.append(nq)
            peer_queues = next_peers

            wave_ns = num_layers * max_attn + layer_tail(instance, sum_tok, max_tok) + aux_op("embedding", max_tok)
            if cand_tok > 0 and (self_had_older or active_peers):
                tok0_wo = tok0 - cand_tok
                attn0_wo = attn0 - cand_attn
                sum_wo = sum_tok - cand_tok
                if sum_wo > 0:
                    max_tok_wo = tok0_wo if tok0_wo > max_peer_tok else max_peer_tok
                    max_attn_wo = attn0_wo if attn0_wo > max_peer_attn else max_peer_attn
                    wave_wo = (
                        num_layers * max_attn_wo
                        + layer_tail(instance, sum_wo, max_tok_wo)
                        + aux_op("embedding", max_tok_wo)
                    )
                    delta = wave_ns - wave_wo
                    if delta < 0:
                        delta = 0
                    if total_safe is not None and not self_had_older and active_peers:
                        eff_wo = min(wave_cap, max(1, total_safe // len(active_peers)))
                        if eff_cap < eff_wo:
                            delta += int(wave_wo * (eff_wo / eff_cap - 1.0))
                    if delta > 0:
                        if self_had_older:
                            same_rank_delay += delta
                            if self_min_hr is not None and delta > self_min_hr:
                                breaches_inflight = True
                            for it in self_q:
                                if it[3] is not None:
                                    it[3] -= delta
                        if active_peers:
                            peer_delay += delta
                            if peer_min_hr is not None and delta > peer_min_hr:
                                breaches_inflight = True
                            for pq in peer_queues:
                                for it in pq:
                                    if it[3] is not None:
                                        it[3] -= delta
            t += wave_ns

        if cand_rem > 0:
            older_rem = sum(it[0] for it in self_q if not it[2])
            if older_rem > 0:
                t += self.prefill_remaining_ns(instance, older_rem, 0)
            t += self.prefill_remaining_ns(instance, cand_rem, cand_off)
        else:
            t += aux_op("lm_head", 1)
        if cand_start is None:
            cand_start = start
        peer_weight = 0.5 * (group_weight - work.ttft_weight)
        ext = same_rank_delay * work.ttft_weight + peer_delay * peer_weight
        return cand_start, t, t - req.arrival_ns, ext, breaches_inflight

    def _predict_chunked_prefill(self, instance, req, prefix, work, peers, group_weight, start):
        remaining = req.prompt_tokens - prefix
        own_ns = self.prefill_remaining_ns(instance, remaining, prefix)
        cap = self._prefill_caps[instance]
        wave_cap = self._prefill_wave_caps[instance]
        first_chunk = min(remaining, cap)
        if not first_chunk:
            return start, start, start - req.arrival_ns, 0.0

        # Only wait behind an older wave when it fills the rank's token or
        # request slots. Otherwise the candidate can use the remaining tokens.
        older_tokens = work.tokens
        older_wave = min(older_tokens, work.requests * cap, wave_cap)
        if older_wave and (older_wave == wave_cap or work.requests >= self.ep_batching.prefill_requests_per_rank):
            ahead = max(older_wave, older_tokens - (wave_cap - first_chunk))
            wait_step = wave_cap if self._prefill_work_conserving else older_wave
            start += self._prefill_queue_ns(instance, ahead, wait_step)
            older_tokens -= ahead

        room = wave_cap - min(older_wave, older_tokens)
        shared_step = min(first_chunk, room)
        shared_per_wave = min(older_tokens, older_wave, wave_cap - shared_step)
        solo_cap = self._solo_prefill_cap(instance)
        shared_tail = 0
        if self._prefill_work_conserving:
            # Give older requests first use of the spare tokens. Once their
            # work drains, subsequent waves can use the full rank budget.
            shared_step = min(remaining, max(shared_step, wave_cap - older_tokens))
            shared_per_wave = min(older_tokens, wave_cap - shared_step)
            if shared_per_wave:
                older_waves = ceil(older_tokens / shared_per_wave)
                shared_tail = min(remaining - shared_step, (older_waves - 1) * cap)

        solo_tail = remaining - shared_step - shared_tail
        if shared_step != min(remaining, solo_cap) or shared_tail:
            equivalent = self._equivalent_prefill[instance]
            context = prefix + shared_step
            own_ns = (self._aux_op("lm_head", 1)
                      + self._prefill_steps_ns(equivalent, shared_step, prefix, shared_step)
                      + self._prefill_steps_ns(equivalent, shared_tail, context, cap)
                      + self._prefill_steps_ns(equivalent, solo_tail, context + shared_tail, solo_cap))
        waves = 1 + ceil(shared_tail / cap) + ceil(solo_tail / solo_cap)
        shared_ns = 0
        same_rank_weight = 0.0
        same_rank_delay = 0
        if shared_per_wave:
            shared_tokens = min(older_tokens, waves * shared_per_wave)
            shared_ns = self._prefill_queue_ns(instance, shared_tokens, shared_per_wave, shared_step)
            same_rank_weight = work.ttft_weight * shared_tokens / (waves * shared_per_wave)
            if self._prefill_work_conserving:
                same_rank_delay = self._prefill_wave_increment(
                    instance, shared_per_wave, shared_step, prefix + shared_step,
                )
                # Older work cannot be delayed by the candidate's solo tail.
                overlap_tail = min(ceil(shared_tail / cap), (older_tokens - 1) // shared_per_wave)
                if overlap_tail:
                    typical = prefix + shared_step + ceil(shared_tail / 2)
                    tail_tokens = min(cap, shared_tail)
                    same_rank_delay += overlap_tail * self._prefill_wave_increment(
                        instance, shared_per_wave, tail_tokens, max(typical, tail_tokens),
                    )

        # Attention is paced by the slowest populated rank. Expert compute and
        # dispatch/combine also see the aggregate tokens across those ranks.
        peer_loads = tuple(
            min(ceil(peer.tokens / waves),
                wave_cap if self._prefill_work_conserving else min(wave_cap, peer.requests * cap))
            for peer in peers if peer.tokens and peer.requests
        )
        if peer_loads:
            local = shared_step + shared_per_wave
            peer = max(peer_loads)
            total = local + sum(peer_loads)
            peer_tail = (self._layer_tail(instance, total, max(local, peer))
                         - self._layer_tail(instance, local, local))
            typical_context = prefix + (remaining + shared_step) // 2
            local_attention = self._attention("prefill", ((shared_step, typical_context),))
            peer_attention = self._attention("prefill", self._queue_contexts(instance, peer))
            shared_ns += waves * (peer_tail + self.model.num_layers * max(0, peer_attention - local_attention))

        done = start + own_ns + shared_ns
        peer_weight = 0.5 * (group_weight - work.ttft_weight)
        if self._prefill_work_conserving:
            peer_delay = 0
            if peer_loads:
                # Price a marginal delay on a typical overlapping peer wave,
                # whose lifetime is bounded by its own queued work.
                peer_tokens = tuple(min(peer.tokens, wave_cap) for peer in peers if peer.tokens and peer.requests)
                peak = max(peer_tokens)
                overlap = min(waves, max(ceil(peer.tokens / wave_cap) for peer in peers if peer.tokens and peer.requests))
                extra = self._layer_tail(instance, local + sum(peer_tokens), max(local, peak))
                extra -= self._layer_tail(instance, sum(peer_tokens), peak)
                extra += self.model.num_layers * max(
                    0, local_attention - self._attention("prefill", self._queue_contexts(instance, peak)),
                )
                peer_delay = overlap * max(0, extra)
            ext = same_rank_delay * work.ttft_weight + peer_delay * peer_weight
        else:
            ext = own_ns * (same_rank_weight + peer_weight)
        return start, done, done - req.arrival_ns, ext

    def _prefill_wave_increment(self, instance, older_tokens, new_tokens, new_context):
        older = self._queue_contexts(instance, older_tokens)
        attention = self._attention("prefill", (*older, (new_tokens, new_context)))
        attention -= self._attention("prefill", older)
        total = older_tokens + new_tokens
        tail = self._layer_tail(instance, total, total) - self._layer_tail(instance, older_tokens, older_tokens)
        embedding = self.profile.aux_op_ns("embedding", total) - self.profile.aux_op_ns("embedding", older_tokens)
        return max(0, self.model.num_layers * attention + tail + embedding)

    def _prefill_queue_ns(self, instance, tokens, wave_tokens, own_tokens=0):
        full, tail = divmod(tokens, wave_tokens)
        return (full * self._prefill_queue_wave_ns(instance, wave_tokens, own_tokens)
                + self._prefill_queue_wave_ns(instance, tail, own_tokens))

    @lru_cache(maxsize=4096)
    def _prefill_queue_wave_ns(self, instance, tokens, own_tokens):
        if not tokens:
            return 0
        contexts = self._queue_contexts(instance, tokens)
        combined = tokens + own_tokens
        tail_ns = self._layer_tail(instance, combined, combined)
        embedding_ns = self.profile.aux_op_ns("embedding", combined)
        if own_tokens:
            tail_ns -= self._layer_tail(instance, own_tokens, own_tokens)
            embedding_ns -= self.profile.aux_op_ns("embedding", own_tokens)
        return self.model.num_layers * self._attention("prefill", contexts) + tail_ns + embedding_ns

    def _queue_contexts(self, instance, tokens):
        # Queue counters have no individual prefix lengths. Approximate the
        # corresponding rank's attention with a batch of capped fresh chunks.
        chunk = self._prefill_caps[instance]
        full, tail = divmod(tokens, chunk)
        return ((chunk, chunk),) * full + (((tail, tail),) if tail else ())

    @lru_cache(maxsize=8192)
    def _decode_2d_cost(self, batch_size: int, context: int) -> int | None:
        return self.profile.decode_grid_ns(batch_size, context)

    @lru_cache(maxsize=8192)
    def decode_rank_cost(self, contexts: tuple[int, ...]) -> int:
        if not contexts:
            return 0
        return self._attention("decode", tuple((1, context) for context in contexts))

    def predict_decode_step_ns(self, decode_states, add_rank=None, add_tokens: int = 0) -> int:
        groups = {}
        for rank, state in decode_states.items():
            contexts = state.contexts
            if rank == add_rank:
                contexts = (*contexts, add_tokens)
            if contexts:
                groups.setdefault(rank.instance, []).append(contexts)
        return max((self._decode_group_ns(group, tuple(contexts)) for group, contexts in groups.items()), default=0)

    def decode_base_snapshot(self, decode_states):
        by_group = {}
        for rank, state in decode_states.items():
            by_group.setdefault(rank.instance, {})[rank] = state.contexts
        if len(by_group) != 1:
            return None
        group, contexts = next(iter(by_group.items()))
        attention = {rank: self.decode_rank_cost(items) for rank, items in contexts.items()}
        ordered = sorted(attention, key=attention.get, reverse=True)
        biggest = ordered[0]
        top_attention = attention[biggest]
        other_attention = attention[ordered[1]] if len(ordered) > 1 else 0
        sizes = {rank: len(items) for rank, items in contexts.items()}
        loads = {rank: sum(items) if self._decode_mean else max(items, default=0) for rank, items in contexts.items()}
        return group, contexts, biggest, top_attention, other_attention, sizes, loads, sum(sizes.values()), max(sizes.values())

    def predict_decode_step_for_rank(self, decode_states, rank, tokens: int, *, base_snapshot=None) -> int:
        if self.measured:
            self.profile.validate_decode_context(tokens)
        snap = base_snapshot if base_snapshot is not None else self.decode_base_snapshot(decode_states)
        if snap is None:
            return self.predict_decode_step_ns(decode_states, rank, tokens)
        group, contexts, biggest, top_attention, other_attention, sizes, loads, total_now, top_size = snap
        total = total_now + 1
        peer_attention = other_attention if rank == biggest else top_attention
        new_size = sizes[rank] + 1
        use_2d = self.measured and self.profile.batched_decode_2d is not None
        if use_2d and new_size > 1:
            load = loads[rank] + tokens if self._decode_mean else max(loads[rank], tokens)
            context = self.profile.decode_grid_context(load, new_size)
            cost = self._decode_2d_cost(new_size, context)
            if cost is not None:
                return self._decode_total_ns(group, total, max(top_size, new_size), max(peer_attention, cost))
        step = max(peer_attention, self.decode_rank_cost((*contexts[rank], tokens)))
        return self._decode_total_ns(group, total, max(top_size, new_size), step)

    def decode_options(self, decode_states, tokens: int, *, base_snapshot=None) -> dict:
        if self.measured:
            self.profile.validate_decode_context(tokens)
        snap = base_snapshot if base_snapshot is not None else self.decode_base_snapshot(decode_states)
        if snap is None:
            return {rank: self.predict_decode_step_ns(decode_states, rank, tokens) for rank in decode_states}
        group, contexts, biggest, top_attention, other_attention, sizes, loads, total_now, top_size = snap
        total = total_now + 1
        use_2d = self.measured and self.profile.batched_decode_2d is not None
        options = {}
        estimates = {}
        for rank, items in contexts.items():
            peer_attention = other_attention if rank == biggest else top_attention
            new_size = sizes[rank] + 1
            if use_2d and new_size > 1:
                load = loads[rank] + tokens if self._decode_mean else max(loads[rank], tokens)
                context = self.profile.decode_grid_context(load, new_size)
                cost = self._decode_2d_cost(new_size, context)
                if cost is not None:
                    key = (new_size, context, peer_attention)
                    if key not in estimates:
                        step = max(peer_attention, cost)
                        estimates[key] = self._decode_total_ns(group, total, max(top_size, new_size), step)
                    options[rank] = estimates[key]
                    continue
            key = (items, peer_attention)
            if key not in estimates:
                step = max(peer_attention, self.decode_rank_cost((*items, tokens)))
                estimates[key] = self._decode_total_ns(group, total, max(top_size, new_size), step)
            options[rank] = estimates[key]
        return options

    @lru_cache(maxsize=8192)
    def _decode_group_ns(self, group: str, contexts: tuple[tuple[int, ...], ...]) -> int:
        rank_tokens = max(map(len, contexts))
        total = sum(map(len, contexts))
        return self._decode_total_ns(group, total, rank_tokens, max(map(self.decode_rank_cost, contexts)))

    @lru_cache(maxsize=8192)
    def _decode_total_ns(self, group, total, rank_tokens, attention):
        return (
            self.model.num_layers * attention
            + self._layer_tail(group, total, rank_tokens)
            + self.profile.aux_op_ns("embedding", rank_tokens)
            + self.profile.aux_op_ns("lm_head", rank_tokens)
        )

    def predict_handoff_ns(
        self, state, p_start, p_done, route, kv_bytes, dec_step_ns, now_ns, *, signals=None, cached_bytes=0,
    ):
        decode_ns = ceil(1.5 * dec_step_ns)
        if kv_bytes == 0:
            return p_done, decode_ns, 0.0
        kv_done = p_done
        net_cost = 0.0
        shard_bytes = kv_bytes / len(route)
        cached_shard = cached_bytes / len(route)
        computed_shard = shard_bytes - cached_shard
        for src, dst, path_rate in route:
            if signals is None:
                src_rate, src_backlog = state.effective_res_bw(src), state.effective_backlog(src)
                dst_rate, dst_backlog = state.effective_res_bw(dst), state.effective_backlog(dst)
                pressure = state.pressure(dst)
            else:
                src_rate, src_backlog, _ = signals[src]
                dst_rate, dst_backlog, pressure = signals[dst]
            rate = min(path_rate, src_rate, dst_rate)
            drain = max(src_backlog, dst_backlog) / rate
            duration = shard_bytes / rate
            cached_dur = cached_shard / rate
            computed_dur = computed_shard / rate
            kv_done = max(kv_done, ceil(p_done + computed_dur / self.model.num_layers),
                          ceil(max(now_ns + drain + cached_dur, p_start) + computed_dur))
            tau = dst_backlog / dst_rate
            net_cost = max(net_cost, pressure * duration * (2 * tau + duration))
        return kv_done, kv_done - p_done + decode_ns, net_cost
