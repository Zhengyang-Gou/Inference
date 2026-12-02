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
        self._equivalent_prefill = {}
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
            cap = ep_batching.prefill_tokens_per_rank if ep_batching else None
            if cap and self.measured and self.moe is not None and ep > 1:
                table = profile.expert_table(self.moe.experts // ep, ep_size=ep)
                cap = max(1, _max_tokens_for_expert_budget(table[-1][0], self.moe, ep, cap))
            self._prefill_caps[instance.id] = cap
        equivalents = {}
        for instance in instances:
            if instance.role == "prefill":
                key = (instance.parallel, self._prefill_caps[instance.id], self._ep_network.get(instance.id))
                self._equivalent_prefill[instance.id] = equivalents.setdefault(key, instance.id)

    @lru_cache(maxsize=8192)
    def _attention(self, phase: str, contexts: tuple[tuple[int, int], ...]) -> int:
        if self.measured:
            if phase == "decode":
                top = self.profile.attention_decode[-1][0]
                contexts = tuple((tokens, min(context, top)) for tokens, context in contexts)
            return self.profile.attention_batch_ns(phase, contexts)
        return sum(self.profile.segment_ns("attention", tokens, phase=phase, context_tokens=context)
                   for tokens, context in contexts)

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

    @lru_cache(maxsize=8192)
    def _prefill_ns(self, instance: str, remaining: int, prefix: int) -> int:
        if remaining <= 0:
            return 0
        cap = self._prefill_caps[instance] or remaining
        ns = self.profile.aux_op_ns("lm_head", 1)
        while remaining:
            tokens = min(cap, remaining)
            prefix += tokens
            ns += self.model.num_layers * self._attention("prefill", ((tokens, prefix),))
            ns += self._layer_tail(instance, tokens, tokens) + self.profile.aux_op_ns("embedding", tokens)
            remaining -= tokens
        return ns

    def predict_prefill(
        self, state, p, req, now_ns: int, *, p_hit_tokens: int = 0,
    ) -> tuple[int, int, int, float]:
        work = state.prefill_ranks[p]
        ranks = state.prefill[p.instance]
        group_tokens, group_weight, running_until = state.prefill_group_work[p.instance]
        # Pending work on other ranks can run in parallel, while EP ties a
        # wave to the busiest participating rank.
        queued_tokens = max(work.tokens, ceil(group_tokens / len(ranks)))
        own_ns = self.prefill_remaining_ns(p.instance, req.prompt_tokens - p_hit_tokens, p_hit_tokens)
        queued_ns = self.prefill_remaining_ns(p.instance, queued_tokens, 0) if queued_tokens else 0
        start = max(now_ns, running_until) + queued_ns
        done = start + own_ns
        # Intra-instance EP8 couples all 8 ranks per step; weight peer short-request impact more strongly.
        ext = own_ns * (work.ttft_weight + 0.5 * (group_weight - work.ttft_weight))
        return start, done, done - req.arrival_ns, ext

    @lru_cache(maxsize=8192)
    def _decode_2d_cost(self, batch_size: int, context: int) -> int | None:
        cost = self.profile.decode_grid_ns(batch_size, context)
        if cost is None and not self._decode_mean:
            # Preserve the padded fallback in the legacy predictor.
            return self._attention("decode", ((1, context),) * batch_size)
        return cost

    def _decode_grid_context(self, context_load: int, batch_size: int) -> int:
        if self._decode_mean:
            return self.profile.decode_grid_context(context_load, batch_size)
        return min(context_load, self.profile.attention_decode[-1][0])

    def decode_rank_cost(self, contexts: tuple[int, ...]) -> int:
        if not contexts:
            return 0
        if self.measured and self.profile.batched_decode_2d is not None and len(contexts) > 1:
            load = sum(contexts) if self._decode_mean else max(contexts)
            cost = self._decode_2d_cost(len(contexts), self._decode_grid_context(load, len(contexts)))
            if cost is not None:
                return cost
        return self._decode_rank_cost_exact(contexts)

    @lru_cache(maxsize=8192)
    def _decode_rank_cost_exact(self, contexts: tuple[int, ...]) -> int:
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

    def decode_options(self, decode_states, tokens: int, *, base_snapshot=None) -> dict:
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
                context = self._decode_grid_context(load, new_size)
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
                step = max(peer_attention, self._decode_rank_cost_exact((*items, tokens)))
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
