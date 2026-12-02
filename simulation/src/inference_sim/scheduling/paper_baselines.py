"""Prefill-first routing policies for the simulator's rank-level endpoints."""

from collections import Counter
from itertools import count
from math import isfinite
from random import Random

from ..config import DYNAMO_BINDING_MODES
from .macro_binder import ImmediateBinder, _fits_prompt

_SGLANG_CACHE_THRESHOLD = 0.5
_SGLANG_ABS_THRESHOLD = 32
_SGLANG_REL_THRESHOLD = 1.5


def _kv_free_score(rank):
    return 1.0 - rank.physical_bytes / rank.capacity_bytes


class PaperBaselineBinder(ImmediateBinder):
    def __init__(self, mode, state, *, page_tokens, seed, leaf_by_gpu,
                 dynamo_overlap_credit=1.0, dynamo_overlap_decay=0.0):
        for name, value in (("dynamo_overlap_credit", dynamo_overlap_credit),
                            ("dynamo_overlap_decay", dynamo_overlap_decay)):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.mode = mode
        self.topology_aware = mode == "llm_d_topology_aware"
        self.predict_network_congestion = mode != "min_ttft"
        self.page_tokens = page_tokens
        self.dynamo_overlap_credit = dynamo_overlap_credit
        self.dynamo_overlap_decay = dynamo_overlap_decay
        self._rng = Random(seed)
        self._prefill_picks = count()
        self._decode_picks = count()
        self._prefill_load = Counter()
        self._decode_blocks = Counter()
        self._topology = {}
        if self.topology_aware:
            placements = (*state.decode, *(p for ranks in state.prefill.values() for p in ranks))
            for rank in placements:
                gpu = rank.gpus[0]
                host = state.layout.rank_of_gpu(gpu).node
                self._topology[rank] = host, leaf_by_gpu.get(gpu)

    def clear_load(self):
        self._prefill_load.clear()
        self._decode_blocks.clear()

    def track_load(
        self, p, d, prompt_tokens, *, prefill_active=True, prefill_running=False,
        p_hit_tokens=0,
    ):
        if self.topology_aware or self.mode == "llm_d_default":
            if prefill_active and not prefill_running:
                self._prefill_load[p] += 1
        elif self.mode in DYNAMO_BINDING_MODES:
            if prefill_active:
                # Track the whole uncached prefix workload through all Prefill chunks.
                self._prefill_load[p] += prompt_tokens - p_hit_tokens
            # Track full active Decode prompt blocks through request completion.
            self._decode_blocks[d] += prompt_tokens // self.page_tokens

    def _affinity(self, prefill, decode):
        host, leaf = self._topology[prefill]
        peer_host, peer_leaf = self._topology[decode]
        if host and host == peer_host:
            return 1.0
        if leaf and leaf == peer_leaf:
            return 0.20
        return 0.0

    def _dynamo_cost(self, prompt, hit, active, min_active):
        credit = self.dynamo_overlap_credit
        decay = self.dynamo_overlap_decay
        if credit == 1.0 and decay == 0.0:
            return (active + (prompt - hit)) / self.page_tokens
        if decay:
            excess_blocks = (active - min_active) / self.page_tokens
            credit /= 1.0 + decay * excess_blocks
        return max(0.0, active + prompt - credit * hit) / self.page_tokens

    def _pick(self, candidates, cost, picks):
        scores = [(cost(rank), rank) for rank in candidates]
        best = min(score for score, _ in scores)
        tied = [rank for score, rank in scores if score == best]
        if self.mode in DYNAMO_BINDING_MODES:
            return self._rng.choice(tied)
        return tied[next(picks) % len(tied)]

    def _pick_prefill(self, req, state, p_hits, now_ns, predictor):
        if self.topology_aware or self.mode == "llm_d_default":
            if self.topology_aware and not any(p_hits.values()):
                return self._pick(p_hits, self._prefill_load.__getitem__, self._prefill_picks)
            waits = [self._prefill_load[p] for p in p_hits]
            queue_min, queue_max = min(waits), max(waits)

            def cost(p):
                waiting = self._prefill_load[p]
                queue = 1.0 - (waiting - queue_min) / (queue_max - queue_min) if queue_max != queue_min else 1.0
                if self.topology_aware:
                    return -(2.0 * p_hits[p] / req.prompt_tokens + 1.0 * queue)
                return -(3.0 * (p_hits[p] / req.prompt_tokens) + 2.0 * queue
                         + 2.0 * _kv_free_score(state.prefill_ranks[p]))

            return self._pick(p_hits, cost, self._prefill_picks)

        if self.mode in DYNAMO_BINDING_MODES:
            active = self._prefill_load
            if self.mode == "dynamo_ep_aware":
                group_loads = {
                    name: sum(active[p] for p in ranks) / len(ranks) for name, ranks in state.prefill.items()
                }
                active = {p: max(active[p], group_loads[p.instance]) for p in p_hits}
            min_active = min(active[p] for p in p_hits)

            def cost(p):
                value = self._dynamo_cost(req.prompt_tokens, p_hits[p], active[p], min_active)
                return (value, self._prefill_load[p]) if self.mode == "dynamo_ep_aware" else value

            return self._pick(p_hits, cost, self._prefill_picks)

        if self.mode == "min_ttft":
            def cost(p):
                _, p_done, ttft, _ = predictor.predict_prefill(state, p, req, now_ns, p_hit_tokens=p_hits[p])
                rank = state.prefill_ranks[p]
                return ttft, p_done, rank.tokens + rank.running_tokens, p.instance, p.rank

            return min(p_hits, key=cost)

        if self.mode == "sglang_cache_aware":
            loads = {p: state.prefill_ranks[p].requests for p in p_hits}
            lo, hi = min(loads.values()), max(loads.values())
            imbalanced = hi - lo > _SGLANG_ABS_THRESHOLD and (lo == 0 or hi > lo * _SGLANG_REL_THRESHOLD)
            if not imbalanced and max(p_hits.values()) / req.prompt_tokens > _SGLANG_CACHE_THRESHOLD:
                return self._pick(p_hits, lambda p: (-p_hits[p], loads[p]), self._prefill_picks)
            return self._pick(p_hits, loads.__getitem__, self._prefill_picks)

        # prefix_only uses live projected token work for equal prefix hits.
        loads = {p: rank.tokens + rank.running_tokens for p, rank in state.prefill_ranks.items()}
        group_loads = {name: sum(loads[p] for p in ranks) for name, ranks in state.prefill.items()}
        return self._pick(p_hits, lambda p: (-p_hits[p], group_loads[p.instance], loads[p]), self._prefill_picks)

    def _decode_cost(self, req, p, d, state, hit):
        rank = state.decode_ranks[d]
        if self.topology_aware:
            return -(1.0 * _kv_free_score(rank) + 1.0 * self._affinity(p, d))
        if self.mode == "llm_d_default":
            return -_kv_free_score(rank)
        if self.mode in DYNAMO_BINDING_MODES:
            return self._decode_blocks[d] + (req.prompt_tokens - hit) // self.page_tokens
        if self.mode == "min_ttft":
            return rank.physical_bytes, len(rank.contexts), d.instance, d.rank
        if self.mode == "sglang_cache_aware":
            return len(rank.contexts), rank.physical_bytes
        return -hit, rank.physical_bytes

    def _select_pair(self, req, state, *, now_ns=None, predictor=None):
        shard_bytes = state.shard_token_bytes
        d_hits = {}
        for d in state.decode:
            hit = state.decode_hit_tokens(d, req.prefix_hashes, req.prompt_tokens) if req.prefix_hashes else 0
            if _fits_prompt(state.decode_ranks[d], (req.prompt_tokens - hit) * shard_bytes):
                d_hits[d] = hit
        available = set(d_hits)
        p_hits = {}
        for p, rank in state.prefill_ranks.items():
            if available.isdisjoint(state.reachable_decoders[p]):
                continue
            hit = state.prefill_hit_tokens(p, req.prefix_hashes, req.prompt_tokens) if req.prefix_hashes else 0
            if _fits_prompt(rank, (req.prompt_tokens - hit) * shard_bytes):
                p_hits[p] = hit
        if not p_hits:
            return None

        p = self._pick_prefill(req, state, p_hits, now_ns, predictor)
        d = self._pick(
            (d for d in d_hits if d in state.reachable_decoders[p]),
            lambda d: self._decode_cost(req, p, d, state, d_hits[d]),
            self._decode_picks,
        )
        # A later request at the same decision time sees this admission.
        self.track_load(p, d, req.prompt_tokens, p_hit_tokens=p_hits[p])
        return p, d
