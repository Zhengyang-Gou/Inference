"""Prefill-first routing policies for the simulator's rank-level endpoints."""

from collections import Counter
from itertools import count
from random import Random

from .macro_binder import ImmediateBinder, _fits_prompt

_LLM_D_PREFIX_WEIGHT = 2.0
_LLM_D_QUEUE_WEIGHT = 1.0
_LLM_D_LOAD_WEIGHT = 1.0
_LLM_D_TOPOLOGY_WEIGHT = 1.0
_DYNAMO_PREFILL_LOAD_SCALE = 1.0


class PaperBaselineBinder(ImmediateBinder):
    def __init__(self, mode, state, *, page_tokens, seed, leaf_by_gpu):
        self.topology_aware = mode == "llm_d_topology_aware"
        self.page_tokens = page_tokens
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
        p_hit_tokens=0, d_hit_tokens=0,
    ):
        if self.topology_aware:
            if prefill_active and not prefill_running:
                self._prefill_load[p] += 1
            return

        if prefill_active:
            # Dynamo's default static prefill model retains the whole prompt
            # until the first output token, including across prefill chunks.
            self._prefill_load[p] += prompt_tokens - p_hit_tokens
        # v1.4.0 tracks complete prompt blocks. Output block tracking is off.
        self._decode_blocks[d] += (prompt_tokens - d_hit_tokens) // self.page_tokens

    def _affinity(self, prefill, decode):
        host, leaf = self._topology[prefill]
        peer_host, peer_leaf = self._topology[decode]
        if host and host == peer_host:
            return 1.0
        if leaf and leaf == peer_leaf:
            return 0.20
        return 0.0

    def _prefill_cost(self, req, p, hit, queue_min, queue_max):
        active = self._prefill_load[p]
        if self.topology_aware:
            if queue_min is None:
                return active
            queue_score = 1.0 - (active - queue_min) / (queue_max - queue_min) if queue_max != queue_min else 1.0
            return -(_LLM_D_PREFIX_WEIGHT * hit / req.prompt_tokens + _LLM_D_QUEUE_WEIGHT * queue_score)
        return _DYNAMO_PREFILL_LOAD_SCALE * (active + (req.prompt_tokens - hit)) / self.page_tokens

    def _decode_cost(self, req, p, d, state, hit):
        if self.topology_aware:
            rank = state.decode_ranks[d]
            load_score = 1.0 - rank.physical_bytes / rank.capacity_bytes
            return -(_LLM_D_LOAD_WEIGHT * load_score + _LLM_D_TOPOLOGY_WEIGHT * self._affinity(p, d))
        return self._decode_blocks[d] + (req.prompt_tokens - hit) // self.page_tokens

    def _pick(self, candidates, cost, picks):
        scores = [(cost(rank), rank) for rank in candidates]
        best = min(score for score, _ in scores)
        tied = [rank for score, rank in scores if score == best]
        if self.topology_aware:
            return tied[next(picks) % len(tied)]
        return self._rng.choice(tied)

    def _select_pair(self, req, state):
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

        queue_min, queue_max = None, None
        if self.topology_aware and any(p_hits.values()):
            waits = [self._prefill_load[p] for p in p_hits]
            queue_min, queue_max = min(waits), max(waits)
        p = self._pick(p_hits, lambda p: self._prefill_cost(req, p, p_hits[p], queue_min, queue_max),
                       self._prefill_picks)
        d = self._pick(
            (d for d in d_hits if d in state.reachable_decoders[p]),
            lambda d: self._decode_cost(req, p, d, state, d_hits[d]),
            self._decode_picks,
        )
        # A later request at the same decision time sees this admission.
        self.track_load(p, d, req.prompt_tokens, p_hit_tokens=p_hits[p], d_hit_tokens=d_hits[d])
        return p, d
