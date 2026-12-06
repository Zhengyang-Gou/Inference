"""Prefill-first routing policies for the simulator's rank-level endpoints."""

from collections import Counter
from fractions import Fraction
from math import isfinite
from random import Random

from ..config import DYNAMO_BINDING_MODES
from .macro_binder import ImmediateBinder, _fits_prompt, _prompt_option


_LLM_D_MAX_PREFIX_TOKENS = 131_072
_LLM_D_TOKEN_LOAD_LIMIT = 4_194_304
_LLM_D_FALLBACK_PEAK_PREFILL_TOKENS_PER_SECOND = 33_821.0
_LLM_D_CALIBRATION_LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)
_LLM_D_MAX_STICKY_PENALTY_SECONDS = 18
_LLM_D_AFFINITY_THRESHOLD = 0.8
_LLM_D_MAX_TIE_POOLS = 1024

_SGLANG_AFFINITY_LOAD_FACTOR = 2.0
_SGLANG_AFFINITY_LOAD_GAP = 1024


def _endpoint_name(rank):
    return rank.instance, rank.rank


def estimate_peak_prefill_tokens_per_second(predictor) -> float:
    """Derive single-rank peak Prefill throughput from the active compute profile."""
    lengths = list(_LLM_D_CALIBRATION_LENGTHS)
    solo_cap = getattr(predictor, "_solo_prefill_cap", None)
    instance = getattr(predictor, "prefill_instance", None)
    cap = solo_cap(instance) if callable(solo_cap) and instance is not None else None
    if cap and cap not in lengths:
        lengths.append(cap)
    peak = 0.0
    for tokens in lengths:
        ns = predictor.prefill_base_ns(tokens)
        if ns > 0:
            peak = max(peak, tokens * 1e9 / ns)
    if not isfinite(peak) or peak <= 0:
        raise ValueError("unable to calibrate positive peak Prefill throughput from compute profile")
    return peak


class PaperBaselineBinder(ImmediateBinder):
    def __init__(self, mode, state, *, prefill_page_tokens, decode_page_tokens, seed, predictor=None):
        config = state.config
        for name in ("dynamo_overlap_credit", "dynamo_overlap_decay"):
            value = getattr(config, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        peak_tps = config.llm_d_peak_prefill_tokens_per_second
        if peak_tps is not None and (not isfinite(peak_tps) or peak_tps <= 0):
            raise ValueError("llm_d_peak_prefill_tokens_per_second must be finite and positive")
        for name, value in (("prefill_page_tokens", prefill_page_tokens),
                            ("decode_page_tokens", decode_page_tokens)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        match_ratio = config.sglang_cache_affinity_min_match_ratio
        if match_ratio is not None and not 0 <= match_ratio <= 1:
            raise ValueError("sglang_cache_affinity_min_match_ratio must be in [0, 1]")
        min_matched = config.sglang_cache_affinity_min_matched_tokens
        if type(min_matched) is not int or min_matched <= 0:
            raise ValueError("sglang_cache_affinity_min_matched_tokens must be a positive integer")
        self.mode = mode
        self.predict_network_congestion = mode != "min_ttft"
        self.prefill_page_tokens = prefill_page_tokens
        self.decode_page_tokens = decode_page_tokens
        self._llm_d_indexed_tokens = _LLM_D_MAX_PREFIX_TOKENS // prefill_page_tokens * prefill_page_tokens
        if peak_tps is not None:
            self.llm_d_peak_prefill_tps = float(peak_tps)
        elif predictor is not None:
            self.llm_d_peak_prefill_tps = estimate_peak_prefill_tokens_per_second(predictor)
        else:
            self.llm_d_peak_prefill_tps = _LLM_D_FALLBACK_PEAK_PREFILL_TOKENS_PER_SECOND
        self.dynamo_overlap_credit = config.dynamo_overlap_credit
        self.dynamo_overlap_decay = config.dynamo_overlap_decay
        self.sglang_min_matched = min_matched
        self.sglang_min_match_ratio = match_ratio
        self._rng = Random(seed)
        self._pool_picks = Counter()
        self._prefill_load = Counter()
        self._decode_active_blocks = Counter()
        self._decode_running = Counter()

    def clear_load(self):
        self._prefill_load.clear()
        self._decode_active_blocks.clear()
        self._decode_running.clear()

    def track_load(self, p, d, req, *, prefill_active=True, p_hit_tokens=0, decode_running=False):
        if self.mode == "llm_d_default":
            if prefill_active:
                # Static in-flight load matches the token-load-scorer prefix window.
                missed = req.prompt_tokens - min(p_hit_tokens, self._llm_d_indexed_tokens)
                self._prefill_load[p] += max(0, missed)
        elif self.mode in DYNAMO_BINDING_MODES:
            if prefill_active:
                # Static in-flight load includes running chunks until the first token.
                self._prefill_load[p] += max(0, req.prompt_tokens - p_hit_tokens)
            # Disaggregated Decode sets assume_kv_reuse=false: every active request
            # tracks its own complete prompt blocks without cross-request deduplication.
            self._decode_active_blocks[d] += req.prompt_tokens // self.decode_page_tokens
        elif self.mode == "sglang_cache_aware" and decode_running:
            self._decode_running[d] += 1

    def _dynamo_decode_cost(self, req, d):
        request_blocks = (req.prompt_tokens + self.decode_page_tokens - 1) // self.decode_page_tokens
        return self._decode_active_blocks[d] + request_blocks

    def _dynamo_cost(self, prompt, hit, active, min_active):
        credit = self.dynamo_overlap_credit
        decay = self.dynamo_overlap_decay
        page = self.prefill_page_tokens
        if credit == 1.0 and decay == 0.0:
            return (active + (prompt - hit)) / page
        if decay:
            request_blocks = max(1, (prompt + page - 1) // page)
            excess_blocks = (active - min_active) / page
            credit /= 1.0 + decay * (excess_blocks / request_blocks)
        return max(0.0, active + prompt - credit * hit) / page

    def _dynamo_pick(self, candidates, cost):
        scores = [(cost(rank), rank) for rank in candidates]
        best = min(score for score, _ in scores)
        return self._rng.choice([rank for score, rank in scores if score == best])

    def _llm_d_pick(self, candidates, score):
        ordered = sorted(candidates, key=_endpoint_name)
        pool = tuple(map(_endpoint_name, ordered))
        if len(self._pool_picks) >= _LLM_D_MAX_TIE_POOLS:
            self._pool_picks.clear()
        offset = self._pool_picks[pool]
        self._pool_picks[pool] += 1
        scored = [(score(rank), rank) for rank in ordered]
        best = max(value for value, _ in scored)
        tied = [rank for value, rank in scored if value == best]
        return tied[offset % len(tied)]

    def _power_of_two(self, candidates, cost):
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        return min(self._rng.sample(candidates, 2), key=cost)

    @staticmethod
    def _routing_hit(req, state, p, hit):
        # Execution can recompute the last token of a fully cached prompt.
        # Routing scorers and in-flight load accounting see the cached prefix before that adjustment.
        if hit == req.prompt_tokens - 1 and req.prefix_hashes:
            return max(hit, state.prefill_cache_hit_tokens(p, req.prefix_hashes, req.prompt_tokens))
        return hit

    @classmethod
    def _routing_hits(cls, req, state, p_hits):
        return {p: cls._routing_hit(req, state, p, hit) for p, hit in p_hits.items()}

    @staticmethod
    def _llm_d_token_score(total_missed):
        return 1.0 - min(total_missed, _LLM_D_TOKEN_LOAD_LIMIT) / _LLM_D_TOKEN_LOAD_LIMIT

    def _llm_d_prefill_pool(self, prompt_tokens, hits):
        candidates = tuple(hits)
        page = self.prefill_page_tokens
        # The producer includes a partial final block in the query count,
        # while the simulator can only match complete cached blocks.
        total_blocks = min((prompt_tokens + page - 1) // page, _LLM_D_MAX_PREFIX_TOKENS // page)
        if len(candidates) <= 1 or not total_blocks:
            return candidates
        sticky = tuple(p for p in candidates
                       if min(hits[p] // page, total_blocks) / total_blocks >= _LLM_D_AFFINITY_THRESHOLD)
        if not sticky or len(sticky) == len(candidates):
            return candidates
        sticky_set = set(sticky)
        best_sticky = min(self._prefill_load[p] for p in sticky)
        best_other = min(self._prefill_load[p] for p in candidates if p not in sticky_set)
        # The guide uses the backlog-only TTFT estimate. Equality stays sticky.
        if best_sticky - best_other > self.llm_d_peak_prefill_tps * _LLM_D_MAX_STICKY_PENALTY_SECONDS:
            return candidates
        return sticky

    @staticmethod
    def _sglang_prefill_pressure(rank):
        return rank.tokens + rank.running_tokens, rank.requests - rank.running_requests, rank.running_requests

    def _sglang_prefill(self, req, state, p_hits):
        hits = self._routing_hits(req, state, p_hits)
        pressure = {p: self._sglang_prefill_pressure(state.prefill_ranks[p]) for p in p_hits}
        missed = {p: req.prompt_tokens - hit for p, hit in hits.items()}
        min_ratio = self.sglang_min_match_ratio or 0.0
        owners = (
            p for p, hit in hits.items()
            if hit >= self.sglang_min_matched and hit / req.prompt_tokens >= min_ratio
        )
        owner = min(owners, key=lambda p: (missed[p], pressure[p], _endpoint_name(p)), default=None)
        alternative = self._power_of_two([p for p in p_hits if p != owner], pressure.__getitem__)
        if owner is None:
            return alternative
        if alternative is None:
            return owner
        owner_load = pressure[owner][0] + missed[owner]
        alternative_load = pressure[alternative][0] + missed[alternative]
        if (owner_load - alternative_load > _SGLANG_AFFINITY_LOAD_GAP
                and owner_load > alternative_load * _SGLANG_AFFINITY_LOAD_FACTOR):
            return alternative
        return owner

    def _pick_prefill(self, req, state, p_hits, now_ns, predictor):
        if self.mode == "llm_d_default":
            hits = self._routing_hits(req, state, p_hits)
            pool = self._llm_d_prefill_pool(req.prompt_tokens, hits)

            def score(p):
                missed = req.prompt_tokens - min(hits[p], self._llm_d_indexed_tokens)
                return self._llm_d_token_score(self._prefill_load[p] + missed)

            return self._llm_d_pick(pool, score)

        if self.mode in DYNAMO_BINDING_MODES:
            hits = self._routing_hits(req, state, p_hits)
            loads = self._prefill_load
            min_active = min(loads[p] for p in p_hits)
            return self._dynamo_pick(
                p_hits, lambda p: self._dynamo_cost(req.prompt_tokens, hits[p], loads[p], min_active),
            )

        if self.mode == "min_ttft":
            def cost(p):
                _, p_done, ttft, _ = predictor.predict_prefill(state, p, req, now_ns, p_hit_tokens=p_hits[p])
                rank = state.prefill_ranks[p]
                return ttft, p_done, rank.tokens + rank.running_tokens, p.instance, p.rank

            return min(p_hits, key=cost)

        if self.mode == "sglang_cache_aware":
            return self._sglang_prefill(req, state, p_hits)

        raise ValueError(f"unsupported paper baseline mode: {self.mode}")

    def _sglang_decode_cost(self, rank, running):
        # A binding waits until its first Decode wave. DECODING stays active
        # between subsequent waves. With both counts equal, compare KV usage.
        return (rank.active_requests - running, running,
                Fraction(rank.physical_bytes, rank.capacity_bytes), rank.physical_bytes)

    def _pick_decode(self, req, state, candidates):
        ranks = state.decode_ranks
        if self.mode == "llm_d_default":
            active = {d: ranks[d].active_requests for d in candidates}
            lo, hi = min(active.values()), max(active.values())
            # Reverse min-max has the same ordering and ties as the upstream
            # max-normalized active-request scorer, the only Decode scorer.
            return self._llm_d_pick(active, lambda d: (hi - active[d]) / (hi - lo) if hi != lo else 1.0)
        if self.mode in DYNAMO_BINDING_MODES:
            return self._dynamo_pick(candidates, lambda d: self._dynamo_decode_cost(req, d))
        if self.mode == "min_ttft":
            return min(candidates, key=lambda d: (ranks[d].physical_bytes, len(ranks[d].contexts), d.instance, d.rank))
        if self.mode == "sglang_cache_aware":
            return self._power_of_two(candidates, lambda d: self._sglang_decode_cost(ranks[d], self._decode_running[d]))
        raise ValueError(f"unsupported paper baseline mode: {self.mode}")

    def _select_pair(self, req, state, *, now_ns=None, predictor=None):
        available = []
        for d in state.decode:
            _, size = _prompt_option(state, d, req, prefill=False)
            if _fits_prompt(state.decode_ranks[d], size):
                available.append(d)
        p_hits = {}
        available_set = set(available)
        for p, rank in state.prefill_ranks.items():
            if available_set.isdisjoint(state.reachable_decoders[p]):
                continue
            hit, size = _prompt_option(state, p, req, prefill=True)
            if _fits_prompt(rank, size):
                p_hits[p] = hit
        if not p_hits:
            return None

        p = self._pick_prefill(req, state, p_hits, now_ns, predictor)
        candidates = [d for d in available if d in state.reachable_decoders[p]]
        d = self._pick_decode(req, state, candidates)
        # A later request at the same decision time sees this admission.
        routing_hit = self._routing_hit(req, state, p, p_hits[p])
        self.track_load(p, d, req, p_hit_tokens=routing_hit)
        return p, d
