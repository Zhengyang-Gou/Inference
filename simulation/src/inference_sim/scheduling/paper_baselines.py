"""Prefill-first routing policies for the simulator's rank-level endpoints."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite
from random import Random

from ..config import DYNAMO_BINDING_MODES
from ..kv.prefix_cache import iter_prefix_chain_keys
from .macro_binder import ImmediateBinder, _fits_prompt, _prompt_option


_LLM_D_MAX_PREFIX_TOKENS = 131_072
_LLM_D_TOKEN_LOAD_LIMIT = 4_194_304
_LLM_D_PEAK_PREFILL_TOKENS_PER_SECOND = 33_821
_LLM_D_MAX_STICKY_PENALTY_SECONDS = 18
_LLM_D_AFFINITY_THRESHOLD = 0.8
_LLM_D_MAX_TIE_POOLS = 1024

_SGLANG_AFFINITY_LOAD_FACTOR = 2.0
_SGLANG_AFFINITY_LOAD_GAP = 1024


def _endpoint_name(rank):
    return rank.instance, rank.rank


class PaperBaselineBinder(ImmediateBinder):
    def __init__(self, mode, state, *, prefill_page_tokens, decode_page_tokens, seed):
        config = state.config
        for name in ("dynamo_overlap_credit", "dynamo_overlap_decay"):
            value = getattr(config, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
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
        self.dynamo_overlap_credit = config.dynamo_overlap_credit
        self.dynamo_overlap_decay = config.dynamo_overlap_decay
        self.sglang_min_matched = min_matched
        self.sglang_min_match_ratio = match_ratio
        self._rng = Random(seed)
        self._pool_picks = Counter()
        self._prefill_load = Counter()
        self._decode_block_refs = defaultdict(Counter)
        self._decode_private_blocks = Counter()
        self._decode_running = Counter()

    def clear_load(self):
        self._prefill_load.clear()
        self._decode_block_refs.clear()
        self._decode_private_blocks.clear()
        self._decode_running.clear()

    def track_load(self, p, d, req, *, prefill_active=True, p_hit_tokens=0, decode_running=False):
        if self.mode == "llm_d_default" or self.mode in DYNAMO_BINDING_MODES:
            if prefill_active:
                # Static in-flight load includes running chunks until the first token.
                self._prefill_load[p] += req.prompt_tokens - p_hit_tokens
        if self.mode in DYNAMO_BINDING_MODES:
            blocks = self._dynamo_prompt_blocks(req)
            self._decode_block_refs[d].update(blocks)
            self._decode_private_blocks[d] += req.prompt_tokens // self.decode_page_tokens - len(blocks)
        elif self.mode == "sglang_cache_aware" and decode_running:
            self._decode_running[d] += 1

    def _dynamo_prompt_blocks(self, req):
        hashes = tuple(iter_prefix_chain_keys(req.prefix_hashes, self.prefill_page_tokens, req.prompt_tokens))
        # A complete trace hash certifies all complete Decode pages ending inside
        # it. The page index distinguishes several pages covered by one hash.
        # Pages without a complete covering hash remain private.
        covered_pages = len(hashes) * self.prefill_page_tokens // self.decode_page_tokens
        return tuple(
            (page, hashes[(page * self.decode_page_tokens - 1) // self.prefill_page_tokens])
            for page in range(1, covered_pages + 1)
        )

    def _dynamo_decode_cost(self, req, d, blocks):
        refs = self._decode_block_refs.get(d, {})
        shared = sum(block in refs for block in blocks)
        request_blocks = (req.prompt_tokens + self.decode_page_tokens - 1) // self.decode_page_tokens
        return len(refs) + self._decode_private_blocks[d] + request_blocks - shared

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
    def _routing_hits(req, state, p_hits):
        # Execution can recompute the last token of a fully cached prompt.
        # Cache-affinity thresholds use the cached prefix before that adjustment.
        return {
            p: state.prefill_cache_hit_tokens(p, req.prefix_hashes, req.prompt_tokens)
            if hit == req.prompt_tokens - 1 and req.prefix_hashes else hit
            for p, hit in p_hits.items()
        }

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
        if best_sticky - best_other > (
            _LLM_D_PEAK_PREFILL_TOKENS_PER_SECOND * _LLM_D_MAX_STICKY_PENALTY_SECONDS
        ):
            return candidates
        return sticky

    def _sglang_prefill(self, req, state, p_hits):
        hits = self._routing_hits(req, state, p_hits)
        pending = {p: state.prefill_ranks[p].tokens + state.prefill_ranks[p].running_tokens for p in p_hits}
        missed = {p: req.prompt_tokens - hit for p, hit in hits.items()}
        min_ratio = self.sglang_min_match_ratio or 0.0
        owners = (
            p for p, hit in hits.items()
            if hit >= self.sglang_min_matched and hit / req.prompt_tokens >= min_ratio
        )
        owner = min(owners, key=lambda p: (missed[p], pending[p], _endpoint_name(p)), default=None)
        alternative = self._power_of_two([p for p in p_hits if p != owner], pending.__getitem__)
        if owner is None:
            return alternative
        if alternative is None:
            return owner
        owner_load = pending[owner] + missed[owner]
        alternative_load = pending[alternative] + missed[alternative]
        if (owner_load - alternative_load > _SGLANG_AFFINITY_LOAD_GAP
                and owner_load > alternative_load * _SGLANG_AFFINITY_LOAD_FACTOR):
            return alternative
        return owner

    def _pick_prefill(self, req, state, p_hits, now_ns, predictor):
        if self.mode == "llm_d_default":
            hits = self._routing_hits(req, state, p_hits)
            pool = self._llm_d_prefill_pool(req.prompt_tokens, hits)
            indexed_tokens = _LLM_D_MAX_PREFIX_TOKENS // self.prefill_page_tokens * self.prefill_page_tokens

            def score(p):
                missed = req.prompt_tokens - min(hits[p], indexed_tokens)
                return self._llm_d_token_score(self._prefill_load[p] + missed)

            return self._llm_d_pick(pool, score)

        if self.mode in DYNAMO_BINDING_MODES:
            loads = self._prefill_load
            # EP adaptation: one busy rank contributes only 1/8 of its work to
            # each idle peer in EP8, while keeping its own backlog undiluted.
            group_loads = {
                name: sum(loads[p] for p in ranks) / len(ranks) for name, ranks in state.prefill.items()
            }
            active = {p: max(loads[p], group_loads[p.instance]) for p in p_hits}
            min_active = min(active.values())
            return self._dynamo_pick(
                p_hits, lambda p: self._dynamo_cost(req.prompt_tokens, p_hits[p], active[p], min_active),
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
            blocks = self._dynamo_prompt_blocks(req)
            return self._dynamo_pick(candidates, lambda d: self._dynamo_decode_cost(req, d, blocks))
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
        self.track_load(p, d, req, p_hit_tokens=p_hits[p])
        return p, d
