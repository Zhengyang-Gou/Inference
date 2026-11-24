"""Per-layer MoE token routing with GPU-level deduplication and Zipf hot-expert skew."""

from __future__ import annotations

from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from random import Random

# Exact per-token sampling without replacement up to this token count;
# larger chunks use O(E) deterministic sampling with exact rank deduplication.
_EXACT_TOKEN_THRESHOLD = 64


@lru_cache(maxsize=2048)
def _layer_expert_probs(
    experts: int, seed: int, layer: int, skew_alpha: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return (probs, cdf) for one layer using an independent per-layer expert permutation."""
    digest = sha256(f"{seed}/layer_perm/{layer}".encode()).digest()
    rng = Random(int.from_bytes(digest[:8], "big"))
    perm = list(range(experts))
    rng.shuffle(perm)
    if skew_alpha <= 0.0:
        p = 1.0 / experts
        probs = [p] * experts
    else:
        raw = [0.0] * experts
        for rank_idx, expert_id in enumerate(perm):
            raw[expert_id] = (rank_idx + 1) ** (-skew_alpha)
        total = sum(raw)
        probs = [v / total for v in raw]
    cdf = []
    acc = 0.0
    for v in probs:
        acc += v
        cdf.append(acc)
    cdf[-1] = 1.0
    return tuple(probs), tuple(cdf)


@lru_cache(maxsize=2048)
def _waterfilled_inclusion_probs(
    experts: int, top_k: int, seed: int, layer: int, skew_alpha: float,
) -> tuple[float, ...]:
    """Compute per-expert single-token inclusion probabilities f_e in [0, 1] summing to top_k."""
    probs, _ = _layer_expert_probs(experts, seed, layer, skew_alpha)
    remaining = float(top_k)
    fixed = [False] * experts
    inc = [0.0] * experts
    while True:
        free_weight = sum(probs[e] for e in range(experts) if not fixed[e])
        if free_weight <= 0.0:
            break
        scale = remaining / free_weight
        capped_any = False
        for e in range(experts):
            if fixed[e]:
                continue
            val = probs[e] * scale
            if val >= 1.0:
                inc[e] = 1.0
                fixed[e] = True
                remaining -= 1.0
                capped_any = True
            else:
                inc[e] = val
        if not capped_any:
            break
    return tuple(inc)


def _legacy_cyclic_route(
    moe, batch_id: str, layer: int, tokens: int, size: int, *,
    token_offset: int = 0, track_active_experts: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    route_seed = f"{moe.seed}/{batch_id}/{layer}".encode()
    start = int.from_bytes(sha256(route_seed).digest()[:8], "big") % moe.experts
    start = (start + token_offset * moe.top_k) % moe.experts
    cycles, extra = divmod(tokens * moe.top_k, moe.experts)
    per_rank = moe.experts // size
    counts = [cycles * per_rank] * size
    for offset in range(extra):
        counts[((start + offset) % moe.experts) // per_rank] += 1
    if not track_active_experts:
        out = tuple(counts)
        return out, out, 0
    active_experts = (1 << moe.experts) - 1
    if not cycles:
        slots = ((1 << extra) - 1) << start
        active_experts &= slots | (slots >> moe.experts)
    out = tuple(counts)
    return out, out, active_experts


def expert_token_route(
    moe, batch_id: str, layer: int, tokens: int, size: int, *,
    token_offset: int = 0, track_active_experts: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Return (compute_counts_by_rank, comm_tokens_by_rank, active_experts_mask).

    - compute_counts_by_rank[r]: total expert assignments on rank r (sum == tokens * top_k).
    - comm_tokens_by_rank[r]: GPU-deduplicated unique tokens transmitted to/from rank r (<= tokens).
    - active_experts_mask: bitmask of distinct touched experts (0 if track_active_experts is False).
    """
    mode = getattr(moe, "routing_mode", "scattered")
    if mode == "legacy_cyclic":
        return _legacy_cyclic_route(
            moe, batch_id, layer, tokens, size,
            token_offset=token_offset, track_active_experts=track_active_experts,
        )

    experts = moe.experts
    top_k = moe.top_k
    per_rank = experts // size
    skew_alpha = float(getattr(moe, "skew_alpha", 0.0))

    digest = sha256(f"{moe.seed}/{batch_id}/{layer}/{token_offset}".encode()).digest()
    rng = Random(int.from_bytes(digest[:8], "big"))

    compute_counts = [0] * size
    comm_tokens = [0] * size
    active_experts = 0

    if tokens <= _EXACT_TOKEN_THRESHOLD:
        _, cdf = _layer_expert_probs(experts, moe.seed, layer, skew_alpha)
        for _ in range(tokens):
            chosen_mask = 0
            rank_mask = 0
            picked = 0
            # Fast rejection sampling without replacement (top_k << experts)
            while picked < top_k:
                e = bisect_left(cdf, rng.random())
                if e >= experts:
                    e = experts - 1
                bit = 1 << e
                if chosen_mask & bit:
                    continue
                chosen_mask |= bit
                picked += 1
                r = e // per_rank
                compute_counts[r] += 1
                rank_mask |= 1 << r
            if track_active_experts:
                active_experts |= chosen_mask
            while rank_mask:
                lsb = rank_mask & -rank_mask
                comm_tokens[lsb.bit_length() - 1] += 1
                rank_mask ^= lsb
        return tuple(compute_counts), tuple(comm_tokens), active_experts

    # Large chunk path: O(E) deterministic sampling using layer inclusion probabilities
    inc = _waterfilled_inclusion_probs(experts, top_k, moe.seed, layer, skew_alpha)
    target_total = tokens * top_k
    exp_counts = [0] * experts
    for e, f_e in enumerate(inc):
        mean_c = tokens * f_e
        if f_e <= 0.0:
            c = 0
        elif f_e >= 1.0:
            c = tokens
        else:
            sd = sqrt(mean_c * (1.0 - f_e))
            c = int(round(mean_c + rng.gauss(0.0, sd)))
            if c < 0:
                c = 0
            elif c > tokens:
                c = tokens
        exp_counts[e] = c

    # Reconcile integer residual so sum(exp_counts) == tokens * top_k exactly
    diff = target_total - sum(exp_counts)
    if diff != 0:
        step = 1 if diff > 0 else -1
        need = abs(diff)
        order = sorted(
            range(experts),
            key=lambda e: inc[e] * (1.0 - inc[e]),
            reverse=True,
        )
        idx = 0
        while need > 0:
            e = order[idx % experts]
            if (step > 0 and exp_counts[e] < tokens) or (step < 0 and exp_counts[e] > 0):
                exp_counts[e] += step
                need -= 1
            idx += 1

    inv_tokens = 1.0 / tokens
    for r in range(size):
        start = r * per_rank
        end = start + per_rank
        rc = 0
        miss_prob = 1.0
        for e in range(start, end):
            ce = exp_counts[e]
            if ce:
                rc += ce
                miss_prob *= 1.0 - ce * inv_tokens
                if track_active_experts:
                    active_experts |= 1 << e
        compute_counts[r] = rc
        if rc == 0:
            comm_tokens[r] = 0
        else:
            est = round(tokens * (1.0 - miss_prob))
            comm_tokens[r] = min(tokens, rc, max(1, est))

    return tuple(compute_counts), tuple(comm_tokens), active_experts


@lru_cache(maxsize=256)
def _ep_stats_cached(
    experts: int, top_k: int, seed: int, layers: tuple[int, ...],
    routing_mode: str, skew_alpha: float, ep_size: int,
) -> tuple[float, float, float]:
    """Return (avg_comm_dedup_factor, avg_max_rank_factor, worst_layer_rank_factor)."""
    if routing_mode == "legacy_cyclic" or ep_size <= 1:
        return 1.0, 1.0, 1.0
    per_rank = experts // ep_size
    uniform_rank = top_k / ep_size
    dedup_sum = 0.0
    max_factor_sum = 0.0
    worst_factor = 1.0
    for layer in layers:
        inc = _waterfilled_inclusion_probs(experts, top_k, seed, layer, skew_alpha)
        distinct_ranks_exp = 0.0
        layer_max_rank = 0.0
        for r in range(ep_size):
            start = r * per_rank
            rank_inc_sum = 0.0
            miss = 1.0
            for e in range(start, start + per_rank):
                fe = inc[e]
                rank_inc_sum += fe
                miss *= 1.0 - fe
            distinct_ranks_exp += 1.0 - miss
            if rank_inc_sum > layer_max_rank:
                layer_max_rank = rank_inc_sum
        dedup_sum += distinct_ranks_exp / top_k
        factor = layer_max_rank / uniform_rank
        max_factor_sum += factor
        if factor > worst_factor:
            worst_factor = factor
    n = max(1, len(layers))
    return dedup_sum / n, max_factor_sum / n, worst_factor


def expected_ep_factors(moe, ep_size: int) -> tuple[float, float]:
    """Return (avg_comm_dedup_factor, avg_max_rank_load_factor) for scheduler projections."""
    dedup, avg_max, _ = _ep_stats_cached(
        moe.experts, moe.top_k, moe.seed, moe.layers,
        getattr(moe, "routing_mode", "scattered"),
        float(getattr(moe, "skew_alpha", 0.0)),
        ep_size,
    )
    return dedup, avg_max


def max_ep_rank_factor(moe, ep_size: int) -> float:
    """Conservative upper bound multiplier on the busiest rank across layers for batch sizing."""
    _, _, worst = _ep_stats_cached(
        moe.experts, moe.top_k, moe.seed, moe.layers,
        getattr(moe, "routing_mode", "scattered"),
        float(getattr(moe, "skew_alpha", 0.0)),
        ep_size,
    )
    return worst
