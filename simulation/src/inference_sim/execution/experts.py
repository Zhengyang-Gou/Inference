"""Per-layer MoE token routing with GPU-level deduplication and Zipf hot-expert skew."""

from __future__ import annotations

from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
from random import Random

try:
    import numpy as np
except ImportError:  # The simulator can run in a standard-library-only environment.
    np = None


_ROUTE_BLOCK_TOKENS = 64
_ROUTE_TILE_TOKENS = 64 * _ROUTE_BLOCK_TOKENS
_UINT64_MASK = (1 << 64) - 1
_BLOCK_STEP = 0x9E3779B97F4A7C15
_TOKEN_STEP = 0xD1B54A32D192ED03
_SLOT_STEP = 0x94D049BB133111EB
_RETRY_STEP = 0xBF58476D1CE4E5B9
_UNIFORM_SCALE = 2.0 ** -53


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

    digest = sha256(f"{moe.seed}/{batch_id}/{layer}".encode()).digest()
    seed = int.from_bytes(digest[:8], "big")
    _, cdf = _layer_expert_probs(experts, moe.seed, layer, skew_alpha)
    if top_k == experts:
        active = (1 << experts) - 1 if track_active_experts and tokens else 0
        return (per_rank * tokens,) * size, (tokens,) * size, active
    if np is None or tokens < _ROUTE_BLOCK_TOKENS:
        return _scalar_routes(cdf, seed, top_k, per_rank, tokens, token_offset, track_active_experts)
    return _vector_routes(cdf, seed, top_k, per_rank, tokens, token_offset, track_active_experts)


def _mix64(value):
    """SplitMix64 finalizer for counters, with identical scalar and uint64 array arithmetic."""
    value = ((value ^ (value >> 30)) * _RETRY_STEP) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * _SLOT_STEP) & _UINT64_MASK
    return value ^ (value >> 31)


def _scalar_routes(cdf, seed, top_k, per_rank, tokens, offset, track_active):
    compute = [0] * (len(cdf) // per_rank)
    comm = [0] * len(compute)
    active = 0
    for position in range(offset, offset + tokens):
        block, within_block = divmod(position, _ROUTE_BLOCK_TOKENS)
        counter = _mix64((seed + block * _BLOCK_STEP) & _UINT64_MASK) + within_block * _TOKEN_STEP
        chosen = seen_ranks = 0
        for slot in range(top_k):
            draw = counter + slot * _SLOT_STEP
            while True:
                expert = bisect_left(cdf, (_mix64(draw & _UINT64_MASK) >> 11) * _UNIFORM_SCALE)
                bit = 1 << expert
                if not chosen & bit:
                    break
                draw += _RETRY_STEP
            chosen |= bit
            rank = expert // per_rank
            compute[rank] += 1
            rank_bit = 1 << rank
            if not seen_ranks & rank_bit:
                comm[rank] += 1
                seen_ranks |= rank_bit
        if track_active:
            active |= chosen
    return tuple(compute), tuple(comm), active


_CDF_BUCKET_BITS = 12


@lru_cache(maxsize=2048)
def _cdf_buckets(cdf):
    thresholds = np.asarray(cdf)
    edges = np.arange(1 << _CDF_BUCKET_BITS) * (2.0 ** -_CDF_BUCKET_BITS)
    return thresholds, np.searchsorted(thresholds, edges)


def _vector_choices(thresholds, buckets, values):
    # Most uniforms lie in a bucket with no CDF edge. Check the exact edge
    # against the original CDF so bucket acceleration never changes a draw.
    samples = (values >> 11) * _UNIFORM_SCALE
    experts = buckets[values >> (64 - _CDF_BUCKET_BITS)]
    crosses_edge = samples > thresholds[experts]
    experts[crosses_edge] = np.searchsorted(thresholds, samples[crosses_edge])
    return experts


def _vector_routes(cdf, seed, top_k, per_rank, tokens, offset, track_active):
    thresholds, buckets = _cdf_buckets(cdf)
    size = len(cdf) // per_rank
    compute, comm = np.zeros((2, size), dtype=np.int64)
    active = 0
    end = offset + tokens
    slots = np.arange(top_k, dtype=np.uint64) * np.uint64(_SLOT_STEP)
    # Windows are aligned to a fixed group of 64-token blocks. Counter-based
    # draws give every position and top-k slot its own stream inside the block.
    while offset < end:
        stop = min(end, (offset // _ROUTE_TILE_TOKENS + 1) * _ROUTE_TILE_TOKENS)
        positions = np.arange(offset, stop, dtype=np.uint64)
        blocks = positions // _ROUTE_BLOCK_TOKENS
        counters = _mix64(np.uint64(seed) + blocks * np.uint64(_BLOCK_STEP))
        counters += (positions % _ROUTE_BLOCK_TOKENS) * np.uint64(_TOKEN_STEP)
        draws = slots[:, None] + counters
        chosen = _vector_choices(thresholds, buckets, _mix64(draws))
        seen = np.zeros(((len(cdf) + 63) // 64, stop - offset), dtype=np.uint64)
        row_indices = np.arange(stop - offset)
        for slot in range(top_k):
            rows = row_indices
            retry = 0
            while rows.size:
                candidates = chosen[slot, rows]
                word = candidates >> 6
                bit = np.left_shift(np.uint64(1), (candidates & 63).astype(np.uint64))
                masks = seen[word, rows]
                seen[word, rows] = masks | bit
                rows = rows[(masks & bit) != 0]
                if rows.size:
                    retry = (retry + _RETRY_STEP) & _UINT64_MASK
                    values = _mix64(draws[slot, rows] + np.uint64(retry))
                    chosen[slot, rows] = _vector_choices(thresholds, buckets, values)

        if track_active:
            for word, mask in enumerate(np.bitwise_or.reduce(seen, axis=1)):
                active |= int(mask) << (word * 64)
        ranks = chosen
        ranks //= per_rank
        compute += np.bincount(ranks.ravel(), minlength=size)
        if size <= 64:
            rank_bits = np.left_shift(np.uint64(1), ranks.astype(np.uint64))
            reached = np.bitwise_or.reduce(rank_bits, axis=0)
            comm += [np.count_nonzero(reached & (1 << rank)) for rank in range(size)]
        else:
            ordered = np.sort(ranks, axis=0)
            comm += np.bincount(ordered[0], minlength=size)
            distinct = ordered[1:][ordered[1:] != ordered[:-1]]
            comm += np.bincount(distinct, minlength=size)
        offset = stop
    return tuple(map(int, compute)), tuple(map(int, comm)), active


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
