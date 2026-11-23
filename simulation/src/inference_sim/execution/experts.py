"""Seeded synthetic token routing for the TP1 expert execution model."""

from hashlib import sha256


def expert_token_route(
    moe, batch_id: str, layer: int, tokens: int, size: int, *,
    token_offset: int = 0, track_active_experts: bool = True,
) -> tuple[tuple[int, ...], int]:
    """Return assignment counts by rank and a bit mask of distinct touched experts.

    The routed slots form a cyclic sequence rotated by a layer/batch seed.
    Only the incomplete cycle needs to be counted slot by slot. The mask
    is zero when the caller only requests assignment counts.
    """
    route_seed = f"{moe.seed}/{batch_id}/{layer}".encode()
    start = int.from_bytes(sha256(route_seed).digest()[:8], "big") % moe.experts
    start = (start + token_offset * moe.top_k) % moe.experts
    cycles, extra = divmod(tokens * moe.top_k, moe.experts)
    per_rank = moe.experts // size
    counts = [cycles * per_rank] * size
    for offset in range(extra):
        counts[((start + offset) % moe.experts) // per_rank] += 1
    if not track_active_experts:
        return tuple(counts), 0
    active_experts = (1 << moe.experts) - 1
    if not cycles:
        slots = ((1 << extra) - 1) << start
        active_experts &= slots | (slots >> moe.experts)
    return tuple(counts), active_experts
