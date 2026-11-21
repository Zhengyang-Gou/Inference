"""Seeded synthetic token routing for the TP1 expert execution model."""

from hashlib import sha256


def attention_rank(request_id: str, size: int) -> int:
    if size == 1:
        return 0
    return int.from_bytes(sha256(request_id.encode()).digest()[:8], 'big') % size


def expert_token_counts(
    moe, batch_id: str, layer: int, tokens: int, size: int, *, token_offset: int = 0,
) -> tuple[int, ...]:
    """Assign top-k distinct experts per token, aggregate their contiguous owners.

    For this synthetic profile the selected expert slots form a cyclic sequence.
    A layer/batch seed rotates the sequence. Only one cycle is needed to compute
    the counts, regardless of prompt length.
    """
    start = attention_rank(f'{moe.seed}/{batch_id}/{layer}', moe.experts)
    start += token_offset * moe.top_k
    cycles, extra = divmod(tokens * moe.top_k, moe.experts)
    per_rank = moe.experts // size
    counts = [cycles * per_rank] * size
    for offset in range(extra):
        counts[((start + offset) % moe.experts) // per_rank] += 1
    return tuple(counts)
