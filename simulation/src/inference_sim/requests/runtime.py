"""Construction and rank placement for one P/D execution stack."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from ..communication import CommunicationManager
from ..config import InstanceConfig, ModelConfig
from ..contracts import Identity, instance_id, rank_id
from ..execution import ComputeProfile, StageExecutor
from ..kv import KvCatalog, KvGeometry, LocalPrefixCache
from ..resources import MemoryLedger


@dataclass
class InstanceRuntime:
    instance: InstanceConfig
    executor: StageExecutor
    catalog: KvCatalog
    ledger: MemoryLedger
    layers: tuple[int, ...]
    prefix_cache: LocalPrefixCache | None = None

    def rank_for_shard(self, shard: int, *, selected_rank: int | None = None) -> Identity:
        if selected_rank is None and self.instance.parallel.attention_ranks > 1:
            raise ValueError("a multi-rank Attention instance requires an explicit rank")
        owner = selected_rank if selected_rank is not None else 0
        return rank_id(instance_id(self.instance.id), self.instance.parallel.tp * owner + shard)

    def gpu_of_shard(self, shard: int, *, selected_rank: int | None = None) -> Identity:
        return self.executor.layout.ranks[self.rank_for_shard(shard, selected_rank=selected_rank)].gpu


def build_instance_runtimes(
    instances: Iterable[InstanceConfig],
    *,
    manager: CommunicationManager,
    ledger: MemoryLedger,
    geometry: KvGeometry,
    model: ModelConfig,
    profile: ComputeProfile,
    overlap: str = "across_batches",
    prefix_cache_mode: str = "off",
    prefix_block_tokens: int | None = None,
) -> dict[str, InstanceRuntime]:
    """Create separate stage queues and KV catalogs over the world's shared ledger."""
    if prefix_cache_mode not in ("off", "p_only", "pd"):
        raise ValueError(f"Unknown prefix cache mode: {prefix_cache_mode}")
    # Each memory domain stores only its GPU's TP shard of the full-layer block.
    local_geometry = replace(geometry, shards=1, kv_heads=geometry.heads_per_shard)
    layers = tuple(range(model.num_layers))
    runtimes = {}
    for instance in instances:
        tp_size = instance.parallel.tp
        executor = StageExecutor(
            clock=manager.clock,
            layout=manager.layout,
            manager=manager,
            instance=instance,
            model=model,
            stage=0,
            layers=layers,
            profile=profile,
            tp_size=tp_size,
            tp_group=f"{instance.id}/tp/dp0-pp0-ep0" if tp_size > 1 else None,
            overlap=overlap,
        )
        runtimes[instance.id] = InstanceRuntime(
            instance=instance,
            executor=executor,
            catalog=KvCatalog(ledger, geometry, retain_released=manager.clock.collect_details),
            ledger=ledger,
            layers=layers,
            prefix_cache=(
                LocalPrefixCache(ledger, local_geometry, prefix_block_tokens)
                if prefix_block_tokens is not None and (
                    prefix_cache_mode == "pd" or (prefix_cache_mode == "p_only" and instance.role == "prefill")
                ) else None
            ),
        )
    return runtimes
