"""Read-only network observation.

Every number here comes from the live engine through the native observation
call, which only reads link state: it does not settle, rescale or schedule
anything.  That is what lets a controller inspect the network mid-run without
perturbing the run it is measuring.

Rates travel as milli-bytes per nanosecond so 56.25 B/ns stays exact; the Python
side never needs floating point to compare or subtract them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ..bridge.engine import BridgeError, FlowEngine
from ..cluster import ClusterLayout
from ..contracts import Diagnostic, ErrorCode, SimulationError

__all__ = ["LinkStat", "PortStat", "PathStat", "NetworkObserver"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True, slots=True)
class LinkStat:
    src_gpu: str
    dst_gpu: str
    bandwidth_milli: int
    share_milli: int
    in_flight_bytes: int
    active_flows: int
    latency_ns: int
    pending_bytes: int = 0
    pending_flows: int = 0

    @property
    def free_milli(self) -> int:
        return max(0, self.bandwidth_milli - self.share_milli)

    @property
    def utilisation_milli(self) -> int:
        """Per-mille of the link bandwidth currently granted."""

        if self.bandwidth_milli <= 0:
            return 0
        return min(1000, self.share_milli * 1000 // self.bandwidth_milli)

    def to_document(self) -> dict:
        return {
            "src": self.src_gpu,
            "dst": self.dst_gpu,
            "bandwidth_milli_bytes_per_ns": self.bandwidth_milli,
            "share_milli_bytes_per_ns": self.share_milli,
            "free_milli_bytes_per_ns": self.free_milli,
            "in_flight_bytes": self.in_flight_bytes,
            "active_flows": self.active_flows,
            "latency_ns": self.latency_ns,
            "pending_bytes": self.pending_bytes,
            "pending_flows": self.pending_flows,
            "utilisation_milli": self.utilisation_milli,
        }


@dataclass(frozen=True, slots=True)
class KvLinkStat:
    capacity_milli: int
    non_kv_milli: int
    non_kv_pending_bytes: int
    kv_remaining_bytes: int
    kv_submitted_bytes: int
    latency_ns: int


@dataclass(frozen=True, slots=True)
class PortStat:
    gpu: str
    links: int
    bandwidth_milli: int
    share_milli: int
    in_flight_bytes: int
    active_flows: int

    def to_document(self) -> dict:
        return {
            "gpu": self.gpu,
            "links": self.links,
            "bandwidth_milli_bytes_per_ns": self.bandwidth_milli,
            "share_milli_bytes_per_ns": self.share_milli,
            "in_flight_bytes": self.in_flight_bytes,
            "active_flows": self.active_flows,
        }


@dataclass(frozen=True, slots=True)
class PathStat:
    """A path is a hop list; the bottleneck is the hop with the least free rate."""

    hops: tuple[LinkStat, ...]

    @property
    def bottleneck(self) -> LinkStat:
        if not self.hops:
            raise SimulationError(
                [_diag(ErrorCode.NET_INVALID_PATH, "network.path", "path has no hops")]
            )
        return min(self.hops, key=lambda hop: (hop.free_milli, hop.src_gpu, hop.dst_gpu))

    @property
    def in_flight_bytes(self) -> int:
        # The bottleneck's queue is what constrains injection; other hops are
        # reported individually for the audit trail.
        return self.bottleneck.in_flight_bytes

    def to_document(self) -> dict:
        return {
            "hops": [hop.to_document() for hop in self.hops],
            "bottleneck": f"{self.bottleneck.src_gpu}->{self.bottleneck.dst_gpu}",
        }


class NetworkObserver:
    """Resolves GPU identities to engine device ids and reads link state."""

    def __init__(self, engine: FlowEngine, layout: ClusterLayout) -> None:
        self.engine = engine
        self.layout = layout
        self._device_by_gpu = layout.fabric.devices
        self._links = tuple(sorted(layout.fabric.links))
        self._pair_cache: dict[tuple[tuple[str, str], ...], tuple[tuple[int, int], ...]] = {}

    def device_of(self, gpu: str) -> int:
        try:
            return self._device_by_gpu[gpu]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_PATH,
                        "network.device",
                        "gpu is not part of the layout",
                        gpu,
                    )
                ]
            ) from exc

    def observe(self, src_gpu: str, dst_gpu: str) -> LinkStat:
        try:
            raw = self.engine.observe_link(self.device_of(src_gpu), self.device_of(dst_gpu))
        except BridgeError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_PATH,
                        f"network.{src_gpu}->{dst_gpu}",
                        "link observation failed",
                        str(exc),
                    )
                ]
            ) from exc
        return LinkStat(
            src_gpu=src_gpu,
            dst_gpu=dst_gpu,
            bandwidth_milli=raw["bandwidth_milli_bytes_per_ns"],
            share_milli=raw["share_milli_bytes_per_ns"],
            in_flight_bytes=raw["in_flight_bytes"],
            active_flows=raw["active_flows"],
            latency_ns=raw["latency_ns"],
            pending_bytes=raw["pending_bytes"],
            pending_flows=raw["pending_flows"],
        )

    @property
    def network_revision(self) -> int | None:
        return getattr(self.engine, "network_revision", None)

    def observe_kv(self, src: str, dst: str) -> KvLinkStat:
        raw = self.engine.observe_kv_link(self.device_of(src), self.device_of(dst))
        return KvLinkStat(
            capacity_milli=raw["bandwidth_milli_bytes_per_ns"],
            non_kv_milli=raw["non_kv_milli_bytes_per_ns"],
            non_kv_pending_bytes=raw["pending_non_kv_bytes"],
            kv_remaining_bytes=raw["remaining_kv_bytes"],
            kv_submitted_bytes=raw["kv_submitted_bytes"],
            latency_ns=raw["latency_ns"],
        )

    def _device_pairs(self, hops: Sequence[tuple[str, str]]) -> tuple[tuple[int, int], ...]:
        if type(hops) is tuple:
            cached = self._pair_cache.get(hops)
            if cached is not None:
                return cached
        dev = self._device_by_gpu
        try:
            pairs = tuple((dev[src], dev[dst]) for src, dst in hops)
        except KeyError as exc:
            raise SimulationError(
                [_diag(ErrorCode.NET_INVALID_PATH, "network.device", "gpu is not part of the layout", str(exc.args[0]))]
            ) from exc
        if type(hops) is tuple:
            self._pair_cache[hops] = pairs
        return pairs

    def observe_batch(self, hops: Sequence[tuple[str, str]]) -> list[LinkStat]:
        if not hops:
            return []
        pairs = self._device_pairs(hops)
        try:
            rows = self.engine.observe_links_batch(pairs)
        except BridgeError as exc:
            raise SimulationError(
                [_diag(ErrorCode.NET_INVALID_PATH, "network.batch", "link observation failed", str(exc))]
            ) from exc
        return [
            LinkStat(
                src_gpu=src, dst_gpu=dst,
                bandwidth_milli=bw, share_milli=share, in_flight_bytes=inflight,
                active_flows=active, latency_ns=lat, pending_bytes=pend, pending_flows=pflows,
            )
            for (src, dst), (bw, share, inflight, active, lat, pend, pflows) in zip(hops, rows)
        ]

    def observe_kv_batch(self, hops: Sequence[tuple[str, str]]) -> list[KvLinkStat]:
        if not hops:
            return []
        pairs = self._device_pairs(hops)
        try:
            rows = self.engine.observe_kv_links_batch(pairs)
        except BridgeError as exc:
            raise SimulationError(
                [_diag(ErrorCode.NET_INVALID_PATH, "network.kv_batch", "KV link observation failed", str(exc))]
            ) from exc
        return [
            KvLinkStat(
                capacity_milli=cap, non_kv_milli=non_kv, non_kv_pending_bytes=pend_non_kv,
                kv_remaining_bytes=rem_kv, kv_submitted_bytes=sub_kv, latency_ns=lat,
            )
            for cap, non_kv, pend_non_kv, rem_kv, sub_kv, lat in rows
        ]

    def path(self, hops: Sequence[tuple[str, str]]) -> PathStat:
        if not hops:
            raise SimulationError(
                [_diag(ErrorCode.NET_INVALID_PATH, "network.path", "path has no hops")]
            )
        return PathStat(hops=tuple(self.observe(src, dst) for src, dst in hops))

    def port(self, gpu: str) -> PortStat:
        self.device_of(gpu)
        stats = [self.observe(src, dst) for src, dst in self._links if src == gpu]
        return PortStat(
            gpu=gpu,
            links=len(stats),
            bandwidth_milli=sum(stat.bandwidth_milli for stat in stats),
            share_milli=sum(stat.share_milli for stat in stats),
            in_flight_bytes=sum(stat.in_flight_bytes for stat in stats),
            active_flows=sum(stat.active_flows for stat in stats),
        )

    def snapshot(self, gpus: Iterable[str] | None = None) -> dict:
        targets = set(self._device_by_gpu) if gpus is None else set(gpus)
        for gpu in targets:
            self.device_of(gpu)
        return {"links": [self.observe(src, dst).to_document()
                          for src, dst in self._links if src in targets and dst in targets]}
