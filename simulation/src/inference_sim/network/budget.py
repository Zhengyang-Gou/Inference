"""KV startup budget for one bottleneck resource.

Three quantities are deliberately kept apart:

* **rate** — milli-bytes per nanosecond, as observed on the link,
* **in-flight bytes** — data already committed to the link,
* **concurrency** — how many KV flows the gate is willing to keep open.

Converting a rate into a byte allowance is only allowed through an explicit
``window_ns``::

    usable_milli = free_milli * (1000 - safety - reserve) // 1000
    usable_bytes = usable_milli * window_ns // 1000
    available    = max(0, usable_bytes - max(observed_in_flight, granted))

``safety_margin_milli`` withholds capacity from the controller itself;
``collective_reserve_milli`` keeps room for tensor-parallel collectives.  Under
flowSim's max-min sharing that reserve is a **soft** allowance: an already
running collective keeps its fair share whatever the gate decides, so this must
never be described as a hard reservation or a priority guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..contracts import Diagnostic, ErrorCode, SimulationError
from .observer import KvLinkStat, PathStat

__all__ = ["GatePolicy", "Budget", "compute_budget"]


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


@dataclass(frozen=True)
class GatePolicy:
    window_ns: int
    safety_margin_milli: int = 200
    collective_reserve_milli: int = 300
    max_concurrent_flows: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.window_ns, int) or isinstance(self.window_ns, bool) or self.window_ns <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_POLICY,
                        "policy.window_ns",
                        "budget window must be a positive integer nanosecond value",
                        repr(self.window_ns),
                    )
                ]
            )
        for name in ("safety_margin_milli", "collective_reserve_milli"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 1000:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.NET_INVALID_POLICY,
                            f"policy.{name}",
                            "margin must be an integer per-mille value in [0,1000)",
                            repr(value),
                        )
                    ]
                )
        if self.safety_margin_milli + self.collective_reserve_milli >= 1000:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_POLICY,
                        "policy.margins",
                        "safety and collective margins must leave some capacity",
                        f"{self.safety_margin_milli}+{self.collective_reserve_milli}",
                    )
                ]
            )
        if (
            not isinstance(self.max_concurrent_flows, int)
            or isinstance(self.max_concurrent_flows, bool)
            or self.max_concurrent_flows < 1
        ):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.NET_INVALID_POLICY,
                        "policy.max_concurrent_flows",
                        "concurrency limit must be at least one",
                        repr(self.max_concurrent_flows),
                    )
                ]
            )

    def to_document(self) -> dict:
        return {
            "window_ns": self.window_ns,
            "safety_margin_milli": self.safety_margin_milli,
            "collective_reserve_milli": self.collective_reserve_milli,
            "max_concurrent_flows": self.max_concurrent_flows,
        }


@dataclass(frozen=True, slots=True)
class Budget:
    bottleneck: str
    free_milli: int
    window_ns: int
    usable_bytes: int
    observed_in_flight: int
    granted_bytes: int
    available_bytes: int
    protected_bytes: int | None = None
    latency_ns: int = 0

    def to_document(self) -> dict:
        document = {
            "bottleneck": self.bottleneck,
            "free_milli_bytes_per_ns": self.free_milli,
            "window_ns": self.window_ns,
            "usable_bytes": self.usable_bytes,
            "observed_in_flight": self.observed_in_flight,
            "granted_bytes": self.granted_bytes,
            "available_bytes": self.available_bytes,
        }
        if self.protected_bytes is not None:
            document["protected_bytes"] = self.protected_bytes
            document["latency_ns"] = self.latency_ns
        return document


def compute_budget(
    path: PathStat,
    policy: GatePolicy,
    granted_bytes: Mapping[str, int] | int = 0,
    *,
    account_pending: bool = False,
) -> Budget:
    """Bytes this path may inject now, using its least-free hop."""

    hop = path.bottleneck
    key = f"{hop.src_gpu}->{hop.dst_gpu}"
    granted = (
        granted_bytes.get(key, 0) if isinstance(granted_bytes, Mapping) else int(granted_bytes)
    )
    usable_milli = hop.free_milli * (1000 - policy.safety_margin_milli - policy.collective_reserve_milli) // 1000
    usable_bytes = usable_milli * policy.window_ns // 1000
    outstanding = hop.in_flight_bytes + (hop.pending_bytes if account_pending else 0)
    already = max(outstanding, granted)
    return Budget(
        bottleneck=key,
        free_milli=hop.free_milli,
        window_ns=policy.window_ns,
        usable_bytes=usable_bytes,
        observed_in_flight=outstanding,
        granted_bytes=granted,
        available_bytes=max(0, usable_bytes - already),
    )


def compute_kv_budget(key: str, hop: KvLinkStat, policy: GatePolicy, granted_total: int) -> Budget:
    """Window budget after protecting the larger of configured and observed demand."""
    capacity = hop.capacity_milli * policy.window_ns // 1000
    safety = capacity * policy.safety_margin_milli // 1000
    protected = max(
        capacity * policy.collective_reserve_milli // 1000,
        hop.non_kv_milli * policy.window_ns // 1000 + hop.non_kv_pending_bytes,
    )
    usable = max(0, capacity - safety - protected)
    # A gate grant may still be waiting for its same-tick native submit event.
    unsubmitted = max(0, granted_total - hop.kv_submitted_bytes)
    return Budget(
        bottleneck=key,
        free_milli=usable * 1000 // policy.window_ns,
        window_ns=policy.window_ns,
        usable_bytes=usable,
        observed_in_flight=hop.kv_remaining_bytes,
        granted_bytes=unsubmitted,
        available_bytes=max(0, usable - hop.kv_remaining_bytes - unsubmitted),
        protected_bytes=protected,
        latency_ns=hop.latency_ns,
    )
