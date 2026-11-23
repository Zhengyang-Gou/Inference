"""Bandwidth policy shared by the live and shadow flow engines."""

from dataclasses import asdict, dataclass
from math import isfinite

BANDWIDTH_MODES = ("per_flow", "class_fair", "ep_priority")


@dataclass(frozen=True)
class BandwidthPolicy:
    mode: str = "per_flow"
    ep_weight: float = 1.0
    kv_weight: float = 1.0
    kv_queue_delay_ns: int = 0

    def __post_init__(self) -> None:
        if self.mode not in BANDWIDTH_MODES:
            raise ValueError(f"unknown bandwidth mode {self.mode!r}")
        if any(not isfinite(weight) or weight <= 0 for weight in (self.ep_weight, self.kv_weight)):
            raise ValueError("EP and KV weights must be finite and positive")
        if type(self.kv_queue_delay_ns) is not int or not 0 <= self.kv_queue_delay_ns < (1 << 64):
            raise ValueError("KV queue delay must be an unsigned 64-bit nanosecond count")

    @property
    def classifies_ep(self) -> bool:
        return self.mode != "per_flow" or self.kv_queue_delay_ns != 0

    def to_document(self) -> dict:
        return asdict(self)
