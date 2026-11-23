"""Online bridge: narrow C ABI adapter plus the unified Python/network clock.

Stage B implements:

* :class:`~inference_sim.bridge.engine.FlowEngine` - ctypes adapter for the
  flowSim shared library (single active context, exactly-once completions),
* :class:`~inference_sim.bridge.clock.UnifiedClock` - the only place that
  advances simulated time, coordinating Python events with network events.

Request execution, KV transfer and scheduling are not part of this stage.
"""

from .bandwidth import BANDWIDTH_MODES, BandwidthPolicy
from .clock import INF, PyEvent, StepRecord, UnifiedClock
from .engine import (
    FS_BRIDGE_ABI_VERSION,
    BridgeError,
    CompletionLedger,
    FlowEngine,
    load_default_library,
)

__all__ = [
    "FS_BRIDGE_ABI_VERSION",
    "INF",
    "BANDWIDTH_MODES",
    "BandwidthPolicy",
    "BridgeError",
    "CompletionLedger",
    "FlowEngine",
    "PyEvent",
    "StepRecord",
    "UnifiedClock",
    "load_default_library",
]
