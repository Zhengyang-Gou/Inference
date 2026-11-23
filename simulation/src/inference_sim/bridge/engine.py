"""ctypes adapter for the flowSim online bridge (C ABI v1).

The adapter owns three responsibilities:

* translate Python calls into the narrow C ABI and turn status codes into
  :class:`BridgeError` with the bridge's own message,
* keep a completion ledger so "callback exactly once, never lost" is auditable
  independently of the simulation logic,
* expose 64-bit time/bytes directly, without going through ``double``.

It deliberately does **not** schedule anything: the unified clock in
:mod:`inference_sim.bridge.clock` decides when to advance the engine.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError
from .bandwidth import BANDWIDTH_MODES, BandwidthPolicy

__all__ = [
    "FS_BRIDGE_ABI_VERSION",
    "BridgeError",
    "CompletionLedger",
    "FlowEngine",
    "load_default_library",
]

FS_BRIDGE_ABI_VERSION = 1
FS_OK = 0

STATUS_NAMES: Mapping[int, str] = {
    0: "FS_OK",
    1: "FS_ERR_ARGUMENT",
    2: "FS_ERR_STATE",
    3: "FS_ERR_ROUTE",
    4: "FS_ERR_DUPLICATE_FLOW",
    5: "FS_ERR_OVERFLOW",
    6: "FS_ERR_NETWORK",
    7: "FS_ERR_INTERNAL",
}

#: flowSim keeps remaining bytes in a double; above 2^53 the bridge refuses.
MAX_EXACT_BYTES = 1 << 53
UINT64_MAX = (1 << 64) - 1
INT32_MAX = (1 << 31) - 1


def _integer(value: int, low: int, high: int, operation: str, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise BridgeError(operation, 1, f"{name} must be an integer")
    if value < low or value > high:
        raise BridgeError(operation, 1, f"{name} outside [{low}, {high}]: {value}")
    return value


class BridgeError(RuntimeError):
    """A failed bridge call, carrying the native status and message."""

    def __init__(self, operation: str, status: int, message: str) -> None:
        self.operation = operation
        self.status = status
        self.code = STATUS_NAMES.get(status, f"FS_STATUS_{status}")
        self.message = message
        super().__init__(f"{operation}: {self.code}: {message}")

    def as_dict(self) -> dict:
        return {
            "operation": self.operation,
            "status": self.status,
            "code": self.code,
            "message": self.message,
        }


class FlowBatchError(BridgeError):
    """A native submit rejected a flow after accepting this ordered prefix."""
    def __init__(self, status: int, message: str, accepted: int) -> None:
        super().__init__("fs_flow_submit_batch", status, message)
        self.accepted = accepted


class _EngineConfig(ctypes.Structure):
    _fields_ = [
        ("device_count", ctypes.c_uint32),
        ("npu_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _BandwidthPolicy(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("ep_weight", ctypes.c_double),
        ("kv_weight", ctypes.c_double),
        ("kv_queue_delay_ns", ctypes.c_uint64),
    ]


class _LinkSpec(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_uint32),
        ("dst", ctypes.c_uint32),
        ("bandwidth_gbps", ctypes.c_double),
        ("latency_us", ctypes.c_double),
        ("bidirectional", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
    ]


class _FlowSpec(ctypes.Structure):
    _fields_ = [
        ("flow_id", ctypes.c_uint64),
        ("src", ctypes.c_uint32),
        ("dst", ctypes.c_uint32),
        ("bytes", ctypes.c_uint64),
        ("tag", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class _FlowCompletion(ctypes.Structure):
    _fields_ = [("flow_id", ctypes.c_uint64), ("finish_ns", ctypes.c_uint64)]


class _EngineStats(ctypes.Structure):
    _fields_ = [
        ("submitted", ctypes.c_uint64),
        ("completed", ctypes.c_uint64),
        ("bytes_submitted", ctypes.c_uint64),
        ("outstanding", ctypes.c_uint64),
        ("callbacks", ctypes.c_uint64),
        ("aborted", ctypes.c_uint64),
        ("failed_submits", ctypes.c_uint64),
        ("duplicate_flow_attempts", ctypes.c_uint64),
        ("current_time_ns", ctypes.c_uint64),
        ("last_advance_target_ns", ctypes.c_uint64),
        ("advances", ctypes.c_uint64),
    ]


class _LinkObservation(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_int32),
        ("dst", ctypes.c_int32),
        ("active_flows", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("bandwidth_milli_bytes_per_ns", ctypes.c_uint64),
        ("share_milli_bytes_per_ns", ctypes.c_uint64),
        ("in_flight_bytes", ctypes.c_uint64),
        ("latency_ns", ctypes.c_uint64),
        ("pending_bytes", ctypes.c_uint64),
        ("pending_flows", ctypes.c_int32),
        ("reserved2", ctypes.c_uint32),
    ]


class _KvLinkObservation(ctypes.Structure):
    _fields_ = [
        ("bandwidth_milli_bytes_per_ns", ctypes.c_uint64),
        ("non_kv_milli_bytes_per_ns", ctypes.c_uint64),
        ("pending_non_kv_bytes", ctypes.c_uint64),
        ("remaining_kv_bytes", ctypes.c_uint64),
        ("kv_submitted_bytes", ctypes.c_uint64),
        ("latency_ns", ctypes.c_uint64),
    ]


# Catch ABI drift (padding/order) at import time instead of corrupting memory.
_EXPECTED_SIZES = {
    "_EngineConfig": (ctypes.sizeof(_EngineConfig), 12),
    "_BandwidthPolicy": (ctypes.sizeof(_BandwidthPolicy), 32),
    "_LinkSpec": (ctypes.sizeof(_LinkSpec), 32),
    "_FlowSpec": (ctypes.sizeof(_FlowSpec), 32),
    "_FlowCompletion": (ctypes.sizeof(_FlowCompletion), 16),
    "_EngineStats": (ctypes.sizeof(_EngineStats), 88),
    "_LinkObservation": (ctypes.sizeof(_LinkObservation), 64),
    "_KvLinkObservation": (ctypes.sizeof(_KvLinkObservation), 48),
}
for _name, (_actual, _expected) in _EXPECTED_SIZES.items():
    if _actual != _expected:
        raise ImportError(f"{_name} has size {_actual}, expected {_expected} (ABI drift)")


@dataclass
class CompletionLedger:
    """Independent per-flow completion bookkeeping."""

    records: list[dict] = field(default_factory=list)
    counts: dict[int, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    _last_finish: int = 0
    retain_records: bool = True
    callbacks: int = 0

    def record(self, flow_id: int, finish_ns: int) -> None:
        if not isinstance(flow_id, int) or flow_id <= 0:
            self.errors.append(f"invalid flow_id in callback: {flow_id!r}")
            return
        if finish_ns < self._last_finish:
            self.errors.append(
                f"completion time went backwards: {finish_ns} < {self._last_finish}"
            )
        self._last_finish = finish_ns
        self.callbacks += 1
        if self.retain_records:
            self.counts[flow_id] = self.counts.get(flow_id, 0) + 1
            self.records.append({"flow_id": flow_id, "finish_ns": finish_ns})

    def count_of(self, flow_id: int) -> int:
        return self.counts.get(flow_id, 0)

    @property
    def duplicates(self) -> dict[int, int]:
        return {flow_id: count for flow_id, count in self.counts.items() if count > 1}

    @property
    def flow_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.counts))

    def summary(self) -> dict:
        return {
            "callbacks": len(self.records),
            "distinct_flows": len(self.counts),
            "duplicates": self.duplicates,
            "errors": list(self.errors),
            "first_finish_ns": self.records[0]["finish_ns"] if self.records else None,
            "last_finish_ns": self.records[-1]["finish_ns"] if self.records else None,
        }


class FlowEngine:
    """One live flowSim engine (single active context per process)."""

    # Process-wide counters across every engine instance; used by the stage B
    # evidence to report how many flows the adapter actually accepted.
    _TOTALS = {"submitted": 0, "completed": 0, "aborted": 0}

    @classmethod
    def reset_totals(cls) -> None:
        cls._TOTALS = {"submitted": 0, "completed": 0, "aborted": 0}

    @classmethod
    def totals(cls) -> dict:
        return dict(cls._TOTALS)

    def __init__(
        self,
        library_path: str | Path,
        *,
        device_count: int,
        npu_count: int,
        completion_sink: Callable[[int, int], None] | None = None,
        bandwidth_policy: BandwidthPolicy = BandwidthPolicy(),
    ) -> None:
        path = Path(library_path)
        if not path.is_file():
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONFIG_IO_ERROR,
                        path=str(path),
                        message="flowSim bridge library does not exist",
                    )
                ]
            )
        self.library_path = str(path)
        self.ledger = CompletionLedger()
        self._completion_sink = completion_sink
        self._destroyed = False
        self._started = False
        self._handle: Any = None
        self._next_event_cache: tuple[int | None] | None = None
        self._network_revision = 0
        self._completion_span = ctypes.POINTER(_FlowCompletion)()
        self._completion_count = ctypes.c_size_t()
        self._event_time = ctypes.c_uint64()
        self._has_event = ctypes.c_uint8()

        self._callback_type = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64
        )
        self._lib = ctypes.CDLL(str(path))
        self._bind()
        self.bandwidth_policy = bandwidth_policy

        version = int(self._lib.fs_bridge_abi_version())
        if version != FS_BRIDGE_ABI_VERSION:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONFIG_UNSUPPORTED_SCHEMA_VERSION,
                        path=str(path),
                        message="bridge ABI version mismatch",
                        detail=f"library {version}, adapter {FS_BRIDGE_ABI_VERSION}",
                    )
                ]
            )

        if bandwidth_policy.classifies_ep and (
            self._set_bandwidth_policy is None or self._submit_classified is None
        ):
            raise BridgeError("fs_engine_set_bandwidth_policy", 2,
                              f"rebuild the flowSim library at {path} for classified bandwidth policies")

        self._native_callback = self._callback_type(self._on_legacy_completion)
        _integer(device_count, 1, INT32_MAX, "fs_engine_create", "device_count")
        _integer(npu_count, 1, device_count, "fs_engine_create", "npu_count")
        config = _EngineConfig(device_count, npu_count, 0)
        handle = ctypes.c_void_p()
        self._check(
            "fs_engine_create",
            self._lib.fs_engine_create(
                ctypes.byref(config),
                self._native_callback,
                None,
                ctypes.byref(handle),
            ),
        )
        self._handle = handle
        self.device_count = int(device_count)
        self.npu_count = int(npu_count)
        if bandwidth_policy.classifies_ep:
            raw = _BandwidthPolicy(
                BANDWIDTH_MODES.index(bandwidth_policy.mode), 0, bandwidth_policy.ep_weight,
                bandwidth_policy.kv_weight, bandwidth_policy.kv_queue_delay_ns,
            )
            try:
                self._check("fs_engine_set_bandwidth_policy",
                            self._set_bandwidth_policy(self._handle, ctypes.byref(raw)))
            except BridgeError:
                self.destroy()
                raise

    def _bind(self) -> None:
        lib = self._lib
        lib.fs_bridge_abi_version.restype = ctypes.c_uint32
        lib.fs_bridge_abi_version.argtypes = []
        lib.fs_bridge_last_error.restype = ctypes.c_char_p
        lib.fs_bridge_last_error.argtypes = []
        lib.fs_engine_create.restype = ctypes.c_int
        lib.fs_engine_create.argtypes = [
            ctypes.POINTER(_EngineConfig),
            self._callback_type,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.fs_engine_add_link.restype = ctypes.c_int
        lib.fs_engine_add_link.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LinkSpec)]
        lib.fs_engine_start.restype = ctypes.c_int
        lib.fs_engine_start.argtypes = [ctypes.c_void_p]
        lib.fs_engine_now_ns.restype = ctypes.c_int
        lib.fs_engine_now_ns.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        lib.fs_engine_next_event_ns.restype = ctypes.c_int
        lib.fs_engine_next_event_ns.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.fs_engine_advance_to_ns.restype = ctypes.c_int
        lib.fs_engine_advance_to_ns.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.fs_flow_submit.restype = ctypes.c_int
        lib.fs_flow_submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(_FlowSpec)]
        self._set_bandwidth_policy = getattr(lib, "fs_engine_set_bandwidth_policy", None)
        if self._set_bandwidth_policy is not None:
            self._set_bandwidth_policy.restype = ctypes.c_int
            self._set_bandwidth_policy.argtypes = [ctypes.c_void_p, ctypes.POINTER(_BandwidthPolicy)]
        self._submit_classified = getattr(lib, "fs_flow_submit_classified_batch", None)
        if self._submit_classified is not None:
            self._submit_classified.restype = ctypes.c_int
            self._submit_classified.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_FlowSpec), ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_size_t),
            ]
        self._submit_batch = getattr(lib, "fs_flow_submit_batch", None)
        if self._submit_batch is not None:
            self._submit_batch.restype = ctypes.c_int
            self._submit_batch.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_FlowSpec), ctypes.c_size_t,
                ctypes.c_uint8, ctypes.POINTER(ctypes.c_size_t),
            ]
        self._advance_batch = getattr(lib, "fs_engine_advance_to_ns_batch", None)
        if self._advance_batch is not None:
            self._advance_batch.restype = ctypes.c_int
            self._advance_batch.argtypes = [
                ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.POINTER(_FlowCompletion)),
                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint8),
            ]
        lib.fs_engine_observe_link.restype = ctypes.c_int
        lib.fs_engine_observe_link.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_LinkObservation),
        ]
        self._submit_kv = getattr(lib, "fs_kv_flow_submit", None)
        self._observe_kv = getattr(lib, "fs_engine_observe_kv_link", None)
        if self.supports_kv_observation:
            self._submit_kv.restype = ctypes.c_int
            self._submit_kv.argtypes = [ctypes.c_void_p, ctypes.POINTER(_FlowSpec)]
            self._observe_kv.restype = ctypes.c_int
            self._observe_kv.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(_KvLinkObservation),
            ]
        lib.fs_engine_stats_get.restype = ctypes.c_int
        lib.fs_engine_stats_get.argtypes = [ctypes.c_void_p, ctypes.POINTER(_EngineStats)]
        lib.fs_engine_destroy.restype = ctypes.c_int
        lib.fs_engine_destroy.argtypes = [ctypes.c_void_p, ctypes.POINTER(_EngineStats)]

    def set_completion_sink(self, sink: Callable[[int, int], None] | None) -> None:
        self._completion_sink = sink

    # ------------------------------------------------------------------ #
    # Native helpers
    # ------------------------------------------------------------------ #

    def _last_error(self) -> str:
        raw = self._lib.fs_bridge_last_error()
        return raw.decode("utf-8", "replace") if raw else ""

    def _check(self, operation: str, status: int) -> None:
        if status == FS_OK:
            return
        raise BridgeError(operation, int(status), self._last_error())

    def _require_alive(self, operation: str) -> None:
        if self._destroyed:
            raise BridgeError(operation, 2, "engine was destroyed")

    def _on_legacy_completion(self, user, flow_id: int, finish_ns: int) -> None:
        self._next_event_cache = None
        self._on_completion(user, flow_id, finish_ns)

    def _on_completion(self, _user, flow_id: int, finish_ns: int) -> None:
        # Both native callbacks and the batch path use this ordering and ledger.
        # The sink only queues the completion and must not drive the engine.
        try:
            self.ledger.record(int(flow_id), int(finish_ns))
        except Exception as error:  # pragma: no cover - defensive
            self.ledger.errors.append(f"ledger failure: {error!r}")
            return
        type(self)._TOTALS["completed"] += 1
        if self._completion_sink is not None:
            try:
                self._completion_sink(int(flow_id), int(finish_ns))
            except Exception as error:  # pragma: no cover - defensive
                self.ledger.errors.append(f"completion sink failure: {error!r}")

    # ------------------------------------------------------------------ #
    # Topology
    # ------------------------------------------------------------------ #

    def add_link(
        self,
        src: int,
        dst: int,
        *,
        bandwidth_gbps: float,
        latency_us: float,
        bidirectional: bool = True,
    ) -> None:
        self._require_alive("fs_engine_add_link")
        if self._started:
            raise BridgeError("fs_engine_add_link", 2, "links must be added before start")
        _integer(src, 0, self.device_count - 1, "fs_engine_add_link", "src")
        _integer(dst, 0, self.device_count - 1, "fs_engine_add_link", "dst")
        spec = _LinkSpec(
            src=src,
            dst=dst,
            bandwidth_gbps=float(bandwidth_gbps),
            latency_us=float(latency_us),
            bidirectional=1 if bidirectional else 0,
            reserved=(ctypes.c_uint8 * 7)(),
        )
        self._check("fs_engine_add_link", self._lib.fs_engine_add_link(self._handle, ctypes.byref(spec)))

    def start(self) -> None:
        self._require_alive("fs_engine_start")
        self._check("fs_engine_start", self._lib.fs_engine_start(self._handle))
        self._started = True

    # ------------------------------------------------------------------ #
    # Clock
    # ------------------------------------------------------------------ #

    def now_ns(self) -> int:
        self._require_alive("fs_engine_now_ns")
        value = ctypes.c_uint64(0)
        self._check("fs_engine_now_ns", self._lib.fs_engine_now_ns(self._handle, ctypes.byref(value)))
        return int(value.value)

    def next_event_ns(self) -> int | None:
        self._require_alive("fs_engine_next_event_ns")
        if self._next_event_cache is None:
            self._check(
                "fs_engine_next_event_ns",
                self._lib.fs_engine_next_event_ns(
                    self._handle, ctypes.byref(self._event_time), ctypes.byref(self._has_event)
                ),
            )
            self._next_event_cache = (self._event_time.value if self._has_event.value else None,)
        return self._next_event_cache[0]

    @property
    def network_revision(self) -> int:
        """Read-only token for invalidating link observations after native mutations."""
        return self._network_revision

    def _invalidate_network(self) -> None:
        self._next_event_cache = None
        self._network_revision += 1

    def _validate_advance(self, time_ns: int) -> None:
        self._require_alive("fs_engine_advance_to_ns")
        if not isinstance(time_ns, int) or isinstance(time_ns, bool) or time_ns < 0:
            raise BridgeError("fs_engine_advance_to_ns", 1, "time must be a non-negative integer")
        _integer(time_ns, 0, UINT64_MAX, "fs_engine_advance_to_ns", "time_ns")

    def advance_to_ns(self, time_ns: int) -> None:
        self._validate_advance(time_ns)
        self._invalidate_network()
        try:
            self._check(
                "fs_engine_advance_to_ns",
                self._lib.fs_engine_advance_to_ns(self._handle, time_ns),
            )
        finally:
            # A legacy callback may have queried the queue during the advance.
            self._next_event_cache = None

    @property
    def supports_completion_batches(self) -> bool:
        return self._advance_batch is not None

    def advance_to_ns_batch(self, time_ns: int) -> None:
        """Deliver native completions in order after the network phase finishes."""
        if self._advance_batch is None:
            self.advance_to_ns(time_ns)
            return
        self._validate_advance(time_ns)
        self._invalidate_network()
        status = self._advance_batch(
            self._handle, time_ns, ctypes.byref(self._completion_span),
            ctypes.byref(self._completion_count), ctypes.byref(self._event_time),
            ctypes.byref(self._has_event),
        )
        error = self._last_error() if status != FS_OK else None
        if status == FS_OK:
            self._next_event_cache = (self._event_time.value if self._has_event.value else None,)
        for index in range(self._completion_count.value):
            record = self._completion_span[index]
            self._on_completion(None, record.flow_id, record.finish_ns)
        if error is not None:
            raise BridgeError("fs_engine_advance_to_ns", status, error)

    # ------------------------------------------------------------------ #
    # Flows
    # ------------------------------------------------------------------ #

    def submit_flow(
        self,
        flow_id: int,
        src: int,
        dst: int,
        bytes_: int,
        *,
        tag: int = 0,
        kv: bool = False,
        ep_operation: int | None = None,
    ) -> None:
        self._require_alive("fs_flow_submit")
        spec = _FlowSpec(*self._flow_fields(flow_id, src, dst, bytes_, tag))
        self._invalidate_network()
        if ep_operation is not None:
            accepted = ctypes.c_size_t()
            status = self._submit_ep(ctypes.byref(spec), 1, kv, ep_operation, accepted)
        else:
            submit = self._submit_kv if kv and self.supports_kv_observation else self._lib.fs_flow_submit
            status = submit(self._handle, ctypes.byref(spec))
        self._check("fs_flow_submit", status)
        type(self)._TOTALS["submitted"] += 1

    def _submit_ep(self, specs: Any, count: int, kv: bool, operation: int, accepted: Any) -> int:
        if kv:
            raise BridgeError("fs_flow_submit_classified_batch", 1, "a flow cannot be both EP and KV")
        _integer(operation, 1, UINT64_MAX, "fs_flow_submit_classified_batch", "EP operation ID")
        if self._submit_classified is None:
            raise BridgeError("fs_flow_submit_classified_batch", 2, "classified submit is unavailable")
        return self._submit_classified(self._handle, specs, count, 2, operation, ctypes.byref(accepted))

    @staticmethod
    def _flow_fields(flow_id: int, src: int, dst: int, bytes_: int, tag: int) -> tuple[int, ...]:
        if not isinstance(flow_id, int) or isinstance(flow_id, bool) or flow_id <= 0:
            raise BridgeError("fs_flow_submit", 1, "flow_id must be a positive integer")
        if not isinstance(bytes_, int) or isinstance(bytes_, bool) or bytes_ < 0:
            raise BridgeError("fs_flow_submit", 1, "bytes must be a non-negative integer")
        if bytes_ > MAX_EXACT_BYTES:
            raise BridgeError(
                "fs_flow_submit",
                5,
                f"bytes {bytes_} exceed the exact 2^53 range used by flowSim",
            )
        _integer(flow_id, 1, UINT64_MAX, "fs_flow_submit", "flow_id")
        _integer(src, 0, (1 << 32) - 1, "fs_flow_submit", "src")
        _integer(dst, 0, (1 << 32) - 1, "fs_flow_submit", "dst")
        _integer(tag, -(1 << 31), INT32_MAX, "fs_flow_submit", "tag")
        return flow_id, src, dst, bytes_, tag, 0

    @property
    def supports_flow_batches(self) -> bool:
        return self._submit_batch is not None

    def submit_flow_batch(
        self,
        flows: Sequence[tuple[int, int, int, int, int]],
        *,
        kv: bool = False,
        ep_operation: int | None = None,
    ) -> None:
        """Submit ordered (id, source, destination, bytes, tag) records."""
        self._require_alive("fs_flow_submit_batch")
        if self._submit_batch is None:
            raise BridgeError("fs_flow_submit_batch", 2, "batch submit is unavailable")
        specs = (_FlowSpec * len(flows))(*(self._flow_fields(*flow) for flow in flows))
        accepted = ctypes.c_size_t()
        self._invalidate_network()
        if ep_operation is not None:
            status = self._submit_ep(specs, len(flows), kv, ep_operation, accepted)
        else:
            status = self._submit_batch(self._handle, specs, len(flows), bool(kv), ctypes.byref(accepted))
        type(self)._TOTALS["submitted"] += accepted.value
        if status != FS_OK:
            raise FlowBatchError(status, self._last_error(), accepted.value)

    # ------------------------------------------------------------------ #
    # Accounting / lifetime
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        self._require_alive("fs_engine_stats_get")
        raw = _EngineStats()
        self._check(
            "fs_engine_stats_get",
            self._lib.fs_engine_stats_get(self._handle, ctypes.byref(raw)),
        )
        return {field: int(getattr(raw, field)) for field, _ in raw._fields_}

    def observe_link(self, src: int, dst: int) -> dict:
        """Read-only snapshot of one directed link; never advances the engine."""

        self._require_alive("fs_engine_observe_link")
        raw = _LinkObservation()
        self._check(
            "fs_engine_observe_link",
            self._lib.fs_engine_observe_link(self._handle, int(src), int(dst), ctypes.byref(raw)),
        )
        return {field: int(getattr(raw, field)) for field, _ in raw._fields_}

    @property
    def supports_kv_observation(self) -> bool:
        return self._submit_kv is not None and self._observe_kv is not None

    def observe_kv_link(self, src: int, dst: int) -> dict:
        """Return the link counters used to protect non-KV traffic."""
        self._require_alive("fs_engine_observe_kv_link")
        if not self.supports_kv_observation:
            raise BridgeError("fs_engine_observe_kv_link", 2, "rebuild the flowSim bridge for KV counters")
        raw = _KvLinkObservation()
        self._check("fs_engine_observe_kv_link", self._observe_kv(self._handle, src, dst, ctypes.byref(raw)))
        return {field: int(getattr(raw, field)) for field, _ in raw._fields_}

    def destroy(self) -> dict:
        """Destroy the engine and return the final stats (including aborted)."""

        if self._destroyed:
            return {"already_destroyed": True}
        raw = _EngineStats()
        self._check(
            "fs_engine_destroy",
            self._lib.fs_engine_destroy(self._handle, ctypes.byref(raw)),
        )
        type(self)._TOTALS["aborted"] += int(raw.aborted)
        self._destroyed = True
        self._handle = None
        return {field: int(getattr(raw, field)) for field, _ in raw._fields_}

    @property
    def abi_version(self) -> int:
        return int(self._lib.fs_bridge_abi_version())

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def started(self) -> bool:
        return self._started

    def __enter__(self) -> "FlowEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._destroyed:
            self.destroy()


def load_default_library(build_root: str | Path) -> Path:
    """Locate ``libflowsim_bridge.so`` inside a flowsim build directory."""

    root = Path(build_root)
    candidates = [
        root / "simai_flowsim" / "libflowsim_bridge.so",
        root / "libflowsim_bridge.so",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SimulationError(
        [
            Diagnostic(
                code=ErrorCode.CONFIG_IO_ERROR,
                path=str(root),
                message="libflowsim_bridge.so not found in the build directory",
                detail="expected <build>/simai_flowsim/libflowsim_bridge.so",
            )
        ]
    )
