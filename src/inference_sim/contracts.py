"""Identity, unit, event, timeout and error contracts for inference_sim.

Stage A scope
-------------
This module is the single source of truth for:

* time/byte/bandwidth units and their fixed conversion rules,
* stable identities (request, instance, node, gpu, rank, batch, communicator,
  operation, layer, kv block, flow) and the registry that guarantees global
  uniqueness,
* event kinds, their fixed same-tick class order, and the immutable event
  record shape,
* timeout semantics,
* structured error diagnostics used by configuration, contracts and metrics.

Nothing in this module advances simulated time or mutates simulation state; the
event *log* lives in :mod:`inference_sim.metrics.eventlog` and is append-only.

Unit rules (mirrored in ``docs/inference/development_rules.md``)
----------------------------------------------------------------
* Internal time is signed 64-bit integer nanoseconds, ``0 <= t <= 2**63 - 1``.
* Internal sizes are unsigned 64-bit integer bytes, ``0 <= n <= 2**64 - 1``.
* Bandwidth uses directed decimal units: 1 Gbps = 1e9 bit/s, therefore
  ``bytes_per_ns = gbps / 8`` (8 Gbps is exactly 1 byte/ns).
* User-facing decimal time values are converted with
  ``Decimal(str(value)) * factor`` and ``ROUND_HALF_UP``; conversion happens at
  the configuration boundary only, never inside the simulation kernel.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum, IntEnum
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "NS_PER_US",
    "NS_PER_MS",
    "NS_PER_S",
    "MAX_TIME_NS",
    "MAX_BYTES",
    "BYTES_PER_KIB",
    "BYTES_PER_MIB",
    "BYTES_PER_GIB",
    "TIME_UNIT_FACTORS",
    "DTYPE_NBYTES",
    "ErrorCode",
    "Diagnostic",
    "SimulationError",
    "IdentityKind",
    "Identity",
    "IdentityRegistry",
    "request_id",
    "instance_id",
    "node_id",
    "gpu_id",
    "rank_id",
    "batch_id",
    "communicator_id",
    "operation_id",
    "layer_id",
    "kv_block_id",
    "flow_id",
    "validate_ns",
    "validate_bytes",
    "time_to_ns",
    "ns_to_time",
    "bytes_per_ns_from_gbps",
    "gbps_from_bytes_per_ns",
    "dtype_nbytes",
    "kv_bytes_per_token",
    "EventClass",
    "EventKind",
    "TERMINAL_EVENT_KINDS",
    "event_class_of",
    "EventRecord",
    "tick_order",
    "TimeoutContract",
    "Timeouts",
]

# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #

NS_PER_US = 1_000
NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
MAX_TIME_NS = 2**63 - 1
MAX_BYTES = 2**64 - 1

BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3

TIME_UNIT_FACTORS: Mapping[str, int] = MappingProxyType(
    {"ns": 1, "us": NS_PER_US, "ms": NS_PER_MS, "s": NS_PER_S}
)

#: Element widths for the dtypes accepted by configuration. ``fp8_*`` and
#: ``int8`` are single byte; nothing narrower is assumed.
DTYPE_NBYTES: Mapping[str, int] = MappingProxyType(
    {
        "fp32": 4,
        "fp16": 2,
        "bf16": 2,
        "fp8_e4m3": 1,
        "fp8_e5m2": 1,
        "int8": 1,
    }
)

_GBPS_TO_BYTES_PER_NS = Decimal("0.125")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ErrorCode(str, Enum):
    """Stable machine-readable diagnostic codes.

    Prefixes: ``CONFIG_`` configuration, ``CONTRACT_`` contracts/units/events,
    ``CLUSTER_`` deployment mapping, ``COMM_`` collective communication,
    ``EXEC_`` layer execution, ``RES_`` capacity ledger, ``KV_`` KV directory,
    ``REQ_`` request lifecycle, ``NET_`` network observation and gating,
    ``METRICS_`` recording and accounting.
    """

    CONFIG_INVALID_DOCUMENT = "CONFIG_INVALID_DOCUMENT"
    CONFIG_MISSING_FIELD = "CONFIG_MISSING_FIELD"
    CONFIG_INVALID_TYPE = "CONFIG_INVALID_TYPE"
    CONFIG_INVALID_UNIT = "CONFIG_INVALID_UNIT"
    CONFIG_OUT_OF_RANGE = "CONFIG_OUT_OF_RANGE"
    CONFIG_DUPLICATE_ID = "CONFIG_DUPLICATE_ID"
    CONFIG_UNRESOLVED_REFERENCE = "CONFIG_UNRESOLVED_REFERENCE"
    CONFIG_UNSUPPORTED_FEATURE = "CONFIG_UNSUPPORTED_FEATURE"
    CONFIG_UNSUPPORTED_SCHEMA_VERSION = "CONFIG_UNSUPPORTED_SCHEMA_VERSION"
    CONFIG_IO_ERROR = "CONFIG_IO_ERROR"

    CONTRACT_INVALID_IDENTITY = "CONTRACT_INVALID_IDENTITY"
    CONTRACT_DUPLICATE_IDENTITY = "CONTRACT_DUPLICATE_IDENTITY"
    CONTRACT_INVALID_VALUE = "CONTRACT_INVALID_VALUE"
    CONTRACT_TIME_ROLLBACK = "CONTRACT_TIME_ROLLBACK"
    CONTRACT_CAUSAL_LOOP = "CONTRACT_CAUSAL_LOOP"
    CONTRACT_OVERFLOW = "CONTRACT_OVERFLOW"
    CONTRACT_INVALID_EVENT = "CONTRACT_INVALID_EVENT"

    CLUSTER_UNREACHABLE = "CLUSTER_UNREACHABLE"
    CLUSTER_PARALLEL = "CLUSTER_PARALLEL"
    CLUSTER_KV_SHARDING = "CLUSTER_KV_SHARDING"
    CLUSTER_UNSUPPORTED_SHARING = "CLUSTER_UNSUPPORTED_SHARING"
    CLUSTER_INVALID_REFERENCE = "CLUSTER_INVALID_REFERENCE"

    COMM_UNSUPPORTED_GROUP = "COMM_UNSUPPORTED_GROUP"
    COMM_INVALID_RANK = "COMM_INVALID_RANK"
    COMM_OPERATION_INVALID = "COMM_OPERATION_INVALID"
    COMM_TAG_EXHAUSTED = "COMM_TAG_EXHAUSTED"

    EXEC_INVALID_BATCH = "EXEC_INVALID_BATCH"
    EXEC_INVALID_PROFILE = "EXEC_INVALID_PROFILE"
    EXEC_INVALID_PLAN = "EXEC_INVALID_PLAN"
    EXEC_UNSUPPORTED_OVERLAP = "EXEC_UNSUPPORTED_OVERLAP"
    EXEC_OVERFLOW = "EXEC_OVERFLOW"

    RES_EXCEEDED = "RES_EXCEEDED"
    RES_INVALID = "RES_INVALID"
    RES_UNKNOWN_RESERVATION = "RES_UNKNOWN_RESERVATION"
    RES_INVALID_TRANSITION = "RES_INVALID_TRANSITION"
    RES_UNDERFLOW = "RES_UNDERFLOW"

    KV_INVALID_OBJECT = "KV_INVALID_OBJECT"
    KV_DUPLICATE_OBJECT = "KV_DUPLICATE_OBJECT"
    KV_UNKNOWN_OBJECT = "KV_UNKNOWN_OBJECT"
    KV_INVALID_STATE = "KV_INVALID_STATE"
    KV_READ_BUSY = "KV_READ_BUSY"

    REQ_UNKNOWN_BINDING = "REQ_UNKNOWN_BINDING"
    REQ_INVALID_TRANSITION = "REQ_INVALID_TRANSITION"
    REQ_DUPLICATE = "REQ_DUPLICATE"
    REQ_INCOMPATIBLE_LAYOUT = "REQ_INCOMPATIBLE_LAYOUT"
    REQ_INCOMPLETE = "REQ_INCOMPLETE"

    NET_INVALID_PATH = "NET_INVALID_PATH"
    NET_INVALID_POLICY = "NET_INVALID_POLICY"
    NET_DUPLICATE_BLOCK = "NET_DUPLICATE_BLOCK"
    NET_UNKNOWN_BLOCK = "NET_UNKNOWN_BLOCK"

    PRED_INVALID_CANDIDATE = "PRED_INVALID_CANDIDATE"
    PRED_SNAPSHOT_MISMATCH = "PRED_SNAPSHOT_MISMATCH"
    PRED_UNSUPPORTED_PLAN = "PRED_UNSUPPORTED_PLAN"

    SCHED_INVALID_STATE = "SCHED_INVALID_STATE"
    SCHED_INVALID_PLAN = "SCHED_INVALID_PLAN"

    METRICS_DUPLICATE_CASE = "METRICS_DUPLICATE_CASE"
    METRICS_UNKNOWN_CASE = "METRICS_UNKNOWN_CASE"
    METRICS_COUNT_MISMATCH = "METRICS_COUNT_MISMATCH"


@dataclass(frozen=True)
class Diagnostic:
    """A single structured problem report.

    ``path`` points at the offending element using ``a.b[0].c`` notation so a
    user can locate the problem in the input document without guessing.
    """

    code: ErrorCode
    path: str
    message: str
    detail: str = ""

    def as_dict(self) -> dict:
        out = {
            "code": self.code.value,
            "path": self.path,
            "message": self.message,
        }
        if self.detail:
            out["detail"] = self.detail
        return out

    def __str__(self) -> str:  # pragma: no cover - formatting helper
        suffix = f" ({self.detail})" if self.detail else ""
        return f"[{self.code.value}] {self.path}: {self.message}{suffix}"


class SimulationError(Exception):
    """Raised when one or more diagnostics make an operation impossible.

    Configuration loading accumulates *all* diagnostics before raising so the
    caller can report the complete problem set instead of one error per run.
    """

    def __init__(self, diagnostics: Sequence[Diagnostic], *, context: str = "") -> None:
        diagnostics = tuple(diagnostics)
        if not diagnostics:
            raise ValueError("SimulationError requires at least one diagnostic")
        self.diagnostics = diagnostics
        self.context = context
        first = diagnostics[0]
        prefix = f"{context}: " if context else ""
        summary = f"{prefix}{first}"
        if len(diagnostics) > 1:
            summary += f" (+{len(diagnostics) - 1} more)"
        super().__init__(summary)

    @property
    def codes(self) -> tuple[ErrorCode, ...]:
        return tuple(d.code for d in self.diagnostics)

    def as_dict(self) -> dict:
        return {
            "context": self.context,
            "diagnostics": [d.as_dict() for d in self.diagnostics],
        }


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


# --------------------------------------------------------------------------- #
# Identities
# --------------------------------------------------------------------------- #


class IdentityKind(str, Enum):
    REQUEST = "request"
    INSTANCE = "instance"
    NODE = "node"
    GPU = "gpu"
    RANK = "rank"
    BATCH = "batch"
    COMMUNICATOR = "communicator"
    OPERATION = "operation"
    LAYER = "layer"
    KV_BLOCK = "kv_block"
    FLOW = "flow"


_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/#@-]{0,191}$")


@dataclass(frozen=True, order=True)
class Identity:
    """A stable, globally unique identity of one simulation object.

    ``value`` must not encode the identity's *location*: a local rank is never
    an identity by itself, because two instances may both own ``rank 0``.  Use
    :func:`rank_id` to build ``instance/r<rank>`` values instead.
    """

    kind: IdentityKind
    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, IdentityKind):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        "identity.kind",
                        "identity kind must be an IdentityKind",
                        f"got {type(self.kind).__name__}",
                    )
                ]
            )
        if not isinstance(self.value, str):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        "identity.value",
                        "identity value must be a string",
                        f"got {type(self.value).__name__}",
                    )
                ]
            )
        if not _ID_RE.match(self.value):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        "identity.value",
                        "identity value must match [A-Za-z0-9][A-Za-z0-9_.:/#@-]{0,191}",
                        f"got {self.value!r}",
                    )
                ]
            )

    def __str__(self) -> str:  # pragma: no cover - formatting helper
        return self.token

    @property
    def token(self) -> str:
        """Wire form used in JSONL records: ``kind:value``."""

        return f"{self.kind.value}:{self.value}"

    @classmethod
    def parse(cls, token: str) -> "Identity":
        if not isinstance(token, str) or ":" not in token:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        "identity",
                        "identity token must be 'kind:value'",
                        f"got {token!r}",
                    )
                ]
            )
        kind_text, _, value = token.partition(":")
        try:
            kind = IdentityKind(kind_text)
        except ValueError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        "identity.kind",
                        "unknown identity kind",
                        f"got {kind_text!r}",
                    )
                ]
            ) from exc
        return cls(kind, value)


def _make(kind: IdentityKind, value: str | int) -> Identity:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_IDENTITY,
                    "identity.value",
                    "identity value must be a string or integer",
                    f"got {type(value).__name__}",
                )
            ]
        )
    return Identity(kind, str(value))


def request_id(value: str | int) -> Identity:
    return _make(IdentityKind.REQUEST, value)


def instance_id(value: str | int) -> Identity:
    return _make(IdentityKind.INSTANCE, value)


def node_id(value: str | int) -> Identity:
    return _make(IdentityKind.NODE, value)


def gpu_id(node: str, index: int) -> Identity:
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_IDENTITY,
                    "gpu.index",
                    "gpu index must be a non-negative integer",
                    f"got {index!r}",
                )
            ]
        )
    return Identity(IdentityKind.GPU, f"{node}/gpu{index}")


def rank_id(instance: Identity, local_rank: int) -> Identity:
    """Composite rank identity: instance-qualified, never bare local rank."""

    if instance.kind is not IdentityKind.INSTANCE:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_IDENTITY,
                    "rank.instance",
                    "rank identity requires an instance identity",
                    f"got {instance.kind.value}",
                )
            ]
        )
    if isinstance(local_rank, bool) or not isinstance(local_rank, int) or local_rank < 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_IDENTITY,
                    "rank.local_rank",
                    "local rank must be a non-negative integer",
                    f"got {local_rank!r}",
                )
            ]
        )
    return Identity(IdentityKind.RANK, f"{instance.value}/r{local_rank}")


def batch_id(value: str | int) -> Identity:
    return _make(IdentityKind.BATCH, value)


def communicator_id(value: str | int) -> Identity:
    return _make(IdentityKind.COMMUNICATOR, value)


def operation_id(value: str | int) -> Identity:
    return _make(IdentityKind.OPERATION, value)


def layer_id(value: str | int) -> Identity:
    return _make(IdentityKind.LAYER, value)


def kv_block_id(value: str | int) -> Identity:
    return _make(IdentityKind.KV_BLOCK, value)


def flow_id(value: str | int) -> Identity:
    return _make(IdentityKind.FLOW, value)


class IdentityRegistry:
    """Assigns a dense native index to every interned identity.

    Later stages need a 31-bit integer per object when crossing into C++; the
    registry is the only place that mapping is created.  Re-interning the same
    identity is an error (not a silent no-op) because duplicate registration is
    exactly the bug this registry exists to catch.
    """

    def __init__(self, *, max_index: int = 2**31 - 1) -> None:
        self._max_index = max_index
        self._index: dict[Identity, int] = {}

    def intern(self, identity: Identity, *, path: str = "identity") -> int:
        if not isinstance(identity, Identity):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        path,
                        "registry accepts Identity objects only",
                        f"got {type(identity).__name__}",
                    )
                ]
            )
        if identity in self._index:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_DUPLICATE_IDENTITY,
                        path,
                        "identity registered twice",
                        f"{identity.token} already has index {self._index[identity]}",
                    )
                ]
            )
        index = len(self._index)
        if index > self._max_index:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_OVERFLOW,
                        path,
                        "identity index exceeds native 31-bit range",
                        f"limit {self._max_index}",
                    )
                ]
            )
        self._index[identity] = index
        return index

    def index_of(self, identity: Identity) -> int:
        try:
            return self._index[identity]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_IDENTITY,
                        "identity",
                        "identity is not registered",
                        identity.token,
                    )
                ]
            ) from exc

    @property
    def identities(self) -> tuple[Identity, ...]:
        return tuple(self._index)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._index)

    def __contains__(self, identity: object) -> bool:  # pragma: no cover - trivial
        return identity in self._index


# --------------------------------------------------------------------------- #
# Unit validation and conversion
# --------------------------------------------------------------------------- #


def validate_ns(value: Any, *, path: str = "time_ns") -> int:
    """Return ``value`` as ``int`` after checking the 64-bit time domain."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_VALUE,
                    path,
                    "time must be an integer number of nanoseconds",
                    f"got {type(value).__name__}",
                )
            ]
        )
    if value < 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_OVERFLOW,
                    path,
                    "time must not be negative",
                    f"got {value}",
                )
            ]
        )
    if value > MAX_TIME_NS:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_OVERFLOW,
                    path,
                    "time exceeds signed 64-bit nanosecond range",
                    f"got {value}, max {MAX_TIME_NS}",
                )
            ]
        )
    return value


def validate_bytes(value: Any, *, path: str = "bytes") -> int:
    """Return ``value`` as ``int`` after checking the unsigned 64-bit domain."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_VALUE,
                    path,
                    "size must be an integer number of bytes",
                    f"got {type(value).__name__}",
                )
            ]
        )
    if value < 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_OVERFLOW,
                    path,
                    "size must not be negative",
                    f"got {value}",
                )
            ]
        )
    if value > MAX_BYTES:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_OVERFLOW,
                    path,
                    "size exceeds unsigned 64-bit byte range",
                    f"got {value}, max {MAX_BYTES}",
                )
            ]
        )
    return value


def _decimal(value: Any, *, path: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_INVALID_TYPE,
                    path,
                    "value must be a number",
                    f"got {type(value).__name__}",
                )
            ]
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    path,
                    "value must be finite",
                    f"got {value!r}",
                )
            ]
        )
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:  # pragma: no cover - defensive
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_INVALID_TYPE,
                    path,
                    "value cannot be interpreted as a decimal number",
                    f"got {value!r}",
                )
            ]
        ) from exc


def time_to_ns(value: Any, unit: str, *, path: str = "time") -> int:
    """Convert a user-facing decimal time to integer nanoseconds.

    Fixed rule: multiply by the unit factor, then round half up.  Floats are
    first rendered through ``str`` so ``0.1`` means decimal 0.1, not the
    nearest binary double.
    """

    if not isinstance(unit, str) or unit not in TIME_UNIT_FACTORS:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_INVALID_UNIT,
                    f"{path}.unit",
                    "unsupported time unit",
                    f"got {unit!r}; allowed {sorted(TIME_UNIT_FACTORS)}",
                )
            ]
        )
    decimal_value = _decimal(value, path=path)
    if decimal_value < 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    path,
                    "time must not be negative",
                    f"got {value!r} {unit}",
                )
            ]
        )
    ns_decimal = decimal_value * TIME_UNIT_FACTORS[unit]
    ns = int(ns_decimal.to_integral_value(rounding=ROUND_HALF_UP))
    try:
        return validate_ns(ns, path=path)
    except SimulationError as exc:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    path,
                    "converted time exceeds the supported range",
                    f"{value!r} {unit} -> {ns} ns",
                )
            ]
        ) from exc


def ns_to_time(ns: int, unit: str) -> Decimal:
    """Exact inverse conversion used for reporting only."""

    if unit not in TIME_UNIT_FACTORS:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_INVALID_UNIT,
                    "time.unit",
                    "unsupported time unit",
                    f"got {unit!r}; allowed {sorted(TIME_UNIT_FACTORS)}",
                )
            ]
        )
    return Decimal(validate_ns(ns, path="time_ns")) / TIME_UNIT_FACTORS[unit]


def bytes_per_ns_from_gbps(gbps: Any, *, path: str = "bandwidth_gbps") -> Decimal:
    """Directed decimal bandwidth in bytes per nanosecond.

    ``8 Gbps`` maps to exactly ``Decimal("1")``; no binary float is used.
    """

    value = _decimal(gbps, path=path)
    if value <= 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    path,
                    "bandwidth must be positive",
                    f"got {gbps!r} Gbps",
                )
            ]
        )
    return value * _GBPS_TO_BYTES_PER_NS


def gbps_from_bytes_per_ns(bytes_per_ns: Any, *, path: str = "bytes_per_ns") -> Decimal:
    value = _decimal(bytes_per_ns, path=path)
    if value <= 0:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_OUT_OF_RANGE,
                    path,
                    "bandwidth must be positive",
                    f"got {bytes_per_ns!r} byte/ns",
                )
            ]
        )
    return value / _GBPS_TO_BYTES_PER_NS


def dtype_nbytes(dtype: str) -> int:
    try:
        return DTYPE_NBYTES[dtype]
    except KeyError as exc:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONFIG_INVALID_TYPE,
                    "dtype",
                    "unsupported dtype",
                    f"got {dtype!r}; allowed {sorted(DTYPE_NBYTES)}",
                )
            ]
        ) from exc


def kv_bytes_per_token(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: str,
    kv_dtype: str | None = None,
    path: str = "kv",
) -> int:
    """KV bytes for one token kept for both K and V.

    ``2 (K and V) * layers * kv_heads * head_dim * element_bytes``.  The
    tensor-parallel split is applied later by the KV directory, which divides by
    the actual shard layout; this function returns the unsharded per-token size.
    """

    for name, value in (
        ("num_layers", num_layers),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONFIG_OUT_OF_RANGE,
                        f"{path}.{name}",
                        "value must be a positive integer",
                        f"got {value!r}",
                    )
                ]
            )
    element_bytes = dtype_nbytes(kv_dtype or dtype)
    total = 2 * num_layers * num_kv_heads * head_dim * element_bytes
    try:
        return validate_bytes(total, path=f"{path}.bytes_per_token")
    except SimulationError as exc:  # pragma: no cover - only for absurd models
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_OVERFLOW,
                    f"{path}.bytes_per_token",
                    "per-token KV size exceeds the supported byte range",
                    f"got {total}",
                )
            ]
        ) from exc


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #


class EventClass(IntEnum):
    """Same-tick processing class, in processing order.

    A tick is drained to a fixpoint: existing events are processed
    ``SETTLE -> READY -> DECIDE``; events produced during the tick are appended
    and processed by the same rule.  The log therefore stores *processing*
    order, not a re-sorted view.
    """

    SETTLE = 0
    READY = 1
    DECIDE = 2


class EventKind(str, Enum):
    RUN_START = "run_start"
    RUN_END = "run_end"

    REQUEST_ARRIVAL = "request_arrival"
    BINDING_COMMIT = "binding_commit"
    BATCH_START = "batch_start"
    COMPUTE_COMPLETE = "compute_complete"
    COLLECTIVE_SUBMIT = "collective_submit"
    COLLECTIVE_COMPLETE = "collective_complete"
    LAYER_READY = "layer_ready"
    LAYER_KV_READY = "layer_kv_ready"
    KV_TRANSFER_START = "kv_transfer_start"
    KV_TRANSFER_COMPLETE = "kv_transfer_complete"
    DECODE_READY = "decode_ready"
    TOKEN_EMIT = "token_emit"
    REQUEST_FINISH = "request_finish"
    REQUEST_CANCEL = "request_cancel"
    TIMEOUT = "timeout"

    FLOW_SUBMIT = "flow_submit"
    FLOW_COMPLETE = "flow_complete"

    RESOURCE_RESERVE = "resource_reserve"
    RESOURCE_COMMIT = "resource_commit"
    RESOURCE_RELEASE = "resource_release"
    RESOURCE_READY = "resource_ready"


_EVENT_CLASS: Mapping[EventKind, EventClass] = MappingProxyType(
    {
        EventKind.RUN_START: EventClass.READY,
        EventKind.RUN_END: EventClass.SETTLE,
        EventKind.REQUEST_ARRIVAL: EventClass.READY,
        EventKind.BINDING_COMMIT: EventClass.DECIDE,
        EventKind.BATCH_START: EventClass.DECIDE,
        EventKind.COMPUTE_COMPLETE: EventClass.SETTLE,
        EventKind.COLLECTIVE_SUBMIT: EventClass.DECIDE,
        EventKind.COLLECTIVE_COMPLETE: EventClass.SETTLE,
        EventKind.LAYER_READY: EventClass.READY,
        EventKind.LAYER_KV_READY: EventClass.READY,
        EventKind.KV_TRANSFER_START: EventClass.DECIDE,
        EventKind.KV_TRANSFER_COMPLETE: EventClass.SETTLE,
        EventKind.DECODE_READY: EventClass.READY,
        EventKind.TOKEN_EMIT: EventClass.SETTLE,
        EventKind.REQUEST_FINISH: EventClass.SETTLE,
        EventKind.REQUEST_CANCEL: EventClass.SETTLE,
        EventKind.TIMEOUT: EventClass.READY,
        EventKind.FLOW_SUBMIT: EventClass.DECIDE,
        EventKind.FLOW_COMPLETE: EventClass.SETTLE,
        EventKind.RESOURCE_RESERVE: EventClass.DECIDE,
        EventKind.RESOURCE_COMMIT: EventClass.DECIDE,
        EventKind.RESOURCE_RELEASE: EventClass.SETTLE,
        EventKind.RESOURCE_READY: EventClass.READY,
    }
)

#: Events that terminate a request.  Exactly one may appear per request.
TERMINAL_EVENT_KINDS = frozenset(
    {EventKind.REQUEST_FINISH, EventKind.REQUEST_CANCEL, EventKind.TIMEOUT}
)

_REQUIRED_IDENTITY: Mapping[EventKind, tuple[str, IdentityKind]] = MappingProxyType(
    {
        EventKind.REQUEST_ARRIVAL: ("request", IdentityKind.REQUEST),
        EventKind.REQUEST_FINISH: ("request", IdentityKind.REQUEST),
        EventKind.REQUEST_CANCEL: ("request", IdentityKind.REQUEST),
        EventKind.TIMEOUT: ("request", IdentityKind.REQUEST),
        EventKind.BINDING_COMMIT: ("request", IdentityKind.REQUEST),
        EventKind.BATCH_START: ("batch", IdentityKind.BATCH),
        EventKind.COMPUTE_COMPLETE: ("batch", IdentityKind.BATCH),
        EventKind.COLLECTIVE_SUBMIT: ("operation", IdentityKind.OPERATION),
        EventKind.COLLECTIVE_COMPLETE: ("operation", IdentityKind.OPERATION),
        EventKind.LAYER_READY: ("layer", IdentityKind.LAYER),
        EventKind.LAYER_KV_READY: ("kv_block", IdentityKind.KV_BLOCK),
        EventKind.KV_TRANSFER_START: ("kv_block", IdentityKind.KV_BLOCK),
        EventKind.KV_TRANSFER_COMPLETE: ("kv_block", IdentityKind.KV_BLOCK),
        EventKind.DECODE_READY: ("request", IdentityKind.REQUEST),
        EventKind.TOKEN_EMIT: ("request", IdentityKind.REQUEST),
        EventKind.FLOW_SUBMIT: ("flow", IdentityKind.FLOW),
        EventKind.FLOW_COMPLETE: ("flow", IdentityKind.FLOW),
    }
)


def event_class_of(kind: EventKind) -> EventClass:
    try:
        return _EVENT_CLASS[kind]
    except KeyError as exc:  # pragma: no cover - enum completeness guard
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_EVENT,
                    "event.kind",
                    "event kind has no same-tick class",
                    f"got {kind!r}",
                )
            ]
        ) from exc


def _freeze(value: Any, *, path: str) -> Any:
    """Validate JSON-safety and return an immutable snapshot."""

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        path,
                        "event payload floats must be finite",
                        f"got {value!r}",
                    )
                ]
            )
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, path=f"{path}[{i}]") for i, item in enumerate(value))
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.CONTRACT_INVALID_EVENT,
                            path,
                            "event payload keys must be strings",
                            f"got {type(key).__name__}",
                        )
                    ]
                )
            out[key] = _freeze(item, path=f"{path}.{key}")
        return MappingProxyType(out)
    raise SimulationError(
        [
            _diag(
                ErrorCode.CONTRACT_INVALID_EVENT,
                path,
                "event payload must be JSON-serialisable",
                f"got {type(value).__name__}",
            )
        ]
    )


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True, eq=True)
class EventRecord:
    """One immutable event record.

    ``seq`` is assigned by the log and is strictly increasing across the run;
    it is also the stable tie-breaker inside an :class:`EventClass` at the same
    simulated time.
    """

    seq: int
    sim_time_ns: int
    kind: EventKind
    payload: Mapping[str, Any] = field(default_factory=dict)
    request: Identity | None = None
    instance: Identity | None = None
    flow: Identity | None = None
    operation: Identity | None = None
    layer: Identity | None = None
    kv_block: Identity | None = None
    batch: Identity | None = None
    cause_seq: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EventKind):
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "event.kind",
                        "event kind must be an EventKind",
                        f"got {type(self.kind).__name__}",
                    )
                ]
            )
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "event.seq",
                        "event sequence must be a non-negative integer",
                        f"got {self.seq!r}",
                    )
                ]
            )
        try:
            validate_ns(self.sim_time_ns, path="event.sim_time_ns")
        except SimulationError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "event.sim_time_ns",
                        "invalid event timestamp",
                        str(exc),
                    )
                ]
            ) from exc

        if self.cause_seq is not None:
            if not isinstance(self.cause_seq, int) or self.cause_seq < 0:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.CONTRACT_INVALID_EVENT,
                            "event.cause_seq",
                            "cause sequence must be a non-negative integer",
                            f"got {self.cause_seq!r}",
                        )
                    ]
                )
            if self.cause_seq >= self.seq:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.CONTRACT_INVALID_EVENT,
                            "event.cause_seq",
                            "cause must precede the event it explains",
                            f"cause {self.cause_seq} >= seq {self.seq}",
                        )
                    ]
                )

        for attr in ("request", "instance", "flow", "operation", "layer", "kv_block", "batch"):
            value = getattr(self, attr)
            if value is not None and not isinstance(value, Identity):
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.CONTRACT_INVALID_EVENT,
                            f"event.{attr}",
                            "identity field must be an Identity or None",
                            f"got {type(value).__name__}",
                        )
                    ]
                )

        required = _REQUIRED_IDENTITY.get(self.kind)
        if required is not None:
            attr, kind = required
            value = getattr(self, attr)
            if value is None:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.CONTRACT_INVALID_EVENT,
                            f"event.{attr}",
                            f"{self.kind.value} requires a {kind.value} identity",
                        )
                    ]
                )
            if value.kind is not kind:
                raise SimulationError(
                    [
                        _diag(
                            ErrorCode.CONTRACT_INVALID_EVENT,
                            f"event.{attr}",
                            f"{self.kind.value} requires a {kind.value} identity",
                            f"got {value.kind.value}",
                        )
                    ]
                )

        object.__setattr__(self, "payload", _freeze(self.payload, path="event.payload"))

    def __hash__(self) -> int:
        return hash((self.seq, self.sim_time_ns, self.kind))

    @property
    def event_class(self) -> EventClass:
        return event_class_of(self.kind)

    @property
    def order_key(self) -> tuple[int, int, int]:
        return (self.sim_time_ns, int(self.event_class), self.seq)

    def as_dict(self) -> dict:
        out: dict[str, Any] = {
            "seq": self.seq,
            "sim_time_ns": self.sim_time_ns,
            "kind": self.kind.value,
            "event_class": self.event_class.name,
            "payload": _thaw(self.payload),
        }
        for attr in ("request", "instance", "flow", "operation", "layer", "kv_block", "batch"):
            value: Identity | None = getattr(self, attr)
            if value is not None:
                out[attr] = value.token
        if self.cause_seq is not None:
            out["cause_seq"] = self.cause_seq
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EventRecord":
        def ident(name: str) -> Identity | None:
            raw = data.get(name)
            return None if raw is None else Identity.parse(str(raw))

        expected = {"seq", "sim_time_ns", "kind", "event_class", "payload", "cause_seq"}
        expected |= {"request", "instance", "flow", "operation", "layer", "kv_block", "batch"}
        unknown = sorted(set(data) - expected)
        if unknown:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "event",
                        "unknown field in serialised event",
                        ", ".join(unknown),
                    )
                ]
            )
        try:
            kind = EventKind(str(data["kind"]))
        except ValueError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "event.kind",
                        "unknown event kind",
                        f"got {data.get('kind')!r}",
                    )
                ]
            ) from exc
        record = cls(
            seq=int(data["seq"]),
            sim_time_ns=int(data["sim_time_ns"]),
            kind=kind,
            payload=data.get("payload") or {},
            request=ident("request"),
            instance=ident("instance"),
            flow=ident("flow"),
            operation=ident("operation"),
            layer=ident("layer"),
            kv_block=ident("kv_block"),
            batch=ident("batch"),
            cause_seq=data.get("cause_seq"),
        )
        declared_class = data.get("event_class")
        if declared_class is not None and declared_class != record.event_class.name:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "event.event_class",
                        "serialised event class disagrees with its kind",
                        f"{declared_class} != {record.event_class.name}",
                    )
                ]
            )
        return record


def tick_order(records: Iterable[EventRecord]) -> list[EventRecord]:
    """Stable same-tick processing order: class first, then sequence.

    Only meaningful for records sharing one ``sim_time_ns``; mixing times is a
    programming error, so this helper refuses instead of silently reordering
    across ticks.
    """

    items = list(records)
    if not items:
        return []
    timestamps = {item.sim_time_ns for item in items}
    if len(timestamps) != 1:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.CONTRACT_INVALID_EVENT,
                    "event.sim_time_ns",
                    "tick_order requires events from exactly one tick",
                    f"got {sorted(timestamps)}",
                )
            ]
        )
    return sorted(items, key=lambda item: (int(item.event_class), item.seq))


# --------------------------------------------------------------------------- #
# Timeouts
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TimeoutContract:
    """Deadline semantics for one request.

    The deadline event is a ``READY`` class event at ``deadline_ns``; a
    completion at exactly ``deadline_ns`` is a ``SETTLE`` event and therefore
    wins the tie.  Expiry is ``completion is None or completion > deadline``.
    """

    request: Identity
    deadline_ns: int

    def __post_init__(self) -> None:
        if self.request.kind is not IdentityKind.REQUEST:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "timeout.request",
                        "timeout must reference a request identity",
                        f"got {self.request.kind.value}",
                    )
                ]
            )
        validate_ns(self.deadline_ns, path="timeout.deadline_ns")

    def is_expired(self, completion_ns: int | None) -> bool:
        if completion_ns is None:
            return True
        validate_ns(completion_ns, path="timeout.completion_ns")
        return completion_ns > self.deadline_ns

    def verdict(self, completion_ns: int | None) -> str:
        return "timed_out" if self.is_expired(completion_ns) else "completed"


class Timeouts:
    """Registry of per-request deadline contracts (no state mutation)."""

    def __init__(self) -> None:
        self._contracts: dict[Identity, TimeoutContract] = {}

    def add(self, contract: TimeoutContract) -> None:
        if contract.request in self._contracts:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_DUPLICATE_IDENTITY,
                        "timeout.request",
                        "timeout contract registered twice",
                        contract.request.token,
                    )
                ]
            )
        self._contracts[contract.request] = contract

    def get(self, request: Identity) -> TimeoutContract:
        try:
            return self._contracts[request]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.CONTRACT_INVALID_EVENT,
                        "timeout.request",
                        "request has no timeout contract",
                        request.token,
                    )
                ]
            ) from exc

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._contracts)

    def __contains__(self, request: object) -> bool:  # pragma: no cover - trivial
        return request in self._contracts
