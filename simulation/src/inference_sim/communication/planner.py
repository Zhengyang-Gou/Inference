"""ctypes adapter for the SimCCL planner ABI (``libsimccl_plan.so``).

The planner is the only component that decides *how* a collective decomposes
into point-to-point flows. It owns no network state and no simulated time.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

from ..contracts import Diagnostic, ErrorCode, SimulationError

__all__ = [
    "SC_PLAN_ABI_VERSION",
    "ALGORITHM_NAMES",
    "OP_CODES",
    "PlannedFlow",
    "CollectivePlan",
    "PlannerError",
    "SimCclPlanner",
    "load_planner_library",
]

SC_PLAN_ABI_VERSION = 1
SC_OK = 0
# Conservative ceiling: upstream SimCCL has signed-int chunk-size branches.
MAX_COLLECTIVE_BYTES = (1 << 31) - 1


def _integer(value: int, low: int, high: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise PlannerError("sc_plan_create", 1, f"{name} must be an integer in [{low}, {high}]")
    return value

STATUS_NAMES = {
    0: "SC_OK",
    1: "SC_ERR_ARGUMENT",
    2: "SC_ERR_STATE",
    3: "SC_ERR_UNSUPPORTED",
    4: "SC_ERR_EMPTY",
    5: "SC_ERR_INTERNAL",
}

#: NCCL algorithm ids as emitted by SimCCL.
ALGORITHM_NAMES = {0: "tree", 1: "ring", 4: "nvls", 5: "nvls_tree", 6: "pat", 100: "point_to_point"}
PROTOCOL_NAMES = {0: "ll", 1: "ll128", 2: "simple"}
OP_CODES = {"allreduce": 0, "allgather": 1, "reducescatter": 2, "alltoall": 3}


class PlannerError(RuntimeError):
    def __init__(self, operation: str, status: int, message: str) -> None:
        self.operation = operation
        self.status = status
        self.code = STATUS_NAMES.get(status, f"SC_STATUS_{status}")
        self.message = message
        super().__init__(f"{operation}: {self.code}: {message}")

    def as_dict(self) -> dict:
        return {
            "operation": self.operation,
            "status": self.status,
            "code": self.code,
            "message": self.message,
        }


class _PlanConfig(ctypes.Structure):
    _fields_ = [
        ("ranks", ctypes.c_uint32),
        ("gpus_per_node", ctypes.c_uint32),
        ("nodes", ctypes.c_uint32),
        ("tp", ctypes.c_uint32),
        ("dp", ctypes.c_uint32),
        ("pp", ctypes.c_uint32),
        ("ep", ctypes.c_uint32),
        ("dp_ep", ctypes.c_uint32),
        ("gpu_type", ctypes.c_uint32),
        ("group_type", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _Flow(ctypes.Structure):
    _fields_ = [
        ("flow_id", ctypes.c_int32),
        ("src", ctypes.c_int32),
        ("dst", ctypes.c_int32),
        ("bytes", ctypes.c_uint64),
        ("channel_id", ctypes.c_int32),
        ("chunk_id", ctypes.c_int32),
        ("chunk_count", ctypes.c_int32),
    ]


class _Edge(ctypes.Structure):
    _fields_ = [("from_flow", ctypes.c_int32), ("to_flow", ctypes.c_int32)]


class _PlanResult(ctypes.Structure):
    _fields_ = [
        ("flows", ctypes.POINTER(_Flow)),
        ("flow_count", ctypes.c_uint32),
        ("edges", ctypes.POINTER(_Edge)),
        ("edge_count", ctypes.c_uint32),
        ("algorithm", ctypes.c_int32),
        ("protocol", ctypes.c_int32),
        ("group_type", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


_EXPECTED_SIZES = {
    "_PlanConfig": (ctypes.sizeof(_PlanConfig), 48),
    "_Flow": (ctypes.sizeof(_Flow), 40),
    "_Edge": (ctypes.sizeof(_Edge), 8),
    "_PlanResult": (ctypes.sizeof(_PlanResult), 48),
}
for _name, (_actual, _expected) in _EXPECTED_SIZES.items():
    if _actual != _expected:
        raise ImportError(f"{_name} has size {_actual}, expected {_expected} (ABI drift)")


@dataclass(frozen=True)
class PlannedFlow:
    flow_id: int
    src: int
    dst: int
    bytes: int
    channel_id: int
    chunk_id: int
    chunk_count: int

    def to_document(self) -> dict:
        return {
            "flow_id": self.flow_id,
            "src": self.src,
            "dst": self.dst,
            "bytes": self.bytes,
            "channel_id": self.channel_id,
            "chunk_id": self.chunk_id,
            "chunk_count": self.chunk_count,
        }


@dataclass(frozen=True)
class CollectivePlan:
    op: str
    bytes: int
    flows: tuple[PlannedFlow, ...]
    edges: tuple[tuple[int, int], ...]
    algorithm: int
    protocol: int
    group_type: int

    @property
    def algorithm_name(self) -> str:
        return ALGORITHM_NAMES.get(self.algorithm, f"algo_{self.algorithm}")

    @property
    def protocol_name(self) -> str:
        return PROTOCOL_NAMES.get(self.protocol, f"proto_{self.protocol}")

    @property
    def root_flow_ids(self) -> tuple[int, ...]:
        dependent = {child for _, child in self.edges}
        return tuple(flow.flow_id for flow in self.flows if flow.flow_id not in dependent)

    def parents(self, flow_id: int) -> tuple[int, ...]:
        return tuple(parent for parent, child in self.edges if child == flow_id)

    def to_document(self) -> dict:
        return {
            "op": self.op,
            "bytes": self.bytes,
            "algorithm": self.algorithm,
            "algorithm_name": self.algorithm_name,
            "protocol": self.protocol,
            "protocol_name": self.protocol_name,
            "group_type": self.group_type,
            "flows": [flow.to_document() for flow in self.flows],
            "edges": [list(edge) for edge in self.edges],
        }


class SimCclPlanner:
    """One communication group's SimCCL planning context."""

    def __init__(
        self,
        library_path: str | Path,
        *,
        ranks: int,
        gpus_per_node: int,
        nodes: int,
        group_type: int,
        tp: int | None = None,
        dp: int | None = None,
        gpu_type: int = 0,
    ) -> None:
        path = Path(library_path)
        if not path.is_file():
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONFIG_IO_ERROR,
                        path=str(path),
                        message="SimCCL planner library does not exist",
                    )
                ]
            )
        self.library_path = str(path)
        self.ranks = _integer(ranks, 1, (1 << 31) - 1, "ranks")
        self.gpus_per_node = _integer(gpus_per_node, 1, self.ranks, "gpus_per_node")
        self.nodes = _integer(nodes, 1, self.ranks, "nodes")
        self.group_type = _integer(group_type, 0, 1, "group_type")
        _integer(gpu_type, 0, 4, "gpu_type")
        if tp is not None:
            _integer(tp, 1, self.ranks, "tp")
        if dp is not None:
            _integer(dp, 1, self.ranks, "dp")
        self._handle = ctypes.c_void_p()
        self._destroyed = False

        self._lib = ctypes.CDLL(str(path))
        self._bind()
        version = int(self._lib.sc_plan_abi_version())
        if version != SC_PLAN_ABI_VERSION:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.CONFIG_UNSUPPORTED_SCHEMA_VERSION,
                        path=str(path),
                        message="SimCCL planner ABI mismatch",
                        detail=f"library {version}, adapter {SC_PLAN_ABI_VERSION}",
                    )
                ]
            )
        config = _PlanConfig(
            ranks=self.ranks,
            gpus_per_node=self.gpus_per_node,
            nodes=self.nodes,
            tp=int(tp if tp is not None else gpus_per_node),
            dp=int(dp if dp is not None else self.ranks // max(1, gpus_per_node)),
            pp=1,
            ep=1,
            dp_ep=int(dp if dp is not None else self.ranks // max(1, gpus_per_node)),
            gpu_type=int(gpu_type),
            group_type=self.group_type,
            reserved=(ctypes.c_uint32 * 2)(),
        )
        handle = ctypes.c_void_p()
        self._check("sc_plan_create", self._lib.sc_plan_create(ctypes.byref(config), ctypes.byref(handle)))
        self._handle = handle

    def _bind(self) -> None:
        lib = self._lib
        lib.sc_plan_abi_version.restype = ctypes.c_uint32
        lib.sc_plan_abi_version.argtypes = []
        lib.sc_plan_last_error.restype = ctypes.c_char_p
        lib.sc_plan_last_error.argtypes = []
        lib.sc_plan_create.restype = ctypes.c_int
        lib.sc_plan_create.argtypes = [ctypes.POINTER(_PlanConfig), ctypes.POINTER(ctypes.c_void_p)]
        lib.sc_plan_collective.restype = ctypes.c_int
        lib.sc_plan_collective.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(_PlanResult),
        ]
        lib.sc_plan_result_free.restype = None
        lib.sc_plan_result_free.argtypes = [ctypes.POINTER(_PlanResult)]
        lib.sc_plan_destroy.restype = ctypes.c_int
        lib.sc_plan_destroy.argtypes = [ctypes.c_void_p]

    def _last_error(self) -> str:
        raw = self._lib.sc_plan_last_error()
        return raw.decode("utf-8", "replace") if raw else ""

    def _check(self, operation: str, status: int) -> None:
        if status == SC_OK:
            return
        raise PlannerError(operation, int(status), self._last_error())

    def plan(self, op: str, bytes_: int) -> CollectivePlan:
        if self._destroyed:
            raise PlannerError("sc_plan_collective", 2, "planner was destroyed")
        if op not in OP_CODES:
            raise PlannerError(
                "sc_plan_collective",
                3,
                f"unsupported op {op!r}; supported {sorted(OP_CODES)}",
            )
        if not isinstance(bytes_, int) or isinstance(bytes_, bool) or bytes_ <= 0:
            raise PlannerError("sc_plan_collective", 1, "bytes must be a positive integer")
        if bytes_ > MAX_COLLECTIVE_BYTES:
            raise PlannerError("sc_plan_collective", 1,
                               f"bytes exceed supported SimCCL int32 payload range: {bytes_}")
        result = _PlanResult()
        self._check(
            "sc_plan_collective",
            self._lib.sc_plan_collective(self._handle, OP_CODES[op], ctypes.c_uint64(bytes_), ctypes.byref(result)),
        )
        try:
            flows = tuple(
                PlannedFlow(
                    flow_id=int(result.flows[index].flow_id),
                    src=int(result.flows[index].src),
                    dst=int(result.flows[index].dst),
                    bytes=int(result.flows[index].bytes),
                    channel_id=int(result.flows[index].channel_id),
                    chunk_id=int(result.flows[index].chunk_id),
                    chunk_count=int(result.flows[index].chunk_count),
                )
                for index in range(result.flow_count)
            )
            edges = tuple(
                (int(result.edges[index].from_flow), int(result.edges[index].to_flow))
                for index in range(result.edge_count)
            )
            plan = CollectivePlan(
                op=op,
                bytes=int(bytes_),
                flows=flows,
                edges=edges,
                algorithm=int(result.algorithm),
                protocol=int(result.protocol),
                group_type=int(result.group_type),
            )
        finally:
            self._lib.sc_plan_result_free(ctypes.byref(result))
        if not plan.flows:
            raise PlannerError("sc_plan_collective", 4, "SimCCL produced no flows")
        return plan

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._check("sc_plan_destroy", self._lib.sc_plan_destroy(self._handle))
        self._destroyed = True
        self._handle = None

    def __enter__(self) -> "SimCclPlanner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()


def load_planner_library(build_root: str | Path) -> Path:
    root = Path(build_root)
    for candidate in (
        root / "simai_flowsim" / "libsimccl_plan.so",
        root / "libsimccl_plan.so",
        root / "ns3" / "libsimccl_plan.so",
        root / "flowsim" / "simai_flowsim" / "libsimccl_plan.so",
    ):
        if candidate.is_file():
            return candidate
    raise SimulationError(
        [
            Diagnostic(
                code=ErrorCode.CONFIG_IO_ERROR,
                path=str(root),
                message="libsimccl_plan.so not found in the build directory",
                detail="expected libsimccl_plan.so in the selected backend build directory",
            )
        ]
    )
