"""Python adapter for the ns-3 packet bridge."""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Callable, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError
from .bandwidth import BandwidthPolicy
from .engine import FS_OK, UINT32_MAX, BridgeError, FlowBatchError, FlowEngine, _FlowCompletion, _FlowSpec, _integer, _link_obs_to_dict


NS3_CC_MODES: Mapping[str, int] = {
    "none": 0,
    "dcqcn": 1,
    "hpcc": 3,
    "timely": 7,
    "dctcp": 8,
}
NS3_PG_SCHEDULERS: Mapping[str, int] = {"sp": 0, "dwrr": 1}
_DEFAULT_PG_WEIGHTS = (0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
_MAX_TIME_NS = (1 << 63) - 1
_PATH_CLASSES = {None: 0, "kv": 1, "ep": 2}


@dataclass(frozen=True)
class Ns3Config:
    cc_mode: str = "dcqcn"
    enable_pfc: bool = True
    enable_ecn: bool = True
    packet_payload_bytes: int = 1000
    switch_buffer_mib: int = 32
    ecmp_seed: int = 0x13572468
    ep_priority_group: int | None = None
    kv_priority_group: int = 3
    kv_low_priority_group: int = 4
    pg_scheduler: str | None = None
    pg_weights: tuple[float, ...] = _DEFAULT_PG_WEIGHTS
    ack_coalesce_pkts: int = 1
    fast_intranode: bool = False

    def __post_init__(self) -> None:
        if type(self.cc_mode) is not str or self.cc_mode not in NS3_CC_MODES:
            raise ValueError(f"ns-3 cc_mode must be one of {', '.join(NS3_CC_MODES)}")
        if type(self.enable_pfc) is not bool or type(self.enable_ecn) is not bool:
            raise ValueError("ns-3 enable_pfc and enable_ecn must be boolean")
        if type(self.fast_intranode) is not bool:
            raise ValueError("ns-3 fast_intranode must be boolean")
        for name, low, high in (
            ("packet_payload_bytes", 1, 4096),
            ("ack_coalesce_pkts", 1, 64),
            ("switch_buffer_mib", 1, UINT32_MAX // (1024 * 1024)),
            ("ecmp_seed", 0, UINT32_MAX),
            ("kv_priority_group", 1, 7),
            ("kv_low_priority_group", 1, 7),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"ns-3 {name} must be an integer in [{low}, {high}]")

        if self.ack_coalesce_pkts > 1 and self.cc_mode not in ("none", "dcqcn"):
            raise ValueError("ns-3 ack_coalesce_pkts > 1 requires cc_mode none or dcqcn")
        if self.ep_priority_group is not None and (
            type(self.ep_priority_group) is not int or not 1 <= self.ep_priority_group <= 7
        ):
            raise ValueError("ns-3 ep_priority_group must be an integer in [1, 7]")
        if self.pg_scheduler is not None and (
            type(self.pg_scheduler) is not str or self.pg_scheduler not in NS3_PG_SCHEDULERS
        ):
            raise ValueError(f"ns-3 pg_scheduler must be one of {', '.join(NS3_PG_SCHEDULERS)}")
        try:
            weights = tuple(self.pg_weights)
            valid = (
                len(weights) == 8 and weights[0] == 0
                and all(type(weight) in (int, float) and isfinite(weight) and weight > 0
                        for weight in weights[1:])
            )
        except (TypeError, OverflowError):
            valid = False
        if not valid:
            raise ValueError("ns-3 needs eight PG weights with PG 0 zero and PG 1–7 finite and positive")
        object.__setattr__(self, "pg_weights", weights)

    def for_policy(self, policy: BandwidthPolicy) -> Ns3Config:
        ep_pg = self.ep_priority_group
        kv_pg = self.kv_priority_group
        class_fair = policy.mode == "class_fair"
        if ep_pg is None:
            if policy.mode == "per_flow":
                ep_pg = kv_pg
            elif class_fair and kv_pg == 1:
                ep_pg = 2
            else:
                ep_pg = 1
        scheduler = self.pg_scheduler or ("dwrr" if class_fair else "sp")
        weights = list(self.pg_weights)
        if class_fair:
            if scheduler != "dwrr":
                raise ValueError("ns-3 class_fair requires --ns3-pg-scheduler dwrr")
            if ep_pg == kv_pg and policy.ep_weight != policy.kv_weight:
                raise ValueError("ns-3 class_fair requires distinct EP and KV priority groups for unequal weights")
            weights[ep_pg] = policy.ep_weight
            weights[kv_pg] = policy.kv_weight
        if policy.mode == "ep_priority" and scheduler == "sp" and ep_pg >= kv_pg:
            raise ValueError("ns-3 ep_priority with SP requires ep_priority_group < kv_priority_group")
        return replace(self, ep_priority_group=ep_pg, pg_scheduler=scheduler, pg_weights=tuple(weights))

    def to_document(self) -> dict:
        return asdict(self)


class _Ns3Config(ctypes.Structure):
    _fields_ = [
        ("cc_mode", ctypes.c_uint32),
        ("enable_pfc", ctypes.c_uint32),
        ("enable_ecn", ctypes.c_uint32),
        ("packet_payload_bytes", ctypes.c_uint32),
        ("switch_buffer_mib", ctypes.c_uint32),
        ("ecmp_seed", ctypes.c_uint32),
        ("ep_priority_group", ctypes.c_uint32),
        ("kv_priority_group", ctypes.c_uint32),
        ("kv_low_priority_group", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _Ns3PgConfig(ctypes.Structure):
    _fields_ = [
        ("pg_scheduler", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("pg_weights", ctypes.c_double * 8),
    ]


class _Ns3AckConfig(ctypes.Structure):
    _fields_ = [
        ("ack_coalesce_pkts", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _PathTotals(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_uint32),
        ("dst", ctypes.c_uint32),
        ("ep_flows", ctypes.c_uint64),
        ("ep_bytes", ctypes.c_uint64),
        ("kv_flows", ctypes.c_uint64),
        ("kv_bytes", ctypes.c_uint64),
    ]


class _PacketBandwidthPolicy(BandwidthPolicy):
    @property
    def classifies_ep(self) -> bool:
        # Hardware PG selection applies to EP even in per_flow mode.
        return True


class Ns3PacketEngine(FlowEngine):
    """ABI v1 adapter with packet configuration and optional native stepping."""

    _TOTALS = {"submitted": 0, "completed": 0, "aborted": 0}

    def __init__(
        self,
        library_path: str | Path,
        *,
        device_count: int,
        npu_count: int,
        completion_sink: Callable[[int, int], None] | None = None,
        bandwidth_policy: BandwidthPolicy = BandwidthPolicy(),
        kv_isolated_plane: bool = False,
        ns3_config: Ns3Config | None = None,
        fast_step: bool = True,
    ) -> None:
        self.ns3_config = (ns3_config if ns3_config is not None else Ns3Config()).for_policy(bandwidth_policy)
        super().__init__(
            library_path, device_count=device_count, npu_count=npu_count,
            completion_sink=completion_sink,
            bandwidth_policy=_PacketBandwidthPolicy(**bandwidth_policy.to_document()),
            kv_isolated_plane=kv_isolated_plane,
        )
        self.fast_step = fast_step
        try:
            try:
                configure = self._lib.fs_engine_set_ns3_config
                configure_pg = self._lib.fs_engine_set_ns3_pg_config
            except AttributeError as error:
                raise BridgeError("ns-3 configuration", 2, f"rebuild the ns-3 bridge at {library_path}") from error
            configure.restype = ctypes.c_int
            configure.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Ns3Config)]
            configure_pg.restype = ctypes.c_int
            configure_pg.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Ns3PgConfig)]
            cfg = self.ns3_config
            raw = _Ns3Config(
                cc_mode=NS3_CC_MODES[cfg.cc_mode], enable_pfc=cfg.enable_pfc, enable_ecn=cfg.enable_ecn,
                packet_payload_bytes=cfg.packet_payload_bytes, switch_buffer_mib=cfg.switch_buffer_mib,
                ecmp_seed=cfg.ecmp_seed, ep_priority_group=cfg.ep_priority_group,
                kv_priority_group=cfg.kv_priority_group, kv_low_priority_group=cfg.kv_low_priority_group,
            )
            raw_pg = _Ns3PgConfig(NS3_PG_SCHEDULERS[cfg.pg_scheduler], 0, (ctypes.c_double * 8)(*cfg.pg_weights))
            self._check("fs_engine_set_ns3_config", configure(self._handle, ctypes.byref(raw)))
            self._check("fs_engine_set_ns3_pg_config", configure_pg(self._handle, ctypes.byref(raw_pg)))
            configure_ack = getattr(self._lib, "fs_engine_set_ns3_ack_config", None)
            if configure_ack is not None:
                configure_ack.restype = ctypes.c_int
                configure_ack.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Ns3AckConfig)]
                raw_ack = _Ns3AckConfig(cfg.ack_coalesce_pkts, 0)
                self._check("fs_engine_set_ns3_ack_config", configure_ack(self._handle, ctypes.byref(raw_ack)))
            elif cfg.ack_coalesce_pkts != 1:
                raise BridgeError("fs_engine_set_ns3_ack_config", 2, f"rebuild the ns-3 bridge at {library_path}")
            self._step_batch = getattr(self._lib, "fs_engine_step_until_ns_batch", None)
            if self._step_batch is not None:
                self._step_batch.restype = ctypes.c_int
                self._step_batch.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.POINTER(_FlowCompletion)), ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
                ]
            self._path_nodes = ctypes.POINTER(ctypes.c_uint32)()
            self._path_count = ctypes.c_size_t()
            self._start_ns = ctypes.c_uint64()
            path_out = [ctypes.POINTER(type(self._path_nodes)), ctypes.POINTER(ctypes.c_size_t)]
            try:
                self._flow_path = self._lib.fs_ns3_flow_path
                self._kv_path = self._lib.fs_ns3_kv_path
            except AttributeError as error:
                raise BridgeError("fs_ns3_flow_path", 2, f"rebuild the ns-3 bridge at {library_path}") from error
            self._flow_path.argtypes = [ctypes.c_void_p, ctypes.c_uint64, *path_out,
                                        ctypes.POINTER(ctypes.c_uint64)]
            self._kv_path.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.c_uint8, *path_out]
            self._logical_device = tuple(range(device_count))
            if self._ep_map is not None:
                logical = [0] * (device_count * 2)
                for mapping in (self._ep_map, self._kv_map):
                    for device, native in enumerate(mapping):
                        logical[native] = device
                self._logical_device = tuple(logical)
            self._reached_raw = ctypes.c_uint64()
        except Exception:
            self.destroy()
            raise

    def set_intranode_switches(self, switch_ids: Sequence[int]) -> None:
        """Declare logical fabric switches on each physical plane before start."""
        operation = "fs_engine_set_ns3_intranode_switches"
        self._require_alive(operation)
        if self._started:
            raise BridgeError(operation, 2, "intra-node switches must be set before start")
        for switch_id in switch_ids:
            _integer(switch_id, self.npu_count, self.device_count - 1, operation, "switch ID")

        configure = getattr(self._lib, operation, None)
        if configure is None:
            if switch_ids:
                raise BridgeError(operation, 2, f"rebuild the ns-3 bridge at {self.library_path}")
            return
        configure.restype = ctypes.c_int
        configure.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        if self._ep_map is not None:
            switch_ids = sorted({mapping[idx] for mapping in (self._ep_map, self._kv_map)
                                 for idx in switch_ids})
        raw = (ctypes.c_uint32 * len(switch_ids))(*switch_ids) if switch_ids else None
        self._check(operation, configure(self._handle, raw, len(switch_ids)))

    def _route(self) -> tuple[int, ...]:
        return tuple(self._logical_device[node] for node in self._path_nodes[:self._path_count.value])

    def flow_path(self, flow_id: int) -> tuple[tuple[int, ...], int]:
        self._require_alive("fs_ns3_flow_path")
        _integer(flow_id, 1, (1 << 64) - 1, "fs_ns3_flow_path", "flow_id")
        self._check("fs_ns3_flow_path", self._flow_path(
            self._handle, flow_id, ctypes.byref(self._path_nodes), ctypes.byref(self._path_count),
            ctypes.byref(self._start_ns)))
        return self._route(), self._start_ns.value

    def enable_compact_path_stats(self) -> bool:
        """Keep completed link totals using the native bridge when available."""
        self._require_alive("fs_ns3_enable_compact_path_stats")
        try:
            enable = self._lib.fs_ns3_enable_compact_path_stats
            collect = self._lib.fs_ns3_collect_completed_paths
            read = self._lib.fs_ns3_compact_path_totals
        except AttributeError:
            return False
        enable.argtypes = [ctypes.c_void_p]
        enable.restype = ctypes.c_int
        collect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_uint32]
        collect.restype = ctypes.c_int
        read.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(_PathTotals)), ctypes.POINTER(ctypes.c_size_t)]
        read.restype = ctypes.c_int
        self._check("fs_ns3_enable_compact_path_stats", enable(self._handle))
        self._collect_paths = collect
        self._read_path_totals = read
        self._path_ids = (ctypes.c_uint64 * 1)()
        return True

    def collect_completed_paths(self, flow_ids: Sequence[int], category: str | None) -> None:
        operation = "fs_ns3_collect_completed_paths"
        self._require_alive(operation)
        count = len(flow_ids)
        if count > len(self._path_ids):
            self._path_ids = (ctypes.c_uint64 * (1 << (count - 1).bit_length()))()
        for index, flow_id in enumerate(flow_ids):
            self._path_ids[index] = flow_id
        self._check(operation, self._collect_paths(
            self._handle, self._path_ids, count, _PATH_CLASSES[category],
        ))

    def compact_path_totals(self) -> list[tuple[int, int, int, int, int, int]]:
        operation = "fs_ns3_compact_path_totals"
        self._require_alive(operation)
        records = ctypes.POINTER(_PathTotals)()
        count = ctypes.c_size_t()
        self._check(operation, self._read_path_totals(self._handle, ctypes.byref(records), ctypes.byref(count)))
        logical = self._logical_device
        return [(logical[record.src], logical[record.dst], record.ep_flows, record.ep_bytes,
                 record.kv_flows, record.kv_bytes) for record in records[:count.value]]

    def kv_path(self, src: int, dst: int, *, reserve: bool = False) -> tuple[int, ...]:
        self._require_alive("fs_ns3_kv_path")
        _integer(src, 0, self.npu_count - 1, "fs_ns3_kv_path", "src")
        _integer(dst, 0, self.npu_count - 1, "fs_ns3_kv_path", "dst")
        if self._kv_map is not None:
            src, dst = self._kv_map[src], self._kv_map[dst]
        self._check("fs_ns3_kv_path", self._kv_path(self._handle, src, dst, reserve,
                    ctypes.byref(self._path_nodes), ctypes.byref(self._path_count)))
        return self._route()

    def observe_plane(self, src: int, dst: int, *, kv: bool) -> dict:
        if not kv or self._kv_map is None:
            return self.observe_link(src, dst)
        self._require_alive("fs_engine_observe_link")
        self._check("fs_engine_observe_link", self._lib.fs_engine_observe_link(
            self._handle, self._kv_map[src], self._kv_map[dst], ctypes.byref(self._obs_raw)))
        return _link_obs_to_dict(self._obs_raw)

    def step_until_ns_batch(self, limit_ns: int) -> int:
        """Stop at the first completion tick at or before the supplied limit."""
        operation = "fs_engine_step_until_ns_batch"
        self._require_alive(operation)
        if type(limit_ns) is not int or not 0 <= limit_ns <= _MAX_TIME_NS:
            _integer(limit_ns, 0, _MAX_TIME_NS, operation, "limit_ns")
        if not self.fast_step or self._step_batch is None:
            if limit_ns < self.now_ns():
                raise BridgeError(operation, 1, "time cannot move backwards")
            next_event = self.next_event_ns()
            target = limit_ns if next_event is None else min(limit_ns, next_event)
            self.advance_to_ns_batch(target)
            return target

        self._invalidate_network()
        status = self._step_batch(
            self._handle, limit_ns, ctypes.byref(self._reached_raw),
            ctypes.byref(self._completion_span), ctypes.byref(self._completion_count),
            ctypes.byref(self._event_time), ctypes.byref(self._has_event),
        )
        error = self._last_error() if status != FS_OK else None
        reached = self._reached_raw.value
        self._now_cache = reached if status == FS_OK else None
        if status == FS_OK:
            self._next_event_cache = (self._event_time.value if self._has_event.value else None,)
        if self._completion_count.value:
            self._deliver_step_completions()
        if error is not None:
            raise BridgeError(operation, status, error)
        return reached

    def _deliver_step_completions(self) -> None:
        ledger = self.ledger
        sink = self._completion_batch_sink
        span = self._completion_span
        count = self._completion_count.value
        if sink is None or ledger.retain_records:
            for i in range(count):
                record = span[i]
                self._on_completion(None, record.flow_id, record.finish_ns)
            return
        batch = []
        for i in range(count):
            record = span[i]
            flow_id, finish_ns = record.flow_id, record.finish_ns
            ledger.record(flow_id, finish_ns)
            if flow_id > 0:
                batch.append((flow_id, finish_ns))
        type(self)._TOTALS["completed"] += len(batch)
        if batch:
            sink(batch)

    def submit_kv_flow_with_pg(
        self, flow_id: int, src: int, dst: int, bytes_: int, *, priority_group: int, tag: int = 0,
    ) -> None:
        self.submit_kv_flow_batch_with_pg([(flow_id, src, dst, bytes_, tag)], priority_group=priority_group)

    def submit_kv_flow_batch_with_pg(
        self, flows: Sequence[tuple[int, int, int, int, int]], *, priority_group: int,
    ) -> None:
        """Submit an ordered batch of KV flows with a shared hardware PG."""
        operation = "fs_flow_submit_classified_batch"
        self._require_alive(operation)
        _integer(priority_group, 1, 7, operation, "priority_group")
        if self._submit_classified is None:
            raise BridgeError(operation, 2, "classified submission symbol is unavailable")

        count = len(flows)
        if count > self._flow_buf_cap:
            self._flow_buf_cap = max(count, self._flow_buf_cap * 2, 1024)
            self._flow_buf = (_FlowSpec * self._flow_buf_cap)()
        buffer = self._flow_buf
        for i, flow in enumerate(flows):
            flow_id, src, dst, size, tag, reserved = self._flow_fields(*flow)
            if self._kv_map is not None:
                _integer(src, 0, self.device_count - 1, operation, "src")
                _integer(dst, 0, self.device_count - 1, operation, "dst")
                src, dst = self._kv_map[src], self._kv_map[dst]
            buffer[i] = _FlowSpec(flow_id, src, dst, size, tag, reserved)
        accepted = self._accepted_raw
        accepted.value = 0
        self._invalidate_network()
        status = self._submit_classified(
            self._handle, buffer, count, 10 + priority_group, 0, ctypes.byref(accepted),
        )
        type(self)._TOTALS["submitted"] += accepted.value
        if status != FS_OK:
            raise FlowBatchError(status, self._last_error(), accepted.value)


def load_ns3_library(build_root: str | Path) -> Path:
    root = Path(build_root)
    for directory in (root, root / "ns3", root / "simai_ns3_bridge"):
        candidate = directory / "libns3_bridge.so"
        if candidate.is_file():
            return candidate
    raise SimulationError([
        Diagnostic(
            code=ErrorCode.CONFIG_IO_ERROR,
            path=str(root),
            message="libns3_bridge.so not found in the build directory",
            detail="expected <build>/libns3_bridge.so or an ns3 or simai_ns3_bridge subdirectory",
        )
    ])
