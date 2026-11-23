"""Pure-Python port of the flowSim engine, used only for isolated prediction.

This module never touches the native engine: it reimplements the semantics of
``flowsim/EventQueue.cc``, ``flowsim/Topology.cc`` and the bridge observation
path in Python so a *shadow* run can replay past decisions and extend them with
candidate work.  Everything here is deliberately literal:

* activation charges propagation and the configured EP startup proxy once,
* progress is accounted only at event times (``elapsed * rate``),
* rates come from weighted progressive filling over active links in sorted
  ``(src, dst)`` order, with the same class and priority passes as flowSim,
* the whole topology shares **one** completion event rescheduled after every
  activation/completion, with ``ceil(min delay - 1e-10)`` ticks,
* chunks finish when their remaining size drops to ``<= 1e-7``,
* ``observe_link`` extrapolates active progress from the last settlement and
  reports submitted-but-not-activated flows as pending, without mutating state.

Floats are IEEE doubles on both sides of the port, and the arithmetic order is
kept identical, so a replay of the real run's submissions reproduces the real
engine's completion times bit for bit in the cases this project exercises.
"""

from __future__ import annotations

import heapq
import math
from typing import Callable, Mapping

from ..bridge.bandwidth import BandwidthPolicy
from ..bridge.engine import BridgeError, CompletionLedger
from ..cluster.fabric import ShortestPaths

__all__ = ["ShadowFlowEngine"]

_MAX_EXACT_BYTES = 1 << 53
_UINT64_MAX = (1 << 64) - 1
_COMPLETED_BYTES = 1e-7
_RESIDUAL_ROUNDOFF = 1e-12


def _round_half_away(value: float) -> int:
    """``std::round`` is half-away-from-zero; Python's ``round`` is banker's."""

    return int(math.floor(value + 0.5)) if value >= 0 else int(math.ceil(value - 0.5))


class _ShadowEventQueue:
    """Port of ``EventQueue.cc``: ``(time, id)`` ordering, monotonic ids."""

    def __init__(self) -> None:
        self._now = 0
        self._next_id = 0
        self._heap: list[tuple[int, int, Callable[[], None]]] = []
        self._cancelled: set[int] = set()

    def get_current_time(self) -> int:
        return self._now

    def finished(self) -> bool:
        while self._heap and self._heap[0][1] in self._cancelled:
            heapq.heappop(self._heap)
        return not self._heap

    def next_event_time(self) -> int:
        if self.finished():
            return _UINT64_MAX
        return self._heap[0][0]

    def schedule_event(self, time_ns: int, callback: Callable[[], None]) -> int:
        if time_ns < self._now or callback is None:
            raise ValueError("invalid shadow event time or callback")
        self._next_id += 1
        event_id = self._next_id
        heapq.heappush(self._heap, (time_ns, event_id, callback))
        return event_id

    def cancel_event(self, event_id: int) -> None:
        self._cancelled.add(event_id)
        if len(self._cancelled) > 4 * (len(self._heap) + 1):
            self._heap = [
                entry for entry in self._heap if entry[1] not in self._cancelled
            ]
            heapq.heapify(self._heap)
            self._cancelled.clear()

    def proceed(self) -> None:
        if self.finished():
            raise RuntimeError("cannot advance an empty shadow queue")
        time_ns, _event_id, callback = heapq.heappop(self._heap)
        self._now = time_ns
        callback()

    def advance_clock(self, time_ns: int) -> None:
        if time_ns < self._now or (
            not self.finished() and self._heap[0][0] <= time_ns
        ):
            raise RuntimeError("unprocessed shadow event before requested time")
        self._now = time_ns


class _Chunk:
    """Port of ``Chunk.cc`` (single route, one completion callback)."""

    __slots__ = ("size", "remaining", "route", "rate", "active_link_keys", "callback", "kv", "ep_operation", "weight")

    def __init__(self, size: int, route: tuple[int, ...], callback: Callable[[], None], kv: bool,
                 ep_operation: int | None) -> None:
        self.size = size
        self.kv = kv
        self.ep_operation = ep_operation
        self.weight = 1.0
        self.remaining = float(size)
        self.route = route
        self.rate = 0.0
        self.active_link_keys: list[tuple[int, int]] = []
        self.callback = callback

    def update_remaining_size(self, transmitted: float) -> None:
        if transmitted >= self.remaining:
            self.remaining = 0.0
        else:
            self.remaining -= transmitted


class _Link:
    __slots__ = ("bandwidth", "latency", "active_chunks", "kv_submitted_bytes")

    def __init__(self, bandwidth: float, latency: float) -> None:
        self.bandwidth = bandwidth
        self.latency = latency
        self.active_chunks: list[_Chunk] = []
        self.kv_submitted_bytes = 0


class _Topology:
    """Port of ``Topology.cc`` (including switch routes)."""

    def __init__(self, devices: int, npus: int, bandwidth_policy: BandwidthPolicy) -> None:
        if devices <= 0 or npus <= 0 or npus > devices:
            raise ValueError("invalid shadow topology dimensions")
        self.devices_count = devices
        self.npus_count = npus
        self.links: dict[tuple[int, int], _Link] = {}
        self._active_links: dict[tuple[int, int], _Link] = {}
        self.bandwidth_policy = bandwidth_policy
        self._paths: ShortestPaths | None = None
        self.event_queue: _ShadowEventQueue | None = None
        self._active: dict[int, _Chunk] = {}   # chunk id -> chunk (insertion order)
        self._owned: dict[int, _Chunk] = {}
        self._ids: dict[int, int] = {}          # chunk id (object identity) -> numeric id
        self._next_id = 0
        self._accounted_at = 0
        self._completion_event: int | None = None

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    def connect(self, src: int, dst: int, bandwidth: float, latency: float, both: bool) -> None:
        if (
            src < 0 or dst < 0 or src >= self.devices_count or dst >= self.devices_count
            or src == dst or not math.isfinite(bandwidth) or bandwidth <= 0
            or not math.isfinite(latency) or latency < 0
        ):
            raise ValueError("invalid shadow link")
        if (src, dst) in self.links:
            raise ValueError("duplicate shadow link")
        self._paths = None
        self.links[(src, dst)] = _Link(bandwidth, latency)
        if both:
            if (dst, src) in self.links:
                raise ValueError("duplicate reverse shadow link")
            self.links[(dst, src)] = _Link(bandwidth, latency)

    def route_nodes(self, src: int, dst: int) -> tuple[int, ...]:
        if self._paths is None:
            self._paths = ShortestPaths(self.npus_count, self.links)
        route = self._paths.route(src, dst)
        if not route:
            raise RuntimeError("no route between shadow endpoints")
        return route

    def account_progress(self) -> None:
        assert self.event_queue is not None
        now = self.event_queue.get_current_time()
        elapsed = float(now - self._accounted_at)
        for chunk in self._active.values():
            chunk.update_remaining_size(elapsed * chunk.rate)
        self._accounted_at = now

    def _assign_class_weights(self, ordered_links: list[_Link]) -> None:
        kv_connections: dict[tuple[int, int], int] = {}
        for chunk in self._active.values():
            if chunk.kv:
                connection = (chunk.route[0], chunk.route[-1])
                kv_connections[connection] = kv_connections.get(connection, 0) + 1

        mixed_fanout: dict[_Chunk, int] = {}
        other_fanout: dict[_Chunk, int] = {}
        for link in ordered_links:
            counts: dict[int, int] = {}
            has_kv = False
            for chunk in link.active_chunks:
                if chunk.ep_operation is not None:
                    counts[chunk.ep_operation] = counts.get(chunk.ep_operation, 0) + 1
                has_kv |= chunk.kv
            fanout = mixed_fanout if has_kv else other_fanout
            for chunk in link.active_chunks:
                if chunk.ep_operation is not None:
                    fanout[chunk] = max(fanout.get(chunk, 0), counts[chunk.ep_operation])

        for chunk in self._active.values():
            if chunk.kv:
                chunk.weight = self.bandwidth_policy.kv_weight / kv_connections[chunk.route[0], chunk.route[-1]]
            elif chunk.ep_operation is not None:
                denominator = mixed_fanout.get(chunk, other_fanout.get(chunk, 1))
                chunk.weight = self.bandwidth_policy.ep_weight / denominator

    def recalculate(self) -> None:
        assert self.event_queue is not None
        if self._completion_event is not None:
            self.event_queue.cancel_event(self._completion_event)
            self._completion_event = None
        if not self._active:
            return
        ordered_links = [self._active_links[key] for key in sorted(self._active_links)]
        ep_priority = self.bandwidth_policy.mode == "ep_priority"
        class_fair = self.bandwidth_policy.mode == "class_fair"
        if class_fair:
            self._assign_class_weights(ordered_links)

        fixed: set[_Chunk] = set()

        def fill(target: int, *, ep_only: bool) -> None:
            residual = ep_priority and not ep_only
            while len(fixed) < target:
                minimum = math.inf
                bottleneck: _Link | None = None
                for link in ordered_links:
                    available = link.bandwidth
                    unfixed_weight = 0.0
                    correction = 0.0
                    for chunk in link.active_chunks:
                        if chunk in fixed:
                            available -= chunk.rate
                        elif not ep_only or chunk.ep_operation is not None:
                            if class_fair:
                                increment = chunk.weight - correction
                                weight_sum = unfixed_weight + increment
                                correction = (weight_sum - unfixed_weight) - increment
                                unfixed_weight = weight_sum
                            else:
                                unfixed_weight += 1.0
                    if unfixed_weight == 0.0:
                        continue
                    if residual and available <= _RESIDUAL_ROUNDOFF * link.bandwidth:
                        available = 0.0
                    share = max(0.0, available) / unfixed_weight
                    if share < minimum:
                        minimum = share
                        bottleneck = link
                if bottleneck is None or not math.isfinite(minimum) or (not residual and minimum <= 0.0):
                    raise RuntimeError("invalid max-min shadow bandwidth allocation")
                for chunk in bottleneck.active_chunks:
                    if (not ep_only or chunk.ep_operation is not None) and chunk not in fixed:
                        chunk.rate = minimum * chunk.weight
                        fixed.add(chunk)

        if ep_priority:
            fill(sum(chunk.ep_operation is not None for chunk in self._active.values()), ep_only=True)
        fill(len(self._active), ep_only=False)

        delay = math.inf
        for chunk in self._active.values():
            if chunk.rate > 0.0:
                delay = min(delay, chunk.remaining / chunk.rate)
            elif chunk.remaining <= _COMPLETED_BYTES:
                delay = 0.0
        now = self.event_queue.get_current_time()
        if not math.isfinite(delay):
            raise RuntimeError("shadow flow completion time is out of range")
        ticks = math.ceil(max(0.0, delay - 1e-10))
        if ticks > _UINT64_MAX - now:
            raise RuntimeError("shadow flow completion time is out of range")
        self._completion_event = self.event_queue.schedule_event(now + ticks, self._complete)

    # ------------------------------------------------------------------ #
    # Send / activate / complete
    # ------------------------------------------------------------------ #

    def send(self, size: int, src: int, dst: int, callback: Callable[[], None], *,
             kv: bool = False, ep_operation: int | None = None) -> None:
        if self.event_queue is None:
            raise ValueError("shadow topology has no event queue")
        route = tuple(self.route_nodes(src, dst))
        chunk = _Chunk(size, route, callback, kv, ep_operation)
        latency = 0.0
        queue_delay = 0
        for key in zip(route, route[1:]):
            link = self.links[key]
            chunk.active_link_keys.append(key)
            latency += link.latency
            if (size and ep_operation is not None and self.bandwidth_policy.kv_queue_delay_ns
                    and not queue_delay and any(other.kv for other in link.active_chunks)):
                queue_delay = self.bandwidth_policy.kv_queue_delay_ns
        now = self.event_queue.get_current_time()
        if not math.isfinite(latency) or math.ceil(latency) + queue_delay > _UINT64_MAX - now:
            raise BridgeError("fs_flow_submit", 1, "shadow activation time is out of range")
        self._next_id += 1
        numeric = self._next_id
        self._ids[id(chunk)] = numeric
        self._owned[numeric] = chunk
        self.event_queue.schedule_event(now + math.ceil(latency) + queue_delay, lambda: self._activate(chunk))
        if kv:
            for key in chunk.active_link_keys:
                self.links[key].kv_submitted_bytes += size

    def _activate(self, chunk: _Chunk) -> None:
        self.account_progress()
        if not chunk.active_link_keys or chunk.size == 0:
            self._finish_chunk(chunk)
            return
        self._active[self._ids[id(chunk)]] = chunk
        for key in chunk.active_link_keys:
            link = self.links[key]
            self._active_links[key] = link
            link.active_chunks.append(chunk)
        self.recalculate()

    def _complete(self) -> None:
        self._completion_event = None
        self.account_progress()
        done: list[_Chunk] = []
        for numeric in sorted(self._active):
            chunk = self._active[numeric]
            if chunk.remaining <= _COMPLETED_BYTES:
                for key in chunk.active_link_keys:
                    link = self._active_links[key]
                    link.active_chunks.remove(chunk)
                    if not link.active_chunks:
                        del self._active_links[key]
                done.append(chunk)
                del self._owned[numeric]
                del self._ids[id(chunk)]
                del self._active[numeric]
        if not done:
            raise RuntimeError("shadow completion made no progress")
        self.recalculate()
        for chunk in done:
            chunk.callback()

    def _finish_chunk(self, chunk: _Chunk) -> None:
        numeric = self._ids[id(chunk)]
        del self._owned[numeric]
        del self._ids[id(chunk)]
        chunk.callback()

    def outstanding(self) -> int:
        return len(self._owned)

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #

    def observe_link(self, src: int, dst: int) -> dict:
        link = self.links.get((src, dst))
        if link is None:
            return {}
        assert self.event_queue is not None
        now = self.event_queue.get_current_time()
        elapsed = float(now - self._accounted_at) if now >= self._accounted_at else 0.0
        share = 0.0
        remaining = 0.0
        active = 0
        non_kv_share = 0.0
        remaining_kv = 0.0
        pending_non_kv = 0.0
        active_ptrs = set()
        for chunk in link.active_chunks:
            active_ptrs.add(id(chunk))
            share += chunk.rate
            left = max(0.0, chunk.remaining - elapsed * chunk.rate)
            remaining += left
            if chunk.kv:
                remaining_kv += left
            else:
                non_kv_share += chunk.rate
            active += 1
        pending = 0.0
        pending_flows = 0
        for chunk in self._owned.values():
            if id(chunk) in active_ptrs:
                continue
            route = chunk.route
            uses_link = False
            if len(route) >= 2:
                previous = route[0]
                for node in route[1:]:
                    if previous == src and node == dst:
                        uses_link = True
                        break
                    previous = node
            if not uses_link:
                continue
            pending += chunk.remaining
            if chunk.kv:
                remaining_kv += chunk.remaining
            else:
                pending_non_kv += chunk.remaining
            pending_flows += 1
        return {
            "bandwidth": link.bandwidth,
            "share": share,
            "remaining": remaining,
            "active": active,
            "pending": pending,
            "pending_flows": pending_flows,
            "latency_ns": link.latency,
            "non_kv_share": non_kv_share,
            "remaining_kv": remaining_kv,
            "pending_non_kv": pending_non_kv,
            "kv_submitted_bytes": link.kv_submitted_bytes,
        }


class ShadowFlowEngine:
    """Python stand-in with the same surface the unified clock expects."""

    is_shadow = True

    def __init__(self, *, device_count: int, npu_count: int | None = None,
                 bandwidth_policy: BandwidthPolicy = BandwidthPolicy()) -> None:
        npus = device_count if npu_count is None else npu_count
        self._queue = _ShadowEventQueue()
        self.bandwidth_policy = bandwidth_policy
        self._topology = _Topology(device_count, npus, bandwidth_policy)
        self._topology.event_queue = self._queue
        self._started = False
        self._destroyed = False
        self._completion_sink: Callable[[int, int], None] | None = None
        self.ledger = CompletionLedger()
        self.device_count = device_count
        self._submitted = 0
        self._completed = 0
        self._outstanding = 0
        self._callbacks = 0
        self._bytes_submitted = 0
        self._accepted: set[int] = set()
        self._flow_numbers: dict[int, int] = {}   # numeric chunk id -> flow number

    # ------------------------------------------------------------------ #
    # Lifecycle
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
        if not 0 <= src < self.device_count or not 0 <= dst < self.device_count:
            raise BridgeError("fs_engine_add_link", 1, "endpoint outside the device range")
        bandwidth = float(bandwidth_gbps) / 8.0
        latency = float(latency_us) * 1000.0
        if bandwidth <= 0 or latency < 0:
            raise BridgeError("fs_engine_add_link", 1, "invalid bandwidth or latency")
        self._topology.connect(src, dst, bandwidth, latency, bool(bidirectional))

    def start(self) -> None:
        self._require_alive("fs_engine_start")
        if self._started:
            raise BridgeError("fs_engine_start", 2, "engine already started")
        self._started = True

    def destroy(self) -> dict:
        if self._destroyed:
            return {"already_destroyed": True}
        stats = {
            "submitted": self._submitted,
            "completed": self._completed,
            "bytes_submitted": self._bytes_submitted,
            "outstanding": 0,
            "callbacks": self._callbacks,
            "aborted": 0,
            "failed_submits": 0,
            "duplicate_flow_attempts": 0,
            "current_time_ns": self._queue.get_current_time(),
            "last_advance_target_ns": self._queue.get_current_time(),
            "advances": 0,
        }
        self._destroyed = True
        return stats

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def started(self) -> bool:
        return self._started

    def _require_alive(self, operation: str) -> None:
        if self._destroyed:
            raise BridgeError(operation, 2, "engine was destroyed")

    # ------------------------------------------------------------------ #
    # Clock
    # ------------------------------------------------------------------ #

    def now_ns(self) -> int:
        self._require_alive("fs_engine_now_ns")
        return self._queue.get_current_time()

    def next_event_ns(self) -> int | None:
        self._require_alive("fs_engine_next_event_ns")
        if self._queue.finished():
            return None
        return self._queue.next_event_time()

    def advance_to_ns(self, time_ns: int) -> None:
        self._require_alive("fs_engine_advance_to_ns")
        if not self._started:
            raise BridgeError("fs_engine_advance_to_ns", 2, "engine not started")
        if time_ns < self._queue.get_current_time():
            raise BridgeError(
                "fs_engine_advance_to_ns", 1, "simulated time cannot move backwards"
            )
        while not self._queue.finished() and self._queue.next_event_time() <= time_ns:
            self._queue.proceed()
        self._queue.advance_clock(time_ns)

    # ------------------------------------------------------------------ #
    # Flows
    # ------------------------------------------------------------------ #

    def set_completion_sink(self, sink: Callable[[int, int], None] | None) -> None:
        self._completion_sink = sink

    def submit_flow(
        self,
        flow_number: int,
        src: int,
        dst: int,
        bytes_: int,
        *,
        tag: int = 0,
        kv: bool = False,
        ep_operation: int | None = None,
    ) -> None:
        self._require_alive("fs_flow_submit")
        if not self._started:
            raise BridgeError("fs_flow_submit", 2, "engine not started")
        if not isinstance(flow_number, int) or isinstance(flow_number, bool) or flow_number <= 0:
            raise BridgeError("fs_flow_submit", 1, "flow_id must be a positive integer")
        if not isinstance(bytes_, int) or isinstance(bytes_, bool) or bytes_ < 0:
            raise BridgeError("fs_flow_submit", 1, "bytes must be a non-negative integer")
        if bytes_ > _MAX_EXACT_BYTES:
            raise BridgeError(
                "fs_flow_submit", 5, f"bytes {bytes_} exceed the exact 2^53 range"
            )
        if not 0 <= src < self.device_count or not 0 <= dst < self.device_count:
            raise BridgeError("fs_flow_submit", 1, "endpoint outside the device range")
        if flow_number in self._accepted:
            raise BridgeError(
                "fs_flow_submit", 6, "flow_id was already accepted in this run"
            )
        if ep_operation is not None and (kv or type(ep_operation) is not int
                                         or not 1 <= ep_operation <= _UINT64_MAX):
            raise BridgeError("fs_flow_submit_classified_batch", 1, "invalid EP flow or operation ID")
        self._topology.send(
            bytes_, int(src), int(dst), lambda fn=int(flow_number): self._on_completion(fn),
            kv=kv, ep_operation=ep_operation,
        )
        self._accepted.add(flow_number)
        self._submitted += 1
        self._outstanding += 1
        self._bytes_submitted += bytes_

    def _on_completion(self, flow_number: int) -> None:
        # Mirrors the native completion callback: record, notify, never re-enter.
        finish_ns = self._queue.get_current_time()
        self._completed += 1
        self._outstanding -= 1
        self._callbacks += 1
        try:
            self.ledger.record(flow_number, finish_ns)
        except Exception as error:  # pragma: no cover - defensive
            self.ledger.errors.append(f"ledger failure: {error!r}")
            return
        if self._completion_sink is not None:
            try:
                self._completion_sink(flow_number, finish_ns)
            except Exception as error:  # pragma: no cover - defensive
                self.ledger.errors.append(f"completion sink failure: {error!r}")

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        self._require_alive("fs_engine_stats_get")
        return {
            "submitted": self._submitted,
            "completed": self._completed,
            "bytes_submitted": self._bytes_submitted,
            "outstanding": self._outstanding,
            "callbacks": self._callbacks,
            "aborted": 0,
            "failed_submits": 0,
            "duplicate_flow_attempts": 0,
            "current_time_ns": self._queue.get_current_time(),
            "last_advance_target_ns": self._queue.get_current_time(),
            "advances": 0,
        }

    def _observe(self, src: int, dst: int) -> dict:
        self._require_alive("fs_engine_observe_link")
        if not 0 <= src < self.device_count or not 0 <= dst < self.device_count:
            raise BridgeError("fs_engine_observe_link", 1, "endpoint outside the device range")
        raw = self._topology.observe_link(src, dst)
        if not raw:
            raise BridgeError("fs_engine_observe_link", 1, "no such directed link")
        return raw

    @staticmethod
    def _scale(value: float) -> int:
        if not math.isfinite(value) or value <= 0.0:
            return 0
        return min(_round_half_away(value), _UINT64_MAX)

    def observe_kv_link(self, src: int, dst: int) -> dict:
        raw = self._observe(src, dst)
        return {
            "bandwidth_milli_bytes_per_ns": self._scale(raw["bandwidth"] * 1000.0),
            "non_kv_milli_bytes_per_ns": self._scale(raw["non_kv_share"] * 1000.0),
            "pending_non_kv_bytes": self._scale(raw["pending_non_kv"]),
            "remaining_kv_bytes": self._scale(raw["remaining_kv"]),
            "kv_submitted_bytes": raw["kv_submitted_bytes"],
            "latency_ns": _round_half_away(raw["latency_ns"]),
        }

    def observe_link(self, src: int, dst: int) -> dict:
        """Read-only snapshot of one directed link; never advances the engine."""
        raw = self._observe(src, dst)
        return {
            "src": int(src),
            "dst": int(dst),
            "active_flows": raw["active"] + raw["pending_flows"],
            "reserved": 0,
            "bandwidth_milli_bytes_per_ns": self._scale(raw["bandwidth"] * 1000.0),
            "share_milli_bytes_per_ns": self._scale(raw["share"] * 1000.0),
            "in_flight_bytes": self._scale(raw["remaining"] + raw["pending"]),
            "latency_ns": _round_half_away(raw["latency_ns"]),
            "pending_bytes": self._scale(raw["pending"]),
            "pending_flows": raw["pending_flows"],
            "reserved2": 0,
        }
