"""Pure-Python shadow network engine matching native flowSim semantics.

Used exclusively by the prediction module (stage I) so candidate evaluation can
run inside the same process without touching the single process-wide native
flowSim engine.
"""

from __future__ import annotations

import heapq
import math
from typing import Callable, Sequence

from ..bridge.bandwidth import BandwidthPolicy
from ..bridge.engine import BridgeError, CompletionLedger
from ..cluster.fabric import ShortestPaths

__all__ = ["ShadowFlowEngine"]

_MAX_EXACT_BYTES = 1 << 53
_UINT64_MAX = (1 << 64) - 1
_COMPLETED_BYTES = 1e-7
_COMPLETION_ROUNDOFF_NS = 1e-10
_RESIDUAL_ROUNDOFF = 1e-12


def _round_half_away(value: float) -> int:
    """``std::round`` is half-away-from-zero; Python's ``round`` is banker's."""
    return int(math.floor(value + 0.5)) if value >= 0 else int(math.ceil(value - 0.5))


class _ShadowEventQueue:
    """Port of ``EventQueue.cc``: ``(time, id)`` ordering, monotonic ids, batch activation pop."""

    def __init__(self) -> None:
        self._now = 0
        self._next_id = 0
        self._heap: list[tuple[int, int, Callable, object]] = []
        self._cancelled: set[int] = set()

    def get_current_time(self) -> int:
        return self._now

    def finished(self) -> bool:
        heap = self._heap
        cancelled = self._cancelled
        while heap and cancelled and heap[0][1] in cancelled:
            cancelled.discard(heap[0][1])
            heapq.heappop(heap)
        return not heap

    def next_event_time(self) -> int:
        if self.finished():
            return _UINT64_MAX
        return self._heap[0][0]

    def schedule_event(self, time_ns: int, callback: Callable, arg: object = None) -> int:
        if time_ns < self._now or callback is None:
            raise ValueError("invalid shadow event time or callback")
        self._next_id += 1
        event_id = self._next_id
        heapq.heappush(self._heap, (time_ns, event_id, callback, arg))
        return event_id

    def cancel_event(self, event_id: int) -> None:
        self._cancelled.add(event_id)
        if len(self._cancelled) > 4 * (len(self._heap) + 1):
            cancelled = self._cancelled
            self._heap = [entry for entry in self._heap if entry[1] not in cancelled]
            heapq.heapify(self._heap)
            cancelled.clear()

    def proceed(self) -> None:
        if self.finished():
            raise RuntimeError("cannot advance an empty shadow queue")
        time_ns, _event_id, callback, arg = heapq.heappop(self._heap)
        self._now = time_ns
        if arg is None:
            callback()
        else:
            callback(arg)

    def take_current(self, callback: Callable) -> object | None:
        if self.finished():
            return None
        top = self._heap[0]
        if top[0] != self._now or top[2] is not callback:
            return None
        heapq.heappop(self._heap)
        return top[3]

    def advance_clock(self, time_ns: int) -> None:
        if time_ns < self._now or (not self.finished() and self._heap[0][0] <= time_ns):
            raise RuntimeError("unprocessed shadow event before requested time")
        self._now = time_ns


class _Link:
    __slots__ = (
        "key", "bandwidth", "latency", "active_chunks", "pending_chunks",
        "kv_submitted_bytes", "active_kv_count",
        "solve_available", "solve_unfixed_weight", "solve_unfixed_count",
    )

    def __init__(self, key: tuple[int, int], bandwidth: float, latency: float) -> None:
        self.key = key
        self.bandwidth = bandwidth
        self.latency = latency
        self.active_chunks: list[_Chunk] = []
        self.pending_chunks: set[_Chunk] = set()
        self.kv_submitted_bytes = 0
        self.active_kv_count = 0
        self.solve_available = 0.0
        self.solve_unfixed_weight = 0.0
        self.solve_unfixed_count = 0


class _Chunk:
    """Port of ``Chunk.cc`` (single route, direct link refs, one completion callback)."""

    __slots__ = (
        "id", "size", "remaining", "route", "links", "rate", "callback",
        "kv", "ep_operation", "weight", "fixed_epoch",
    )

    def __init__(
        self,
        chunk_id: int,
        size: int,
        route: tuple[int, ...],
        links: tuple[_Link, ...],
        callback: Callable[[], None],
        kv: bool,
        ep_operation: int | None,
    ) -> None:
        self.id = chunk_id
        self.size = size
        self.kv = kv
        self.ep_operation = ep_operation
        self.weight = 1.0
        self.remaining = float(size)
        self.route = route
        self.links = links
        self.rate = 0.0
        self.callback = callback
        self.fixed_epoch = 0

    def update_remaining_size(self, transmitted: float) -> None:
        if transmitted >= self.remaining:
            self.remaining = 0.0
        else:
            self.remaining -= transmitted


class _Topology:
    """Port of ``Topology.cc`` (incremental progressive filling + activation batching)."""

    def __init__(self, devices: int, npus: int, bandwidth_policy: BandwidthPolicy) -> None:
        if devices <= 0 or npus <= 0 or npus > devices:
            raise ValueError("invalid shadow topology dimensions")
        self.devices_count = devices
        self.npus_count = npus
        self.links: dict[tuple[int, int], _Link] = {}
        self._active_links: dict[tuple[int, int], _Link] = {}
        self.bandwidth_policy = bandwidth_policy
        self._paths: ShortestPaths | None = None
        self._route_links_cache: dict[tuple[int, int], tuple[tuple[int, ...], tuple[_Link, ...], int]] = {}
        self.event_queue: _ShadowEventQueue | None = None
        self._active: dict[int, _Chunk] = {}
        self._owned: dict[int, _Chunk] = {}
        self._next_id = 0
        self._accounted_at = 0
        self._max_bandwidth = 0.0
        self._completion_event: int | None = None
        self._completion_at = 0
        self._fixed_epoch = 0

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
        self._route_links_cache.clear()
        self.links[(src, dst)] = _Link((src, dst), bandwidth, latency)
        if bandwidth > self._max_bandwidth:
            self._max_bandwidth = bandwidth
        if both:
            if (dst, src) in self.links:
                raise ValueError("duplicate reverse shadow link")
            self.links[(dst, src)] = _Link((dst, src), bandwidth, latency)

    def _route_info(self, src: int, dst: int) -> tuple[tuple[int, ...], tuple[_Link, ...], int]:
        key = (src, dst)
        cached = self._route_links_cache.get(key)
        if cached is not None:
            return cached
        if self._paths is None:
            self._paths = ShortestPaths(self.npus_count, self.links)
        route = self._paths.route(src, dst)
        if not route:
            raise RuntimeError("no route between shadow endpoints")
        links = tuple(self.links[hop] for hop in zip(route, route[1:]))
        latency = sum(link.latency for link in links)
        if not math.isfinite(latency):
            raise BridgeError("fs_flow_submit", 1, "shadow activation time is out of range")
        rounded = math.ceil(latency)
        cached = (route, links, rounded)
        self._route_links_cache[key] = cached
        return cached

    def account_progress(self) -> float:
        assert self.event_queue is not None
        now = self.event_queue.get_current_time()
        elapsed = float(now - self._accounted_at)
        smallest = math.inf
        if elapsed > 0.0:
            for chunk in self._active.values():
                chunk.update_remaining_size(elapsed * chunk.rate)
                if chunk.remaining < smallest:
                    smallest = chunk.remaining
        else:
            for chunk in self._active.values():
                if chunk.remaining < smallest:
                    smallest = chunk.remaining
        self._accounted_at = now
        return smallest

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
            for chunk in link.active_chunks:
                op = chunk.ep_operation
                if op is not None:
                    counts[op] = counts.get(op, 0) + 1
            if not counts:
                continue
            fanout = mixed_fanout if link.active_kv_count > 0 else other_fanout
            for chunk in link.active_chunks:
                op = chunk.ep_operation
                if op is not None:
                    c = counts[op]
                    prev = fanout.get(chunk, 0)
                    if c > prev:
                        fanout[chunk] = c

        ep_weight = self.bandwidth_policy.ep_weight
        kv_weight = self.bandwidth_policy.kv_weight
        for chunk in self._active.values():
            if chunk.kv:
                chunk.weight = kv_weight / kv_connections[chunk.route[0], chunk.route[-1]]
            elif chunk.ep_operation is not None:
                denominator = mixed_fanout.get(chunk, other_fanout.get(chunk, 1))
                chunk.weight = ep_weight / denominator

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

        self._fixed_epoch += 1
        epoch = self._fixed_epoch
        for link in ordered_links:
            link.solve_available = link.bandwidth

        fixed_count = 0

        def fill(target: int, *, ep_only: bool) -> None:
            nonlocal fixed_count
            if fixed_count >= target:
                return
            residual = ep_priority and not ep_only
            unfixed_links: list[_Link] = []
            for link in ordered_links:
                count = 0
                weight = 0.0
                correction = 0.0
                for chunk in link.active_chunks:
                    if chunk.fixed_epoch == epoch:
                        continue
                    if ep_only and chunk.ep_operation is None:
                        continue
                    count += 1
                    if class_fair:
                        increment = chunk.weight - correction
                        weight_sum = weight + increment
                        correction = (weight_sum - weight) - increment
                        weight = weight_sum
                    else:
                        weight += 1.0
                link.solve_unfixed_count = count
                link.solve_unfixed_weight = weight
                if count > 0:
                    unfixed_links.append(link)

            while fixed_count < target:
                minimum = math.inf
                bottleneck: _Link | None = None
                for link in unfixed_links:
                    if link.solve_unfixed_count == 0:
                        continue
                    available = link.solve_available
                    if residual and available <= _RESIDUAL_ROUNDOFF * link.bandwidth:
                        available = 0.0
                    weight = link.solve_unfixed_weight
                    if class_fair and weight <= 0.0:
                        weight = sum(
                            c.weight for c in link.active_chunks
                            if c.fixed_epoch != epoch and (not ep_only or c.ep_operation is not None)
                        )
                        link.solve_unfixed_weight = weight
                    share = (available if available > 0.0 else 0.0) / weight
                    if share < minimum:
                        minimum = share
                        bottleneck = link
                if bottleneck is None or not math.isfinite(minimum) or (not residual and minimum <= 0.0):
                    raise RuntimeError("invalid max-min shadow bandwidth allocation")
                newly_fixed: list[_Chunk] = []
                for chunk in bottleneck.active_chunks:
                    if chunk.fixed_epoch != epoch and (not ep_only or chunk.ep_operation is not None):
                        chunk.fixed_epoch = epoch
                        chunk.rate = minimum * chunk.weight
                        newly_fixed.append(chunk)
                        fixed_count += 1
                any_empty = False
                for chunk in newly_fixed:
                    rate = chunk.rate
                    w_dec = chunk.weight if class_fair else 1.0
                    for hop_link in chunk.links:
                        hop_link.solve_available -= rate
                        if hop_link.solve_unfixed_count > 0:
                            hop_link.solve_unfixed_count -= 1
                            if hop_link.solve_unfixed_count == 0:
                                hop_link.solve_unfixed_weight = 0.0
                                any_empty = True
                            else:
                                hop_link.solve_unfixed_weight -= w_dec
                if any_empty:
                    unfixed_links = [lnk for lnk in unfixed_links if lnk.solve_unfixed_count > 0]

        if ep_priority:
            fill(sum(chunk.ep_operation is not None for chunk in self._active.values()), ep_only=True)
        fill(len(self._active), ep_only=False)

        delay = math.inf
        for chunk in self._active.values():
            if chunk.rate > 0.0:
                d = chunk.remaining / chunk.rate
                if d < delay:
                    delay = d
            elif chunk.remaining <= _COMPLETED_BYTES:
                delay = 0.0
        now = self.event_queue.get_current_time()
        if not math.isfinite(delay):
            raise RuntimeError("shadow flow completion time is out of range")
        ticks = math.ceil(max(0.0, delay - _COMPLETION_ROUNDOFF_NS))
        if ticks > _UINT64_MAX - now:
            raise RuntimeError("shadow flow completion time is out of range")
        self._completion_at = now + ticks
        self._completion_event = self.event_queue.schedule_event(self._completion_at, self._complete)

    def send(
        self, size: int, src: int, dst: int, callback: Callable[[], None], *,
        kv: bool = False, ep_operation: int | None = None,
    ) -> None:
        if self.event_queue is None:
            raise ValueError("shadow topology has no event queue")
        route, links, rounded_latency = self._route_info(src, dst)
        queue_delay = 0
        if size and ep_operation is not None and self.bandwidth_policy.kv_queue_delay_ns:
            for link in links:
                if link.active_kv_count > 0:
                    queue_delay = self.bandwidth_policy.kv_queue_delay_ns
                    break
        now = self.event_queue.get_current_time()
        if rounded_latency + queue_delay > _UINT64_MAX - now:
            raise BridgeError("fs_flow_submit", 1, "shadow activation time is out of range")
        self._next_id += 1
        numeric = self._next_id
        chunk = _Chunk(numeric, size, route, links, callback, kv, ep_operation)
        self._owned[numeric] = chunk
        for link in links:
            link.pending_chunks.add(chunk)
        activation = now + rounded_latency + queue_delay
        if not links or size == 0:
            self.event_queue.schedule_event(activation, self._complete_immediate, chunk)
        else:
            self.event_queue.schedule_event(activation, self._activate, chunk)
        if kv:
            for link in links:
                link.kv_submitted_bytes += size

    def _register_active(self, chunk: _Chunk) -> None:
        self._active[chunk.id] = chunk
        kv = chunk.kv
        active_links = self._active_links
        for link in chunk.links:
            link.pending_chunks.discard(chunk)
            if not link.active_chunks:
                active_links[link.key] = link
            link.active_chunks.append(chunk)
            if kv:
                link.active_kv_count += 1

    def _complete_immediate(self, chunk: _Chunk) -> None:
        self.account_progress()
        for link in chunk.links:
            link.pending_chunks.discard(chunk)
        del self._owned[chunk.id]
        chunk.callback()

    def _activate(self, chunk: _Chunk) -> None:
        assert self.event_queue is not None
        smallest = self.account_progress()
        self._register_active(chunk)

        now = self.event_queue.get_current_time()
        bytes_in_roundoff = self._max_bandwidth * (2.0 * _COMPLETION_ROUNDOFF_NS)
        if (
            (self._completion_event is None or self._completion_at > now)
            and bytes_in_roundoff < 1.0
            and smallest > bytes_in_roundoff
        ):
            while True:
                nxt = self.event_queue.take_current(self._activate)
                if nxt is None:
                    break
                self._register_active(nxt)
        self.recalculate()

    def _complete(self) -> None:
        self._completion_event = None
        self.account_progress()
        done: list[_Chunk] = []
        for numeric in list(self._active):
            chunk = self._active[numeric]
            if chunk.remaining <= _COMPLETED_BYTES:
                kv = chunk.kv
                for link in chunk.links:
                    link.active_chunks.remove(chunk)
                    if kv:
                        link.active_kv_count -= 1
                    if not link.active_chunks:
                        del self._active_links[link.key]
                done.append(chunk)
                del self._owned[numeric]
                del self._active[numeric]
        if not done:
            raise RuntimeError("shadow completion made no progress")
        if len(done) > 1:
            done.sort(key=lambda item: item.id)
        self.recalculate()
        for chunk in done:
            chunk.callback()

    def outstanding(self) -> int:
        return len(self._owned)

    def observe_link(self, src: int, dst: int) -> dict:
        link = self.links.get((src, dst))
        if link is None:
            return {}
        assert self.event_queue is not None
        now = self.event_queue.get_current_time()
        elapsed = float(now - self._accounted_at) if now >= self._accounted_at else 0.0
        share = 0.0
        remaining = 0.0
        non_kv_share = 0.0
        remaining_kv = 0.0
        for chunk in link.active_chunks:
            rate = chunk.rate
            share += rate
            left = chunk.remaining - elapsed * rate
            if left < 0.0:
                left = 0.0
            remaining += left
            if chunk.kv:
                remaining_kv += left
            else:
                non_kv_share += rate
        pending = 0.0
        pending_non_kv = 0.0
        for chunk in link.pending_chunks:
            rem = chunk.remaining
            pending += rem
            if chunk.kv:
                remaining_kv += rem
            else:
                pending_non_kv += rem
        return {
            "bandwidth": link.bandwidth,
            "share": share,
            "remaining": remaining,
            "active": len(link.active_chunks),
            "pending": pending,
            "pending_flows": len(link.pending_chunks),
            "latency_ns": link.latency,
            "non_kv_share": non_kv_share,
            "remaining_kv": remaining_kv,
            "pending_non_kv": pending_non_kv,
            "kv_submitted_bytes": link.kv_submitted_bytes,
        }


class ShadowFlowEngine:
    """Python stand-in with the same surface the unified clock expects."""

    is_shadow = True

    def __init__(
        self, *, device_count: int, npu_count: int | None = None,
        bandwidth_policy: BandwidthPolicy = BandwidthPolicy(),
    ) -> None:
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
            raise BridgeError("fs_engine_advance_to_ns", 1, "simulated time cannot move backwards")
        while not self._queue.finished() and self._queue.next_event_time() <= time_ns:
            self._queue.proceed()
        self._queue.advance_clock(time_ns)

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
                "fs_flow_submit", 5,
                f"bytes {bytes_} exceed the exact 2^53 range used by flowSim",
            )
        if not 0 <= src < self.device_count or not 0 <= dst < self.device_count:
            raise BridgeError("fs_flow_submit", 1, "endpoint outside the device range")
        if flow_number in self._accepted:
            raise BridgeError("fs_flow_submit", 6, "flow_id was already accepted in this run")
        if ep_operation is not None and (
            kv or type(ep_operation) is not int or not 1 <= ep_operation <= _UINT64_MAX
        ):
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

    def observe_links_batch(self, pairs: Sequence[tuple[int, int]]) -> list[tuple[int, int, int, int, int, int, int]]:
        scale = self._scale
        result = []
        for src, dst in pairs:
            raw = self._observe(src, dst)
            result.append((
                scale(raw["bandwidth"] * 1000.0),
                scale(raw["share"] * 1000.0),
                scale(raw["remaining"] + raw["pending"]),
                raw["active"] + raw["pending_flows"],
                _round_half_away(raw["latency_ns"]),
                scale(raw["pending"]),
                raw["pending_flows"],
            ))
        return result

    def observe_kv_links_batch(self, pairs: Sequence[tuple[int, int]]) -> list[tuple[int, int, int, int, int, int]]:
        scale = self._scale
        result = []
        for src, dst in pairs:
            raw = self._observe(src, dst)
            result.append((
                scale(raw["bandwidth"] * 1000.0),
                scale(raw["non_kv_share"] * 1000.0),
                scale(raw["pending_non_kv"]),
                scale(raw["remaining_kv"]),
                raw["kv_submitted_bytes"],
                _round_half_away(raw["latency_ns"]),
            ))
        return result
