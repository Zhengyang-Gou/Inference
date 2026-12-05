"""Event-driven layered KV submission with directional NIC watermarks."""

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable

from ..contracts import EventClass
from ..kv.transfer import KvTransfer


@dataclass
class _Request:
    route: tuple
    remaining: int
    p_done_ns: int
    deadline_ns: int
    urgent_ns: float
    handoff_ns: int
    tier: int
    macro_demoted: bool
    locked: bool = False
    physically_late: bool = False
    inflight_bytes: int = 0
    last_guaranteed_serve_ns: int = -1
    blocks: deque[tuple[KvTransfer, Callable, int]] = field(default_factory=deque)
    backlog: Counter = field(default_factory=Counter)


class MicroKvScheduler:
    def __init__(self, state, clock, *, decode_ep_active=lambda _: False):
        self.state = state
        self.clock = clock
        self.decode_ep_active = decode_ep_active
        self.requests: dict[str, _Request] = {}
        self.pending: dict[str, None] = {}
        self.stats = Counter()
        self.bytes_by_pg = Counter()
        self._sampled_transfers: set[str] = set()
        self._pump_at: int | None = None
        self._pump_gen = 0

    def register_request(
        self, record, route, p_done_est_ns, kv_deadline_ns, demoted: bool, *, handoff_ns, kv_bytes: int | None = None,
    ):
        volume = record.prompt_tokens * self.state.token_bytes if kv_bytes is None else kv_bytes
        self.requests[record.id] = _Request(
            route, volume, p_done_est_ns, kv_deadline_ns,
            self.state.config.urgent_slack_ratio * handoff_ns,
            handoff_ns, 3 if demoted else 2, demoted,
        )

    def on_prefill_progress(self, record_id, new_p_done_est_ns, locked: bool = False):
        request = self.requests.get(record_id)
        if request is None or request.locked:
            return
        request.deadline_ns += new_p_done_est_ns - request.p_done_ns
        request.p_done_ns = new_p_done_est_ns
        request.locked = locked
        if request.blocks:
            self._schedule_pump(self.clock.now_ns())

    def enqueue_transfer(self, record_id, transfer: KvTransfer, start_callback):
        request = self.requests[record_id]
        now = self.clock.now_ns()
        request.blocks.append((transfer, start_callback, now))
        self.pending[record_id] = None
        src, dst, _ = request.route[transfer.shard]
        for port in (src, dst):
            request.backlog[port] += transfer.nbytes
            self.state.ports[port].add_backlog(request.tier, transfer.nbytes)
        self._schedule_pump(now)

    def on_transfer_complete(self, record_id, transfer: KvTransfer, now_ns: int):
        request = self.requests[record_id]
        src, dst, _ = request.route[transfer.shard]
        sampled = transfer.id in self._sampled_transfers
        self._sampled_transfers.discard(transfer.id)
        for port_id in (src, dst):
            telemetry = self.state.ports[port_id]
            telemetry.complete(now_ns, transfer.nbytes, self.state.config, sample_bw=sampled)
            telemetry.add_backlog(request.tier, -transfer.nbytes)
            request.backlog[port_id] -= transfer.nbytes
        request.remaining -= transfer.nbytes
        request.inflight_bytes -= transfer.nbytes
        if self.pending:
            self._schedule_pump(now_ns)

    def discard_request(self, record_id: str):
        """Drop queued blocks. Keep the route until submitted transfers settle."""
        request = self.requests.get(record_id)
        if request is None:
            return ()
        transfers = []
        while request.blocks:
            transfer, _, _ = request.blocks.popleft()
            transfers.append(transfer)
            for port in request.route[transfer.shard][:2]:
                request.backlog[port] -= transfer.nbytes
                self.state.ports[port].add_backlog(request.tier, -transfer.nbytes)
        self.pending.pop(record_id, None)
        if not self.pending:
            self._invalidate_pump()
        return transfers

    def retire_request(self, record_id: str) -> None:
        request = self.requests.get(record_id)
        if request is not None and not any(request.backlog.values()):
            del self.requests[record_id]
        if not self.pending:
            self._invalidate_pump()

    def _score(self, request, now):
        raise NotImplementedError

    def _retier(self, request, now):
        old = request.tier
        score, demote = self._score(request, now)
        if demote:
            request.tier = 3
        elif old == 3:
            if self._can_recover(request, now):
                request.tier = 1 if score <= self._urgent_boundary(request, now) else 2
        elif old == 2 and score <= self._urgent_boundary(request, now):
            request.tier = 1
        elif old == 1 and score > self._urgent_boundary(request, now) + 0.4 * request.urgent_ns:
            request.tier = 2
        if request.tier != old:
            self.stats["promotions" if request.tier < old else "demotions"] += 1
            for port_id, nbytes in request.backlog.items():
                port = self.state.ports[port_id]
                port.add_backlog(old, -nbytes)
                port.add_backlog(request.tier, nbytes)
        return score

    def _urgent_boundary(self, request, now):
        return request.urgent_ns

    def _can_recover(self, request, now):
        return True

    def _invalidate_pump(self) -> None:
        if self._pump_at is not None:
            self._pump_at = None
            self._pump_gen += 1

    def _schedule_pump(self, when: int) -> None:
        if not self.pending or (self._pump_at is not None and self._pump_at <= when):
            return
        self._pump_at = when
        self._pump_gen += 1
        generation = self._pump_gen

        def pump():
            self._invalidate_pump()
            self._pump_ports(when)

        self.clock.schedule_at(
            when, event_class=EventClass.DECIDE, callback=pump,
            cancel_if=lambda: generation != self._pump_gen or not self.pending,
        )

    def _service_due(self, port_ids, enqueued, now):
        config = self.state.config
        return any(
            now - enqueued >= config.demote_min_service_ns
            or port.high_blocks_since_demoted >= config.demote_min_service_blocks
            for port_id in port_ids for port in (self.state.ports[port_id],)
        )

    def _pump_ports(self, now: int) -> None:
        config = self.state.config
        ports = self.state.ports
        waiting_high: Counter = Counter()
        scores = []
        for record_id in self.pending:
            request = self.requests[record_id]
            score = self._retier(request, now)
            transfer, _, enqueued = request.blocks[0]
            port_ids = request.route[transfer.shard][:2]
            due = config.endpoint_gate and request.tier == 3 and self._service_due(port_ids, enqueued, now)
            if request.tier < 3:
                waiting_high.update(port_ids)
            # An overdue block can claim one slot before urgent refills.
            order = 0 if due else request.tier
            last_served = request.last_guaranteed_serve_ns if due else -1
            scores.append((order, enqueued if request.tier == 3 else score, last_served, record_id))
        next_wakeup = None
        reserved = {}
        served_demoted = set()
        for tier_order, _, _, record_id in sorted(scores):
            request = self.requests[record_id]
            tier = request.tier
            while request.blocks:
                transfer, start, enqueued = request.blocks[0]
                src, dst, _ = request.route[transfer.shard]
                endpoints = (src, dst)
                first = ports[src]
                second = ports[dst]
                if config.endpoint_gate:
                    due = tier_order == 0 and self._service_due(endpoints, enqueued, now)
                    if tier == 3 and any(port in reserved or port in served_demoted for port in endpoints):
                        break
                    if tier == 3 and not due and any(waiting_high[p] for p in endpoints):
                        self.stats["gate_blocks"] += 1
                        wake = enqueued + config.demote_min_service_ns
                        if wake > now:
                            next_wakeup = wake if next_wakeup is None else min(next_wakeup, wake)
                        break
                    factor = 1.0 if due else config.tier_watermarks[tier - 1]
                    dst_cap = second.cap_bytes * (0.5 if self.decode_ep_active(dst) else 1)
                    limits = ((src, first, first.cap_bytes), (dst, second, dst_cap))
                    # One overdue block may exceed the soft Tier 3 watermark.
                    # Keep its slot available on both ends if a hard cap blocks it.
                    if any(
                        port.in_flight_bytes >= factor * cap
                        or (port.in_flight_bytes or port_id in reserved)
                        and port.in_flight_bytes + transfer.nbytes > cap - reserved.get(port_id, 0)
                        for port_id, port, cap in limits
                    ):
                        self.stats["gate_blocks"] += 1
                        if due:
                            for port_id, _, cap in limits:
                                reserved[port_id] = min(transfer.nbytes, cap)
                        break
                request.blocks.popleft()
                pg = tier + 1
                start(transfer, priority_group=pg)
                self.bytes_by_pg[pg] += transfer.nbytes
                request.inflight_bytes += transfer.nbytes
                sampled = tier < 3
                if sampled:
                    self._sampled_transfers.add(transfer.id)
                for port in (first, second):
                    port.start(now, transfer.nbytes, sample_bw=sampled)
                    if tier == 3:
                        port.high_blocks_since_demoted = 0
                    else:
                        port.high_blocks_since_demoted += 1
                if tier < 3:
                    waiting_high.subtract(endpoints)
                    if request.blocks:
                        waiting_high.update(request.route[request.blocks[0][0].shard][:2])
                if due:
                    served_demoted.update(endpoints)
                    request.last_guaranteed_serve_ns = now
                    break
            if not request.blocks:
                self.pending.pop(record_id)
        if not self.pending:
            self._invalidate_pump()
        elif next_wakeup is not None:
            self._schedule_pump(next_wakeup)

    def _network_ns(self, request) -> float:
        rate = min(
            min(path_rate, self.state.ports[src].res_bw_bytes_per_ns,
                self.state.ports[dst].res_bw_bytes_per_ns)
            for src, dst, path_rate in request.route
        )
        return request.remaining / (rate * len(request.route))


class PfflsKvScheduler(MicroKvScheduler):
    def _score(self, request, now):
        network = self._network_ns(request)
        slack = request.deadline_ns - now - network
        comp = max(0, request.p_done_ns - now)
        config = self.state.config
        score = slack + config.pipe_headroom_weight * max(0, comp - network)
        if request.locked and not request.physically_late:
            # In-flight blocks may already be at the receiver. The engine
            # exposes no partial delivery count, so credit them in full here.
            unsent = request.remaining - request.inflight_bytes
            line_rate = sum(
                min(path_rate, self.state.ports[src].line_rate_bytes_per_ns,
                    self.state.ports[dst].line_rate_bytes_per_ns)
                for src, dst, path_rate in request.route
            )
            hard_deadline = request.p_done_ns + request.handoff_ns
            request.physically_late = now + unsent / line_rate > hard_deadline
        return score, request.macro_demoted or request.physically_late or slack < -config.demote_tolerance_ns

    def _can_recover(self, request, now):
        return request.deadline_ns - now >= self._network_ns(request)


class EdfKvScheduler(MicroKvScheduler):
    def _score(self, request, now):
        return request.deadline_ns, request.macro_demoted

    def _urgent_boundary(self, request, now):
        return now + request.urgent_ns + self._network_ns(request)



class SrptKvScheduler(MicroKvScheduler):
    def _score(self, request, now):
        return request.remaining, request.macro_demoted

    def _urgent_boundary(self, request, now):
        # Remaining work is in bytes. Ready blocks always have positive work,
        # so SRPT uses the normal tier and inherits demoted-flow service.
        return 0
