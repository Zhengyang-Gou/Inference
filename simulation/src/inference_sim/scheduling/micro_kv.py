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
    tier: int
    demoted: bool
    locked: bool = False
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

    def register_request(
        self, record, route, p_done_est_ns, kv_deadline_ns, demoted: bool, *, handoff_ns, kv_bytes: int | None = None,
    ):
        volume = record.prompt_tokens * self.state.token_bytes if kv_bytes is None else kv_bytes
        self.requests[record.id] = _Request(
            route, volume, p_done_est_ns, kv_deadline_ns,
            self.state.config.urgent_slack_ratio * handoff_ns,
            3 if demoted else 2, demoted,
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
        return transfers

    def retire_request(self, record_id: str) -> None:
        request = self.requests.get(record_id)
        if request is not None and not any(request.backlog.values()):
            del self.requests[record_id]

    def _score(self, request, now):
        raise NotImplementedError

    def _retier(self, request, now):
        old = request.tier
        score, demote = self._score(request, now)
        if demote:
            request.demoted = True
            request.tier = 3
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

    def _schedule_pump(self, when: int) -> None:
        if self._pump_at is not None and self._pump_at <= when:
            return
        self._pump_at = when

        def pump():
            if self._pump_at == when:
                self._pump_at = None
                self._pump_ports(when)

        self.clock.schedule_at(when, event_class=EventClass.DECIDE, callback=pump)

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
            due = request.tier == 3 and any(
                now - max(enqueued, ports[p].last_demoted_serve_ns or 0) >= config.demote_min_service_ns
                or ports[p].high_blocks_since_demoted >= config.demote_min_service_blocks
                for p in port_ids
            )
            if request.tier < 3:
                waiting_high.update(port_ids)
            # Keep Tier 1 (urgent feasible KV) strictly ahead of starvation-promoted Tier 3.
            order = 0 if request.tier == 1 else (
                1 if due and config.endpoint_gate else (2 if request.tier == 2 else 3)
            )
            scores.append((order, enqueued if request.tier == 3 else score, record_id))
        next_wakeup = None
        draining_for_demoted = set()
        for tier_order, _, record_id in sorted(scores):
            request = self.requests[record_id]
            tier = request.tier
            while request.blocks:
                transfer, start, enqueued = request.blocks[0]
                src, dst, _ = request.route[transfer.shard]
                endpoints = (src, dst)
                first = ports[src]
                second = ports[dst]
                if config.endpoint_gate:
                    due = tier == 3 and any(
                        now - max(enqueued, port.last_demoted_serve_ns or 0) >= config.demote_min_service_ns
                        or port.high_blocks_since_demoted >= config.demote_min_service_blocks
                        for port in (first, second)
                    )
                    if tier == 3 and not due and any(waiting_high[p] for p in endpoints):
                        self.stats["gate_blocks"] += 1
                        wake = min(
                            max(enqueued, port.last_demoted_serve_ns or 0) + config.demote_min_service_ns
                            for port in (first, second)
                        )
                        if wake > now:
                            next_wakeup = wake if next_wakeup is None else min(next_wakeup, wake)
                        break
                    # Only yield Tier 2 (never Tier 1 urgent flows) while draining for a due Tier 3 block.
                    if tier == 2 and draining_for_demoted.intersection(endpoints):
                        self.stats["gate_blocks"] += 1
                        break
                    factor = config.tier_watermarks[tier - 1]
                    dst_cap = second.cap_bytes * (0.5 if self.decode_ep_active(dst) else 1)
                    # Allow one oversized block on an empty endpoint when the
                    # user supplies a larger block limit than the watermark cap.
                    if any(port.in_flight_bytes >= factor * cap or (
                            port.in_flight_bytes and port.in_flight_bytes + transfer.nbytes > cap)
                           for port, cap in ((first, first.cap_bytes), (second, dst_cap))):
                        self.stats["gate_blocks"] += 1
                        if due:
                            draining_for_demoted.update(endpoints)
                        break
                request.blocks.popleft()
                pg = tier + 1
                start(transfer, priority_group=pg)
                self.bytes_by_pg[pg] += transfer.nbytes
                sampled = tier < 3
                if sampled:
                    self._sampled_transfers.add(transfer.id)
                for port in (first, second):
                    port.start(now, transfer.nbytes, sample_bw=sampled)
                    if tier == 3:
                        port.high_blocks_since_demoted = 0
                        port.last_demoted_serve_ns = now
                    elif tier < 3:
                        port.high_blocks_since_demoted += 1
                if tier < 3:
                    waiting_high.subtract(endpoints)
                    if request.blocks:
                        waiting_high.update(request.route[request.blocks[0][0].shard][:2])
                # A starvation-promoted Tier 3 admission sends one block only;
                # further blocks wait for completion or the next starvation window.
                if tier_order == 1:
                    break
            if not request.blocks:
                self.pending.pop(record_id)
        if next_wakeup is not None and self.pending:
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
        return score, request.demoted or slack < -config.demote_tolerance_ns


class EdfKvScheduler(MicroKvScheduler):
    def _score(self, request, now):
        return request.deadline_ns, request.demoted

    def _urgent_boundary(self, request, now):
        return now + request.urgent_ns + self._network_ns(request)



class SrptKvScheduler(MicroKvScheduler):
    def _score(self, request, now):
        return request.remaining, request.demoted

    def _urgent_boundary(self, request, now):
        # Remaining work is in bytes. Ready blocks always have positive work,
        # so SRPT uses the normal tier and inherits demoted-flow service.
        return 0
