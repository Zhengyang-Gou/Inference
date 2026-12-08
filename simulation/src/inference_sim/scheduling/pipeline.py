"""Connect online scheduling decisions to the real request lifecycle."""

from collections import Counter, defaultdict
from math import ceil
from time import perf_counter_ns

from ..config import PAPER_BASELINE_BINDING_MODES
from ..contracts import EventClass, EventKind
from ..requests.pipeline import FixedBindingPipeline, RequestState
from .macro_binder import BindDecision, LeastLoadedBinder, PendingRequest, WindowJointBinder
from .micro_kv import EdfKvScheduler, PfflsKvScheduler, SrptKvScheduler
from .paper_baselines import PaperBaselineBinder
from .state import SharedSchedulerState


def _quantiles(samples, points):
    values = sorted(samples)
    return {
        **{f"p{p}": values[max(0, ceil(p * len(values) / 100) - 1)] if values else None for p in points},
        "max": values[-1] if values else None,
    }


class JointScheduledPipeline(FixedBindingPipeline):
    paper_baseline: PaperBaselineBinder | None = None

    def __init__(self, *, scheduling, predictor, slos, gate_mode="ready", ep_priority=False,
                 routing_seed=0, prefix_block_tokens=None, **kwargs):
        super().__init__(oracle_output_length=scheduling.length_estimator == "oracle", **kwargs)
        self.scheduling = scheduling
        self.predictor = predictor
        self.slos = slos
        self.shared = SharedSchedulerState(self.layout, self.runtimes, self.geometry, scheduling)
        if self.fixed_binding_label in PAPER_BASELINE_BINDING_MODES:
            # Workload hashes use the Prefill cache block width, independently of
            # the Decode allocator's page width. Retain that metadata in cache-off runs.
            prefill_cache = getattr(self.prefill, "prefix_cache", None)
            prefill_page_tokens = prefix_block_tokens or (prefill_cache.block_tokens if prefill_cache else 16)
            self.paper_baseline = PaperBaselineBinder(
                self.fixed_binding_label, self.shared, seed=routing_seed,
                prefill_page_tokens=prefill_page_tokens, decode_page_tokens=self.decode_page_tokens,
                predictor=self.predictor,
            )
        self.macro = self.paper_baseline
        if self.fixed_binding_label == "least_loaded":
            self.macro = LeastLoadedBinder()
        elif self.fixed_binding_label == "window_joint":
            self.macro = WindowJointBinder()
        self.micro = None
        if gate_mode != "ready":
            micro_cls = {
                "p_ffls": PfflsKvScheduler, "edf": EdfKvScheduler, "srpt": SrptKvScheduler,
            }[gate_mode]
            self.micro = micro_cls(self.shared, self.clock, decode_ep_active=self._decode_ep_active)
        self._shared_decode_ports = defaultdict(set)
        if self.micro is not None and not ep_priority and not hasattr(self.clock.engine, "ns3_config"):
            for (_, d), route in self.shared.routes.items():
                ranks = self.layout.instance_ranks(d.instance)
                if self.runtimes[d.instance].instance.parallel.ep > 1 and len({r.node for r in ranks}) > 1:
                    for _, dst, _ in route:
                        self._shared_decode_ports[dst].add(d.instance)
        self.pending = {}
        self.active: dict[str, BindDecision] = {}
        self.decisions: dict[str, BindDecision] = {}
        self._prefill_remaining: dict[str, int] = {}
        self._running_prefill: dict[str, tuple[int, int]] = {}
        self._running_prefill_wave: dict[str, tuple[int, int, int]] = {}
        self._routing_p_hits: dict[str, int] = {}
        self._oracle_remaining: dict[str, int] = {}
        self._window_at: int | None = None
        self._window_gen = 0
        self._last_solve_ns: int | None = None
        self._deferred: set[str] = set()
        self._capacity_blocked: bool = False
        self.window_solve_ns: list[int] = []
        self.window_decision_ns: list[int] = []
        self.stats = Counter()
        self.rejected: list[str] = []

    def submit(self, spec):
        return self._schedule_arrival(spec, self._arrive, validate_binding=self.macro is None)

    def _decode_ep_active(self, port):
        return any(self._ep_queues[inst].running for inst in self._shared_decode_ports.get(port, ())
                   if inst in self._ep_queues)

    def _arrive(self, record, spec):
        if record.terminal:
            return
        now = self.clock.now_ns()
        slo = self.slos[record.id]
        prompt = record.prompt_tokens
        ttft = slo.ttft_budget_ns(self.predictor.prefill_base_ns(prompt))
        admit_max = record.arrival_ns + ttft - self.predictor.prefill_base_ns(prompt)
        if self.paper_baseline is None and self.scheduling.length_estimator == "oracle":
            self._oracle_remaining[record.id] = max(0, spec.max_output_tokens - 1)
        req = self._pending_request(record, spec, ttft, admit_max, slo)
        if self.macro is None:
            self._sync(now)
            p = self.shared.prefill[record.prefill_instance][record.prefill_rank or 0]
            d = next(p for p in self.shared.decode
                     if (p.instance, p.rank) == (record.decode_instance, record.decode_rank or 0))
            p_hit = self.shared.prefill_hit_tokens(p, req.prefix_hashes, prompt) if req.prefix_hashes else 0
            d_hit = self.shared.decode_hit_tokens(d, req.prefix_hashes, prompt) if req.prefix_hashes else 0
            p_start, p_done, predicted_ttft, _ = self.predictor.predict_prefill(
                self.shared, p, req, now, p_hit_tokens=p_hit,
            )
            step = self.predictor.predict_decode_step_ns(self.shared.decode_ranks, d, prompt)
            route = self.shared.routes.get((p, d))
            _, handoff, _ = self.predictor.predict_handoff_ns(
                self.shared, p_start, p_done, route, (prompt - d_hit) * self.shared.token_bytes,
                step, now, cached_bytes=max(0, p_hit - d_hit) * self.shared.token_bytes,
            ) if route else (p_done, 0, 0.0)
            decision = BindDecision(req, p, d, p_done, predicted_ttft, handoff, step, 0, True,
                                    p_hit_tokens=p_hit, d_hit_tokens=d_hit)
            self._register(record, decision)
            self._bind(record, spec)
            return

        self.pending[record.id] = spec, ttft, admit_max, slo
        window = self.scheduling.window_ns
        urgent = admit_max - now <= window
        wait_for_window = self.fixed_binding_label == "window_joint" and not urgent
        self._schedule_window(now + window if wait_for_window else now)

    def _pending_request(self, record, spec, ttft, admit_max, slo) -> PendingRequest:
        remaining = 0 if self.paper_baseline is not None else self._estimated_growth(record)
        return PendingRequest(record.id, record.arrival_ns, record.prompt_tokens,
                              record.prompt_tokens + remaining, ttft, admit_max, slo, spec.prefix_hashes)

    def _estimated_growth(self, record) -> int:
        # The KV written by a Decode step corresponds to the previous token.
        if self.scheduling.length_estimator == "oracle":
            output_kv = self._oracle_remaining[record.id]
        else:
            output_kv = max(0, record.emitted + self.shared.length.expected_remaining(record.emitted) - 1)
        if self.decode_reserve_mode == "dynamic_paged":
            return ceil(output_kv / self.decode_page_tokens) * self.decode_page_tokens
        return output_kv

    def _sync(self, now):
        prefill = {}
        contexts = defaultdict(list)
        growth = Counter()
        min_itl_guard = float("inf")
        paper = self.paper_baseline
        if paper is not None:
            paper.clear_load()
        queued_cont = defaultdict(list)
        queued_pend = defaultdict(list)
        running_wave = defaultdict(lambda: defaultdict(list))
        wave_start = {}
        prefill_role_short = Counter()
        prefill_role_long = Counter()
        prefill_role_demoted = Counter()
        use_exact = paper is None and self.fixed_binding_label == "window_joint"
        for record_id, decision in self.active.items():
            record = self.records[record_id]
            if record.terminal:
                continue
            prefill_active = record_id in self._prefill_remaining
            if paper is not None:
                paper.track_load(
                    decision.prefill, decision.decode, decision.request,
                    prefill_active=prefill_active,
                    p_hit_tokens=self._routing_p_hits.get(record_id, record.p_hit_tokens),
                    decode_running=record.state is RequestState.DECODING,
                )
            if prefill_active:
                if decision.demoted:
                    prefill_role_demoted[decision.prefill.instance] += 1
                elif getattr(decision, "is_heavy", False):
                    prefill_role_long[decision.prefill.instance] += 1
                else:
                    prefill_role_short[decision.prefill.instance] += 1
                tokens, count, until, running, weight, running_reqs = prefill.get(
                    decision.prefill, (0, 0, 0, 0, 0.0, 0),
                )
                running_entry = self._running_prefill.get(record_id)
                running_tokens, done = running_entry if running_entry is not None else (0, 0)
                queued = self._prefill_remaining[record_id] - running_tokens
                prefill[decision.prefill] = (
                    tokens + queued, count + 1, max(until, done),
                    running + running_tokens, weight + 1 / decision.request.ttft_budget_ns,
                    running_reqs + int(running_entry is not None),
                )
                if use_exact:
                    wave_entry = self._running_prefill_wave.get(record_id)
                    if wave_entry is not None:
                        wtok, wctx, wstart = wave_entry
                        inst = decision.prefill.instance
                        running_wave[inst][decision.prefill].append((wtok, wctx))
                        prev_s = wave_start.get(inst)
                        if prev_s is None or wstart < prev_s:
                            wave_start[inst] = wstart
                    if queued > 0:
                        offset = record.prompt_tokens - queued
                        entry_q = (queued, offset, record_id, record.arrival_ns + decision.request.ttft_budget_ns, decision.demoted)
                        if running_entry is not None or offset > record.p_hit_tokens:
                            queued_cont[decision.prefill].append(entry_q)
                        else:
                            queued_pend[decision.prefill].append(entry_q)
            # Keep every non-terminal active request visible on its bound D rank
            # without peeking at future max_output_tokens.
            contexts[decision.decode].append(record.prompt_tokens + record.emitted)
            min_itl_guard = min(min_itl_guard, decision.request.slo.itl_ns - self.scheduling.itl_guard_margin_ns)
            if paper is None and self.decode_reserve_mode == "dynamic_paged":
                pages = self._decode_growth_res.get(record_id, ())
                runtime = self.runtimes[record.decode_instance]
                if getattr(runtime, "prefix_cache", None) is not None:
                    pages = [res for res in pages if runtime.ledger.reservation(res).note == "decode KV page"]
                allocated = len(pages) // self.geometry.shards * self.decode_page_tokens
                growth[decision.decode] += max(
                    0, (self._estimated_growth(record) - allocated) * self.shared.shard_token_bytes,
                )
        if use_exact:
            exact_until = {}
            for inst, members in running_wave.items():
                exact_until[inst] = max(
                    now, wave_start[inst] + self.predictor.prefill_running_wave_ns(inst, members),
                )
            exact_prefill = {}
            done_map_all = {}
            for inst, placements in self.shared.prefill.items():
                inst_until = exact_until.get(inst, 0)
                inst_queues = {}
                raw_by_rank = {}
                for p in placements:
                    raw = (*queued_cont.get(p, ()), *queued_pend.get(p, ()))
                    raw_by_rank[p] = raw
                    if raw:
                        inst_queues[p] = [(q, off, rid) for q, off, rid, _, _ in raw]
                done_map = (
                    self.predictor.prefill_baseline_done_ns(inst, inst_queues, max(now, inst_until))
                    if inst_queues and hasattr(self.predictor, "prefill_baseline_done_ns")
                    else {}
                )
                done_map_all.update(done_map)
                for p in placements:
                    entry = prefill.get(p)
                    q_items = tuple(
                        (q, off, (dl - done_map[rid]) if (not is_dem and rid in done_map and dl > done_map[rid]) else None)
                        for q, off, rid, dl, is_dem in raw_by_rank[p]
                    )
                    if entry is None:
                        exact_prefill[p] = (0, 0, inst_until, 0, 0.0, 0, q_items, True)
                    else:
                        tokens, count, until, running, weight, running_reqs = entry
                        exact_prefill[p] = (
                            tokens, count, inst_until if inst in exact_until else until,
                            running, weight, running_reqs, q_items, True,
                        )
            prefill = exact_prefill
            if self.micro is not None:
                for rid, decision in self.active.items():
                    if rid not in self._prefill_remaining:
                        continue
                    req_m = self.micro.requests.get(rid)
                    if req_m is None or req_m.locked:
                        continue
                    inst = decision.prefill.instance
                    if rid in done_map_all:
                        est_done = done_map_all[rid]
                    elif inst in exact_until and rid in self._running_prefill_wave:
                        est_done = exact_until[inst]
                    else:
                        continue
                    if abs(est_done - req_m.p_done_ns) >= 5_000_000:
                        self.micro.on_prefill_progress(rid, est_done)
        prefill_roles = {
            inst: (prefill_role_short[inst], prefill_role_long[inst], prefill_role_demoted[inst])
            for inst in self.shared.prefill
        }
        self.shared.reconcile(
            prefill, {d: (values, growth[d]) for d, values in contexts.items()}, now,
            min_itl_guard_ns=min_itl_guard, prefill_roles=prefill_roles,
        )

    def _has_live_pending(self):
        return any(not self.records[record_id].terminal for record_id in self.pending)

    def _invalidate_window(self):
        if self._window_at is not None:
            self._window_at = None
            self._window_gen += 1

    def _schedule_window(self, when):
        if not self._has_live_pending():
            self._invalidate_window()
            return
        if when == self._last_solve_ns:
            # A release caused by a decision at this tick cannot be seen by
            # that same solve. Preserve the wake at the next clock tick.
            when += 1
        if self._window_at is not None and self._window_at <= when:
            return
        self._window_at = when
        self._window_gen += 1
        generation = self._window_gen

        def solve():
            self._invalidate_window()
            self._solve(when)

        self.clock.schedule_at(
            when, event_class=EventClass.DECIDE, callback=solve,
            cancel_if=lambda: generation != self._window_gen or not self._has_live_pending(),
        )

    def _wake_deferred(self, now):
        if not self.pending:
            return
        if self.fixed_binding_label != "window_joint" or any(
            not self.records[record_id].terminal for record_id in self._deferred
        ):
            self._schedule_window(now)

    def _on_binding_capacity_released(self):
        if not self.pending:
            return
        if (self.fixed_binding_label != "window_joint"
                or self._capacity_blocked
                or self._window_at is None):
            self._wake_deferred(self.clock.now_ns())

    def _solve(self, now):
        for record_id in tuple(self.pending):
            if self.records[record_id].terminal:
                self.pending.pop(record_id)
                self._deferred.discard(record_id)
        if not self.pending:
            self._invalidate_window()
            return
        self._last_solve_ns = now
        started = perf_counter_ns()
        self._sync(now)
        requests = [self._pending_request(self.records[key], spec, ttft, admit_max, slo)
                    for key, (spec, ttft, admit_max, slo) in self.pending.items()]
        result = self.macro.bind_window(now, requests, self.shared, self.predictor)
        if (result.has_unevaluated and not self.active and not self._transfer_ops
                and not result.admitted and not result.demoted_admitted):
            # Let the capped fast path stand whenever it can make progress.
            # An idle deployment must evaluate its tail before rejecting it.
            result = self.macro.bind_window(now, requests, self.shared, self.predictor, exhaustive=True)
        self.window_solve_ns.append(result.solve_wall_ns)
        self.window_decision_ns.append(perf_counter_ns() - started)
        self._deferred = {req.id for req in result.deferred}
        self._capacity_blocked = result.capacity_blocked
        self.stats["deferrals"] += len(result.deferred)
        self.stats["relocates"] += result.relocates
        self.stats["swaps"] += result.swaps
        for decision in (*result.admitted, *result.demoted_admitted):
            record = self.records[decision.request.id]
            spec, *_ = self.pending.pop(record.id)
            self._register(record, decision)
            self._bind_placement(record, spec, decision.prefill, decision.decode)
        if not self._has_live_pending():
            self._invalidate_window()
            return
        if result.retry_ns is not None:
            self._schedule_window(result.retry_ns)
        elif not self.active and self._transfer_ops:
            # Terminal requests can still hold source KV until their in-flight
            # reads finish. Completion will wake the macro solver.
            return
        elif not self.active:
            for req in result.deferred:
                self._reject(req, now)
        # If all remaining requests already missed their admission deadlines,
        # wait for a physical release instead of polling unchanged constraints.

    def _reject(self, req, now):
        self.pending.pop(req.id)
        self.rejected.append(req.id)
        record = self.records[req.id]
        reason = "no feasible P/D slot in an idle deployment"
        record.cancel(now, reason)
        self.clock.schedule_at(now, EventKind.REQUEST_CANCEL, request=record.identity,
                               payload={"reason": reason, "state": record.state.value})
        self._cleanup_reservations(record)

    def _register(self, record, decision):
        self.active[record.id] = self.decisions[record.id] = decision
        self._prefill_remaining[record.id] = record.prompt_tokens - decision.p_hit_tokens
        if self.micro is not None:
            tx_bytes = (record.prompt_tokens - decision.d_hit_tokens) * self.geometry.token_bytes()
            self._register_micro(record, decision, tx_bytes)

    def _register_micro(self, record, decision, tx_bytes):
        route = self.shared.routes.get((decision.prefill, decision.decode))
        if route and tx_bytes:
            handoff = decision.request.slo.handoff_ns
            self.micro.register_request(
                record, route, decision.p_done_ns, decision.p_done_ns + handoff - ceil(1.5 * decision.decode_step_ns),
                decision.demoted, handoff_ns=handoff, kv_bytes=tx_bytes,
            )

    def _reserve_kv(self, spec):
        super()._reserve_kv(spec)
        record = self.records[spec.id]
        decision = self.active[spec.id]
        self._prefill_remaining[spec.id] = record.prompt_tokens - record.p_hit_tokens
        routing_hit = record.p_hit_tokens
        if routing_hit == record.prompt_tokens - 1 and spec.prefix_hashes:
            routing_hit = max(
                routing_hit,
                self.shared.prefill_cache_hit_tokens(decision.prefill, spec.prefix_hashes, record.prompt_tokens),
            )
        self._routing_p_hits[spec.id] = routing_hit
        # Reservations may observe a different cache than the binder did.
        # Reconcile before Prefill submits the first cached transfer.
        if self.micro is not None and record.d_hit_tokens != decision.d_hit_tokens:
            tx_bytes = self._pending_kv_bytes[spec.id]
            request = self.micro.requests.get(spec.id)
            if not tx_bytes:
                self.micro.retire_request(spec.id)
            elif request is None:
                self._register_micro(record, decision, tx_bytes)
            else:
                request.remaining = tx_bytes

    def _reports_reservation_failure(self) -> bool:
        return True

    def _register_batch_member(self, runtime, record, batch):
        if batch.phase == "prefill" and record.state is RequestState.PENDING_BINDING:
            decision = self.active[record.id]
            if record.p_hit_tokens != decision.p_hit_tokens:
                self._prefill_remaining[record.id] = record.prompt_tokens - record.p_hit_tokens
        super()._register_batch_member(runtime, record, batch)
        if batch.phase == "prefill":
            now = self.clock.now_ns()
            prefix = batch.prefill_token_offset
            done = now + self.predictor.prefill_remaining_ns(runtime.instance.id, batch.tokens, prefix)
            self._running_prefill[record.id] = batch.tokens, done
            self._running_prefill_wave[record.id] = batch.tokens, prefix + batch.tokens, now
            if self.micro is not None:
                remaining = record.prompt_tokens - prefix
                done = now + self.predictor.prefill_remaining_ns(runtime.instance.id, remaining, prefix)
                if self.fixed_binding_label == "window_joint":
                    req_m = self.micro.requests.get(record.id)
                    if req_m is not None and not req_m.locked:
                        done = max(req_m.p_done_ns, done)
                self.micro.on_prefill_progress(record.id, done)

    def _on_prefill_chunk_completed(self, record, remaining, now_ns):
        self._running_prefill.pop(record.id, None)
        self._running_prefill_wave.pop(record.id, None)
        self._prefill_remaining[record.id] = remaining
        if self.micro is not None:
            estimate = self.predictor.prefill_remaining_ns(record.prefill_instance, remaining,
                                                          record.prompt_tokens - remaining)
            done = now_ns + estimate
            if self.fixed_binding_label == "window_joint":
                req_m = self.micro.requests.get(record.id)
                if req_m is not None and not req_m.locked:
                    done = max(req_m.p_done_ns, done)
            self.micro.on_prefill_progress(record.id, done)

    def _submit_layer_transfer(self, record, transfer):
        if self.micro is not None:
            self.micro.enqueue_transfer(record.id, transfer, self._start_transfer)
        else:
            self._start_transfer(transfer)

    def _start_transfer(self, transfer, *, priority_group=None):
        operation = super()._start_transfer(transfer, priority_group=priority_group)
        if self.micro is None:
            decision = self.active[transfer.request]
            src, dst, _ = self.shared.routes[decision.prefill, decision.decode][transfer.shard]
            for port_id in (src, dst):
                port = self.shared.ports[port_id]
                port.start(self.clock.now_ns(), transfer.nbytes)
                # Without a micro scheduler, all KV flows share the normal queue (PG3).
                port.add_backlog(2, transfer.nbytes)
            backend = getattr(self.clock.engine, "ns3_config", None)
            self.stats[f"PG{backend.kv_priority_group if backend else 3}_bytes"] += transfer.nbytes
        return operation

    def _on_transfer_completed(self, transfer, operation, now_ns):
        record = self.records[transfer.request]
        if self.micro is not None:
            self.micro.on_transfer_complete(record.id, transfer, now_ns)
            if record.terminal:
                self.micro.retire_request(record.id)
        else:
            decision = self.decisions[record.id]
            src, dst, _ = self.shared.routes[decision.prefill, decision.decode][transfer.shard]
            for port_id in (src, dst):
                port = self.shared.ports[port_id]
                port.complete(now_ns, transfer.nbytes, self.scheduling)
                port.add_backlog(2, -transfer.nbytes)
        if record.terminal and not self.active and not self._transfer_ops:
            self._wake_deferred(now_ns)

    def _on_first_token_emitted(self, record, now_ns):
        self._prefill_remaining.pop(record.id, None)
        self._running_prefill.pop(record.id, None)
        self._running_prefill_wave.pop(record.id, None)
        if self.micro is not None:
            self.micro.on_prefill_progress(record.id, now_ns, locked=True)
        if self._deferred:
            self._wake_deferred(now_ns)

    def _discard_queued_kv(self, record):
        if self.micro is not None:
            catalog = self.runtimes[record.prefill_instance].catalog
            for transfer in self.micro.discard_request(record.id):
                if transfer.from_prefix_cache:
                    self._drop_prefill_pin_ref(record)
                    continue
                for layer in transfer.layers:
                    catalog.end_read(self._kv_by_layer[record.id, layer, transfer.shard].id)

    def _cleanup_reservations(self, record):
        super()._cleanup_reservations(record)
        self._remove(record)

    def _on_request_finished(self, record, now_ns):
        if record.state is RequestState.FINISHED:
            self.shared.length.observe(record.emitted)
        self._remove(record)

    def _remove(self, record):
        self.pending.pop(record.id, None)
        self._deferred.discard(record.id)
        was_active = self.active.pop(record.id, None) is not None
        self._running_prefill.pop(record.id, None)
        self._running_prefill_wave.pop(record.id, None)
        self._prefill_remaining.pop(record.id, None)
        self._routing_p_hits.pop(record.id, None)
        self._oracle_remaining.pop(record.id, None)
        if self.micro is not None:
            self.micro.retire_request(record.id)
        if not self._has_live_pending():
            self._invalidate_window()
        elif was_active:
            # An active departure also removes its projected load and can
            # unblock admission even when all its physical KV was freed earlier.
            self._wake_deferred(self.clock.now_ns())

    def scheduling_summary(self):
        errors = {"ttft": [], "handoff": []}
        for record_id, decision in self.decisions.items():
            record = self.records[record_id]
            samples = [(record.ttft_ns, decision.ttft_ns)]
            samples.append((record.token_ns[1] - record.token_ns[0] if record.emitted > 1 else None,
                            decision.handoff_ns))
            for key, (actual, predicted) in zip(errors, samples, strict=True):
                if actual is not None and actual > 0:
                    errors[key].append(abs(predicted - actual) / actual)
        pg = {f"PG{i}": self.micro.bytes_by_pg[i] if self.micro is not None
              else self.stats[f"PG{i}_bytes"] for i in (2, 3, 4)}
        total = sum(pg.values())
        return {
            "window_solve_us": _quantiles([ns / 1000 for ns in self.window_solve_ns], (50, 95, 99)),
            "window_decision_us": _quantiles([ns / 1000 for ns in self.window_decision_ns], (50, 95, 99)),
            "window_triggers": len(self.window_solve_ns),
            "slo_active_admitted": sum(not decision.demoted for decision in self.decisions.values()),
            "slo_demoted_admitted": sum(decision.demoted for decision in self.decisions.values()),
            "deferrals": self.stats["deferrals"],
            "relocates": self.stats["relocates"],
            "swaps": self.stats["swaps"],
            "prediction_absolute_relative_error": {
                key: {"samples": len(values), **_quantiles(values, (50, 90, 95, 99))}
                for key, values in errors.items()
            },
            "pg_bytes": pg,
            "pg_byte_share": {key: value / total if total else 0.0 for key, value in pg.items()},
            **{key: self.micro.stats[key] if self.micro is not None else 0
               for key in ("promotions", "demotions", "gate_blocks")},
            "mean_residual_bandwidth_bytes_per_ns": {
                port_type: sum(values) / len(values) if values else None
                for port_type in ("tx", "rx")
                for values in [[p.res_bw_bytes_per_ns for (_, direction), p in self.shared.ports.items()
                                if direction == port_type and p.bw_samples > 0]]
            },
        }
