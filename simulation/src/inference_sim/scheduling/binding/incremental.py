"""Project worker and directed-link work from live progress without replaying events."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import ceil

from ...contracts import dtype_nbytes
from ...execution.experts import expected_ep_factors
from ...execution.profile import MeasuredComputeProfile


def serialization_ns(nbytes, bandwidth_milli):
    return (nbytes * 1000 + bandwidth_milli - 1) // bandwidth_milli


@dataclass(frozen=True, slots=True)
class Path:
    hops: tuple
    bandwidth_milli: int
    latency_ns: int


@dataclass(frozen=True, slots=True)
class PrefillWork:
    end_ns: int
    running_round_end_ns: int
    service_ns: int
    shared_ep_ns: int
    # (first layer's KV release, spacing, number of layers, bytes per shard/layer)
    releases: tuple[tuple[int, int, int, int], ...]


@dataclass(slots=True)
class Estimate:
    prefill_end_ns: int
    kv_ready_ns: int
    decode_begin_ns: int | None
    second_token_ns: int | None
    decode_end_ns: int
    ttft_ns: int
    handoff_ns: int | None
    max_itl_ns: int | None
    link_tails: dict
    prefill_begin_ns: int
    decode_step_ns: int
    prefill_service_ns: int
    prefill_shared_ep_ns: int

    def metrics(self):
        return (self.ttft_ns, self.handoff_ns, self.max_itl_ns)

    def document(self):
        return {"predicted_ttft_ns": self.ttft_ns, "predicted_handoff_ns": self.handoff_ns,
                "predicted_max_itl_ns": self.max_itl_ns, "prefill_done_ns": self.prefill_end_ns,
                "kv_ready_ns": self.kv_ready_ns, "decode_begin_ns": self.decode_begin_ns,
                "second_token_ns": self.second_token_ns, "finish_ns": self.decode_end_ns,
                "prefill_shared_ep_ns": self.prefill_shared_ep_ns}


class CostModel:
    """Static routes and an EP communication approximation for single-request work."""

    def __init__(self, pipeline, observer, pairs):
        self.pipeline = pipeline
        self.observer = observer
        self.paths = {}
        self.links = {}
        self.ep_cost = {}
        self.layer_runs = {}
        for p, d, p_rank, d_rank in pairs:
            prefill, decode = pipeline.runtimes[p], pipeline.runtimes[d]
            paths = tuple(
                self._path(prefill.gpu_of_shard(shard, selected_rank=p_rank).value,
                           decode.gpu_of_shard(shard, selected_rank=d_rank).value)
                for shard in range(pipeline.geometry.shards)
            )
            self.paths[p, d, p_rank, d_rank] = paths
        self.kv_hops = tuple(sorted({hop for paths in self.paths.values() for path in paths for hop in path.hops}))
        moe = pipeline.model.moe
        moe_layers = frozenset(moe.layers) if moe else frozenset()
        for name, runtime in pipeline.runtimes.items():
            if runtime.instance.parallel.ep > 1 and moe_layers:
                for rank in range(runtime.instance.parallel.attention_ranks):
                    self._ep_directions(name, rank)
            self.layer_runs[name] = tuple(
                (is_moe, len(tuple(layers))) for is_moe, layers in
                groupby(runtime.layers, key=lambda layer: runtime.instance.parallel.ep > 1 and layer in moe_layers)
            )

    def _link(self, hop):
        if hop not in self.links:
            self.links[hop] = self.observer.observe(*hop)
        return self.links[hop]

    def _path(self, src, dst):
        hops = self.pipeline.layout.fabric.hops(src, dst)
        links = tuple(self._link(hop) for hop in hops)
        return Path(hops, min(link.bandwidth_milli for link in links),
                    sum(link.latency_ns for link in links))

    def _ep_directions(self, name, rank):
        key = name, rank or 0
        if key not in self.ep_cost:
            runtime = self.pipeline.runtimes[name]
            workers = [runtime.gpu_of_shard(0, selected_rank=index).value
                       for index in range(runtime.instance.parallel.ep)]
            src = workers[rank or 0]
            directions = []
            for reverse in (False, True):
                paths = [self._path(dst, src) if reverse else self._path(src, dst)
                         for dst in workers if dst != src]
                multiplicity = Counter(hop for path in paths for hop in path.hops)
                directions.append((
                    max(count / self._link(hop).bandwidth_milli for hop, count in multiplicity.items()),
                    max(path.latency_ns for path in paths),
                ))
            self.ep_cost[key] = tuple(directions)
        return self.ep_cost[key]

    def ep(self, name, rank, assignments):
        """Spread expected activation bytes over other EP ranks in each direction."""
        model = self.pipeline.model
        payload_per_rank = assignments * model.hidden_size * dtype_nbytes(model.dtype)
        payload_per_rank /= self.pipeline.runtimes[name].instance.parallel.ep
        return sum(ceil(payload_per_rank * 1000 * per_milli) + latency
                   for per_milli, latency in self._ep_directions(name, rank))


def pair_of(request):
    return request.prefill_instance, request.decode_instance, request.prefill_rank, request.decode_rank


class WindowProjection:
    def __init__(self, model, now, limits, protect_existing, records):
        self.model = model
        self.pipeline = model.pipeline
        self.now = now
        self.costs = {}
        self.prefill_tails = defaultdict(lambda: now)
        self.decode_tails = defaultdict(lambda: now)
        self.prefill_rounds = defaultdict(lambda: now)
        self.staged_prefill = defaultdict(Counter)
        self.decode_rounds = defaultdict(lambda: now)
        self.protection = defaultdict(dict)
        self.link_tails = {}
        self.kv_pending = {}
        live = sorted(records, key=lambda r: (not r.decode_step_running, not r.prefill_chunk_tokens,
                                              r.dispatch_ns, r.id))
        for hop, link in zip(model.kv_hops, model.observer.observe_batch(model.kv_hops)):
            if link.in_flight_bytes:
                self.link_tails[hop] = now + serialization_ns(link.in_flight_bytes, link.bandwidth_milli)
        for transfer in self.pipeline.submitted_kv_transfers():
            record = self.pipeline.records[transfer.request]
            if record.terminal:
                continue
            # The bytes are already on the link timeline. Only associate
            # their projected completion with the owning request.
            path = model.paths[pair_of(record)][transfer.shard]
            ready = max(self.link_tails.get(hop, now) for hop in path.hops) + path.latency_ns
            self.kv_pending[record.id] = max(self.kv_pending.get(record.id, now), ready)
        for transfer in self.pipeline.queued_kv_transfers():
            record = self.pipeline.records[transfer.request]
            if record.terminal:
                continue
            path = model.paths[pair_of(record)][transfer.shard]
            self.kv_pending[record.id] = max(
                self.kv_pending.get(record.id, now),
                self._transfer(path, now, 0, 1, transfer.nbytes, self.link_tails),
            )
        # Running members already share a single EP round. Their remaining
        # current-round work can overlap across ranks before serving new work.
        for record in live:
            p, d, p_rank, d_rank = pair_of(record)
            if record.prefill_chunk_tokens:
                work = self.prefill(p, p_rank, record, now, record=record)
                self.prefill_rounds[p] = max(self.prefill_rounds[p], work.running_round_end_ns)
            if record.decode_step_running:
                step = self.decode_step(d, d_rank, record.prompt_tokens + record.emitted)
                left = len(self.pipeline.runtimes[d].layers) - record.decode_layers_done
                self.decode_rounds[d] = max(self.decode_rounds[d], now + step * left // len(self.pipeline.runtimes[d].layers))
        for record in live:
            p, d, p_rank, d_rank = pair_of(record)
            work = self.prefill(p, p_rank, record, max(now, record.dispatch_ns), record=record)
            prediction = self.estimate(pair_of(record), record, work, max(now, record.dispatch_ns), record=record)
            self.add(pair_of(record), record, prediction)
            if protect_existing:
                ttft, itl = limits[record.id]
                self.protect(pair_of(record), record, prediction, ttft, itl, emitted=record.emitted)

    def _layer(self, name, rank, phase, tokens, context, moe):
        key = name, rank, phase, tokens, context, moe
        if key not in self.costs:
            runtime = self.pipeline.runtimes[name]
            profile = runtime.executor.profile
            ep_size = runtime.instance.parallel.ep
            attention = profile.segment_ns("attention", tokens, phase=phase, context_tokens=context)
            assignments = tokens
            communication = 0
            config = self.pipeline.model.moe if moe else None
            if config is not None:
                raw_assignments = tokens * config.top_k
                dedup_factor, skew_factor = expected_ep_factors(config, ep_size)
                comm_assignments = max(1, round(raw_assignments * dedup_factor))
                communication = self.model.ep(name, rank, comm_assignments)
                assignments = ceil((raw_assignments / ep_size) * skew_factor)
            if (config is not None and ep_size > 1
                    and isinstance(profile, MeasuredComputeProfile)):
                mlp = profile.expert_rank_ns(
                    assignments, experts_per_rank=config.experts // ep_size, ep_size=ep_size,
                )
            else:
                mlp = profile.segment_ns("mlp", assignments)
            router = 0
            combine_post = 0
            if config is not None and ep_size > 1:
                router = profile.aux_op_ns("post_norm_and_router", tokens)
                combine_post = profile.aux_op_ns("ep_combine_post", tokens)
            self.costs[key] = attention, attention + router + mlp + communication + combine_post
        return self.costs[key]

    def prefill(self, name, rank, request, dispatch, *, record=None):
        if record is not None and record.prefill_done_ns is not None:
            return PrefillWork(record.prefill_done_ns, self.now, 0, 0, ())
        runtime = self.pipeline.runtimes[name]
        offset = record.prefill_tokens_done if record else 0
        active_tokens = record.prefill_chunk_tokens if record else 0
        done = record.prefill_layers_done if record else 0
        written = record.prefill_layers_written if record else 0
        chunk_limit = (self.pipeline.ep_batching.prefill_tokens_per_rank
                       if runtime.instance.parallel.shared_attention_ep else None)
        chunk_limit = chunk_limit or request.prompt_tokens
        at = max(dispatch, self.prefill_tails[name, rank])
        if not active_tokens:
            at = max(at, self.prefill_rounds[name])
        running_end = self.now
        service = 0
        shared = 0
        extra_layer_ns = 0
        if record is None and runtime.instance.parallel.shared_attention_ep:
            # Simultaneous admissions can enter the same EP round. Reserve
            # the other ranks' solo work as a conservative contention term.
            staged = self.staged_prefill.get(name, {})
            shared_work = sum(ns for worker, ns in staged.items() if worker != rank)
            rounds = (request.prompt_tokens + chunk_limit - 1) // chunk_limit
            extra_layer_ns = ceil(shared_work / (rounds * len(runtime.layers)))
        releases = []
        profile = runtime.executor.profile
        has_first_layer = runtime.layers[0] == 0
        has_last_layer = runtime.layers[-1] == self.pipeline.model.num_layers - 1
        while offset < request.prompt_tokens:
            tokens = active_tokens or min(chunk_limit, request.prompt_tokens - offset)
            nbytes = self.pipeline.geometry.layer_shard_bytes(tokens)
            if done == 0 and has_first_layer:
                emb = profile.aux_op_ns("embedding", tokens)
                at += emb
                service += emb
            for moe, layers in self.model.layer_runs[name]:
                attention, layer_ns = self._layer(name, rank, "prefill", tokens, offset + tokens, moe)
                computing = layers - min(done, layers)
                producing = layers - min(written, layers)
                service += computing * layer_ns
                if moe:
                    layer_ns += extra_layer_ns
                    shared += computing * extra_layer_ns
                if request.max_output_tokens > 1 and producing and not self.pipeline.kv_after_prefill:
                    # Shared EP writes after attention. On the other path the
                    # layer-completion hook makes KV available.
                    ready_offset = attention if runtime.instance.parallel.ep > 1 else layer_ns
                    first = at + (computing - producing) * layer_ns + ready_offset
                    releases.append((first, layer_ns, producing, nbytes))
                at += computing * layer_ns
                done = max(0, done - layers)
                written = max(0, written - layers)
            if offset + tokens >= request.prompt_tokens and has_last_layer:
                lm = profile.aux_op_ns("lm_head", 1)
                at += lm
                service += lm
            if active_tokens:
                running_end = at
                at = max(at, self.prefill_rounds[name])
                active_tokens = 0
            offset += tokens
        if request.max_output_tokens > 1 and self.pipeline.kv_after_prefill:
            size = self.pipeline.geometry.layer_shard_bytes(request.prompt_tokens) * len(runtime.layers)
            releases.append((at, 0, 1, size))
        return PrefillWork(at, running_end, service, shared, tuple(releases))

    def decode_step(self, name, rank, context):
        runtime = self.pipeline.runtimes[name]
        profile = runtime.executor.profile
        total = sum(count * self._layer(name, rank, "decode", 1, context, moe)[1]
                    for moe, count in self.model.layer_runs[name])
        if runtime.layers[0] == 0:
            total += profile.aux_op_ns("embedding", 1)
        if runtime.layers[-1] == self.pipeline.model.num_layers - 1:
            total += profile.aux_op_ns("lm_head", 1)
        return total

    def _transfer(self, path, release, spacing, count, nbytes, updates):
        start = release
        link_tails = self.link_tails
        now = self.now
        for hop in path.hops:
            tail = updates.get(hop)
            if tail is None:
                tail = link_tails.get(hop, now)
            if tail > start:
                start = tail
        duration = (nbytes * 1000 + path.bandwidth_milli - 1) // path.bandwidth_milli
        end = start + count * duration
        alt = release + (count - 1) * spacing + duration
        if alt > end:
            end = alt
        for hop in path.hops:
            updates[hop] = end
        return end + path.latency_ns

    def first_release_ready(self, pair, release):
        """Price the first produced layer, including its current path queue."""
        at, _, _, nbytes = release
        link_tails = self.link_tails
        now = self.now
        best = 0
        for path in self.model.paths[pair]:
            start = at
            for hop in path.hops:
                tail = link_tails.get(hop, now)
                if tail > start:
                    start = tail
            ready = start + (nbytes * 1000 + path.bandwidth_milli - 1) // path.bandwidth_milli + path.latency_ns
            if ready > best:
                best = ready
        return best

    def estimate(self, pair, request, work, dispatch, *, record=None):
        p, d, p_rank, d_rank = pair
        steps = request.max_output_tokens - max(1, record.emitted if record else 0)
        ttft = work.end_ns - request.arrival_ns
        if not steps:
            return Estimate(work.end_ns, work.end_ns, None, None, work.end_ns, ttft,
                            None, None, {}, dispatch, 0, work.service_ns, work.shared_ep_ns)
        paths = self.model.paths[pair]
        kv_ready = self.kv_pending.get(request.id, self.now)
        updates = {}
        for first, spacing, count, nbytes in work.releases:
            if len(paths) == 1:
                kv_ready = max(kv_ready, self._transfer(paths[0], first, spacing, count, nbytes, updates))
            else:
                for layer in range(count):
                    for path in paths:
                        kv_ready = max(kv_ready, self._transfer(path, first + layer * spacing, 0, 1, nbytes, updates))
        begin = max(dispatch, work.end_ns, kv_ready, self.decode_tails[d, d_rank])
        if not record or not record.decode_step_running:
            begin = max(begin, self.decode_rounds[d])
        first_step = self.decode_step(d, d_rank, request.prompt_tokens + max(1, record.emitted if record else 0))
        if record and record.decode_step_running:
            layers = len(self.pipeline.runtimes[d].layers)
            first_step = first_step * (layers - record.decode_layers_done) // layers
        last_step = self.decode_step(d, d_rank, request.prompt_tokens + request.max_output_tokens - 1)
        next_token = begin + first_step
        handoff = next_token - work.end_ns if not record or record.emitted < 2 else None
        later = max(first_step, last_step) if steps > 1 else None
        if record and record.emitted >= 2:
            later = max(later or 0, next_token - record.token_ns[-1])
        return Estimate(work.end_ns, kv_ready, begin, next_token if handoff is not None else None,
                        next_token + (steps - 1) * last_step, ttft, handoff, later, updates,
                        max(dispatch, self.prefill_tails[p, p_rank], self.prefill_rounds[p]), last_step,
                        work.service_ns, work.shared_ep_ns)

    def add(self, pair, request, prediction, *, staged=False):
        p, d, p_rank, d_rank = pair
        self.prefill_tails[p, p_rank] = max(self.prefill_tails[p, p_rank], prediction.prefill_end_ns)
        if request.max_output_tokens > 1:
            self.decode_tails[d, d_rank] = prediction.decode_end_ns
        self.link_tails.update(prediction.link_tails)
        if staged:
            self.staged_prefill[p][p_rank] += prediction.prefill_service_ns

    def protect(self, pair, request, prediction, ttft, itl, *, emitted=0):
        # Reserve margin for possible extra work in a shared EP round. This
        # guard estimates interference between ranks; the projected link/rank
        # queues already place new work after their incumbent reservations.
        p, d, _, _ = pair
        limits = (ttft, itl, itl)
        slacks = tuple(limit - value if value is not None else None
                       for limit, value in zip(limits, prediction.metrics(), strict=True))
        if any(slack is not None and slack < 0 for slack in slacks):
            return
        if not emitted:
            self.protection[p][request.id] = (prediction.prefill_end_ns, slacks[0])
        if (slack := min((s for s in slacks[1:] if s is not None), default=None)) is not None:
            self.protection[d][request.id] = (prediction.decode_end_ns, slack)

    def interference(self, pair, prediction):
        p, d, _, _ = pair
        begin_prefill = self.now if self.staged_prefill.get(p) else prediction.prefill_begin_ns
        for name, begin, delay in (
            (p, begin_prefill, prediction.prefill_service_ns),
            (d, prediction.decode_begin_ns, prediction.decode_step_ns),
        ):
            if begin is None or delay <= 0 or not self.pipeline.runtimes[name].instance.parallel.shared_attention_ep:
                continue
            for request, (end, slack) in self.protection.get(name, {}).items():
                if begin < end:
                    yield name, request, end, slack - delay
