"""Joint window admission with incremental rank, path and capacity projections."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import product
from time import perf_counter_ns

from ...contracts import EventClass, EventKind, request_id
from ...requests import RequestSpec
from .incremental import CostModel, WindowProjection


@dataclass(frozen=True)
class WindowPolicy:
    window_ns: int
    max_wait_ns: int
    early_ns: int = 0
    dispatch_cost_ns: int = 0
    evaluation_budget: int = 64
    protect_existing: bool = True

    def __post_init__(self):
        if min(self.window_ns, self.max_wait_ns, self.evaluation_budget) <= 0:
            raise ValueError("window, maximum wait and search budget must be positive")
        if min(self.early_ns, self.dispatch_cost_ns) < 0:
            raise ValueError("early lead and dispatch cost must be non-negative")


class WindowBinder:
    def __init__(self, *, pipeline, clock, observer, policy: WindowPolicy,
                 limits: dict[str, tuple[int, int]]):
        started = perf_counter_ns()
        self.pipeline = pipeline
        self.clock = clock
        self.policy = policy
        self.limits = limits
        self.ledger = pipeline.prefill.ledger
        self.pending: dict[str, RequestSpec] = {}
        self.outcomes: dict[str, dict] = {}
        self.decisions: list[dict] = []
        self._seen: set[str] = set()
        self._active: set[str] = set()
        self._wake: int | None = None
        self._early: set[str] = set()
        self._rank_mode = any(runtime.instance.parallel.shared_attention_ep
                              for runtime in pipeline.runtimes.values())
        self._paths = {}
        self._rank_locations = {}
        self._pairs = self._reachable_pairs()
        self._model = CostModel(pipeline, observer, self._pairs)
        self._prefill_workers = tuple(sorted({(p, p_rank) for p, _, p_rank, _ in self._pairs}))
        self._decode_workers = tuple(sorted({(d, d_rank) for _, d, _, d_rank in self._pairs}))
        self._workers = {
            (name, rank): tuple(pipeline.layout.ranks[pipeline.runtimes[name].rank_for_shard(
                shard, selected_rank=rank,
            )].memory_domain for shard in range(pipeline.geometry.shards))
            for name, rank in (*self._prefill_workers, *self._decode_workers)
        }
        self._worker_domain_counts = {
            worker: tuple(Counter(domains).items()) for worker, domains in self._workers.items()
        }
        self._shared_domains = {key for worker in self._prefill_workers for key in self._workers[worker]} & {
            key for worker in self._decode_workers for key in self._workers[worker]
        }
        self.setup_wall_ns = perf_counter_ns() - started

    def _reachable_pairs(self):
        runtimes = self.pipeline.runtimes
        if not self._rank_mode:
            links = {(item[2], item[3]) for item in self.pipeline.layout.link_index.values() if item[0] > 0}
            return tuple(
                (p, d, None, None)
                for p, prefill in sorted(runtimes.items()) if prefill.instance.role == "prefill"
                for d, decode in sorted(runtimes.items()) if decode.instance.role == "decode"
                if all((prefill.gpu_of_shard(s).value, decode.gpu_of_shard(s).value) in links
                       for s in range(self.pipeline.geometry.shards))
            )

        layout = self.pipeline.layout
        workers = {"prefill": [], "decode": []}
        for name, runtime in sorted(runtimes.items()):
            for rank in range(runtime.instance.parallel.attention_ranks):
                workers[runtime.instance.role].append((name, rank))
                self._rank_locations[name, rank] = layout.ranks[runtime.rank_for_shard(0, selected_rank=rank)]
        for p, d in product(workers["prefill"], workers["decode"]):
            path = layout.fabric.hops(self._rank_locations[p].gpu.value, self._rank_locations[d].gpu.value)
            if path:
                self._paths[p[0], d[0], p[1], d[1]] = path
        return tuple(self._paths)

    def submit(self, request: RequestSpec) -> None:
        if request.id in self._seen:
            raise ValueError(f"duplicate window request {request.id}")
        if min(self.limits[request.id]) <= 0:
            raise ValueError(f"SLO limits must be positive for {request.id}")
        self._seen.add(request.id)
        self.clock.schedule_at(
            request.arrival_ns, EventKind.REQUEST_ARRIVAL, request=request_id(request.id),
            payload={"prompt_tokens": request.prompt_tokens, "max_output_tokens": request.max_output_tokens},
            callback=lambda: self._arrive(request),
        )

    def _arrive(self, request: RequestSpec) -> None:
        self.pending[request.id] = request
        self._schedule(self._next_time(request, self.clock.now_ns(), initial=True))

    def _expiry(self, request: RequestSpec) -> int:
        latest = request.arrival_ns + self.policy.max_wait_ns
        if request.deadline_ns is not None:
            latest = min(latest, request.deadline_ns - self.policy.dispatch_cost_ns - 1)
        return max(request.arrival_ns, latest)

    def _next_time(self, request: RequestSpec, now: int, *, initial: bool = False) -> int:
        window = self.policy.window_ns
        next_window = ((now + window - 1) // window if initial else now // window + 1) * window
        times = [next_window, max(now, self._expiry(request))]
        if self.policy.early_ns and request.id not in self._early:
            times.append(max(now, request.arrival_ns + self.limits[request.id][0] - self.policy.early_ns))
        return min(times)

    def _schedule(self, at: int) -> None:
        if self._wake is not None and self._wake <= at:
            return
        self._wake = at
        self.clock.schedule_at(at, event_class=EventClass.DECIDE,
                               callback=lambda: self._run_if_current(at))

    def _run_if_current(self, at: int) -> None:
        if self._wake == at:
            self._wake = None
            self.decide()

    def _capacity(self, worker, tokens):
        name, _ = worker
        runtime = self.pipeline.runtimes[name]
        size = self.pipeline.geometry.layer_shard_bytes(tokens) * len(runtime.layers)
        return tuple((domain, count * size) for domain, count in self._worker_domain_counts[worker])

    def _options(self, request, dispatch, free, prefixes, projection):
        ttft, itl = self.limits[request.id]
        prefill = {}
        decode = {}
        for worker in self._prefill_workers:
            shared = (worker, request.prefix, request.prompt_tokens) in prefixes
            prefill[worker] = () if shared else self._capacity(worker, request.prompt_tokens)
        for worker in self._decode_workers:
            decode[worker] = (self._capacity(worker, request.prompt_tokens + request.max_output_tokens - 1)
                              if request.max_output_tokens > 1 else ())
        work_by_worker = {}
        step_by_worker = {}
        domains = self.ledger.domains
        oversized = set()
        overfree = set()
        for worker, sizes in (*prefill.items(), *decode.items()):
            for key, size in sizes:
                if size > domains[key].capacity_bytes:
                    oversized.add(worker)
                    break
            for key, size in sizes:
                if size > free[key]:
                    overfree.add(worker)
                    break
        permanent = False
        options = []
        shared_domains = self._shared_domains
        for pair in self._pairs:
            p, d, p_rank, d_rank = pair
            p_worker, d_worker = (p, p_rank), (d, d_rank)
            if p_worker in oversized or d_worker in oversized:
                continue
            if shared_domains:
                combined: dict[str, int] = {}
                for key, size in prefill[p_worker]:
                    combined[key] = combined.get(key, 0) + size
                for key, size in decode[d_worker]:
                    combined[key] = combined.get(key, 0) + size
                if any(size > domains[key].capacity_bytes for key, size in combined.items()):
                    continue
                permanent = True
                if any(size > free[key] for key, size in combined.items()):
                    continue
            else:
                permanent = True
                if p_worker in overfree or d_worker in overfree:
                    continue
            if p_worker not in work_by_worker:
                work_by_worker[p_worker] = projection.prefill(*p_worker, request, dispatch)
            work = work_by_worker[p_worker]
            prefill_slack = (work.end_ns - request.arrival_ns) / ttft
            decode_end = 0
            lower_handoff = 0
            if work.releases:
                if d_worker not in step_by_worker:
                    step_by_worker[d_worker] = projection.decode_step(*d_worker, request.prompt_tokens + 1)
                decode_end = max(projection.decode_tails[d_worker], projection.decode_rounds[d])
                ready = projection.first_release_ready(pair, work.releases[0])
                lower_handoff = max(0, decode_end - work.end_ns, ready - work.end_ns) + step_by_worker[d_worker]
            key = (max(prefill_slack, lower_handoff / itl), work.end_ns,
                   projection.prefill_tails[p_worker], decode_end, pair)
            options.append((key, pair, work))
        options.sort(key=lambda item: item[0])
        return permanent, options, prefill, decode

    def decide(self) -> None:
        if not self.pending:
            return
        started = perf_counter_ns()
        now = self.clock.now_ns()
        dispatch = now + self.policy.dispatch_cost_ns
        version = self.ledger.version
        requests = sorted(self.pending.values(),
                          key=lambda req: (req.arrival_ns + self.limits[req.id][0], req.arrival_ns, req.id))
        due = {req.id for req in requests if now >= self._expiry(req)}
        early = {req.id for req in requests if self.policy.early_ns and req.id not in self._early
                 and now >= req.arrival_ns + self.limits[req.id][0] - self.policy.early_ns}
        self._early.update(early)
        free = {key: domain.free_bytes for key, domain in self.ledger.domains.items()}
        self._active = {key for key in self._active if not self.pipeline.records[key].terminal}
        live = [self.pipeline.records[key] for key in self._active]
        projection = WindowProjection(self._model, now, self.limits, self.policy.protect_existing, live)
        prefixes = set()
        trials = []
        selected = []
        outcomes = {}
        predictions = {}
        for request in requests:
            result = {"at_ns": now}
            outcomes[request.id] = result
            if request.deadline_ns is not None and dispatch >= request.deadline_ns:
                result.update(state="rejected", reason="deadline")
                continue
            permanent, options, prefill, decode = self._options(request, dispatch, free, prefixes, projection)
            if not options:
                reason = "capacity" if permanent else "no_structurally_feasible_pair"
                result.update(state="deferred" if permanent and request.id not in due else "rejected", reason=reason)
                continue
            ttft, itl = self.limits[request.id]
            best = None
            protected = False
            for index, (lower_bound, pair, work) in enumerate(options):
                if index >= self.policy.evaluation_budget and (best is not None or lower_bound[0] > 1):
                    break
                prediction = projection.estimate(pair, request, work, dispatch)
                m_num, m_den = ttft - prediction.ttft_ns, ttft
                if prediction.handoff_ns is not None:
                    h_num = itl - prediction.handoff_ns
                    if h_num * m_den < m_num * itl:
                        m_num, m_den = h_num, itl
                if prediction.max_itl_ns is not None:
                    i_num = itl - prediction.max_itl_ns
                    if i_num * m_den < m_num * itl:
                        m_num, m_den = i_num, itl
                margin = Fraction(m_num, m_den)
                timely = request.deadline_ns is None or prediction.decode_end_ns <= request.deadline_ns
                changes = ()
                status = "slo_predicted_miss"
                if margin >= 0 and timely:
                    if self.policy.protect_existing:
                        changes = tuple(projection.interference(pair, prediction))
                    status = "protected" if any(slack < 0 for _, _, _, slack in changes) else "feasible"
                elif margin >= 0:
                    status = "predicted_deadline"
                if index < self.policy.evaluation_budget:
                    trials.append({"binding": (request.id, *pair), "status": status, "margin": str(margin)})
                else:
                    result["fallback_evaluations"] = result.get("fallback_evaluations", 0) + 1
                if status == "protected":
                    protected = True
                if status != "feasible":
                    if "best_rejected_margin" not in result or margin > result["best_rejected_margin"]:
                        result["best_rejected_margin"] = margin
                        result["best_rejected_prediction"] = prediction.document()
                    continue
                score = (-margin, prediction.ttft_ns, prediction.handoff_ns or 0,
                         projection.decode_tails[pair[1], pair[3]], pair)
                if best is None or score < best[0]:
                    best = score, prediction, changes

            if best is None:
                reason = ("protected_existing" if protected else
                          "predicted_deadline" if request.deadline_ns is not None
                          and result["best_rejected_margin"] >= 0 else "slo_predicted_miss")
                state = "deferred" if protected and request.id not in due else "rejected"
                result.update(state=state, reason=reason, best_rejected_margin=str(result["best_rejected_margin"]))
                continue

            result.pop("best_rejected_margin", None)
            result.pop("best_rejected_prediction", None)
            score, prediction, changes = best
            pair = score[-1]
            p, d, p_rank, d_rank = pair
            spec = replace(request, prefill_instance=p, decode_instance=d, prefill_rank=p_rank, decode_rank=d_rank)
            selected.append(spec)
            predictions[request.id] = prediction.document()
            projection.add(pair, request, prediction, staged=True)
            if self.policy.protect_existing:
                for name, incumbent, end, slack in changes:
                    projection.protection[name][incumbent] = end, slack
                projection.protect(pair, request, prediction, ttft, itl)
            for key, size in prefill[p, p_rank]:
                free[key] -= size
            for key, size in decode[d, d_rank]:
                free[key] -= size
            if spec.prefix:
                prefixes.add(((p, p_rank), spec.prefix, spec.prompt_tokens))
            result.update(state="bound_meets", reason="", prefill=p, decode=d, margin=str(-score[0]))
            if self._rank_mode:
                p_location, d_location = self._rank_locations[p, p_rank], self._rank_locations[d, d_rank]
                result.update(prefill_rank=p_rank, decode_rank=d_rank,
                              prefill_node=p_location.node, decode_node=d_location.node,
                              prefill_gpu=p_location.gpu.value, decode_gpu=d_location.gpu.value,
                              kv_path=self._paths[pair])

        committed = not selected or self.pipeline.reserve_bindings(selected, version=version, dispatch_ns=dispatch)
        if committed:
            self._active.update(spec.id for spec in selected)
            for request in requests:
                result = outcomes[request.id]
                if result["state"] == "deferred":
                    self._schedule(self._next_time(request, now))
                else:
                    self.pending.pop(request.id)
            self.outcomes.update(outcomes)
        else:
            self._schedule(now + 1)
        chosen = tuple((spec.id, spec.prefill_instance, spec.decode_instance, *(
            (spec.prefill_rank, spec.decode_rank) if self._rank_mode else ()
        )) for spec in selected)
        self.decisions.append({
            "at_ns": now, "dispatch_ns": dispatch, "due": sorted(due), "early": sorted(early),
            "ledger_version": version, "search": "incremental", "trials": trials,
            "evaluations": len(trials) + sum(r.get("fallback_evaluations", 0) for r in outcomes.values()),
            "selected": chosen, "prediction": predictions, "committed": committed,
            "outcomes": outcomes if committed else {}, "wall_ns": perf_counter_ns() - started,
        })

    def to_document(self) -> dict:
        return {"policy": asdict(self.policy), "setup_wall_ns": self.setup_wall_ns,
                "reachable_pairs": self._pairs if self._rank_mode else tuple(pair[:2] for pair in self._pairs),
                **({"binding_granularity": "attention_rank"} if self._rank_mode else {}),
                "decisions": self.decisions, "outcomes": self.outcomes}
