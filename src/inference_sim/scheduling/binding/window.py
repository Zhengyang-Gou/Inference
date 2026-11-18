"""Joint window admission on the live ledger and an isolated latency model."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import product
from math import prod
from time import perf_counter_ns

from ...contracts import ErrorCode, EventClass, EventKind, SimulationError, request_id
from ...prediction import build_snapshot, RequestPlan
from ...requests import RequestSpec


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


def normalized_margin(prediction, limits: tuple[int, int]) -> Fraction:
    """Minimum relative slack across each applicable F/H/I objective."""
    if prediction is None or prediction.final_state != "finished":
        return Fraction(-2)
    metrics = (prediction.predicted_ttft_ns, prediction.predicted_handoff_ns,
               prediction.predicted_max_itl_ns)
    return min(Fraction(limit - value, limit) for value, limit in zip(
        metrics, (limits[0], limits[1], limits[1]), strict=True
    ) if value is not None)


class WindowBinder:
    def __init__(self, *, pipeline, clock, observer, predictor, policy: WindowPolicy,
                 limits: dict[str, tuple[int, int]]):
        self.pipeline = pipeline
        self.clock = clock
        self.observer = observer
        self.predictor = predictor
        self.policy = policy
        self.limits = limits
        self.ledger = pipeline.prefill.ledger
        self.pending: dict[str, RequestSpec] = {}
        self.outcomes: dict[str, dict] = {}
        self.decisions: list[dict] = []
        self._seen: set[str] = set()
        self._wake: int | None = None
        self._early: set[str] = set()
        self._pairs = self._reachable_pairs()

    def _reachable_pairs(self) -> tuple[tuple[str, str], ...]:
        runtimes = self.pipeline.runtimes
        links = {(item[2], item[3]) for item in self.pipeline.layout.link_index.values()
                 if item[0] > 0}
        return tuple(
            (p, d) for p, prefill in sorted(runtimes.items()) if prefill.instance.role == "prefill"
            for d, decode in sorted(runtimes.items()) if decode.instance.role == "decode"
            if all((prefill.gpu_of_shard(s).value, decode.gpu_of_shard(s).value) in links
                   for s in range(self.pipeline.geometry.shards))
        )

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

    def required_bytes(self, specs: tuple[RequestSpec, ...]) -> Counter:
        """Count each co-admitted immutable P prefix once per instance."""
        result: Counter = Counter()
        prefixes = set()
        for spec in specs:
            sides = [(spec.prefill_instance, spec.prompt_tokens)]
            key = (spec.prefill_instance, spec.prefix, spec.prompt_tokens)
            if spec.prefix:
                if key in prefixes:
                    sides.clear()
                prefixes.add(key)
            if spec.max_output_tokens > 1:
                sides.append((spec.decode_instance, spec.prompt_tokens + spec.max_output_tokens - 1))
            for name, tokens in sides:
                runtime = self.pipeline.runtimes[name]
                shard_bytes = self.pipeline.geometry.layer_shard_bytes(tokens) * len(runtime.layers)
                for shard in range(self.pipeline.geometry.shards):
                    domain = self.pipeline.layout.ranks[runtime.rank_for_shard(shard)].memory_domain
                    result[domain] += shard_bytes
        return result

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
        options = []
        for req in requests:
            choices = []
            if req.deadline_ns is None or dispatch < req.deadline_ns:
                for p, d in self._pairs:
                    spec = replace(req, prefill_instance=p, decode_instance=d)
                    sizes = self.required_bytes((spec,))
                    if all(size <= self.ledger.domains[key].capacity_bytes for key, size in sizes.items()):
                        choices.append(spec)
            options.append([None, *choices])

        snapshot = build_snapshot(self.clock, self.pipeline, self.observer, self.pipeline.gate)
        admissions = self.pipeline.admissions
        fixed = [] if admissions else [
            RequestPlan(r.id, r.arrival_ns, r.prompt_tokens, r.max_output_tokens,
                        r.prefill_instance, r.decode_instance)
            for r in self.pipeline.records.values() if r.arrival_ns <= now
        ]
        active = {r.id for r in self.pipeline.records.values() if not r.terminal}
        baseline = self.predictor.predict(replay=fixed, candidates=[], snapshot=snapshot,
                                          admissions=admissions, strict_agreement=False)
        protected = {
            key for key in active if normalized_margin(baseline.for_request(key), self.limits[key]) >= 0
        } if self.policy.protect_existing else set()
        trials = []
        visited = set()
        best_specs = ()
        best_margins = {}
        best_prediction = {}
        best_score = (0, 0, Fraction(0), 0)
        best_key = ()
        evaluated = 0

        def assess(vector):
            nonlocal best_specs, best_margins, best_prediction, best_score, best_key, evaluated
            specs = tuple(option for option in vector if option is not None)
            key = tuple(sorted((spec.id, spec.prefill_instance, spec.decode_instance) for spec in specs))
            if not specs or key in visited or len(trials) >= self.policy.evaluation_budget:
                return
            visited.add(key)
            sizes = self.required_bytes(specs)
            trial = {"bindings": key, "bytes": dict(sizes)}
            trials.append(trial)
            if any(size > free[domain] for domain, size in sizes.items()):
                trial["status"] = "capacity"
                return
            try:
                prediction = self.predictor.predict(
                    replay=fixed, candidates=[], snapshot=snapshot, admissions=admissions,
                    upcoming=(dispatch, specs), strict_agreement=False,
                )
            except SimulationError as exc:
                if any(item.code != ErrorCode.PRED_SNAPSHOT_MISMATCH for item in exc.diagnostics):
                    raise
                trial["status"] = "shadow_admission"
                return
            evaluated += 1
            lost = sorted(item for item in protected
                          if normalized_margin(prediction.for_request(item), self.limits[item]) < 0)
            if lost:
                trial.update(status="protected", lost=lost)
                return
            margins = {spec.id: normalized_margin(prediction.for_request(spec.id), self.limits[spec.id])
                       for spec in specs}
            score = (len(due & margins.keys()), sum(value >= 0 for value in margins.values()),
                     sum(margins.values(), Fraction(0)), len(margins))
            trial.update(status="feasible", score=(score[0], score[1], str(score[2]), score[3]),
                         margins={key: str(value) for key, value in margins.items()})
            if score > best_score or (score == best_score and key < best_key):
                best_specs, best_margins, best_prediction = specs, margins, prediction.to_document()
                best_score, best_key = score, key

        exhaustive = prod(map(len, options)) - 1 <= self.policy.evaluation_budget
        if exhaustive:
            for vector in product(*options):
                assess(vector)
        else:
            # Bounded coordinate search: try each pair in urgency order, then
            # improve the resulting plan with a second pass if budget remains.
            for _ in range(2):
                for req, choices in zip(requests, options, strict=True):
                    for choice in choices[1:]:
                        assess(tuple(spec for spec in best_specs if spec.id != req.id) + (choice,))
                        if len(trials) >= self.policy.evaluation_budget:
                            break
                    if len(trials) >= self.policy.evaluation_budget:
                        break
                if len(trials) >= self.policy.evaluation_budget:
                    break

        committed = not best_specs or self.pipeline.reserve_bindings(
            best_specs, version=version, dispatch_ns=dispatch,
        )
        decision = {
            "at_ns": now, "dispatch_ns": dispatch, "due": sorted(due), "early": sorted(early),
            "ledger_version": version, "free_bytes": free, "snapshot_digest": snapshot["digest"],
            "protected": sorted(protected), "search": "exact" if exhaustive else "bounded",
            "evaluations": evaluated, "trials": trials, "selected": best_key,
            "prediction": best_prediction, "committed": committed, "outcomes": {},
        }
        self.decisions.append(decision)

        if not committed:
            self._schedule(now + 1)
        else:
            for req, choices in zip(requests, options, strict=True):
                if req.id in best_margins:
                    outcome = "bound_meets" if best_margins[req.id] >= 0 else "bound_misses"
                    self.pending.pop(req.id)
                elif len(choices) == 1 or req.id in due:
                    outcome = "rejected"
                    self.pending.pop(req.id)
                else:
                    outcome = "deferred"
                    self._schedule(self._next_time(req, now))
                result = {"state": outcome, "at_ns": now,
                          "reason": ("no_structurally_feasible_pair" if len(choices) == 1
                                     else "wait_limit" if outcome == "rejected" else "")}
                if req.id in best_margins:
                    result.update(prefill=next(spec.prefill_instance for spec in best_specs if spec.id == req.id),
                                  decode=next(spec.decode_instance for spec in best_specs if spec.id == req.id),
                                  margin=str(best_margins[req.id]))
                self.outcomes[req.id] = result
                decision["outcomes"][req.id] = result
        decision["wall_ns"] = perf_counter_ns() - started

    def to_document(self) -> dict:
        return {"policy": asdict(self.policy), "reachable_pairs": self._pairs,
                "decisions": self.decisions, "outcomes": self.outcomes}
