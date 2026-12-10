"""Regression cases for the scheduling and clock audits."""

from dataclasses import replace
import heapq
from itertools import count
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

from inference_sim import __main__ as cli
from inference_sim.bridge import UnifiedClock
from inference_sim.config import EpBatchingConfig
from inference_sim.contracts import EventClass
from inference_sim.kv import KvGeometry, LocalPrefixCache
from inference_sim.kv.transfer import KvTransfer
from inference_sim.requests import RequestSpec
from inference_sim.requests.runtime import InstanceRuntime
from inference_sim.requests.state import RequestState
from inference_sim.resources import MemoryLedger
from inference_sim.scheduling import AnalyticalPredictor, JointScheduledPipeline, JointSchedulingConfig, SloSpec
from inference_sim.scheduling.macro_binder import BindDecision, LeastLoadedBinder, PendingRequest, WindowJointBinder, _update
from inference_sim.scheduling.metrics import slo_goodput
from inference_sim.scheduling.micro_kv import EdfKvScheduler, PfflsKvScheduler
from inference_sim.scheduling.paper_baselines import PaperBaselineBinder
from inference_sim.scheduling.state import PortTelemetry, PrefillRankState, SharedSchedulerState

import test_prefix_cache
import test_scheduling

MS = 1_000_000
MIB = 2**20
IMMEDIATE_MODES = ("least_loaded", "llm_d_default", "dynamo_ep_aware", "sglang_cache_aware", "min_ttft")


class PredictorFixture:
    def prefill_base_ns(self, prompt):
        return 700 * MS

    def prefill_remaining_ns(self, instance, remaining, hit):
        return (120 if hit else 700) * MS

    def predict_prefill(self, state, p, req, now, *, p_hit_tokens=0):
        done = now + self.prefill_remaining_ns(p.instance, req.prompt_tokens - p_hit_tokens, p_hit_tokens)
        return now, done, done - req.arrival_ns, 0.0

    def decode_base_snapshot(self, ranks):
        return None

    def predict_decode_step_ns(self, ranks, d=None, prompt=0):
        return (80 if d is not None and ranks[d].contexts else 50) * MS

    def decode_options(self, ranks, prompt, *, base_snapshot=None):
        return {d: self.predict_decode_step_ns(ranks, d, prompt) for d in ranks}

    def predict_handoff_ns(self, *args, **kwargs):
        return 0, 10 * MS, 0.0


class SchedulingAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_prefix_cache.PipelineTests.setUpClass()
        test_scheduling.PrefillChunkTests.setUpClass()

    def request(self, key, *, prompt=25, hashes=(), slo=None, admit=300 * MS, budget=1000 * MS):
        return PendingRequest(key, 0, prompt, prompt, budget, admit, slo or SloSpec(), hashes)

    def joint_stack(self, *, gate="ready", slos=None, prefix="pd", config=None, mode="window_joint",
                    clock=None, p_capacity=128):
        fixture = test_prefix_cache.PipelineTests()
        fixture.stack(mode=prefix, p_capacity=p_capacity)
        if clock is not None:
            fixture.clock = clock
        pipe = JointScheduledPipeline(
            clock=fixture.clock, layout=fixture.layout, model=fixture.bundle.model(fixture.prefill.instance.model),
            geometry=fixture.geometry, prefill=fixture.prefill, decode=fixture.decode,
            scheduling=config or JointSchedulingConfig(length_prior_mean=16, length_prior_std=1),
            predictor=PredictorFixture(), slos=slos or {}, gate_mode=gate,
            fixed_binding_label=mode, decode_reserve_mode="dynamic_paged",
        )
        return fixture, pipe

    def shared_stack(self, *, ranks=1, config=None):
        fixture = test_prefix_cache.PipelineTests()
        fixture.stack()
        geometry = KvGeometry(1, 1, 1, 1, 1)
        ledger = MemoryLedger({domain: 100 for domain in fixture.ledger.domains})
        runtimes = {
            rt.instance.id: SimpleNamespace(instance=rt.instance, ledger=ledger,
                                            prefix_cache=LocalPrefixCache(ledger, geometry, 5))
            for rt in (fixture.prefill, fixture.decode)
        }
        for rt in runtimes.values():
            rt.rank_for_shard = InstanceRuntime.rank_for_shard.__get__(rt)
        state = SharedSchedulerState(fixture.layout, runtimes, geometry, config or JointSchedulingConfig())
        state.prefill = {"prefill0": state.prefill["prefill0"][:ranks]}
        state.decode = state.decode[:1]
        return state, ledger, state.prefill["prefill0"], state.decode[0]

    def seed(self, state, rank, hashes):
        cache = state.runtimes[rank.instance].prefix_cache
        keys = cache.chain_keys(hashes, max_tokens=5 * len(hashes))
        self.assertEqual(cache.insert_blocks(rank.domains[0], keys), len(hashes))
        return cache

    def test_p0_01_online_single_token_has_same_prefill_footprint_and_cleans_transfers(self):
        snapshots = []
        for output in (1, 2):
            with self.subTest(output=output):
                slo = SloSpec(ttft_mode="fixed")
                fixture, pipe = self.joint_stack(gate="p_ffls", slos={"request": slo})
                fixture.seed(fixture.prefill, (1, 2))
                fixture.seed(fixture.decode, (1,))
                pipe.shared.prefill = {"prefill0": pipe.shared.prefill["prefill0"][:1]}
                pipe.shared.decode = pipe.shared.decode[:1]
                spec = RequestSpec("request", 0, 48, output, "prefill0", "decode0",
                                   prefill_rank=0, decode_rank=0, prefix_hashes=(1, 2, 3))
                record = pipe.submit(spec)
                with (
                    patch.object(type(spec), "max_output_tokens", create=True, new_callable=PropertyMock,
                                 side_effect=AssertionError("future output length read")),
                    patch.object(type(record), "max_output_tokens", create=True, new_callable=PropertyMock,
                                 side_effect=AssertionError("future output length read")),
                    patch.object(pipe, "_bind_placement", side_effect=lambda r, s, p, d: pipe._bind(r, s)),
                ):
                    pipe._arrive(record, spec)
                    pipe._solve(0)
                    pipe._start_prefill(record, spec)
                    _, batch = pipe._ep_queues["prefill0"].pending.popleft()
                    pipe._register_batch_member(fixture.prefill, record, batch)
                    layers = fixture.prefill.layers
                    pipe._on_prefill_kv_written(batch.id, layers[0], 1)
                    req = pipe.micro.requests[record.id]
                    snapshots.append((fixture.ledger.snapshot(), req.remaining,
                                      [(kv.nbytes, kv.from_prefix_cache) for kv, *_ in req.blocks]))
                    pipe.micro._pump_ports(1)
                    submitted = fixture.transfers(pipe, record)
                    self.assertTrue(submitted)
                    pipe._on_prefill_kv_written(batch.id, layers[-1], 2)
                    self.assertTrue(req.blocks)
                fixture.clock.now_ns.return_value = 2
                pipe._on_prefill_layer(batch.id, layers[-1], 2)
                if output == 1:
                    self.assertIs(record.state, RequestState.FINISHED)
                    self.assertNotIn(record.id, pipe._decode_tx)
                    self.assertNotIn(record.id, pipe.micro.pending)
                    self.assertFalse(pipe._shard_remaining)
                    fixture.settle(pipe, submitted)
                    self.assertNotIn(record.id, pipe.micro.requests)
                    fixture.assert_clean(pipe)
                else:
                    self.assertIs(record.state, RequestState.HANDOFF_WAIT)
        self.assertEqual(len(snapshots), 2)
        self.assertEqual(snapshots[0], snapshots[1])
        args = cli.build_parser().parse_args([
            "run", "--scenario", str(test_scheduling.scenario), "--run-dir", ".",
            "--build-dir", ".", "--stage", "M", "--binding-mode", "window_joint",
            "--length-estimator", "rolling", "--decode-reserve-mode", "oracle_full",
        ])
        with patch.object(Path, "mkdir"), self.assertRaisesRegex(SystemExit, "requires --length-estimator oracle"):
            cli.run(args)

    def test_p0_02_real_pin_cost_all_binders_shared_pins_and_same_window_eviction(self):
        hashes = (1, 2, 3)
        req = self.request("first", hashes=hashes)
        modes = ("window_joint", *IMMEDIATE_MODES)
        for mode in modes:
            for side in ("prefill", "decode"):
                with self.subTest(mode=mode, side=side):
                    state, ledger, (p,), d = self.shared_stack()
                    rank = p if side == "prefill" else d
                    domain = rank.domains[0]
                    ledger.commit(ledger.reserve(domain, 70, "live").id)
                    cache = self.seed(state, rank, hashes)
                    state.reconcile({}, {}, 0)
                    binder = (WindowJointBinder() if mode == "window_joint" else LeastLoadedBinder()
                              if mode == "least_loaded" else PaperBaselineBinder(mode, state, prefill_page_tokens=5, decode_page_tokens=16, seed=1))
                    result = binder.bind_window(0, [req], state, PredictorFixture())
                    self.assertEqual(result.deferred, [req])
                    self.assertEqual(cache.evictable_bytes_of(domain), 30)
                    keys = cache.chain_keys(hashes, max_tokens=25)
                    self.assertEqual(cache.reclaimable_pin_keys(domain, keys[-1:]), set(keys))
                    self.assertEqual(ledger.domain(domain).free_bytes, 0)
        state, ledger, (p,), d = self.shared_stack()
        for rank in (p, d):
            self.seed(state, rank, hashes)
        state.reconcile({}, {}, 0)
        pair = LeastLoadedBinder().bind_window(0, [req, replace(req, id="second")], state, PredictorFixture())
        self.assertEqual(len(pair.admitted), 2)
        self.assertEqual((state.prefill_ranks[p].physical_bytes, state.decode_ranks[d].physical_bytes), (70, 70))
        for decision in reversed(pair.admitted):
            _update(state, decision, -1, forecast=False)
        self.assertEqual((state.prefill_ranks[p].physical_bytes, state.decode_ranks[d].physical_bytes), (0, 0))
        state, ledger, (p,), d = self.shared_stack()
        for rank in (p, d):
            ledger.commit(ledger.reserve(rank.domains[0], 50, "live").id)
            cache = self.seed(state, rank, hashes)
        state.reconcile({}, {}, 0)
        cold = self.request("cold", prompt=20)
        decision, = LeastLoadedBinder().bind_window(0, [cold], state, PredictorFixture()).admitted
        self.assertEqual(state.prefill_hit_tokens(p, hashes, 25), 5)
        self.assertEqual(state.decode_hit_tokens(d, hashes, 25), 5)
        self.assertEqual(cache.match_prefix(d.domains[0], hashes, max_tokens=25)[0], 15)
        _update(state, decision, -1, forecast=False)
        self.assertEqual(state.decode_hit_tokens(d, hashes, 25), 15)

    def test_immediate_baselines_share_reachability_and_hard_capacity(self):
        for mode in IMMEDIATE_MODES:
            with self.subTest(mode=mode):
                state, _, (p0, p1), d = self.shared_stack(ranks=2)
                state.reachable_decoders[p0] = frozenset()
                del state.routes[p0, d]
                state.reconcile({}, {}, 0)
                rank = state.prefill_ranks[p1]
                rank.physical_bytes = rank.capacity_bytes
                binder = (LeastLoadedBinder() if mode == "least_loaded"
                          else PaperBaselineBinder(mode, state, prefill_page_tokens=5, decode_page_tokens=16, seed=1))
                req = self.request("reachable")
                result = binder.bind_window(0, [req], state, PredictorFixture())
                self.assertEqual(result.deferred, [req])
                self.assertFalse(result.admitted)
                rank.physical_bytes = 0
                decision, = binder.bind_window(0, [req], state, PredictorFixture()).admitted
                self.assertEqual((decision.prefill, decision.decode), (p1, d))

    def register_paper_request(self, pipe, key, *, hashes=(1, 2, 3, 4)):
        req = self.request(key, prompt=64, hashes=hashes)
        record = pipe.submit(RequestSpec(key, 0, req.prompt_tokens, 2, "prefill0", "decode0",
                                         prefix_hashes=hashes))
        p, d = pipe.shared.prefill["prefill0"][0], pipe.shared.decode[0]
        pipe._register(record, BindDecision(req, p, d, 0, 0, 0, 0, 0, True))
        return record, p, d

    def test_llm_d_prefill_work_survives_running_chunk_until_first_token(self):
        _, pipe = self.joint_stack(mode="llm_d_default")
        record, p, d = self.register_paper_request(pipe, "first")
        binder = pipe.paper_baseline
        record.p_hit_tokens = 16
        pipe._prefill_remaining[record.id] = 48
        pipe._sync(0)
        self.assertEqual(binder._prefill_load[p], 48)
        pipe._running_prefill[record.id] = 16, MS
        pipe._sync(0)
        self.assertEqual(binder._prefill_load[p], 48)
        self.assertEqual(pipe.shared.prefill_ranks[p].running_tokens, 16)
        pipe._on_prefill_chunk_completed(record, 32, MS)
        pipe._sync(MS)
        self.assertEqual(binder._prefill_load[p], 48)
        pipe._on_first_token_emitted(record, 2 * MS)
        pipe._sync(2 * MS)
        self.assertEqual(binder._prefill_load[p], 0)
        self.assertEqual(pipe.shared.decode_ranks[d].active_requests, 1)
        record.cancel(3 * MS, "test terminal cleanup")
        pipe._sync(3 * MS)
        self.assertEqual(pipe.shared.decode_ranks[d].active_requests, 0)

    def test_dynamo_rebuild_releases_complete_blocks_per_active_request(self):
        _, pipe = self.joint_stack(mode="dynamo_ep_aware")
        first, _, d = self.register_paper_request(pipe, "first")
        second, _, _ = self.register_paper_request(pipe, "second")
        binder = pipe.paper_baseline
        candidate = self.request("candidate", prompt=64, hashes=(1, 2, 3, 4))
        for active_count in (2, 1, 0):
            pipe._sync(0)
            self.assertEqual(binder._decode_active_blocks[d], active_count * 4)
            self.assertEqual(binder._dynamo_decode_cost(candidate, d), active_count * 4 + 4)
            if active_count == 2:
                first.cancel(0, "finished tracking")
                pipe._remove(first)
            elif active_count == 1:
                second.cancel(0, "finished tracking")
                pipe._remove(second)

    def test_full_cache_hit_tracks_zero_prefill_load_and_running_reqs_sync(self):
        for mode in ("llm_d_default", "dynamo_ep_aware"):
            with self.subTest(mode=mode):
                _, pipe = self.joint_stack(mode=mode, prefix="pd")
                p = pipe.shared.prefill["prefill0"][0]
                cache = pipe.runtimes["prefill0"].prefix_cache
                hashes = (1, 2, 3, 4)
                keys = cache.chain_keys(hashes, max_tokens=64)
                for domain in p.domains:
                    cache.insert_blocks(domain, keys)
                d = pipe.shared.decode[0]
                spec = RequestSpec("full", 0, 64, 2, "prefill0", "decode0",
                                   prefill_rank=p.rank, decode_rank=d.rank, prefix_hashes=hashes)
                record = pipe.submit(spec)
                req = self.request("full", prompt=64, hashes=hashes)
                pipe._register(record, BindDecision(req, p, d, 0, 0, 0, 0, 0, True, p_hit_tokens=63))
                pipe._reserve_kv(spec)
                self.assertEqual(record.p_hit_tokens, 63)
                pipe._running_prefill[record.id] = 1, MS
                pipe._sync(0)
                self.assertEqual(pipe.paper_baseline._prefill_load[p], 0)
                self.assertEqual(pipe.shared.prefill_ranks[p].running_requests, 1)
                self.assertEqual(pipe.shared.prefill_ranks[p].requests, 1)

    def test_sglang_decode_waiting_to_running_transition_updates_load(self):
        _, pipe = self.joint_stack(mode="sglang_cache_aware")
        record, _, d = self.register_paper_request(pipe, "first")
        binder = pipe.paper_baseline
        for stage in (RequestState.PENDING_BINDING, RequestState.PREFILL_RUNNING,
                      RequestState.HANDOFF_WAIT, RequestState.DECODE_READY, RequestState.DECODING):
            record.move(stage, 0)
            pipe._sync(0)
            rank = pipe.shared.decode_ranks[d]
            expected = (0, 1) if stage is RequestState.DECODING else (1, 0)
            self.assertEqual(binder._sglang_decode_cost(rank, binder._decode_running[d])[:2], expected)
        record.cancel(0, "finished tracking")
        pipe._sync(0)
        rank = pipe.shared.decode_ranks[d]
        self.assertEqual(binder._sglang_decode_cost(rank, binder._decode_running[d])[:2], (0, 0))

    def test_p0_03_hot_prefix_keeps_active_eligibility_past_cold_deadline(self):
        state, _, (p,), _ = self.shared_stack()
        self.seed(state, p, (1, 2, 3))
        state.reconcile({}, {}, 0)
        binder = WindowJointBinder()
        req = self.request("hot", hashes=(1, 2, 3))
        result = binder.bind_window(350 * MS, [req], state, PredictorFixture())
        decision, = result.admitted
        self.assertEqual((decision.p_hit_tokens, decision.ttft_ns, decision.demoted), (15, 470 * MS, False))
        state.reconcile({}, {}, 0)
        cold = self.request("equality")
        decision, = binder.bind_window(300 * MS, [cold], state, PredictorFixture()).admitted
        self.assertEqual(decision.ttft_ns, cold.ttft_budget_ns)

    def test_p0_04_idle_window_admits_ninth_request_beyond_evaluation_limit(self):
        slos = {str(i): SloSpec(ttft_mode="fixed") for i in range(9)}
        fixture, pipe = self.joint_stack(slos=slos, prefix="off")
        for index in range(9):
            spec = RequestSpec(str(index), 0, 256 if index < 8 else 20, 2, "prefill0", "decode0")
            pipe._arrive(pipe.submit(spec), spec)
        fixture.clock.now_ns.return_value = 1100 * MS
        pipe._solve(1100 * MS)
        self.assertIn("8", pipe.active)
        self.assertIs(pipe.records["8"].state, RequestState.PENDING_BINDING)
        self.assertNotIn("8", pipe.rejected)

    def test_p0_05_tight_live_itl_is_enforced_in_admission_and_replay(self):
        state, _, (p,), d = self.shared_stack()
        binder = WindowJointBinder()
        predictor = PredictorFixture()
        tight = self.request("tight", slo=SloSpec(itl_ns=60 * MS))
        loose = self.request("loose", prompt=5, slo=SloSpec(itl_ns=125 * MS))
        state.reconcile({}, {}, 0)
        decision, = binder.bind_window(0, [tight], state, predictor).admitted
        self.assertEqual(state.min_active_itl_guard_ns, 55 * MS)
        self.assertIsNone(binder._price(loose, p, d, 0, state, predictor))
        self.assertIsNone(binder._best(loose, 0, state, predictor, demoted=True))
        self.assertEqual(binder.bind_window(0, [loose], state, predictor).deferred, [loose])
        _update(state, decision, -1, forecast=True)
        self.assertEqual(state.min_active_itl_guard_ns, float("inf"))
        self.assertEqual(len(binder.bind_window(0, [loose], state, predictor).admitted), 1)
        fixture, pipe = self.joint_stack(slos={"tight": tight.slo}, prefix="off")
        spec = RequestSpec("tight", 0, 25, 8, "prefill0", "decode0")
        pipe._arrive(pipe.submit(spec), spec)
        pipe._solve(0)
        self.assertIn("tight", pipe.active)
        pipe._sync(0)
        self.assertEqual(pipe.shared.min_active_itl_guard_ns, 55 * MS)

    def test_p0_06_400g_dynamic_pg4_recovers_but_macro_demotion_does_not(self):
        clock = test_scheduling.Clock()
        clock.time = 33 * MS
        state = SimpleNamespace(config=JointSchedulingConfig(), token_bytes=1,
                                ports={p: PortTelemetry(50, 8 * MIB) for p in ("p", "d")})
        scheduler = PfflsKvScheduler(state, clock)
        for key, macro_demoted in (("dynamic", False), ("macro", True)):
            scheduler.register_request(SimpleNamespace(id=key, prompt_tokens=1024 * MIB), (("p", "d", 50),),
                                       0, 40 * MS, macro_demoted, handoff_ns=220 * MS)
        sent = []
        first = KvTransfer("dynamic", (0,), 0, 2 * MIB)
        scheduler.enqueue_transfer("dynamic", first, lambda tx, priority_group: sent.append(priority_group))
        clock.advance(33 * MS)
        self.assertEqual(sent, [4])
        scheduler.on_prefill_progress("dynamic", 100 * MS)
        req = scheduler.requests["dynamic"]
        scheduler.on_transfer_complete("dynamic", first, 34 * MS)
        scheduler.enqueue_transfer("dynamic", KvTransfer("dynamic", (1,), 0, 2 * MIB),
                                   lambda tx, priority_group: sent.append(priority_group))
        clock.advance(34 * MS)
        self.assertIn(sent[-1], (2, 3))
        self.assertIn(req.tier, (1, 2))
        scheduler.on_prefill_progress("macro", 100 * MS)
        scheduler._retier(scheduler.requests["macro"], clock.now_ns())
        self.assertEqual(scheduler.requests["macro"].tier, 3)
        scheduler.on_prefill_progress("dynamic", 100 * MS, locked=True)
        scheduler._retier(req, 400 * MS)
        self.assertTrue(req.physically_late)

    def test_p0_07_two_sources_give_due_pg4_a_slot_under_continuous_tier_one(self):
        clock = test_scheduling.Clock()
        config = JointSchedulingConfig(demote_min_service_blocks=4)
        state = SimpleNamespace(config=config, token_bytes=1,
                                ports={p: PortTelemetry(50, 8 * MIB) for p in ("A", "B", "D")})
        scheduler = EdfKvScheduler(state, clock)
        sent = []

        def enqueue(key, port, demoted=False):
            scheduler.register_request(SimpleNamespace(id=key, prompt_tokens=2 * MIB), ((port, "D", 50),),
                                       0, clock.now_ns() + 5 * MS, demoted, handoff_ns=220 * MS)
            block = KvTransfer(key, (0,), 0, 2 * MIB)
            scheduler.enqueue_transfer(key, block, lambda tx, priority_group: sent.append((tx.request, priority_group)))
            return block

        high = [enqueue(f"urgent-{i}", "A") for i in range(4)]
        enqueue("waiting", "B", demoted=True)
        clock.advance(0)
        self.assertEqual(sent, [(f"urgent-{i}", 2) for i in range(4)])
        clock.time = MS
        enqueue("urgent-refill", "A")
        scheduler.on_transfer_complete(high[0].request, high[0], MS)
        clock.advance(MS)
        self.assertEqual(sent[-1], ("waiting", 4))
        self.assertEqual(state.ports["D"].in_flight_bytes, 8 * MIB)

    def test_p0_08_open_loop_excludes_live_pg4_and_keeps_only_own_forecast(self):
        state, _, _, _ = self.shared_stack(config=JointSchedulingConfig(open_loop=True))
        port_id, port = next(iter(state.ports.items()))
        port.add_backlog(3, 2 * MIB)
        port.add_backlog(1, 3 * MIB)
        port.res_bw_bytes_per_ns = port.line_rate_bytes_per_ns / 2
        self.assertEqual(state.port_signals()[port_id], (port.line_rate_bytes_per_ns, 0, 1.0))
        state.forecast_backlog[port_id] = MIB
        self.assertEqual(state.port_signals()[port_id], (port.line_rate_bytes_per_ns, MIB, 1.0))
        self.assertEqual(state.effective_backlog(port_id), MIB)
        self.assertEqual(state.pressure(port_id), 1.0)

    def test_p1_02_work_conserving_externality_only_charges_first_shared_wave(self):
        fixture = test_scheduling.PrefillChunkTests
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        predictor = AnalyticalPredictor(fixture.profile, fixture.layout, fixture.instances, fixture.model, config)
        instance = fixture.instance.id
        weight = 1 / (1000 * MS)
        rank = PrefillRankState(0, 0, tokens=100, requests=1, ttft_weight=weight)
        req = self.request("long", prompt=16384)
        _, _, _, ext = predictor._predict_chunked_prefill(instance, req, 0, rank, (), weight, 0)
        expected = predictor._prefill_wave_increment(instance, 100, 3996, 3996) * weight
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(ext, expected)
        slightly_shorter = replace(req, prompt_tokens=8192)
        shorter_ext = predictor._predict_chunked_prefill(instance, slightly_shorter, 0, rank, (), weight, 0)[-1]
        self.assertAlmostEqual(ext, shorter_ext)

    def test_p1_05_failed_fast_path_scans_middle_hot_rank(self):
        state, _, ps, d = self.shared_stack(ranks=3)
        for rank, hashes in zip(ps[1:], ((1,), (1, 2)), strict=True):
            self.seed(state, rank, hashes)
        state.reconcile({}, {}, 0)
        p_ports = {p: state.routes[p, d][0][0] for p in ps}
        for p, q in zip(ps, (0, 10, 20), strict=True):
            state.ports[p_ports[p]].q_urg_bytes = q
        predictor = PredictorFixture()
        seen = []

        def prefill(current_state, rank, req, now, *, p_hit_tokens=0):
            seen.append((rank.rank, p_hit_tokens))
            ttft = (120, 50, 110)[rank.rank]
            return 0, ttft, ttft, 0.0

        predictor.predict_prefill = prefill
        result = WindowJointBinder()._best(self.request("middle", hashes=(1, 2), budget=100), 0, state, predictor)
        self.assertEqual((result.prefill, result.p_hit_tokens), (ps[1], 5))
        self.assertEqual(seen, [(0, 0), (2, 10), (1, 5)])

    def test_metrics_exclude_unfinished_subsequent_itl_and_window_oom_by_time(self):
        class _Pred:
            @staticmethod
            def prefill_base_ns(tokens):
                return 100 * MS

        from inference_sim.requests.state import RequestRecord
        slo = SloSpec(ttft_mode="fixed", ttft_ns=500 * MS, handoff_ns=200 * MS, itl_ns=100 * MS)

        # Request 1: arrived at 19s (before steady), OOMed at 25s (inside steady) mid-decode.
        r1 = RequestRecord("r1", 19_000 * MS, 64, 10, "p0", "d0")
        r1.move(RequestState.PENDING_BINDING, 19_000 * MS)
        r1.move(RequestState.PREFILL_RUNNING, 19_000 * MS)
        r1.emit_token(19_100 * MS)
        r1.move(RequestState.DECODE_READY, 19_150 * MS)
        r1.move(RequestState.DECODING, 19_150 * MS)
        r1.emit_token(19_200 * MS)
        r1.emit_token(19_250 * MS)
        r1.cancel(25_000 * MS, "RES_EXCEEDED")

        # Request 2: arrived at 21s (inside steady), OOMed at 22s mid-decode after 3 tokens.
        r2 = RequestRecord("r2", 21_000 * MS, 64, 10, "p0", "d0")
        r2.move(RequestState.PENDING_BINDING, 21_000 * MS)
        r2.move(RequestState.PREFILL_RUNNING, 21_000 * MS)
        r2.emit_token(21_100 * MS)
        r2.move(RequestState.DECODE_READY, 21_150 * MS)
        r2.move(RequestState.DECODING, 21_150 * MS)
        r2.emit_token(21_200 * MS)
        r2.emit_token(21_240 * MS)
        r2.cancel(22_000 * MS, "RES_EXCEEDED")

        # Request 3: arrived at 22s (inside steady), finished cleanly with ITL 80ms <= 100ms.
        r3 = RequestRecord("r3", 22_000 * MS, 64, 3, "p0", "d0")
        r3.move(RequestState.PENDING_BINDING, 22_000 * MS)
        r3.move(RequestState.PREFILL_RUNNING, 22_000 * MS)
        r3.emit_token(22_100 * MS)
        r3.move(RequestState.DECODE_READY, 22_150 * MS)
        r3.move(RequestState.DECODING, 22_150 * MS)
        r3.emit_token(22_200 * MS)
        r3.emit_token(22_280 * MS)
        r3.finish(22_280 * MS)

        ooms = [
            {"request": "r1", "time_ns": 25_000 * MS},
            {"request": "r2", "time_ns": 22_000 * MS},
        ]
        result = slo_goodput(
            [r1, r2, r3], {"r1": slo, "r2": slo, "r3": slo}, _Pred(),
            end_ns=25_000 * MS, demoted=set(), oom_events=ooms,
            decode_peaks={"d0": 1_000_000_000},
            steady_start_ns=20_000 * MS, steady_end_ns=45_000 * MS,
        )
        steady = result["steady"]
        self.assertEqual(steady["requests"], 2)
        self.assertEqual(steady["finished"], 1)
        self.assertEqual(steady["all_slo_met"], 1)
        # r2 cancelled mid-decode: does NOT count as subsequent ITL met or in quantiles.
        self.assertEqual(steady["subsequent_itl_meet_rate"], 0.5)
        self.assertEqual(steady["subsequent_max_itl_ms"]["samples"], 1)
        self.assertEqual(steady["subsequent_max_itl_ms"]["p50"], 80.0)
        # r1 OOMed at 25s (inside steady) even though it arrived at 19s.
        self.assertEqual(steady["oom_events"], 2)
        self.assertEqual(steady["oom_events_by_arrival"], 1)
        self.assertEqual(steady["peak_hbm_scope"], "full_run")
        # OOM at exact end_ns is included in full window.
        self.assertEqual(result["full"]["oom_events"], 2)

    def test_scheduling_summary_residual_bandwidth_ignores_unsampled_ports(self):
        _, pipe = self.joint_stack(mode="window_joint")
        self.assertEqual(pipe.scheduling_summary()["mean_residual_bandwidth_bytes_per_ns"],
                         {"tx": None, "rx": None})
        tx_port = next(port for (_, direction), port in pipe.shared.ports.items() if direction == "tx")
        tx_port.start(0, 1000)
        tx_port.complete(2000, 1000, pipe.scheduling)
        self.assertEqual(tx_port.bw_samples, 1)
        summary_bw = pipe.scheduling_summary()["mean_residual_bandwidth_bytes_per_ns"]
        self.assertAlmostEqual(summary_bw["tx"], tx_port.res_bw_bytes_per_ns)
        self.assertIsNone(summary_bw["rx"])


class ClockAuditNetwork:
    """Deterministic network completions on the engine side of UnifiedClock."""

    def __init__(self):
        self.time = 0
        self.completions = []

    def now_ns(self):
        return self.time

    def next_event_ns(self):
        return self.completions[0][0] if self.completions else None

    def set_completion_sink(self, sink):
        self.completion = sink

    def submit_flow(self, number, src, dst, nbytes, *, tag, kv):
        heapq.heappush(self.completions, (self.time + 1_000, number))

    def advance_to_ns(self, when):
        self.time = when
        while self.completions and self.completions[0][0] <= when:
            finish, flow = heapq.heappop(self.completions)
            self.completion(flow, finish)


class ClockAuditTests(unittest.TestCase):
    joint_stack = SchedulingAuditTests.joint_stack

    @classmethod
    def setUpClass(cls):
        test_prefix_cache.PipelineTests.setUpClass()

    def setUp(self):
        self.engine = ClockAuditNetwork()
        self.clock = UnifiedClock(self.engine, collect_details=False)

    def submit(self, pipe, name, arrival, output=4, *, deadline=None):
        return pipe.submit(RequestSpec(name, arrival, 64, output, "prefill0", "decode0", deadline_ns=deadline))

    def binding_at(self, record):
        return next(when for state, when in record.state_log if state == RequestState.PENDING_BINDING.value)

    def test_baselines_retry_at_prefill_capacity_release(self):
        for mode in ("llm_d_default", "dynamo_ep_aware", "sglang_cache_aware"):
            for extra_arrival in (False, True):
                with self.subTest(mode=mode, extra_arrival=extra_arrival):
                    clock = UnifiedClock(ClockAuditNetwork(), collect_details=False)
                    slos = dict.fromkeys(("first", "second", "extra"), SloSpec())
                    fixture, pipe = self.joint_stack(clock=clock, slos=slos, prefix="off", mode=mode, p_capacity=64)
                    available = pipe.shared.prefill["prefill0"][:1]
                    pipe.shared.prefill["prefill0"] = available
                    domain = fixture.ledger.domain(available[0].domains[0])
                    first = self.submit(pipe, "first", 0, 6)
                    second = self.submit(pipe, "second", 1)
                    if extra_arrival:
                        self.submit(pipe, "extra", 70 * MS)
                    clock.run_until_ns(1)
                    self.assertEqual(domain.free_bytes, 0)
                    self.assertIn(second.id, pipe._deferred)

                    member = pipe._prefill_batch["first/p"][1]
                    def prefill_layer(layer):
                        pipe._on_prefill_kv_written(member.id, layer, clock.now_ns())
                        pipe._on_prefill_layer(member.id, layer, clock.now_ns())

                    for layer in fixture.prefill.layers:
                        clock.schedule_at(2 + layer, callback=lambda layer=layer: prefill_layer(layer))
                    clock.run_until_ns(3)
                    transfers = fixture.transfers(pipe, first)
                    self.assertEqual(len(transfers), len(fixture.prefill.layers))
                    release = 60 * MS
                    for operation in transfers:
                        clock.schedule_at(
                            release, event_class=EventClass.SETTLE,
                            callback=lambda op=operation: pipe._on_operation_done(SimpleNamespace(id=op)),
                        )
                    with patch.object(pipe, "_solve", wraps=pipe._solve) as solve:
                        clock.run_until_ns(release)
                        solve.assert_called_once_with(release)
                    self.assertEqual(self.binding_at(second), release)
                    self.assertIsNone(first.finish_ns)
                    clock.run_until_ns(70 * MS)
                    self.assertEqual(self.binding_at(second), release)

    def test_prefill_retry_waits_for_the_last_shared_cache_pin(self):
        urgent = SloSpec(ttft_mode="fixed", ttft_ns=710 * MS)
        fixture, pipe = self.joint_stack(clock=self.clock, slos={"waiting": urgent}, p_capacity=64)
        pipe.shared.prefill["prefill0"] = pipe.shared.prefill["prefill0"][:1]
        keys = fixture.seed(fixture.prefill, (1, 2, 3, 4))
        cache = fixture.prefill.prefix_cache
        domain = fixture.domain(fixture.prefill)
        for owner in ("a", "b"):
            cache.pin_blocks(domain, keys, owner)
            pipe._p_pin_refs[owner] = 1
        waiting = self.submit(pipe, "waiting", 0)
        self.clock.run_until_ns(0)
        for when, owner in ((2, "a"), (3, "b")):
            record = SimpleNamespace(id=owner, prefill_instance="prefill0", prefill_rank=0)
            self.clock.schedule_at(when, callback=lambda record=record: pipe._drop_prefill_pin_ref(record))
        self.clock.run_until_ns(2)
        self.assertIn(waiting.id, pipe._deferred)
        self.assertEqual(cache.evictable_bytes_of(domain), 0)
        self.clock.run_until_ns(3)
        self.assertEqual(self.binding_at(waiting), 3)

    def window_stack(self, slos):
        _, pipe = self.joint_stack(
            clock=self.clock, slos=slos, prefix="off",
            config=JointSchedulingConfig(window_ns=500 * MS, length_prior_mean=16, length_prior_std=1),
        )

        def start_prefill(record, _):
            record.move(RequestState.PREFILL_RUNNING, self.clock.now_ns())

            def finish():
                record.emit_token(self.clock.now_ns())
                pipe._finish(record.id, self.clock.now_ns())

            self.clock.schedule_at(self.clock.now_ns() + 10 * MS, event_class=EventClass.SETTLE, callback=finish)

        pipe._start_prefill = start_prefill
        return pipe

    def test_window_preemption_cancels_late_timer_and_preserves_fresh_batching(self):
        relaxed = SloSpec(ttft_mode="fixed", ttft_ns=2_000 * MS)
        urgent = SloSpec(ttft_mode="fixed", ttft_ns=1_000 * MS)
        pipe = self.window_stack({"regular": relaxed, "urgent": urgent})
        regular = self.submit(pipe, "regular", 0, 1)
        urgent = self.submit(pipe, "urgent", MS, 1)
        self.clock.run_until_ns(0)
        self.assertEqual(pipe._window_at, 500 * MS)
        self.clock.schedule_at(500, event_class=EventClass.SETTLE, callback=pipe._on_binding_capacity_released)
        self.clock.run_until_ns(500)
        self.assertEqual(pipe._window_at, 500 * MS)
        self.assertIs(regular.state, RequestState.ARRIVED)
        self.clock.drain()
        self.assertEqual([self.binding_at(row) for row in (regular, urgent)], [MS, MS])
        self.assertEqual(self.clock.now_ns(), max(regular.finish_ns, urgent.finish_ns))
        self.assertIsNone(pipe._window_at)

    def fairness_stack(self):
        config = JointSchedulingConfig(demote_min_service_ns=50 * MS)
        state = SimpleNamespace(config=config, token_bytes=1,
                                ports={key: PortTelemetry(1, 16) for key in ("p", "d")})
        scheduler = PfflsKvScheduler(state, self.clock)
        flows = {}
        flow_ids = count()
        completed = []

        def start(transfer, *, priority_group):
            flow_id = next(flow_ids)
            flows[flow_id] = transfer
            self.clock.submit_flow(flow_id, 0, 1, transfer.nbytes, kv=True, priority_group=priority_group)

        def settle(flow_id, now):
            transfer = flows.pop(flow_id)
            scheduler.on_transfer_complete(transfer.request, transfer, now)
            completed.append((transfer.request, now))

        def enqueue(key, blocks, *, demoted=False):
            scheduler.register_request(SimpleNamespace(id=key, prompt_tokens=16 * blocks), (("p", "d", 1),),
                                       0, MS, demoted, handoff_ns=MS)
            for layer in range(blocks):
                scheduler.enqueue_transfer(key, KvTransfer(key, (layer,), 0, 16), start)

        self.clock.add_flow_completion_hook(settle)
        enqueue("high", 2)
        enqueue("low", 1, demoted=True)
        self.clock.run_until_ns(0)
        self.assertEqual(scheduler._pump_at, 50 * MS)
        return scheduler, enqueue, completed

    def test_obsolete_fairness_wakeup_does_not_extend_drain(self):
        scheduler, _, completed = self.fairness_stack()
        self.clock.drain()
        self.assertEqual(completed, [("high", 1_000), ("high", 2_000), ("low", 3_000)])
        self.assertEqual(self.clock.now_ns(), 3_000)
        self.assertFalse(scheduler.pending)
        self.assertIsNone(scheduler._pump_at)

    def test_cancelled_timers_allow_inflight_completion_and_later_work(self):
        scheduler, enqueue, completed = self.fairness_stack()
        relaxed = SloSpec(ttft_mode="fixed", ttft_ns=2_000 * MS)
        urgent = SloSpec(ttft_mode="fixed", ttft_ns=1_000 * MS)
        pipe = self.window_stack({"expires": relaxed, "later": urgent})
        expires = self.submit(pipe, "expires", 0, 1, deadline=200)
        self.clock.run_until_ns(100)
        scheduler.discard_request("high")
        scheduler.discard_request("low")
        scheduler.retire_request("high")
        scheduler.retire_request("low")
        self.clock.run_until_ns(200)
        self.assertIs(expires.state, RequestState.TIMED_OUT)
        self.assertIsNone(pipe._window_at)
        self.assertIsNone(scheduler._pump_at)
        self.assertEqual(self.clock.pending_python, 0)
        self.assertIn("high", scheduler.requests)
        self.assertEqual(self.engine.next_event_ns(), 1_000)

        self.clock.drain()
        self.assertEqual(completed, [("high", 1_000)])
        self.assertEqual(self.clock.now_ns(), 1_000)
        scheduler.retire_request("high")
        self.assertFalse(scheduler.requests)

        later = self.submit(pipe, "later", self.clock.now_ns(), 1)
        enqueue("later", 1)
        self.clock.drain()
        self.assertEqual(completed, [("high", 1_000), ("later", 2_000)])
        self.assertEqual(self.binding_at(later), 1_000)
        self.assertEqual(self.clock.now_ns(), later.finish_ns)

    def test_decode_continuation_precedes_newly_ready_request(self):
        from inference_sim.config import MoeConfig, ParallelConfig
        from inference_sim.requests.batching import EpBatchQueue
        from inference_sim.requests.pipeline import FixedBindingPipeline
        from inference_sim.requests.state import RequestRecord

        queue = EpBatchQueue(running=True)
        instance = SimpleNamespace(id="d0", role="decode", parallel=ParallelConfig(tp=1, pp=1, dp=2, ep=2, shared_attention_ep=True))
        dummy = SimpleNamespace(
            records={},
            runtimes={"d0": SimpleNamespace(instance=instance)},
            decode_reserve_mode="oracle_full",
            _ep_queues={"d0": queue},
            _schedule_ep_batch=lambda *args: None,
        )
        dummy._enqueue_batch = FixedBindingPipeline._enqueue_batch.__get__(dummy)

        newly_ready = RequestRecord("new", 0, prompt_tokens=16, max_output_tokens=4,
                                    prefill_instance="p0", decode_instance="d0", decode_rank=0)
        newly_ready.state = RequestState.DECODE_READY
        newly_ready.emit_token(10)  # emitted == 1 (first token from prefill)

        running = RequestRecord("active", 0, prompt_tokens=16, max_output_tokens=4,
                                prefill_instance="p0", decode_instance="d0", decode_rank=0)
        running.state = RequestState.DECODING
        running.emit_token(10)
        running.emit_token(20)  # emitted == 2 (continuing decode request)

        dummy.records = {"new": newly_ready, "active": running}
        # New request becomes DECODE_READY while current wave is running, then active finishes and re-enqueues.
        FixedBindingPipeline._start_decode_step(dummy, "new", 15)
        FixedBindingPipeline._start_decode_step(dummy, "active", 20)

        wave = queue.take_batch(instance, EpBatchingConfig(decode_requests_per_rank=1),
                                MoeConfig(experts=8, top_k=2, layers=(0,), seed=0))
        self.assertEqual([rec.id for rec, _ in wave], ["active"])
