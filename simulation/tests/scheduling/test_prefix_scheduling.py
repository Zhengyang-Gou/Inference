"""Phase 2 prefix-aware placement, estimates, and ordered trace tests."""

from dataclasses import replace
from io import BytesIO
import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

from inference_sim.cluster import build_layout
from inference_sim.config import load_scenario
from inference_sim.execution import load_compute_profile
from inference_sim.kv import KvGeometry, LocalPrefixCache
from inference_sim.requests import RequestSpec
from inference_sim.requests.runtime import InstanceRuntime
from inference_sim.resources import MemoryLedger
from inference_sim.scheduling import AnalyticalPredictor, JointScheduledPipeline, JointSchedulingConfig, SloSpec
from inference_sim.scheduling.macro_binder import BindDecision, LeastLoadedBinder, PendingRequest, WindowJointBinder, _update
from inference_sim.scheduling.paper_baselines import PaperBaselineBinder
from inference_sim.scheduling.state import SharedSchedulerState
from scripts.generate_workload import _read_trace, sequential_requests, theoretical_prefix_hit_rate
import test_prefix_cache

MS = 1_000_000
SCENARIO = Path(__file__).with_name("fixtures") / "scenario.json"


class SchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = load_scenario(SCENARIO, stage="M")
        cls.layout = build_layout(bundle)
        cls.instances = tuple(bundle.instance(item.value) for item in cls.layout.instances)
        model = bundle.model(cls.instances[0].model)
        cls.geometry = KvGeometry.from_model(model, 1)
        profile = load_compute_profile(json.loads((SCENARIO.parent / bundle.scenario.compute_profile).read_text()))
        cls.predictor = AnalyticalPredictor(profile, cls.layout, cls.instances, model, bundle.scenario.ep_batching)

    def setUp(self):
        ledger = MemoryLedger({name: d.capacity_bytes for name, d in self.layout.memory_domains.items()})
        runtimes = {row.id: SimpleNamespace(instance=row, ledger=ledger, prefix_cache=LocalPrefixCache(
            ledger, self.geometry, 16,
        )) for row in self.instances}
        for runtime in runtimes.values():
            runtime.rank_for_shard = InstanceRuntime.rank_for_shard.__get__(runtime)
        self.shared = SharedSchedulerState(self.layout, runtimes, self.geometry, JointSchedulingConfig())
        self.other_ps = self.shared.prefill["prefill1"]
        self.ps = self.shared.prefill["prefill0"]
        self.all_ds = self.shared.decode
        self.ds = self.all_ds[:2]
        self.shared.prefill = {"prefill0": self.ps}
        self.shared.decode = self.ds
        self.shared.reconcile({}, {}, 0)
        self.req = PendingRequest("r", 0, 64, 128, 1000 * MS, 1000 * MS, SloSpec(), (1, 2, 3, 4))
        self.binder = WindowJointBinder()

    def seed(self, placement, hashes):
        cache = self.shared.runtimes[placement.instance].prefix_cache
        keys = cache.chain_keys(hashes, max_tokens=16 * len(hashes))
        for domain in placement.domains:
            cache.insert_blocks(domain, keys)

    def test_prefill_suffix_estimates_are_monotone_and_slo_remains_cold(self):
        req = replace(self.req, prompt_tokens=1024)
        p = self.ps[0]
        base = self.predictor.prefill_base_ns(req.prompt_tokens)
        values = [self.predictor.predict_prefill(self.shared, p, req, 0, p_hit_tokens=n)[2]
                  for n in (0, 128, 512, 768, 1023)]
        self.assertEqual(values[0], base)
        self.assertGreater(values[-1], 0)
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])), values)
        self.assertEqual(self.predictor.prefill_base_ns(req.prompt_tokens), base)

    def test_ragged_decode_2d_uses_mean_and_replays_legacy_max(self):
        profile = self.predictor.profile
        contexts = (2048, 2048, 2048, 32768)
        queries = tuple((1, ctx) for ctx in contexts)
        mean = sum(contexts) // len(contexts)
        expected = profile.batched_decode_2d.interpolate(len(contexts), mean)
        self.assertEqual(profile.attention_batch_ns("decode", queries), expected)
        self.assertEqual(self.predictor.decode_rank_cost(contexts), expected)
        self.assertEqual(profile.attention_batch_ns("decode", ((1, mean),) * len(contexts)), expected)

        legacy = replace(profile, decode_batch_context="max")
        restored = load_compute_profile(legacy.to_document())
        self.assertEqual(restored.decode_batch_context, "max")
        self.assertEqual(restored.attention_batch_ns("decode", queries),
                         legacy.batched_decode_2d.interpolate(len(contexts), max(contexts)))
        self.assertGreater(restored.attention_batch_ns("decode", queries), expected)

    def test_decode_candidate_snapshot_matches_direct_price_in_both_modes(self):
        original = self.predictor.profile
        states = {
            self.ds[0]: SimpleNamespace(contexts=(2048, 32768)),
            self.ds[1]: SimpleNamespace(contexts=(4096, 32768)),
        }
        for mode in ("mean", "max"):
            with self.subTest(mode=mode):
                profile = replace(original, decode_batch_context=mode)
                predictor = AnalyticalPredictor(profile, self.layout, self.instances,
                                                 self.predictor.model, self.predictor.ep_batching)
                snapshot = predictor.decode_base_snapshot(states)
                self.assertEqual(predictor.decode_options(states, 8192, base_snapshot=snapshot), {
                    rank: predictor.predict_decode_step_ns(states, rank, 8192) for rank in states
                })

    def test_mean_decode_fallback_uses_each_context_outside_the_batch_grid(self):
        original = self.predictor.profile
        grid = original.batched_decode_2d
        profile = replace(original, batched_decode_2d=replace(grid, x=grid.x[:2], ns=grid.ns[:2]))
        predictor = AnalyticalPredictor(profile, self.layout, self.instances,
                                        self.predictor.model, self.predictor.ep_batching)
        contexts = (1024, 2048, 8192)
        expected = sum(profile.attention_batch_ns("decode", ((1, ctx),)) for ctx in contexts)
        self.assertEqual(profile.attention_batch_ns("decode", tuple((1, ctx) for ctx in contexts)), expected)
        self.assertEqual(predictor.decode_rank_cost(contexts), expected)
        states = {self.ds[0]: SimpleNamespace(contexts=contexts[:2])}
        self.assertEqual(predictor.decode_options(states, contexts[-1])[self.ds[0]],
                         predictor.predict_decode_step_ns(states, self.ds[0], contexts[-1]))

    def test_handoff_zero_and_exact_cold_formula(self):
        state = self.shared
        route = state.routes[self.ps[0], self.ds[0]]
        src, dst, speed = route[0]
        signals = {src: (0.9 * speed, 1557, 0.3), dst: (0.75 * speed, 2703, 1.4)}
        start, done, now, step = 77_777, 220_031, 451, 19_997
        size = 137_987_123
        rate = 0.75 * speed
        duration = size / rate
        drain = 2703 / rate
        kv = max(done, ceil(done + duration / self.predictor.model.num_layers),
                 ceil(max(now + drain, start) + duration))
        cold = (kv, kv - done + ceil(1.5 * step), 1.4 * duration * (2 * 2703 / rate + duration))
        self.assertEqual(self.predictor.predict_handoff_ns(
            state, start, done, route, size, step, now, signals=signals, cached_bytes=0,
        ), cold)
        self.assertEqual(self.predictor.predict_handoff_ns(state, start, done, route, 0, step, now),
                         (done, ceil(1.5 * step), 0.0))
        cached = self.predictor.predict_handoff_ns(
            state, start, done, route, size, step, now, signals=signals, cached_bytes=size // 2,
        )
        self.assertLess(cached[0], cold[0])
        self.assertEqual(cached[2], cold[2])

    def test_window_joint_selects_prefill_rank_three_and_can_spill(self):
        state = self.shared
        warm = self.ps[3]
        self.assertEqual(self.binder._best(self.req, 0, state, self.predictor).prefill, self.ps[0])
        self.seed(warm, self.req.prefix_hashes)
        selected = self.binder._best(self.req, 0, state, self.predictor)
        self.assertEqual((selected.prefill, selected.p_hit_tokens), (warm, 63))
        state.prefill_ranks[warm].tokens = 20_000
        overflow = self.binder._best(self.req, 0, state, self.predictor)
        self.assertEqual((overflow.prefill, overflow.p_hit_tokens), (self.ps[0], 0))

    def test_uniform_decode_dedup_preserves_hit_even_with_equal_memory_cost(self):
        state = self.shared
        d0, warm = self.ds
        self.assertTrue(state.uniform_dest_ports)
        self.assertEqual(state.port_signals()[state.uniform_dest_ports[d0]],
                         state.port_signals()[state.uniform_dest_ports[warm]])
        w1, w2, w3, _, w5 = state.config.weights
        state.config = replace(state.config, weights=(w1, w2, w3, 0, w5))
        self.seed(warm, self.req.prefix_hashes)
        selected = self.binder._best(self.req, 0, state, self.predictor)
        self.assertEqual((selected.decode, selected.d_hit_tokens), (warm, 64))
        self.assertEqual(self.binder._price(self.req, selected.prefill, warm, 0,
                                            state, self.predictor).d_hit_tokens, 64)
        # Forecast uses the observed full context but zero network or prompt bytes.
        previous_bytes = state.decode_ranks[warm].physical_bytes
        _update(state, selected, 1, forecast=True)
        self.assertEqual(state.decode_ranks[warm].contexts, (64,))
        self.assertEqual(state.decode_ranks[warm].physical_bytes, previous_bytes)
        self.assertEqual(state.forecast_backlog, {})
        _update(state, selected, -1, forecast=True)
        rank = state.decode_ranks[warm]
        rank.effective_bytes = rank.capacity_bytes
        self.assertEqual(self.binder._best(self.req, 0, state, self.predictor).decode, d0)

    def test_least_loaded_uses_hits_for_forecasts_but_keeps_load_order(self):
        self.seed(self.ps[3], self.req.prefix_hashes)
        self.seed(self.ds[0], self.req.prefix_hashes[:1])
        choice, = LeastLoadedBinder().bind_window(0, [self.req], self.shared, self.predictor).admitted
        self.assertEqual((choice.prefill, choice.p_hit_tokens, choice.d_hit_tokens), (self.ps[0], 0, 16))

    def paper(self, mode, *, leaf_by_gpu=None, **kwargs):
        return PaperBaselineBinder(mode, self.shared, page_tokens=16, seed=29,
                                   leaf_by_gpu=leaf_by_gpu or {}, **kwargs)

    def add_second_prefill_group(self):
        self.shared.prefill["prefill1"] = self.other_ps
        self.shared.reconcile({}, {}, 0)

    def test_llm_d_weights_prefix_and_queue_with_legacy_cold_order(self):
        p0, warm = self.ps[0], self.ps[3]
        self.seed(warm, self.req.prefix_hashes)
        binder = self.paper("llm_d_topology_aware")
        binder.track_load(warm, self.ds[0], 64)
        self.assertEqual(binder._select_pair(self.req, self.shared)[0], warm)
        self.shared.runtimes[warm.instance].prefix_cache = None
        binder = self.paper("llm_d_topology_aware")
        binder.track_load(warm, self.ds[0], 64)
        self.assertEqual(binder._select_pair(self.req, self.shared)[0], p0)

    def test_llm_d_default_combines_waiting_and_kv_pressure_to_spill_a_near_full_hit(self):
        warm = self.ps[3]
        self.seed(warm, self.req.prefix_hashes)
        binder = self.paper("llm_d_default")
        binder.track_load(warm, self.ds[0], 64, prefill_running=True)
        binder.track_load(warm, self.ds[0], 64, prefill_active=False)
        self.assertEqual(binder._prefill_load[warm], 0)
        rank = self.shared.prefill_ranks[warm]
        rank.physical_bytes = 3 * rank.capacity_bytes // 4
        self.assertEqual(binder._select_pair(self.req, self.shared)[0], warm)
        # The previous admission contributes one waiter. Its normalized queue
        # and memory penalties together outweigh the 63/64 cache hit.
        self.assertIn(binder._select_pair(self.req, self.shared)[0], set(self.ps) - {warm})

    def test_llm_d_default_decode_chooses_free_kv_over_same_leaf(self):
        warm = self.ps[3]
        d0 = self.ds[0]
        local_host = self.layout.rank_of_gpu(d0.gpus[0]).node
        d1 = next(d for d in self.all_ds if self.layout.rank_of_gpu(d.gpus[0]).node != local_host)
        self.shared.decode = (d0, d1)
        self.shared.reconcile({}, {}, 0)
        self.seed(warm, self.req.prefix_hashes)
        d0_state = self.shared.decode_ranks[d0]
        d0_state.physical_bytes = d0_state.capacity_bytes // 10
        leaves = {warm.gpus[0]: "local", d0.gpus[0]: "local", d1.gpus[0]: "other"}
        old = self.paper("llm_d_topology_aware", leaf_by_gpu=leaves)
        new = self.paper("llm_d_default", leaf_by_gpu=leaves)
        self.assertEqual(old._select_pair(self.req, self.shared), (warm, d0))
        self.assertEqual(new._select_pair(self.req, self.shared), (warm, d1))
        d0_state.physical_bytes = 0
        self.assertEqual(new._select_pair(self.req, self.shared), (warm, d1))
        self.assertEqual(new._select_pair(self.req, self.shared), (warm, d0))

    def test_dynamo_prices_and_tracks_missed_prefill_tokens_and_decode_blocks(self):
        warm_p, warm_d = self.ps[3], self.ds[1]
        self.seed(warm_p, self.req.prefix_hashes)
        self.seed(warm_d, self.req.prefix_hashes[:3])
        binder = self.paper("dynamo_load_aware")
        binder.track_load(warm_p, warm_d, 16)
        pick, = binder.bind_window(0, [self.req], self.shared, self.predictor).admitted
        self.assertEqual((pick.prefill, pick.p_hit_tokens), (warm_p, 63))
        self.assertEqual((pick.decode, pick.d_hit_tokens), (warm_d, 48))
        # Active Decode load tracks full prompt blocks (1 prior + 4 active = 5)
        # so cached requests cannot pile endlessly onto one D rank as zero load.
        self.assertEqual((binder._prefill_load[warm_p], binder._decode_blocks[warm_d]), (17, 5))
        # A subsequent identical request now sees warm_d cost 5+1=6 > cold ds[0] cost 0+4=4.
        second, = binder.bind_window(0, [replace(self.req, id="r2")], self.shared, self.predictor).admitted
        self.assertEqual(second.decode, self.ds[0])


    def test_dynamo_credit_and_decay_keep_exact_default_cost_and_change_selection(self):
        cold, warm = self.ps[0], self.ps[3]
        self.seed(warm, self.req.prefix_hashes[:3])
        for credit, decay, expected in ((1.0, 0.0, warm), (0.0, 0.0, cold),
                                         (1.0, 1.0, cold), (4.0, 0.0, warm)):
            with self.subTest(credit=credit, decay=decay):
                binder = self.paper("dynamo_load_aware", dynamo_overlap_credit=credit, dynamo_overlap_decay=decay)
                binder.track_load(warm, self.ds[0], 32)
                if credit == 1.0 and decay == 0.0:
                    for active, hit in ((0, 0), (32, 48), (473, 63), (2**53 + 5, 63)):
                        self.assertEqual(binder._dynamo_cost(64, hit, active, 0),
                                         (active + (64 - hit)) / 16)
                elif credit == 4.0:
                    self.assertEqual(binder._dynamo_cost(64, 48, 32, 0), 0.0)
                picked, _ = binder._select_pair(self.req, self.shared)
                if expected == warm:
                    self.assertEqual(picked, warm)
                else:
                    self.assertNotEqual(picked, warm)

    def test_dynamo_ep_aware_avoids_hot_group_and_breaks_group_ties_by_rank_load(self):
        self.add_second_prefill_group()
        warm, cold = self.ps[3], self.other_ps[3]
        self.seed(warm, self.req.prefix_hashes)
        rank_binder = self.paper("dynamo_load_aware")
        group_binder = self.paper("dynamo_ep_aware")
        for binder in (rank_binder, group_binder):
            for p in (*self.ps, *self.other_ps):
                if p != warm and p != cold:
                    binder.track_load(p, self.ds[0], 128 if p in self.ps else 16)
        self.assertEqual(rank_binder._select_pair(self.req, self.shared)[0], warm)
        self.assertEqual(group_binder._select_pair(self.req, self.shared)[0], cold)
        # Do not dilute a single hot rank's own backlog by averaging over idle siblings.
        hot_binder = self.paper("dynamo_ep_aware")
        hot_binder.track_load(warm, self.ds[0], 128)
        self.assertNotEqual(hot_binder._select_pair(self.req, self.shared)[0], warm)

    def test_min_ttft_uses_ep_predictor_and_physical_decode_load(self):
        self.add_second_prefill_group()
        state = self.shared
        self.seed(self.ps[3], self.req.prefix_hashes)
        state.prefill_group_work["prefill0"] = 20_000, 0, 0
        now = 30 * MS
        state.prefill_ranks[self.other_ps[0]].running_tokens = 16
        d0, d1 = self.ds
        state.decode_ranks[d0].contexts = (64,)
        state.decode_ranks[d1].effective_bytes = state.decode_ranks[d1].capacity_bytes
        with (patch.object(self.predictor, "predict_prefill", wraps=self.predictor.predict_prefill) as estimate,
              patch.object(state, "effective_res_bw", side_effect=AssertionError("network contention used"))):
            decision, = self.paper("min_ttft").bind_window(now, [self.req], state, self.predictor).admitted
        self.assertEqual((decision.prefill, decision.decode), (self.other_ps[1], d1))
        self.assertEqual({call.args[1] for call in estimate.call_args_list}, set(state.prefill_ranks))
        self.assertTrue(all(call.args[3] == now for call in estimate.call_args_list))
        self.assertIn(63, [call.kwargs["p_hit_tokens"] for call in estimate.call_args_list])

    def test_sglang_cache_aware_uses_both_strict_balance_thresholds(self):
        p0, warm = self.ps[:2]
        state = self.shared
        self.seed(warm, self.req.prefix_hashes)
        for low, high, expected in ((0, 32, warm), (0, 33, p0), (70, 105, warm), (70, 106, p0)):
            with self.subTest(low=low, high=high):
                for rank in state.prefill_ranks.values():
                    rank.requests = high
                state.prefill_ranks[p0].requests = low
                self.assertEqual(self.paper("sglang_cache_aware")._select_pair(self.req, state)[0], expected)
        # Exactly 50% is below the strict admission threshold for cache preference.
        state.prefill_ranks[p0].requests = 100
        req = replace(self.req, prompt_tokens=128)
        self.assertEqual(self.paper("sglang_cache_aware")._select_pair(req, state)[0], p0)

    def test_sglang_decode_prioritizes_request_count_then_kv_bytes(self):
        d0, d1 = self.ds
        ranks = self.shared.decode_ranks
        ranks[d0].contexts = (64,)
        ranks[d1].physical_bytes = 128
        self.assertEqual(self.paper("sglang_cache_aware")._select_pair(self.req, self.shared)[1], d1)
        ranks[d1].contexts = (64,)
        self.assertEqual(self.paper("sglang_cache_aware")._select_pair(self.req, self.shared)[1], d0)

    def test_prefix_only_prefers_matches_then_group_rank_and_decode_memory(self):
        self.add_second_prefill_group()
        state = self.shared
        p0, warm = self.ps[:2]
        d0, d1 = self.ds
        self.seed(warm, self.req.prefix_hashes)
        self.seed(d1, self.req.prefix_hashes)
        state.prefill_ranks[warm].tokens = 64
        state.decode_ranks[d1].physical_bytes = 128
        self.assertEqual(self.paper("prefix_only")._select_pair(self.req, state), (warm, d1))

        p1, p2 = self.other_ps[:2]
        for p in (p0, p1, p2):
            self.seed(p, self.req.prefix_hashes)
        self.seed(d0, self.req.prefix_hashes)
        state.prefill_ranks[p1].running_tokens = 16
        binder = self.paper("prefix_only")
        self.assertEqual(binder._select_pair(self.req, state), (p2, d0))
        state.prefill_ranks[p1].running_tokens = 0
        state.decode_ranks[d1].physical_bytes = 0
        self.assertEqual(binder._select_pair(self.req, state), (p2, d1))
        self.assertEqual(binder._select_pair(self.req, state), (p1, d0))


class MicroCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_prefix_cache.PipelineTests.setUpClass()

    def test_min_ttft_admission_does_not_read_future_output_even_with_oracle_estimator(self):
        fixture = test_prefix_cache.PipelineTests()
        fixture.stack()
        profile = load_compute_profile(json.loads((SCENARIO.parent / fixture.bundle.scenario.compute_profile).read_text()))
        model = fixture.bundle.model(fixture.prefill.instance.model)
        instances = tuple(runtime.instance for runtime in (fixture.prefill, fixture.decode))
        predictor = AnalyticalPredictor(profile, fixture.layout, instances, model, fixture.bundle.scenario.ep_batching)
        slo = SloSpec()
        pipe = JointScheduledPipeline(
            clock=fixture.clock, layout=fixture.layout, model=model, geometry=fixture.geometry,
            prefill=fixture.prefill, decode=fixture.decode, slos={"r": slo},
            scheduling=JointSchedulingConfig(length_estimator="oracle"), predictor=predictor,
            fixed_binding_label="min_ttft", decode_reserve_mode="dynamic_paged",
        )
        spec = RequestSpec("r", 0, 64, 2, "prefill0", "decode0", prefix_hashes=(1, 2, 3, 4))
        record = pipe.submit(spec)
        with (patch.object(type(record), "max_output_tokens", create=True, new_callable=PropertyMock,
                           side_effect=AssertionError("output oracle read")),
              patch.object(type(spec), "max_output_tokens", create=True, new_callable=PropertyMock,
                           side_effect=AssertionError("output oracle read")),
              patch.object(pipe, "_bind_placement")):
            pipe._arrive(record, spec)
            pipe._solve(0)
            pipe._sync(0)
        self.assertEqual(pipe.decisions["r"].request.reserve_tokens, 64)
        self.assertEqual(pipe._oracle_remaining, {})

    def test_pffls_registers_actual_missing_bytes_and_handles_changed_hits(self):
        for expected, actual in ((16, 16), (64, 64), (16, 64), (64, 16), (16, 32)):
            with self.subTest(expected=expected, actual=actual):
                fixture = test_prefix_cache.PipelineTests()
                fixture.stack()
                fixture.seed(fixture.decode, (1, 2, 3, 4)[:actual // 16])
                request = RequestSpec("r", 0, 64, 2, "prefill0", "decode0",
                                      prefill_rank=0, decode_rank=0, prefix_hashes=(1, 2, 3, 4))
                slo = SloSpec()
                pipe = JointScheduledPipeline(
                    clock=fixture.clock, layout=fixture.layout, model=fixture.bundle.model(fixture.prefill.instance.model),
                    geometry=fixture.geometry, prefill=fixture.prefill, decode=fixture.decode,
                    scheduling=JointSchedulingConfig(), predictor=None, slos={"r": slo}, gate_mode="p_ffls",
                )
                record = pipe.submit(request)
                p, d = pipe.shared.prefill["prefill0"][0], pipe.shared.decode[0]
                decision = BindDecision(PendingRequest("r", 0, 64, 64, 1000 * MS, 1000 * MS, slo),
                                        p, d, 10 * MS, 10 * MS, 10 * MS, MS, 0, True, d_hit_tokens=expected)
                pipe._register(record, decision)
                if expected == 64:
                    self.assertNotIn("r", pipe.micro.requests)
                else:
                    self.assertEqual(pipe.micro.requests["r"].remaining, (64 - expected) * fixture.token_bytes)
                pipe._reserve_kv(request)
                self.assertEqual(record.d_hit_tokens, actual)
                if actual == 64:
                    self.assertNotIn("r", pipe.micro.requests)
                else:
                    self.assertEqual(pipe.micro.requests["r"].remaining, (64 - actual) * fixture.token_bytes)
                self.assertFalse(pipe.micro.pending)


class TraceSliceTests(unittest.TestCase):
    def test_token_caps_apply_before_the_slice_and_keep_inclusive_limits(self):
        rows = [(32, 6, 0), (33, 6, 1), (32, 7, 2), (16, 6, 3), (32, 6, 4), (2, 2, 5)]
        raw = b"".join((json.dumps(dict(input_length=p, output_length=o, timestamp=t)) + "\n").encode()
                       for p, o, t in rows)
        with patch.object(Path, "open", return_value=BytesIO(raw)):
            ordinary, long, selected, _, excluded = _read_trace(
                Path("trace.jsonl"), 128, 32, preserve_prefix_hashes=False, selection=range(1, 3),
                max_prompt_tokens=32, max_output_tokens=6,
            )
        self.assertEqual(selected, [(16, 6, (), 3), (32, 6, (), 4)])
        self.assertEqual((ordinary, long), ([(16, 6, ())], [(32, 6, ())]))
        self.assertEqual(excluded, {"zero_length": 0, "over_context": 0,
                                    "over_prompt_limit": 1, "over_output_limit": 1})
        with patch.object(Path, "open", return_value=BytesIO(raw)):
            _, _, unfiltered, _, _ = _read_trace(
                Path("trace.jsonl"), 128, 32, preserve_prefix_hashes=False, selection=range(1, 3),
            )
        self.assertEqual(unfiltered, [(33, 6, (), 1), (32, 7, (), 2)])

    def test_filtered_offset_timestamps_and_chain_theory(self):
        rows = [
            (16, 1, 0, [8]), (0, 1, 1, []), (130, 1, 2, [7]),
            (32, 1, 3, [1, 2]), (32, 1, 4, [9, 2]), (33, 1, 10, [1, 2]), (16, 1, 11, [7]),
        ]
        raw = b"".join((json.dumps(dict(input_length=p, output_length=o, timestamp=t, hash_ids=h)) + "\n").encode()
                       for p, o, t, h in rows)
        with patch.object(Path, "open", return_value=BytesIO(raw)):
            _, _, samples, _, excluded = _read_trace(
                Path("trace.jsonl"), 128, 32, preserve_prefix_hashes=True, selection=range(1, 4),
            )
        self.assertEqual(excluded, {"zero_length": 1, "over_context": 1})
        self.assertEqual(samples, [(32, 1, (1, 2), 3), (32, 1, (9, 2), 4), (33, 1, (1, 2), 10)])
        requests = sequential_requests(samples, 1000)
        self.assertEqual([r.arrival for r in requests], [0, 142, 999])
        self.assertEqual(sequential_requests([(*s[:3], s[3] * 1000) for s in samples], 1000), requests)
        self.assertEqual(theoretical_prefix_hit_rate(requests, 16), 32 / 97)
        self.assertEqual([r.arrival for r in sequential_requests([(*s[:3], 7) for s in samples], 1000)],
                         [0, 333, 666])
