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
from inference_sim.contracts import SimulationError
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

    def test_attention_profile_boundary_extrapolation_and_decode_range(self):
        profile = self.predictor.profile
        query = lambda chunk, prefix: profile.attention_batch_ns("prefill", ((chunk, chunk + prefix),))
        grid = profile.chunked_prefill_2d
        self.assertEqual(query(512, 49152), grid.interpolate(512, 49152))
        self.assertEqual(query(8192, 8192), grid.interpolate(8192, 8192))
        for points in (
            [query(512, prefix) for prefix in (49152, 49153, 65536)],
            [query(1, prefix) for prefix in (49152, 49153, 65536)],
            [query(chunk, 8192) for chunk in (8192, 8193, 16384)],
            [query(chunk, 65536) for chunk in (8192, 8193, 16384)],
        ):
            self.assertLess(points[0], points[1])
            self.assertLess(points[1], points[2])
            self.assertLess(points[1] - points[0], points[0] / 100)

        for mode in ("mean", "max"):
            measured = replace(profile, decode_batch_context=mode)
            predictor = AnalyticalPredictor(measured, self.layout, self.instances,
                                             self.predictor.model, self.predictor.ep_batching)
            for contexts in ((128, 131073), (131073, 131073)):
                with self.subTest(mode=mode, contexts=contexts):
                    with self.assertRaisesRegex(SimulationError, "outside the measured range"):
                        measured.attention_batch_ns("decode", tuple((1, ctx) for ctx in contexts))
                    with self.assertRaisesRegex(SimulationError, "outside the measured range"):
                        predictor.decode_rank_cost(contexts)
            states = {self.ds[0]: SimpleNamespace(contexts=(128,))}
            with self.assertRaisesRegex(SimulationError, "outside the measured range"):
                predictor.decode_options(states, 131073, base_snapshot=predictor.decode_base_snapshot(states))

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
        # The full hit adds no network bytes but protects the resident blocks.
        previous_bytes = state.decode_ranks[warm].physical_bytes
        _update(state, selected, 1, forecast=True)
        self.assertEqual(state.decode_ranks[warm].contexts, (64,))
        self.assertEqual(state.decode_ranks[warm].physical_bytes,
                         previous_bytes + 64 * state.shard_token_bytes)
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

    def paper(self, mode, *, prefill_page_tokens=16, decode_page_tokens=16, seed=29, predictor=None, **config):
        state = SimpleNamespace(config=replace(self.shared.config, **config))
        return PaperBaselineBinder(mode, state, prefill_page_tokens=prefill_page_tokens,
                                   decode_page_tokens=decode_page_tokens, seed=seed, predictor=predictor)

    def add_second_prefill_group(self):
        self.shared.prefill["prefill1"] = self.other_ps
        self.shared.reconcile({}, {}, 0)

    def test_llm_d_affinity_and_token_load_score(self):
        warm, cold = self.ps[:2]
        req = replace(self.req, prompt_tokens=80, prefix_hashes=(1, 2, 3, 4, 5))
        self.seed(warm, req.prefix_hashes[:4])
        # Auto-calibration derives peak throughput from the active compute profile.
        calibrated = self.paper("llm_d_default", predictor=self.predictor)
        expected_peak = max(
            tokens * 1e9 / self.predictor.prefill_base_ns(tokens)
            for tokens in (256, 512, 1024, 2048, 4096, 8192, 16384)
        )
        self.assertAlmostEqual(calibrated.llm_d_peak_prefill_tps, expected_peak)
        self.assertLess(calibrated.llm_d_peak_prefill_tps, 10_000)

        # Explicit throughput override controls the 18-second sticky break threshold.
        binder = self.paper("llm_d_default", llm_d_peak_prefill_tokens_per_second=4000.0)
        hits = {warm: 64, cold: 0}
        backlog_limit = 4000 * 18
        binder.track_load(warm, self.ds[0], replace(req, prompt_tokens=backlog_limit))
        # 4/5 blocks qualifies, and exactly 18 seconds retains affinity.
        self.assertEqual(binder._llm_d_prefill_pool(req.prompt_tokens, hits), (warm,))
        self.assertEqual(binder._pick_prefill(req, self.shared, hits, 0, None), warm)
        binder.track_load(warm, self.ds[0], replace(req, prompt_tokens=1))
        self.assertEqual(binder._llm_d_prefill_pool(req.prompt_tokens, hits), tuple(hits))
        self.assertEqual(binder._pick_prefill(req, self.shared, hits, 0, None), cold)
        self.assertEqual(binder._llm_d_prefill_pool(req.prompt_tokens, {warm: 48, cold: 0}), tuple(hits))
        self.assertEqual(binder._llm_d_prefill_pool(req.prompt_tokens + 1, hits), tuple(hits))
        self.assertEqual(binder._llm_d_token_score(0), 1)
        self.assertEqual(binder._llm_d_token_score(2_097_152), 0.5)
        self.assertEqual(binder._llm_d_token_score(4_194_304), 0)
        self.assertEqual(binder._llm_d_token_score(8_388_608), 0)
        binder.clear_load()
        binder.track_load(warm, self.ds[0], replace(req, prompt_tokens=48))
        # With no affinity, new-request misses can reverse the existing-load order.
        self.assertEqual(binder._pick_prefill(req, self.shared, {warm: 32, cold: 0}, 0, None), cold)
        binder.clear_load()
        binder.track_load(warm, self.ds[0], replace(req, prompt_tokens=16))
        self.assertEqual(binder._pick_prefill(req, self.shared, {warm: 32, cold: 0}, 0, None), warm)
        # A 100% cached prompt adds 0 in-flight tokens on same-tick tracking, matching scoring.
        full_req = replace(self.req, prompt_tokens=64, prefix_hashes=(1, 2, 3, 4))
        binder.clear_load()
        chosen_p, _ = binder._select_pair(full_req, self.shared)
        self.assertEqual(chosen_p, warm)
        self.assertEqual(binder._prefill_load[warm], 0)
        # Hits above the 131,072-token index window are capped consistently in tracking.
        binder.clear_load()
        huge = replace(self.req, prompt_tokens=140_000, prefix_hashes=())
        binder.track_load(warm, self.ds[0], huge, p_hit_tokens=140_000)
        self.assertEqual(binder._prefill_load[warm], 140_000 - 131_072)

    def test_llm_d_decode_counts_same_tick_admissions_instead_of_free_kv(self):
        d0, d1 = self.ds
        state = self.shared
        state.decode_ranks[d0].contexts = (16,)
        rank = state.decode_ranks[d1]
        rank.physical_bytes = rank.capacity_bytes // 2
        first, second = self.paper("llm_d_default").bind_window(
            0, [self.req, replace(self.req, id="second")], state, self.predictor,
        ).admitted
        self.assertEqual((first.decode, second.decode), (d1, d1))
        self.assertEqual(rank.active_requests, 2)

    def test_llm_d_ties_sort_endpoints_and_rotate_per_candidate_pool(self):
        p0, p1, p2 = self.ps[:3]
        binder = self.paper("llm_d_default")
        # Even a unique winner advances the counter of the full pool.
        self.assertEqual(binder._llm_d_pick((p2, p1, p0), lambda p: p == p2), p2)
        self.assertEqual(binder._llm_d_pick((p2, p0), lambda p: 0), p0)
        self.assertEqual(binder._llm_d_pick((p2, p1, p0), lambda p: p != p2), p1)
        self.assertEqual(binder._llm_d_pick((p0, p2), lambda p: 0), p2)

    def test_dynamo_normalizes_decay_by_request_blocks_and_uses_prefill_width(self):
        binder = self.paper("dynamo_ep_aware", dynamo_overlap_decay=1.0, decode_page_tokens=32)
        self.assertAlmostEqual(binder._dynamo_cost(64, 48, 32, 0), (32 + 64 - (2 / 3) * 48) / 16)
        # A partial fourth block still belongs in the normalization denominator.
        self.assertAlmostEqual(binder._dynamo_cost(63, 48, 32, 0), (32 + 63 - (2 / 3) * 48) / 16)
        other = self.paper("dynamo_ep_aware", prefill_page_tokens=32, decode_page_tokens=16)
        self.assertEqual(other._dynamo_cost(64, 16, 0, 0), 1.5)
        default = self.paper("dynamo_ep_aware")
        self.assertEqual(default._dynamo_cost(64, 63, 2**53 + 5, 0), (2**53 + 6) / 16)
        high_credit = self.paper("dynamo_ep_aware", dynamo_overlap_credit=4.0)
        self.assertEqual(high_credit._dynamo_cost(64, 48, 32, 0), 0)

    def test_dynamo_decode_tracks_complete_blocks_and_candidate_tail(self):
        p, d = self.ps[0], self.ds[0]
        for prompt, projected, complete in ((15, 1, 0), (16, 1, 1), (17, 2, 1), (31, 2, 1)):
            with self.subTest(prompt=prompt):
                binder = self.paper("dynamo_ep_aware")
                req = replace(self.req, prompt_tokens=prompt, prefix_hashes=())
                self.assertEqual(binder._dynamo_decode_cost(req, d), projected)
                binder.track_load(p, d, req)
                self.assertEqual(binder._decode_active_blocks[d], complete)
                self.assertEqual(binder._dynamo_decode_cost(req, d), complete + projected)

    def test_dynamo_decode_assumes_no_kv_reuse_for_disaggregated_requests(self):
        p, (d0, d1) = self.ps[0], self.ds
        binder = self.paper("dynamo_ep_aware")
        self.seed(d1, self.req.prefix_hashes)
        self.assertEqual(self.shared.decode_hit_tokens(d1, self.req.prefix_hashes, 64), 64)
        # Idle cache does not reduce Decode cost.
        self.assertEqual([binder._dynamo_decode_cost(self.req, d) for d in self.ds], [4, 4])
        # Upstream disaggregated Decode sets assume_kv_reuse=false: active requests
        # with identical prefixes accumulate independently without deduplication.
        binder.track_load(p, d1, self.req)
        binder.track_load(p, d1, replace(self.req, id="second"))
        self.assertEqual(binder._decode_active_blocks[d1], 8)
        self.assertEqual(binder._dynamo_decode_cost(self.req, d1), 12)
        self.assertEqual(binder._dynamo_decode_cost(self.req, d0), 4)
        self.assertEqual(binder._pick_decode(self.req, self.shared, [d0, d1]), d0)

    def test_dynamo_prefill_uses_per_rank_load_full_hit_and_random_ties(self):
        self.add_second_prefill_group()
        warm, cold = self.ps[3], self.other_ps[3]
        self.seed(warm, self.req.prefix_hashes)
        binder = self.paper("dynamo_ep_aware")
        # Upstream Dynamo scores each rank purely by its own active prefill tokens
        # (no custom EP group mean), and credits 100% cache hits before last-token recompute.
        for p in (*self.ps, *self.other_ps):
            if p != warm and p != cold:
                binder.track_load(p, self.ds[0], replace(self.req, prompt_tokens=128 if p in self.ps else 16))
        chosen_p, _ = binder._select_pair(self.req, self.shared)
        self.assertEqual(chosen_p, warm)
        self.assertEqual(binder._prefill_load[warm], 0)
        # Exact tie: warm has 64 active tokens + 64 full hit -> cost 64/16 = 4.0;
        # cold has 0 active tokens + 0 hit -> cost 64/16 = 4.0.
        tie_binder = self.paper("dynamo_ep_aware")
        tie_binder.track_load(warm, self.ds[0], replace(self.req, prompt_tokens=64))
        with patch.object(tie_binder._rng, "choice", return_value=warm) as choose:
            hits = {warm: 63, cold: 0}
            self.assertEqual(tie_binder._pick_prefill(self.req, self.shared, hits, 0, None), warm)
            choose.assert_called_once_with([warm, cold])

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

    def test_sglang_prefill_threshold_pressure_and_worker_id(self):
        p0, p1, p2 = self.ps[:3]
        state = self.shared
        req = replace(self.req, prompt_tokens=2048)
        binder = self.paper("sglang_cache_aware")
        self.assertEqual(binder._sglang_prefill(req, state, {p0: 0, p1: 1024}), p1)
        with patch.object(binder._rng, "sample", return_value=[p0, p2]) as sample:
            self.assertEqual(binder._sglang_prefill(req, state, {p0: 0, p1: 1023, p2: 0}), p0)
            sample.assert_called_once_with([p0, p1, p2], 2)
        state.prefill_ranks[p1].running_tokens = 1
        self.assertEqual(binder._sglang_prefill(req, state, {p1: 1024, p0: 1024}), p0)
        self.assertEqual(binder._sglang_prefill(req, state, {p0: 1024, p1: 1040}), p1)
        state.prefill_ranks[p1].running_tokens = 0
        self.assertEqual(binder._sglang_prefill(req, state, {p1: 1024, p0: 1024}), p0)

        ratio = self.paper("sglang_cache_aware", sglang_cache_affinity_min_match_ratio=0.5)
        self.assertEqual(ratio._sglang_prefill(req, state, {p0: 0, p1: 1024}), p1)
        hashes = tuple(range(64))
        self.seed(p1, hashes)
        full_hit = replace(req, prompt_tokens=1024, prefix_hashes=hashes)
        self.assertEqual(state.prefill_hit_tokens(p1, hashes, full_hit.prompt_tokens), 1023)
        self.assertEqual(binder._sglang_prefill(full_hit, state, {p0: 0, p1: 1023}), p1)
        # Equal pending tokens break ties by waiting_reqs, then running_reqs, for both
        # cache owners and power-of-two fallback candidates.
        r0, r1 = state.prefill_ranks[p0], state.prefill_ranks[p1]
        r0.tokens, r0.running_tokens, r0.requests, r0.running_requests = 512, 0, 1, 0   # 1 waiting, 0 running
        r1.tokens, r1.running_tokens, r1.requests, r1.running_requests = 0, 512, 1, 1   # 0 waiting, 1 running
        self.assertEqual(binder._sglang_prefill(req, state, {p0: 1024, p1: 1024}), p1)
        with patch.object(binder._rng, "sample", return_value=[p0, p1]):
            self.assertEqual(binder._sglang_prefill(req, state, {p0: 0, p1: 0}), p1)
        r0.tokens, r0.running_tokens, r0.requests, r0.running_requests = 0, 512, 2, 2   # 0 waiting, 2 running
        self.assertEqual(binder._sglang_prefill(req, state, {p0: 1024, p1: 1024}), p1)

    def test_sglang_balanced_compares_projected_work_with_strict_gap_and_factor(self):
        owner, other = self.ps[:2]
        state = self.shared
        req = replace(self.req, prompt_tokens=1024)
        hits = {owner: 1024, other: 0}
        binder = self.paper("sglang_cache_aware")
        for backlog, other_wait, expected in (
            (2048, 0, owner),     # Exactly 1024 tokens of gap and exactly 2x.
            (2049, 0, other),
            (4096, 1024, owner),  # Gap exceeds 1024, but exactly 2x.
            (4097, 1024, other),
        ):
            with self.subTest(backlog=backlog, other_wait=other_wait):
                state.prefill_ranks[owner].tokens = backlog // 2
                state.prefill_ranks[owner].running_tokens = backlog - backlog // 2
                state.prefill_ranks[other].tokens = other_wait
                self.assertEqual(binder._sglang_prefill(req, state, hits), expected)

    def test_sglang_decode_power_of_two_orders_waiting_running_and_kv(self):
        d0, d1, d2 = self.all_ds[:3]
        state = self.shared
        state.decode = (d0, d1, d2)
        state.reconcile({}, {}, 0)
        binder = self.paper("sglang_cache_aware")
        ranks = state.decode_ranks
        p = self.ps[0]
        ranks[d0].contexts = (64,)
        ranks[d1].contexts = (64, 64)
        binder.track_load(p, d1, self.req, decode_running=True)
        binder.track_load(p, d1, self.req, decode_running=True)
        with patch.object(binder._rng, "sample", return_value=[d0, d1]) as sample:
            self.assertEqual(binder._pick_decode(self.req, state, [d0, d1, d2]), d1)
            sample.assert_called_once_with([d0, d1, d2], 2)
        # The unused d2 remains the global minimum. The sample alone decides.
        ranks[d0].contexts = ()
        with patch.object(binder._rng, "sample", return_value=[d1, d0]):
            self.assertEqual(binder._pick_decode(self.req, state, [d0, d1, d2]), d0)
        ranks[d1].contexts = ()
        binder.clear_load()
        ranks[d0].physical_bytes = 10
        ranks[d1].physical_bytes = 20
        ranks[d0].capacity_bytes = 20
        ranks[d1].capacity_bytes = 100
        self.assertEqual(binder._pick_decode(self.req, state, [d0, d1]), d1)
        ranks[d0].physical_bytes = ranks[d1].physical_bytes = 0
        with patch.object(binder._rng, "sample", return_value=[d1, d0]):
            self.assertEqual(binder._pick_decode(self.req, state, [d0, d1]), d1)
        self.assertEqual(binder._pick_decode(self.req, state, [d2]), d2)
        first = self.paper("sglang_cache_aware")
        second = self.paper("sglang_cache_aware")
        pool = [d0, d1, d2]
        picks = [first._pick_decode(self.req, state, pool) for _ in range(12)]
        self.assertGreater(len(set(picks)), 1)
        self.assertEqual(picks, [second._pick_decode(self.req, state, pool) for _ in range(12)])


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
