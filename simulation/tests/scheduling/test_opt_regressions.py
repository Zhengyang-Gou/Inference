"""Regression tests for Opt 1-4 scheduling optimizations (zero-oracle, real-time, calibrated)."""

from types import SimpleNamespace
import unittest

from inference_sim.config import EpBatchingConfig
from inference_sim.contracts import EventClass
from inference_sim.scheduling.config import SloSpec
from inference_sim.scheduling.predictor import AnalyticalPredictor
from inference_sim.scheduling.state import DecodeRankState, Placement, PrefillRankState, _PrefixProjection

from tests.scheduling import test_audit_regressions, test_scheduling

MS = 1_000_000


class OptRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(test_scheduling.PrefillChunkTests, "profile"):
            test_scheduling.PrefillChunkTests.setUpClass()
        cls.fixture = test_scheduling.PrefillChunkTests

    def _predictor(self):
        config = EpBatchingConfig(
            prefill_tokens_per_rank=4096, prefill_chunk_tokens=2048,
            prefill_requests_per_rank=16, decode_requests_per_rank=32,
        )
        return (
            AnalyticalPredictor(self.fixture.profile, self.fixture.layout,
                                self.fixture.instances, self.fixture.model, config),
            self.fixture.instance.id,
        )

    def test_cached_chain_keys_match_prefix_cache_with_evictions(self):
        helper = test_audit_regressions.SchedulingAuditTests()
        state, _, ps, _ = helper.shared_stack(ranks=2)
        hashes = (11, 22, 33, 44)
        helper.seed(state, ps[0], hashes)
        helper.seed(state, ps[1], hashes[:2])
        state.reconcile({}, {}, 0)
        block_tokens = state.runtimes[ps[0].instance].prefix_cache.block_tokens
        self.assertEqual(state.prefill_cache_hit_tokens(ps[0], hashes, 4 * block_tokens), 4 * block_tokens)
        self.assertEqual(state.prefill_cache_hit_tokens(ps[1], hashes, 4 * block_tokens), 2 * block_tokens)
        cache = state.runtimes[ps[0].instance].prefix_cache
        keys = cache.chain_keys(hashes, max_tokens=4 * block_tokens)
        state._prefix_projection[ps[0].instance, ps[0].domains[0]] = _PrefixProjection(
            free_bytes=0, evicted={keys[1]},
        )
        self.assertEqual(state.prefill_cache_hit_tokens(ps[0], hashes, 4 * block_tokens), block_tokens)

    def test_predict_decode_step_for_rank_matches_decode_options(self):
        predictor, _ = self._predictor()
        decode_inst = next(i.id for i in self.fixture.instances if i.role == "decode")
        ranks = [Placement(decode_inst, r, (), ()) for r in range(4)]
        decode_states = {
            ranks[0]: DecodeRankState(0, 10**9, 0, (1024, 2048)),
            ranks[1]: DecodeRankState(0, 10**9, 0, (512,)),
            ranks[2]: DecodeRankState(0, 10**9, 0, ()),
            ranks[3]: DecodeRankState(0, 10**9, 0, (4096, 4096, 4096)),
        }
        snap = predictor.decode_base_snapshot(decode_states)
        opts = predictor.decode_options(decode_states, 2048, base_snapshot=snap)
        for rank in ranks:
            single = predictor.predict_decode_step_for_rank(decode_states, rank, 2048, base_snapshot=snap)
            self.assertEqual(single, opts[rank])
            self.assertEqual(single, predictor.predict_decode_step_ns(decode_states, rank, 2048))

    def test_non_capacity_release_does_not_preempt_scheduled_window(self):
        helper = test_audit_regressions.ClockAuditTests()
        helper.setUp()
        relaxed = SloSpec(ttft_mode="fixed", ttft_ns=2_000 * MS)
        pipe = helper.window_stack({"a": relaxed})
        pipe._capacity_blocked = False
        req = helper.submit(pipe, "a", 0, 1)
        helper.clock.run_until_ns(0)
        self.assertEqual(pipe._window_at, 500 * MS)
        pipe._deferred.add(req.id)
        helper.clock.schedule_at(100 * MS, event_class=EventClass.SETTLE, callback=pipe._on_binding_capacity_released)
        helper.clock.run_until_ns(100 * MS)
        self.assertEqual(pipe._window_at, 500 * MS)
        pipe._capacity_blocked = True
        helper.clock.schedule_at(200 * MS, event_class=EventClass.SETTLE, callback=pipe._on_binding_capacity_released)
        helper.clock.run_until_ns(200 * MS)
        self.assertEqual(helper.binding_at(req), 200 * MS)

    def test_high_context_peer_increases_predicted_ttft_and_running_wave(self):
        pred, inst = self._predictor()
        p0 = Placement(inst, 0, (), ())
        p1 = Placement(inst, 1, (), ())
        req = SimpleNamespace(prompt_tokens=2048, arrival_ns=0)
        low_ctx_peer = PrefillRankState(0, 0, tokens=4096, requests=1, queued_items=((4096, 0, None),), running_exact=True)
        high_ctx_peer = PrefillRankState(0, 0, tokens=4096, requests=1, queued_items=((4096, 24576, None),), running_exact=True)
        idle_p0 = PrefillRankState(0, 0, running_exact=True)
        s_low = SimpleNamespace(prefill_ranks={p0: idle_p0, p1: low_ctx_peer}, prefill={inst: (p0, p1)},
                                prefill_group_work={inst: (4096, 0.0, 0)})
        s_high = SimpleNamespace(prefill_ranks={p0: idle_p0, p1: high_ctx_peer}, prefill={inst: (p0, p1)},
                                 prefill_group_work={inst: (4096, 0.0, 0)})
        _, done_low, _, _ = pred.predict_prefill(s_low, p0, req, 0)
        _, done_high, _, _ = pred.predict_prefill(s_high, p0, req, 0)
        self.assertGreater(done_high, done_low)
        wave_low = pred.prefill_running_wave_ns(inst, {p0: [(2048, 2048)], p1: [(2048, 2048)]})
        wave_high = pred.prefill_running_wave_ns(inst, {p0: [(2048, 2048)], p1: [(2048, 28672)]})
        self.assertGreater(wave_high, wave_low)

    def test_inflight_prefill_guard_detects_peer_ttft_breach(self):
        pred, inst = self._predictor()
        p0 = Placement(inst, 0, (), ())
        p1 = Placement(inst, 1, (), ())
        tight_peer = PrefillRankState(0, 0, tokens=2048, requests=1, ttft_weight=1e-9,
                                      queued_items=((2048, 0, 50 * MS),), running_exact=True)
        relaxed_peer = PrefillRankState(0, 0, tokens=2048, requests=1, ttft_weight=1e-9,
                                        queued_items=((2048, 0, 5_000 * MS),), running_exact=True)
        idle_p0 = PrefillRankState(0, 0, running_exact=True)
        monster = SimpleNamespace(prompt_tokens=24576, arrival_ns=0)
        s_tight = SimpleNamespace(prefill_ranks={p0: idle_p0, p1: tight_peer}, prefill={inst: (p0, p1)},
                                  prefill_group_work={inst: (2048, 1e-9, 0)})
        s_relaxed = SimpleNamespace(prefill_ranks={p0: idle_p0, p1: relaxed_peer}, prefill={inst: (p0, p1)},
                                    prefill_group_work={inst: (2048, 1e-9, 0)})
        _, _, _, _, breaches_tight = pred.predict_prefill_with_impact(s_tight, p0, monster, 0)
        _, _, _, _, breaches_relaxed = pred.predict_prefill_with_impact(s_relaxed, p0, monster, 0)
        self.assertTrue(breaches_tight)
        self.assertFalse(breaches_relaxed)



    def test_v6_prefix_aware_wave_class_consolidation_and_capped_demoted_lanes(self):
        from inference_sim.scheduling.config import SloSpec
        from inference_sim.scheduling.macro_binder import PendingRequest, WindowJointBinder
        p_insts = {f"prefill{i}": (Placement(f"prefill{i}", 0, (), ()), Placement(f"prefill{i}", 1, (), ()))
                   for i in range(6)}
        ranks = {p: PrefillRankState(0, 10**9) for ps in p_insts.values() for p in ps}
        group_work = {iid: (0, 0.0, 0) for iid in p_insts}
        roles = {iid: (0, 0, 0) for iid in p_insts}
        for i in range(4):
            roles[f"prefill{i}"] = (2, 0, 0)
        roles["prefill5"] = (0, 0, 1)
        ranks[p_insts["prefill5"][0]].tokens = 4096
        st = SimpleNamespace(prefill=p_insts, prefill_ranks=ranks, prefill_group_work=group_work,
                             prefill_group_roles=roles)
        # Packs onto prefill5 first, with prefill4 as Tier 2 fallback when dem_lane_count < 2
        self.assertEqual(WindowJointBinder._demoted_prefill_tiers(st, starving=False), [["prefill5"], ["prefill4"]])
        # Long SLO_ACTIVE on prefill5 (0, 1, 0) allows demoted packing when dem_lane_count < 2
        roles["prefill5"] = (0, 1, 0)
        self.assertEqual(WindowJointBinder._demoted_prefill_tiers(st, starving=False), [["prefill5"], ["prefill4"]])
        # V6 strict cap: once 2 demoted lanes exist (prefill5, prefill4), a long_active lane on prefill0
        # must NEVER admit non-starving demoted requests!
        roles["prefill5"] = (0, 0, 2)
        roles["prefill4"] = (0, 0, 2)
        roles["prefill0"] = (0, 1, 0)
        ranks[p_insts["prefill5"][1]].tokens = 4096
        ranks[p_insts["prefill4"][0]].tokens = 4096
        ranks[p_insts["prefill4"][1]].tokens = 4096
        self.assertEqual(WindowJointBinder._demoted_prefill_tiers(st, starving=False), [])
        # Prefix-aware heavy classification: 10k prompt with 9k hit on prefill0 (only 1k miss = 250ms)
        # is NOT a heavy monster and preserves cache locality on prefill0!
        slo = SloSpec(ttft_mode="prompt_aware", ttft_min_ns=1500_000_000, ttft_scale=1.5,
                      handoff_ns=180_000_000, itl_ns=95_000_000)
        fake_pred = SimpleNamespace(prefill_remaining_ns=lambda iid, rem, pre: rem * 250_000)
        warm_10k = PendingRequest("w1", 0, 10000, 10512, 3750_000_000, 1250_000_000, slo)
        cold_10k = PendingRequest("c1", 0, 10000, 10512, 3750_000_000, 1250_000_000, slo)
        p_hits_warm = {p: (9000 if p.instance == "prefill0" else 0) for ps in p_insts.values() for p in ps}
        p_hits_cold = {p: 0 for ps in p_insts.values() for p in ps}
        roles["prefill0"] = (0, 0, 0)
        roles["prefill4"] = (0, 0, 0)
        roles["prefill5"] = (0, 1, 0)
        warm_tiers, is_heavy_warm = WindowJointBinder._active_prefill_tiers(st, warm_10k, fake_pred, p_hits_warm)
        cold_tiers, is_heavy_cold = WindowJointBinder._active_prefill_tiers(st, cold_10k, fake_pred, p_hits_cold)
        self.assertFalse(is_heavy_warm)
        self.assertIn("prefill0", warm_tiers[0])
        self.assertTrue(is_heavy_cold)
        self.assertEqual(cold_tiers[0], ["prefill5"])
        self.assertEqual(cold_tiers[1], ["prefill4", "prefill0"])


    def test_v7_demoted_cost_not_inverted_and_depth_cap_stops_snowball(self):
        from inference_sim.scheduling.config import JointSchedulingConfig, SloSpec
        from inference_sim.scheduling.macro_binder import PendingRequest, WindowJointBinder
        # 1. Depth cap prevents a jammed heavy lane (requests >= 2*ranks) from trapping starving requests
        p_insts = {f"prefill{i}": (Placement(f"prefill{i}", 0, (), ()), Placement(f"prefill{i}", 1, (), ()))
                   for i in range(6)}
        ranks = {p: PrefillRankState(0, 10**9) for ps in p_insts.values() for p in ps}
        group_work = {iid: (0, 0.0, 0) for iid in p_insts}
        roles = {f"prefill{i}": (2, 0, 0) for i in range(5)}
        roles["prefill5"] = (0, 0, 6)
        # Jam prefill5 past depth_cap (2*2=4): 3 requests per rank = 6 total
        for p in p_insts["prefill5"]:
            ranks[p].tokens = 12288
            ranks[p].requests = 3
        st = SimpleNamespace(prefill=p_insts, prefill_ranks=ranks, prefill_group_work=group_work,
                             prefill_group_roles=roles)
        tiers_starve = WindowJointBinder._demoted_prefill_tiers(st, starving=True)
        self.assertEqual(len(tiers_starve), 1)
        self.assertIn("prefill5", tiers_starve[0])
        self.assertIn("prefill0", tiers_starve[0])

        # 2. Demoted _price must prefer a light instance (done=1.5s, ext=0.4) over a jammed one (done=15s, ext=0.0)
        p_jam = Placement("prefill5", 0, (), ())
        p_light = Placement("prefill1", 0, (), ())
        d0 = Placement("decode0", 0, (), ())
        slo = SloSpec(ttft_mode="prompt_aware", ttft_min_ns=1500_000_000, ttft_scale=1.5,
                      handoff_ns=180_000_000, itl_ns=95_000_000)
        req = PendingRequest("d1", 0, 4096, 4608, 2000_000_000, 1000_000_000, slo)
        fake_state = SimpleNamespace(
            config=JointSchedulingConfig(),
            routes={(p_jam, d0): ((("n0", "tx"), ("n1", "rx"), 10.0),),
                    (p_light, d0): ((("n2", "tx"), ("n1", "rx"), 10.0),)},
            prefill_ranks={p_jam: PrefillRankState(400_000_000, 1_000_000_000),
                           p_light: PrefillRankState(50_000_000, 1_000_000_000)},
            decode_ranks={d0: SimpleNamespace(effective_bytes=0, capacity_bytes=10**12, contexts=())},
            shard_token_bytes=1024,
            token_bytes=1024,
            min_active_itl_guard_ns=95_000_000,
            prefill_hit_tokens=lambda *a, **kw: 0,
            decode_hit_tokens=lambda *a, **kw: 0,
            prompt_increment=lambda pl, h, pt, hit: (pt - hit) * 1024,
        )
        fake_pred = SimpleNamespace(
            predict_decode_step_ns=lambda *a, **kw: 30_000_000,
            predict_handoff_ns=lambda *a, **kw: (0, 50_000_000, 0.0),
        )
        now = 10_000_000_000
        dec_jam = WindowJointBinder._price(
            req, p_jam, d0, now, fake_state, fake_pred,
            prefill=(now + 12_000_000_000, now + 15_000_000_000, 25_000_000_000, 0.0), demoted=True,
        )
        dec_light = WindowJointBinder._price(
            req, p_light, d0, now, fake_state, fake_pred,
            prefill=(now, now + 1_500_000_000, 11_500_000_000, 0.4), demoted=True,
        )
        self.assertIsNotNone(dec_jam)
        self.assertIsNotNone(dec_light)
        self.assertLess(dec_light.cost, dec_jam.cost)


if __name__ == "__main__":
    unittest.main()
