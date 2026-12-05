import heapq
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from inference_sim import __main__ as cli
from inference_sim.bridge import UnifiedClock
from inference_sim.cluster import build_layout
from inference_sim.config import EpBatchingConfig, load_scenario
from inference_sim.contracts import ErrorCode, SimulationError
from inference_sim.execution import BatchSpec, load_compute_profile
from inference_sim.execution.experts import expert_token_route
from inference_sim.kv import KvGeometry
from inference_sim.kv.transfer import KvTransfer
from inference_sim.requests.batching import EpBatchQueue, _expert_bound
from inference_sim.requests.state import RequestRecord
from inference_sim.resources import MemoryLedger
from inference_sim.scheduling import (
    AnalyticalPredictor, EdfKvScheduler, JointScheduledPipeline,
    JointSchedulingConfig, PfflsKvScheduler, SharedSchedulerState, SloSpec, SrptKvScheduler,
    WindowJointBinder,
)
from inference_sim.scheduling.macro_binder import PendingRequest
from inference_sim.scheduling.pipeline import _quantiles
from inference_sim.scheduling.state import Placement, PortTelemetry, PrefillRankState

sim = Path(__file__).resolve().parents[2]
scenario = Path(__file__).with_name("fixtures") / "scenario.json"
profile_path = sim / "profiles/compute/qwen3-235b-h800-bf16.json"
us = 1000
ms = 1000 * us
mib = 1024**2


class Clock:
    time = 0

    def __init__(self):
        self.events = []
        self.sequence = 0

    def schedule_at(self, at, *, event_class, callback, cancel_if=None):
        self.sequence += 1
        heapq.heappush(self.events, (at, self.sequence, callback, cancel_if))

    def now_ns(self):
        return self.time

    def advance(self, now):
        while self.events and self.events[0][0] <= now:
            at, _, callback, cancel_if = heapq.heappop(self.events)
            if cancel_if is None or not cancel_if():
                self.time = at
                callback()
        self.time = now


class PrefillChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_scenario(scenario, stage="M")
        cls.layout = build_layout(cls.bundle)
        cls.instances = tuple(cls.bundle.instance(i.value) for i in cls.layout.instances)
        cls.instance = next(i for i in cls.instances if i.role == "prefill")
        cls.model = cls.bundle.model(cls.instance.model)
        cls.moe = replace(cls.model.moe, routing_mode="legacy_cyclic")
        cls.profile = load_compute_profile(json.loads(profile_path.read_text()))

    def enqueue(self, queue, key, prompt, *, offset=0, rank=0, continuation=False):
        record = SimpleNamespace(id=key, terminal=False, prompt_tokens=prompt)
        member = BatchSpec(id=key, stage=0, tokens=prompt - offset, phase="prefill",
                           attention_rank=rank, context_tokens=prompt if offset else None)
        queue.enqueue(record, member, continuation=continuation)

    def test_same_rank_short_request_fits_first_wave(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        for continuation in (False, True):
            for budget in (None, _expert_bound(4096, self.moe, 8)):
                with self.subTest(continuation=continuation, expert_budget=budget):
                    queue = EpBatchQueue()
                    offset = 1024 if continuation else 0
                    self.enqueue(queue, "long", 24576, offset=offset, continuation=continuation)
                    self.enqueue(queue, "short", 512)
                    wave = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
                    self.assertEqual(
                        [(r.id, m.tokens, m.context_tokens, m.prefill_token_offset, m.final_prefill_chunk)
                         for r, m in wave],
                        [("long", 3584, offset + 3584, offset, False), ("short", 512, 512, 0, True)],
                    )
                    self.assertFalse(queue.has_pending)

    def test_long_request_uses_full_rank_budget_when_alone(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        for budget in (None, _expert_bound(4096, self.moe, 8)):
            with self.subTest(expert_budget=budget):
                queue = EpBatchQueue()
                self.enqueue(queue, "long", 24576)
                (_, member), = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
                self.assertEqual((member.tokens, member.context_tokens, member.final_prefill_chunk),
                                 (4096, 4096, False))

    def test_backfill_preserves_admission_order_on_a_full_rank(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        for budget in (None, _expert_bound(4096, self.moe, 8)):
            with self.subTest(expert_budget=budget):
                queue = EpBatchQueue()
                self.enqueue(queue, "long", 24576)
                for i in range(4):
                    self.enqueue(queue, f"short-{i}", 1024)
                wave = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
                self.assertEqual([(r.id, m.tokens, m.final_prefill_chunk) for r, m in wave],
                                 [("long", 1024, False), *((f"short-{i}", 1024, True) for i in range(3))])
                (waiting, _), = queue.pending
                self.assertEqual(waiting.id, "short-3")

    def test_backfill_when_request_limit_blocks_waiting_short(self):
        config = EpBatchingConfig(prefill_requests_per_rank=1, prefill_tokens_per_rank=4096,
                                  prefill_chunk_tokens=1024)
        for budget in (None, _expert_bound(4096, self.moe, 8)):
            with self.subTest(expert_budget=budget):
                queue = EpBatchQueue()
                self.enqueue(queue, "long", 24576)
                self.enqueue(queue, "short", 512)
                (record, member), = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
                self.assertEqual((record.id, member.tokens), ("long", 4096))
                self.assertEqual(queue.pending[0][0].id, "short")

    def test_expert_budget_backfill_round_robins_ranks(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        queue = EpBatchQueue()
        for rank in range(2):
            for member in range(2):
                self.enqueue(queue, f"{rank}-{member}", 1536, rank=rank)
        budget = _expert_bound(5120, self.moe, 8)
        wave = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
        self.assertEqual([(r.id, m.tokens, m.final_prefill_chunk) for r, m in wave],
                         [("0-0", 1536, True), ("0-1", 1024, False),
                          ("1-0", 1536, True), ("1-1", 1024, False)])
        self.assertEqual(sum(_expert_bound(m.tokens, self.moe, 8) for _, m in wave), budget)

    def test_expert_budget_backfill_fairly_splits_lone_long_requests(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        queue = EpBatchQueue()
        for rank in range(2):
            self.enqueue(queue, f"long-{rank}", 24576, rank=rank)
        budget = _expert_bound(6000, self.moe, 8)
        wave = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
        tokens = {r.id: m.tokens for r, m in wave}
        self.assertLessEqual(sum(_expert_bound(m.tokens, self.moe, 8) for _, m in wave), budget)
        self.assertGreater(tokens["long-0"], 2500)
        self.assertGreater(tokens["long-1"], 2500)
        self.assertLessEqual(abs(tokens["long-0"] - tokens["long-1"]), 64)

    def test_budget_backfill_leaves_room_when_another_request_is_eligible(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1025)
        queue = EpBatchQueue()
        self.enqueue(queue, "long", 24576)
        self.enqueue(queue, "short", 512)
        budget = _expert_bound(1025, self.moe, 8)
        # There is no room for another member's minimum expert assignment,
        # but the selected member could grow within its rounded expert bound.
        self.assertEqual(_expert_bound(1040, self.moe, 8), budget)
        (record, member), = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
        self.assertEqual((record.id, member.tokens), ("long", 1025))
        self.assertEqual(queue.pending[0][0].id, "short")

    def test_expert_fair_share_then_refill_respects_expert_budget(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        queue = EpBatchQueue()
        self.enqueue(queue, "long", 24576, offset=1024, continuation=True)
        self.enqueue(queue, "cached", 1024, offset=512)
        self.enqueue(queue, "peer", 128, rank=1)
        # Rank 0 starts below 1024 at the fair split. Rank 1 leaves
        # sufficient budget to extend the long chunk and take the cached one.
        limit = _expert_bound(1728, self.moe, 8)
        wave = queue.take_batch(self.instance, config, self.moe, expert_limit=limit)
        self.assertEqual(
            [(r.id, m.tokens, m.context_tokens, m.final_prefill_chunk) for r, m in wave],
            [("long", 1088, 2112, False), ("cached", 512, 1024, True), ("peer", 128, 128, True)],
        )
        self.assertLessEqual(sum(_expert_bound(m.tokens, self.moe, 8) for _, m in wave), limit)

    def test_second_level_can_be_used_without_rank_budget(self):
        config = EpBatchingConfig(prefill_chunk_tokens=1024)
        for budget in (None, _expert_bound(1536, self.moe, 8)):
            with self.subTest(expert_budget=budget):
                queue = EpBatchQueue()
                self.enqueue(queue, "long", 24576)
                self.enqueue(queue, "short", 512)
                wave = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
                self.assertEqual([(r.id, m.tokens) for r, m in wave], [("long", 1024), ("short", 512)])

    def test_disabled_cap_preserves_legacy_selection_and_document(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=None)
        self.assertEqual(config.to_document(), {
            "prefill_requests_per_rank": 16, "decode_requests_per_rank": 32, "prefill_tokens_per_rank": 4096,
        })
        for budget in (None, _expert_bound(4096, self.moe, 8)):
            with self.subTest(expert_budget=budget):
                queue = EpBatchQueue()
                self.enqueue(queue, "long", 24576, continuation=True)
                self.enqueue(queue, "short", 512)
                wave = queue.take_batch(self.instance, config, self.moe, expert_limit=budget)
                self.assertEqual([(r.id, m.tokens, m.final_prefill_chunk) for r, m in wave],
                                 [("long", 4096, False)])
                self.assertEqual(queue.pending[0][0].id, "short")

    def test_scenario_and_cli_share_chunk_validation(self):
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            EpBatchingConfig(prefill_tokens_per_rank=1024, prefill_chunk_tokens=2048)
        with self.assertRaisesRegex(SimulationError, "must not exceed"):
            load_scenario(scenario, stage="M", prefill_tokens_per_rank=1024, prefill_chunk_tokens=2048)
        args = cli.build_parser().parse_args([
            "run", "--scenario", str(scenario), "--run-dir", "unused", "--build-dir", "unused",
            "--prefill-tokens-per-rank", "2048", "--prefill-chunk-tokens", "1024",
        ])
        overrides = {"prefill_tokens_per_rank": args.prefill_tokens_per_rank,
                     "prefill_chunk_tokens": args.prefill_chunk_tokens}
        bundle = load_scenario(scenario, stage="M", **overrides)
        snapshot = bundle.snapshot()["scenario"]["run"]["ep_batching"]
        self.assertEqual({name: snapshot[name] for name in overrides}, overrides)

        document = json.loads(scenario.read_text())
        document["includes"] = [str((scenario.parent / name).resolve()) for name in document["includes"]]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scenario.json"
            for invalid in (0, -1, 1.5, True, 4097):
                with self.subTest(invalid=invalid):
                    document["run"]["ep_batching"] = {
                        "prefill_tokens_per_rank": 4096, "prefill_chunk_tokens": invalid,
                    }
                    path.write_text(json.dumps(document))
                    with self.assertRaisesRegex(SimulationError, "prefill_chunk_tokens"):
                        load_scenario(path, stage="M")
            document["run"]["ep_batching"] = {"prefill_chunk_tokens": 1024}
            path.write_text(json.dumps(document))
            self.assertEqual(load_scenario(path, stage="M").scenario.ep_batching,
                             EpBatchingConfig(prefill_chunk_tokens=1024))

    def test_predictor_base_is_independent_of_work_conserving_chunk_cap(self):
        instance = self.instance.id
        for requests in (1, 16):
            config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_requests_per_rank=requests)
            legacy = AnalyticalPredictor(self.profile, self.layout, self.instances, self.model, config)
            active = AnalyticalPredictor(self.profile, self.layout, self.instances, self.model,
                                         replace(config, prefill_chunk_tokens=1024))
            for prompt in (512, 2560, 4096, 9728, 24576):
                with self.subTest(prompt=prompt, requests=requests):
                    self.assertEqual(active.prefill_base_ns(prompt), legacy.prefill_base_ns(prompt))
                    self.assertEqual(active.prefill_remaining_ns(instance, prompt - 512, 512),
                                     legacy.prefill_remaining_ns(instance, prompt - 512, 512))

    def test_predictor_chunk_only_uses_strict_steps(self):
        config = EpBatchingConfig(prefill_chunk_tokens=1024)
        predictor = AnalyticalPredictor(self.profile, self.layout, self.instances, self.model, config)
        instance = self.instance.id
        head = self.profile.aux_op_ns("lm_head", 1)
        self.assertEqual(predictor.prefill_base_ns(2560),
                         head + predictor._prefill_steps_ns(instance, 2560, 0, 1024))

    def test_predictor_backfills_after_short_request_and_prices_long_solo_tail(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        predictor = AnalyticalPredictor(self.profile, self.layout, self.instances, self.model, config)
        instance = self.instance.id
        placement = Placement(instance, 0, (), ())
        rank = PrefillRankState(0, 0, tokens=512, requests=1)
        state = SimpleNamespace(prefill_ranks={placement: rank}, prefill={instance: (placement,)},
                                prefill_group_work={instance: (512, 0.0, 0)})
        request = SimpleNamespace(prompt_tokens=8192, arrival_ns=0)
        equivalent = predictor._equivalent_prefill[instance]
        start, done, _, _ = predictor.predict_prefill(state, placement, request, 0)
        expected = (predictor._prefill_steps_ns(equivalent, 3584, 0, 3584)
                    + predictor._prefill_steps_ns(equivalent, 4608, 3584, 4096)
                    + self.profile.aux_op_ns("lm_head", 1)
                    + predictor._prefill_queue_wave_ns(instance, 512, 3584))
        self.assertEqual((start, done), (0, expected))

    def test_predictor_keeps_short_requests_in_shared_wave_and_prices_peers(self):
        config = EpBatchingConfig(prefill_tokens_per_rank=4096, prefill_chunk_tokens=1024)
        predictor = AnalyticalPredictor(self.profile, self.layout, self.instances, self.model, config)
        instance = self.instance.id
        placement = Placement(instance, 0, (), ())
        rank = PrefillRankState(0, 0, tokens=24576, requests=1, ttft_weight=.1)
        state = SimpleNamespace(prefill_ranks={placement: rank}, prefill={instance: (placement,)},
                                prefill_group_work={instance: (24576, .1, 100)})
        request = SimpleNamespace(prompt_tokens=512, arrival_ns=0)
        start, done, _, externality = predictor.predict_prefill(state, placement, request, 0)
        self.assertEqual(start, 100)
        self.assertGreater(done, start + predictor.prefill_base_ns(512))
        self.assertGreater(externality, 0)
        rank.tokens, rank.requests = 3800, 4
        state.prefill_group_work[instance] = (3800, .1, 100)
        self.assertEqual(predictor.predict_prefill(state, placement, request, 0)[0], 100)
        rank.tokens = 8192
        state.prefill_group_work[instance] = (8192, .1, 100)
        self.assertGreater(predictor.predict_prefill(state, placement, request, 0)[0], 100)

        peer = Placement(instance, 1, (), ())
        empty = PrefillRankState(0, 0)
        state.prefill_ranks = {placement: empty, peer: empty}
        state.prefill[instance] = (placement, peer)
        state.prefill_group_work[instance] = (0, 0.0, 100)
        _, idle_done, _, _ = predictor.predict_prefill(state, placement, request, 0)
        state.prefill_ranks[peer] = PrefillRankState(0, 0, tokens=4096, requests=4, ttft_weight=.3)
        state.prefill_group_work[instance] = (4096, .3, 100)
        start, busy_done, _, _ = predictor.predict_prefill(state, placement, request, 0)
        self.assertEqual(start, 100)
        self.assertGreater(busy_done, idle_done)

    def test_mixed_attention_uses_each_members_context(self):
        # The measured profile prices each continuation at its own prefix length.
        attention = self.profile.attention_batch_ns
        members = ((1024, 2048), (512, 1024), (512, 512))
        self.assertEqual(attention("prefill", members),
                         sum(attention("prefill", (member,)) for member in members))
        self.assertNotEqual(attention("prefill", members), attention("prefill", ((2048, 2048),)))


class ClockTests(unittest.TestCase):
    def test_cancelled_events_do_not_advance_the_clock(self):
        engine = SimpleNamespace(time=0, next_event_ns=lambda: None, set_completion_sink=Mock())
        engine.now_ns = lambda: engine.time
        engine.advance_to_ns = lambda when: setattr(engine, "time", when)
        clock = UnifiedClock(engine, collect_details=False)
        finished = False
        observed = []

        def finish():
            nonlocal finished
            finished = True

        clock.schedule_at(5, callback=finish)
        for when in (5, 10):
            clock.schedule_at(when, callback=lambda: self.fail("cancelled callback ran"),
                              cancel_if=lambda: finished)
        clock.schedule_at(7, callback=lambda: observed.append(clock.now_ns()))
        clock.run_until_ns(6)
        self.assertEqual(clock.now_ns(), 6)
        self.assertEqual(clock.pending_python, 1)
        clock.drain()
        self.assertEqual(observed, [7])
        self.assertEqual(clock.now_ns(), 7)
        self.assertEqual(clock.pending_python, 0)


class CliLifecycleTests(unittest.TestCase):
    def test_setup_failure_closes_manager_then_engine(self):
        args = cli.build_parser().parse_args([
            "run", "--scenario", str(scenario), "--run-dir", str(sim),
            "--build-dir", str(sim), "--network-backend", "ns3",
        ])
        engine = MagicMock()
        engine.__enter__.return_value = engine
        manager = Mock()
        cleanup = Mock()
        cleanup.attach_mock(manager.close, "close_manager")
        cleanup.attach_mock(engine.__exit__, "close_engine")
        with (
            patch.object(Path, "mkdir"),
            patch.object(cli, "load_ns3_library", return_value=Path("ns3")),
            patch.object(cli, "load_planner_library", return_value=Path("planner")),
            patch.object(cli, "Ns3PacketEngine", return_value=engine),
            patch.object(cli, "CommunicationManager", return_value=manager),
            patch.object(cli, "MemoryLedger", side_effect=RuntimeError("setup failure")),
            self.assertRaisesRegex(RuntimeError, "setup failure"),
        ):
            cli.run(args)

        self.assertEqual([call[0] for call in cleanup.mock_calls], ["close_manager", "close_engine"])


class MicroTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.cfg = JointSchedulingConfig()
        self.ports = {p: PortTelemetry(6.25, 4*mib) for p in ("p", "p2", "d", "d2")}
        self.state = SimpleNamespace(config=self.cfg, ports=self.ports, token_bytes=100)
        self.micro = PfflsKvScheduler(self.state, self.clock)
        self.started = []

    def register(self, key, deadline, route=("p", "d"), demoted=False, finish=0):
        self.micro.register_request(SimpleNamespace(id=key, prompt_tokens=20000), ((*route, 6.25),),
                                    finish, deadline, demoted, handoff_ns=220*ms)

    def block(self, key, chunk=0):
        transfer = KvTransfer(key, (0,), 0, 2*mib, chunk=chunk, chunks=10)
        self.micro.enqueue_transfer(key, transfer, self.start)
        return transfer

    def start(self, transfer, *, priority_group):
        self.started.append((self.clock.time, transfer.id, priority_group))

    def test_hysteresis_and_three_pg_values(self):
        self.register("x", 80*ms)
        request = self.micro.requests["x"]
        for deadline, expected in ((50, 1), (70, 1), (85, 2), (60, 2), (55, 1), (-11, 3), (0, 3), (500, 2)):
            request.deadline_ns = deadline * ms
            self.micro._retier(request, 0)
            self.assertEqual(request.tier, expected)
        self.reg_and_submit_expected()

    def reg_and_submit_expected(self):
        self.register("urgent", 20*ms)
        self.register("normal", 120*ms, ("p2", "d2"))
        self.register("expired", 5*ms, ("p", "d2"), demoted=True)
        self.block("urgent")
        self.block("normal")
        self.block("expired")
        self.clock.advance(0)
        self.assertEqual([r[2] for r in self.started], [2, 3])
        self.micro.on_transfer_complete("normal", KvTransfer("normal", (0,), 0, 2*mib), ms)
        self.micro.on_transfer_complete("urgent", KvTransfer("urgent", (0,), 0, 2*mib), ms)
        self.clock.advance(ms)
        self.assertEqual([r[2] for r in self.started], [2, 3, 4])

    def test_watermarks_on_both_endpoints(self):
        self.register("a", 100*ms)
        self.register("b", 100*ms, ("p2", "d"))
        self.register("c", 100*ms, ("p", "d2"))
        first, second = self.block("a"), self.block("a", 1)
        self.block("b")
        self.block("c")
        self.clock.advance(0)
        self.assertEqual([row[1] for row in self.started], [first.id, second.id])
        self.assertEqual((self.ports["d"].in_flight_bytes, self.ports["p"].in_flight_bytes), (4*mib, 4*mib))
        self.clock.time = ms
        self.micro.on_transfer_complete("a", first, ms)
        self.clock.advance(ms)
        self.assertEqual(len(self.started), 4)

    def test_starvation_reserves_both_endpoints(self):
        self.register("normal", 180*ms)
        self.register("expired", 0, ("p2", "d"), demoted=True)
        sent = self.block("normal")
        self.block("normal", 1)
        self.block("normal", 2)
        self.block("expired")
        self.clock.advance(0)
        self.assertEqual([row[2] for row in self.started], [3, 3])
        self.clock.advance(50*ms)
        self.micro.on_transfer_complete("normal", sent, 50*ms)
        self.clock.advance(50*ms)
        self.assertEqual([row[2] for row in self.started], [3, 3, 4])

    def test_edf_orders_by_absolute_deadline_and_does_not_demote(self):
        self.micro = EdfKvScheduler(self.state, self.clock)
        self.register("later", 190*ms)
        self.register("before", -100*ms)
        self.block("later")
        self.block("before")
        self.clock.advance(0)
        self.assertEqual([row[1].split("/")[0] for row in self.started], ["before", "later"])
        self.assertNotIn(4, [row[2] for row in self.started])

    def test_srpt_orders_ready_layers_by_remaining_bytes_and_updates_on_completion(self):
        self.micro = SrptKvScheduler(self.state, self.clock)
        for key, volume, deadline in (("long", 10*mib, -ms), ("short", 4*mib, 220*ms)):
            self.micro.register_request(SimpleNamespace(id=key, prompt_tokens=1), (("p", "d", 6.25),),
                                        0, deadline, False, handoff_ns=220*ms, kv_bytes=volume)
        self.block("long")
        first = self.block("short")
        self.block("short", 1)
        self.clock.advance(0)
        self.assertEqual([row[1].split("/")[0] for row in self.started], ["short", "short"])
        self.assertEqual([row[2] for row in self.started], [3, 3])
        self.assertEqual(self.micro.requests["short"].remaining, 4*mib)
        self.micro.on_transfer_complete("short", first, ms)
        self.clock.advance(ms)
        self.assertEqual(self.micro.requests["short"].remaining, 2*mib)
        self.assertEqual(self.started[-1][1].split("/")[0], "long")

    def test_telemetry_samples_busy_intervals_only(self):
        port = self.ports["p"]
        chunk = 4 * mib
        cold_start = 0.90 * port.line_rate_bytes_per_ns
        port.start(10 * ms, chunk)
        port.start(11 * ms, chunk)
        port.complete(12 * ms, chunk, self.cfg)
        self.assertEqual(port.res_bw_bytes_per_ns, cold_start)
        port.complete(13 * ms, chunk, self.cfg)
        measured = 2 * chunk / (3 * ms)
        expected = cold_start + self.cfg.bw_ewma_alpha * (measured - cold_start)
        self.assertAlmostEqual(port.res_bw_bytes_per_ns, expected)
        port.settle(100 * ms, self.cfg)
        port.start(110 * ms, chunk)
        port.settle(140 * ms, self.cfg)
        self.assertAlmostEqual(port.res_bw_bytes_per_ns, expected)
        self.assertEqual(port.busy_start_ns, 110 * ms)



class MacroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b = load_scenario(scenario, stage="M")
        layout = build_layout(b)
        instances = tuple(b.instance(item.value) for item in layout.instances)
        model = b.model(instances[0].model)
        geometry = KvGeometry.from_model(model, 1)
        ledger = MemoryLedger({name: d.capacity_bytes for name, d in layout.memory_domains.items()})
        runtimes = {row.id: SimpleNamespace(instance=row, ledger=ledger) for row in instances}
        from inference_sim.requests.runtime import InstanceRuntime
        for runtime in runtimes.values():
            runtime.rank_for_shard = InstanceRuntime.rank_for_shard.__get__(runtime)
        cls.shared = SharedSchedulerState(layout, runtimes, geometry, JointSchedulingConfig())
        cls.predictor = AnalyticalPredictor(load_compute_profile(json.loads(profile_path.read_text())),
                                           layout, instances, model, b.scenario.ep_batching)
        cls.slo = SloSpec()
        cls.binder = WindowJointBinder()

    def setUp(self):
        self.shared.config = JointSchedulingConfig()
        self.shared.reconcile({}, {}, 0)

    def request(self, key, prompt=64, max_admit=1000*ms, reserve_tokens=398):
        return PendingRequest(key, 0, prompt, reserve_tokens, 1000*ms, max_admit, self.slo)

    def test_near_deadline_arrival_triggers_before_expiration(self):
        pipeline = object.__new__(JointScheduledPipeline)
        pipeline.clock = Clock()
        pipeline.clock.time = 20 * ms
        pipeline.predictor = SimpleNamespace(prefill_base_ns=lambda _: 1 * ms)
        pipeline.slos = {"near": replace(self.slo, ttft_mode="fixed", ttft_ns=9 * ms)}
        pipeline.fixed_binding_label = "window_joint"
        pipeline.macro = self.binder
        pipeline.pending = {}
        pipeline._oracle_remaining = {}
        pipeline.shared = self.shared
        pipeline.scheduling = JointSchedulingConfig()
        pipeline.decode_reserve_mode = "dynamic_paged"
        pipeline.decode_page_tokens = 16
        scheduled = []
        pipeline._schedule_window = scheduled.append
        record = SimpleNamespace(id="near", terminal=False, prompt_tokens=64, arrival_ns=20 * ms, emitted=0)
        pipeline._arrive(record, SimpleNamespace(prefix_hashes=()))
        self.assertEqual(scheduled, [20 * ms])
        self.assertEqual(pipeline.pending["near"][2], 28 * ms)

    def test_prefill_and_pages_use_no_future_length(self):
        class OnlineOnly:
            id = "online"
            arrival_ns = 0
            prompt_tokens = 1024
            emitted = 0

            @property
            def max_output_tokens(self):
                raise AssertionError("future request length was inspected")

        pipeline = object.__new__(JointScheduledPipeline)
        pipeline.shared = self.shared
        pipeline.scheduling = JointSchedulingConfig()
        pipeline.decode_reserve_mode = "dynamic_paged"
        pipeline.decode_page_tokens = 16
        pending = pipeline._pending_request(OnlineOnly(), SimpleNamespace(prefix_hashes=()), 1000*ms, 100*ms, self.slo)
        binding = self.binder.bind_window(0, [pending], self.shared, self.predictor)
        self.assertEqual(len(binding.admitted), 1)
        self.assertGreater(pending.reserve_tokens, pending.prompt_tokens)

    def test_closed_open_and_memory_restrictions(self):
        p = next(iter(self.shared.ports))
        port = self.shared.ports[p]
        port.q_urg_bytes, port.q_norm_bytes, port.q_dem_bytes = (100, 100, 100)
        self.assertEqual(self.shared.effective_backlog(p), 170)
        self.shared.config = replace(self.shared.config, open_loop=True)
        self.assertEqual(self.shared.effective_backlog(p), 0)
        self.assertEqual(self.shared.effective_res_bw(p), port.line_rate_bytes_per_ns)
        port.q_urg_bytes = port.q_norm_bytes = port.q_dem_bytes = 0
        for slot in self.shared.decode_ranks.values():
            slot.effective_bytes = slot.capacity_bytes
        req = self.request("held")
        decision = self.binder.bind_window(0, [req], self.shared, self.predictor)
        self.assertEqual(decision.deferred, [req])
        self.shared.reconcile({}, {}, 0)
        admissible = self.binder.bind_window(1010*ms, [req], self.shared, self.predictor)
        self.assertEqual(len(admissible.demoted_admitted), 1)

    def test_lexicographic_objective_is_monotone_and_preserves_assignments(self):
        reqs = [self.request(str(i), prompt=64+64*i, reserve_tokens=398+64*i) for i in range(4)]
        self.shared.config = replace(self.shared.config, local_search_rounds=0)
        baseline = self.binder.bind_window(0, reqs, self.shared, self.predictor)
        self.shared.config = replace(self.shared.config, local_search_rounds=2)
        self.shared.reconcile({}, {}, 0)
        result = self.binder.bind_window(0, reqs, self.shared, self.predictor)
        self.assertLessEqual(self.binder._objective(result.admitted), self.binder._objective(baseline.admitted))
        self.assertEqual({x.request.id for x in result.admitted}, {x.id for x in reqs})

    def test_solver_latency_6p2d_warmed(self):
        samples = {}
        for count in (1, 2, 3):
            windows = [[self.request(f"{j}-{i}", prompt=1024+512*i+j, reserve_tokens=1360+512*i+j)
                        for i in range(count)] for j in range(105)]
            times = []
            for pending in windows:
                self.shared.reconcile({}, {}, 0)
                result = self.binder.bind_window(0, pending, self.shared, self.predictor)
                self.assertEqual(len(result.admitted), count)
                times.append(result.solve_wall_ns / us)
            samples[str(count)] = _quantiles(times[5:], (50, 95, 99))
        type(self).solver_latency = samples
        self.assertLess(samples["1"]["p99"], 1000)


class ExpertRoutingTests(unittest.TestCase):
    def test_scattered_routes_are_invariant_to_absolute_token_partition(self):
        moe = load_scenario(scenario, stage="M").model("qwen3-235b-a22b").moe
        for ep in (8, 16):
            for start, chunks in ((0, (64, 64)), (0, (30, 98)), (0, (1024, 1024)),
                                  (4070, (30, 98)), (0, (512, 512, 1024, 2048))):
                with self.subTest(ep=ep, offset=start, chunks=chunks):
                    count = sum(chunks)
                    expected = expert_token_route(moe, "request/p", 17, count, ep, token_offset=start)
                    offset = start
                    compute, comm, active = [0] * ep, [0] * ep, 0
                    for tokens in chunks:
                        local, remote, mask = expert_token_route(moe, "request/p", 17, tokens, ep, token_offset=offset)
                        compute = [a + b for a, b in zip(compute, local, strict=True)]
                        comm = [a + b for a, b in zip(comm, remote, strict=True)]
                        active |= mask
                        offset += tokens
                    self.assertEqual((tuple(compute), tuple(comm), active), expected)
                    self.assertEqual(sum(compute), count * moe.top_k)


class PhysicalMemoryTests(unittest.TestCase):
    def test_atomic_multi_shard_growth_and_rollback(self):
        pipeline = object.__new__(JointScheduledPipeline)
        pipeline.decode_page_tokens = 16
        pipeline.geometry = SimpleNamespace(shards=2, bytes_per_token_layer_shard=2)
        pipeline._decode_growth_res = {}
        pipeline._domain = lambda runtime, shard, rank: str(shard)
        seen = []
        pipeline._abort_oom = lambda record, now, error: seen.extend(error.diagnostics)
        decode = SimpleNamespace(ledger=MemoryLedger({"0": 64, "1": 63}), layers=(0, 1))
        record = RequestRecord("r", 0, 1, 3, "p", "d")
        self.assertFalse(pipeline._grow_decode_kv(record, decode, 0))
        self.assertEqual(seen[0].code, ErrorCode.RES_EXCEEDED)
        self.assertEqual(decode.ledger.totals()["reserved_bytes"], 0)
        self.assertEqual(decode.ledger.totals()["occupied_bytes"], 0)
        decode.ledger = MemoryLedger({"0": 64, "1": 64})
        self.assertTrue(pipeline._grow_decode_kv(record, decode, 0))
        self.assertEqual(decode.ledger.totals()["occupied_bytes"], 128)
        pipeline.runtimes = {"d": decode}
        pipeline._decode_tx = {}
        pipeline._on_binding_capacity_released = Mock()
        pipeline._release_decode_kv(record)
        pipeline._on_binding_capacity_released.assert_called_once_with()
        self.assertEqual(decode.ledger.totals()["occupied_bytes"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
