import heapq
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from inference_sim import __main__ as cli
from inference_sim.bridge import UnifiedClock
from inference_sim.cluster import build_layout
from inference_sim.config import load_scenario
from inference_sim.contracts import ErrorCode, SimulationError
from inference_sim.execution import load_compute_profile
from inference_sim.kv import KvGeometry
from inference_sim.kv.transfer import KvTransfer
from inference_sim.requests.state import RequestRecord
from inference_sim.resources import MemoryLedger
from inference_sim.scheduling import (
    AnalyticalPredictor, EdfKvScheduler, JointScheduledPipeline,
    JointSchedulingConfig, PfflsKvScheduler, SharedSchedulerState, SloSpec, SrptKvScheduler,
    WindowJointBinder,
)
from inference_sim.scheduling.macro_binder import PendingRequest
from inference_sim.scheduling.pipeline import _quantiles
from inference_sim.scheduling.state import PortTelemetry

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

    def schedule_at(self, at, *, event_class, callback):
        self.sequence += 1
        heapq.heappush(self.events, (at, self.sequence, callback))

    def now_ns(self):
        return self.time

    def advance(self, now):
        while self.events and self.events[0][0] <= now:
            self.time, _, callback = heapq.heappop(self.events)
            callback()
        self.time = now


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
        for deadline, expected in ((50, 1), (70, 1), (85, 2), (60, 2), (55, 1), (-11, 3), (500, 3)):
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
        self.assertEqual(len(self.started), 2)
        self.clock.time = 51*ms
        self.micro.on_transfer_complete("normal", sent, 51*ms)
        self.clock.advance(51*ms)
        self.assertEqual(self.started[2][2], 4)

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
        self.assertEqual(self.shared.effective_backlog(p), 300)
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
        pipeline._release_decode_kv(record)
        self.assertEqual(decode.ledger.totals()["occupied_bytes"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
