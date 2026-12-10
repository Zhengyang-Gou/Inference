"""GPU-local prefix storage and request data-plane lifecycle tests."""

from dataclasses import replace
from io import BytesIO
from itertools import count
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference_sim.cluster import build_layout
from inference_sim.config import load_scenario
from inference_sim.execution import BatchSpec
from inference_sim.contracts import Diagnostic, ErrorCode, SimulationError
from inference_sim.kv import KvCatalog, KvGeometry, LocalPrefixCache
from inference_sim.requests import FixedBindingPipeline, InstanceRuntime, RequestSpec
from inference_sim.requests.state import RequestState
from inference_sim.resources import MemoryLedger
from scripts.generate_workload import read_lengths


class TracePrefixTests(unittest.TestCase):
    def test_preserving_hashes_requires_hash_ids_with_line_number(self):
        path = Path("trace.jsonl")
        raw = b'\n{"input_length": 16, "output_length": 1}\n'
        with patch.object(Path, "open", return_value=BytesIO(raw)):
            with self.assertRaisesRegex(ValueError, r"trace\.jsonl:2: missing hash_ids"):
                read_lengths(path, 128, 64, preserve_prefix_hashes=True)
        with patch.object(Path, "open", return_value=BytesIO(raw)):
            ordinary, _, _, _ = read_lengths(path, 128, 64)
        self.assertEqual(ordinary, [(16, 1, ())])

    def test_preserving_hashes_rejects_all_empty_usable_rows(self):
        path = Path("trace.jsonl")
        raw = (
            b'{"input_length": 16, "output_length": 1, "hash_ids": []}\n'
            b'{"input_length": 64, "output_length": 1, "hash_ids": []}\n'
            b'{"input_length": 128, "output_length": 1, "hash_ids": [1]}\n'
        )
        with patch.object(Path, "open", return_value=BytesIO(raw)):
            with self.assertRaisesRegex(ValueError, "hash_ids are empty for all usable rows"):
                read_lengths(path, 128, 64, preserve_prefix_hashes=True)


class CacheTests(unittest.TestCase):
    def test_chain_stops_at_a_missing_block_and_keeps_domains_separate(self):
        geometry = KvGeometry(2, 1, 1, 2, 2)
        ledger = MemoryLedger({"p0": 256, "p1": 256})
        cache = LocalPrefixCache(ledger, geometry, block_tokens=4)
        keys = cache.chain_keys((1, 2, 3, 4), max_tokens=13)
        self.assertEqual(len(keys), 3)
        self.assertEqual(cache.insert_blocks("p0", keys), 3)
        self.assertEqual(cache.match_prefix("p0", (1, 9, 3), max_tokens=12), (4, keys[:1]))
        self.assertEqual(cache.match_prefix("p1", (1, 2, 3), max_tokens=12), (0, ()))
        self.assertEqual(cache.stats(), {
            "evictions": 0, "evicted_bytes": 0, "insertions": 3, "evictable_bytes": 3 * cache.block_bytes,
        })

    def test_dedup_pin_lru_and_best_effort_insert(self):
        geometry = KvGeometry(2, 1, 1, 2, 2)
        block_bytes = geometry.token_bytes() * 4
        ledger = MemoryLedger({"gpu": 3 * block_bytes})
        cache = LocalPrefixCache(ledger, geometry, block_tokens=4)
        a, b, c, d = (cache.chain_keys((key,), max_tokens=4)[0] for key in (1, 2, 3, 4))
        for key in (a, b, c):
            cache.insert_blocks("gpu", (key,))
        cache.insert_blocks("gpu", (a,))  # Refresh the oldest block.
        self.assertEqual(cache.pin_blocks("gpu", (c,), "request"), 4)
        self.assertEqual(cache.insert_blocks("gpu", (c,), holder_id="request"), 0)
        self.assertEqual(cache.blocks["gpu"][c].refcount, 1)
        cache.insert_blocks("gpu", (d,), holder_id="another")
        self.assertNotIn(b, cache.blocks["gpu"])
        cache.insert_blocks("gpu", (a,), holder_id="third")
        self.assertEqual(cache.evictable_bytes_of("gpu"), 0)
        self.assertEqual(cache.insert_blocks("gpu", (b,)), 0)
        self.assertEqual(cache.evict_for("gpu", block_bytes), 0)
        cache.unpin_blocks("gpu", "request")
        self.assertEqual(cache.evict_for("gpu", block_bytes), block_bytes)
        self.assertEqual(cache.match_prefix("gpu", (1, 2, 3, 4), max_tokens=16), (4, (a,)))
        self.assertEqual(ledger.totals()["occupied_bytes"], 2 * block_bytes)
        self.assertEqual(ledger.check_invariant(), [])

    def test_leaf_lru_preserves_reachable_prefix_and_reclaimable_bytes(self):
        geometry = KvGeometry(94, 1, 4, 128, 2)
        block_bytes = geometry.token_bytes() * 512
        ledger = MemoryLedger({"gpu": 2 * block_bytes})
        cache = LocalPrefixCache(ledger, geometry, block_tokens=512)
        a, b, child = cache.chain_keys((1, 2, 4), max_tokens=1536)
        c, = cache.chain_keys((3,), max_tokens=512)

        self.assertEqual(cache.insert_blocks("gpu", (a, b)), 2)
        self.assertEqual(cache.pin_blocks("gpu", (b,), "active"), 512)
        self.assertEqual(cache.evictable_bytes_of("gpu"), 0)
        self.assertEqual(cache.evict_for("gpu", block_bytes), 0)
        cache.unpin_blocks("gpu", "active")
        self.assertEqual(cache.evictable_bytes_of("gpu"), 2 * block_bytes)

        self.assertEqual(cache.insert_blocks("gpu", (c,)), 1)
        self.assertEqual(cache.match_prefix("gpu", (1, 2), max_tokens=1024), (512, (a,)))
        self.assertEqual(set(cache.blocks["gpu"]), {a, c})
        self.assertEqual(cache.evicted_bytes, block_bytes)
        self.assertEqual(cache.insert_blocks("gpu", (a, b, child)), 1)
        self.assertEqual(set(cache.blocks["gpu"]), {a, b})
        self.assertEqual(cache.blocks["gpu"][b].parent, a)
        self.assertEqual(cache.blocks["gpu"][a].children, {b})
        self.assertEqual(cache.evictable_bytes_of("gpu"), 2 * block_bytes)
        self.assertEqual(cache.evict_for("gpu", 2 * block_bytes), 2 * block_bytes)
        self.assertEqual(cache.evictable_bytes_of("gpu"), 0)
        self.assertEqual(ledger.check_invariant(), [])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scenario = Path(__file__).with_name("fixtures") / "scenario.json"
        cls.bundle = load_scenario(scenario, stage="M")
        cls.layout = build_layout(cls.bundle)

    def stack(self, *, mode="pd", reserve="dynamic_paged", p_capacity=128, d_capacity=128):
        # Deliberately use two layers and small capacities here. The CLI suite
        # exercises the real executors, model geometry and native transports.
        self.geometry = KvGeometry(2, 1, 1, 2, 2)
        self.token_bytes = self.geometry.token_bytes()
        p, d = (self.bundle.instance(name) for name in ("prefill0", "decode0"))
        self.ledger = MemoryLedger({
            rank.memory_domain: (p_capacity if inst.role == "prefill" else d_capacity) * self.token_bytes
            for inst in (p, d) for rank in self.layout.instance_ranks(inst.id)
        })
        self.clock = Mock()
        self.clock.now_ns.return_value = 0
        manager = Mock()
        ids = count()
        manager.submit_point_to_point.side_effect = lambda **kw: SimpleNamespace(id=next(ids), **kw)

        def runtime(instance, enabled):
            executor = Mock(manager=manager, layout=self.layout)
            return InstanceRuntime(
                instance, executor, KvCatalog(self.ledger, self.geometry, retain_released=False),
                self.ledger, (0, 1), LocalPrefixCache(self.ledger, self.geometry, 16) if enabled else None,
            )

        self.prefill, self.decode = runtime(p, mode != "off"), runtime(d, mode == "pd")
        return FixedBindingPipeline(
            clock=self.clock, layout=self.layout, model=self.bundle.model(p.model), geometry=self.geometry,
            prefill=self.prefill, decode=self.decode, prefix_cache_mode=mode,
            decode_reserve_mode=reserve, kv_block_bytes=33,
        )

    def domain(self, runtime, rank=0):
        return self.layout.ranks[runtime.rank_for_shard(0, selected_rank=rank)].memory_domain

    def seed(self, runtime, hashes, rank=0):
        cache = runtime.prefix_cache
        keys = cache.chain_keys(hashes, max_tokens=16 * len(hashes))
        cache.insert_blocks(self.domain(runtime, rank), keys)
        return keys

    def start(self, pipeline, name, hashes, *, prompt=48, output=2, p_rank=0, d_rank=0, deadline=None):
        spec = RequestSpec(name, 0, prompt, output, "prefill0", "decode0", deadline_ns=deadline,
                           prefill_rank=p_rank, decode_rank=d_rank, prefix_hashes=hashes)
        record = pipeline.submit(spec)
        record.move(RequestState.PENDING_BINDING, self.clock.now_ns())
        pipeline._start_prefill(record, spec)
        return record

    def run_prefill(self, pipeline, record, *, chunk_tokens=128):
        queue = pipeline._ep_queues["prefill0"]
        queued, member = queue.pending.popleft()
        self.assertIs(queued, record)
        self.assertEqual(member.prefill_token_offset, record.p_hit_tokens)
        while True:
            offset = record.prompt_tokens - member.tokens
            tokens = min(chunk_tokens, member.tokens)
            chunk = replace(member, tokens=tokens, context_tokens=offset + tokens,
                            final_prefill_chunk=offset + tokens == record.prompt_tokens)
            pipeline._register_batch_member(self.prefill, record, chunk)
            for layer in self.prefill.layers:
                self.clock.now_ns.return_value += 1
                now = self.clock.now_ns()
                pipeline._on_prefill_kv_written(chunk.id, layer, now)
                pipeline._on_prefill_layer(chunk.id, layer, now)
            if chunk.final_prefill_chunk:
                break
            queued, member = queue.continuations.popleft()
            self.assertIs(queued, record)
        self.assertGreater(record.ttft_ns, 0)

    def transfers(self, pipeline, record):
        return {op: tx for op, tx in pipeline._transfer_ops.items() if tx.request == record.id}

    def settle(self, pipeline, transfers):
        for op in transfers:
            pipeline._on_operation_done(SimpleNamespace(id=op))

    def handoff(self, pipeline, record, *, chunk_tokens=128, cached_last=False):
        self.run_prefill(pipeline, record, chunk_tokens=chunk_tokens)
        transfers = self.transfers(pipeline, record)
        self.assertEqual(sum(tx.nbytes for tx in transfers.values()),
                         (record.prompt_tokens - record.d_hit_tokens) * self.token_bytes)
        self.assertEqual(sum(tx.nbytes for tx in transfers.values() if tx.from_prefix_cache),
                         max(0, record.p_hit_tokens - record.d_hit_tokens) * self.token_bytes)
        self.assertEqual(len({tx.id for tx in transfers.values()}), len(transfers))
        if cached_last:
            transfers = sorted(transfers, key=lambda op: transfers[op].from_prefix_cache)
        self.settle(pipeline, transfers)
        self.assertEqual(record.state, RequestState.DECODE_READY)
        self.assertFalse(pipeline._pending_kv_bytes[record.id])

    def finish(self, pipeline, record):
        pipeline._start_decode_step(record.id, self.clock.now_ns())
        queued, batch = pipeline._ep_queues["decode0"].pending.popleft()
        self.assertIs(queued, record)
        pipeline._register_batch_member(self.decode, record, batch)
        self.clock.now_ns.return_value += 1
        pipeline._on_decode_layer(batch.id, self.decode.layers[-1], self.clock.now_ns())
        self.assertEqual(record.state, RequestState.FINISHED)

    def assert_clean(self, pipeline):
        self.assertEqual(self.ledger.check_invariant(), [])
        totals = self.ledger.totals()
        self.assertEqual(totals["reserved_bytes"], 0)
        self.assertEqual(totals["occupied_bytes"], pipeline.prefix_cache_stats()["evictable_bytes"])
        self.assertFalse(pipeline._p_pin_refs)
        self.assertFalse(pipeline._transfer_ops)
        for runtime in (self.prefill, self.decode):
            if runtime.prefix_cache is not None:
                self.assertFalse(runtime.prefix_cache.holders)

    def test_full_hit_leaves_one_prefill_token_and_zero_transfer(self):
        for reserve in ("oracle_full", "dynamic_paged"):
            with self.subTest(reserve=reserve):
                pipe = self.stack(reserve=reserve)
                first = self.start(pipe, "warm", (1, 2, 3))
                self.assertEqual((first.p_hit_tokens, first.d_hit_tokens), (0, 0))
                self.handoff(pipe, first)
                self.finish(pipe, first)
                hit = self.start(pipe, "hit", (1, 2, 3))
                self.assertEqual((hit.p_hit_tokens, hit.d_hit_tokens), (47, 48))
                self.assertFalse(pipe._pending_kv_bytes[hit.id])
                self.handoff(pipe, hit)
                self.finish(pipe, hit)
                branch = self.start(pipe, "branch", (1, 9, 3))
                self.assertEqual((branch.p_hit_tokens, branch.d_hit_tokens), (16, 16))
                self.handoff(pipe, branch, chunk_tokens=7)
                self.finish(pipe, branch)
                self.assert_clean(pipe)

    def test_asymmetric_hits_chunk_intersections_and_oracle_tail(self):
        for mode, p_rank, d_rank, expected in (
            ("p_only", 0, 0, (32, 0)),
            ("pd", 0, 1, (32, 0)),
            ("pd", 0, 0, (32, 32)),
            ("pd", 1, 0, (0, 32)),
        ):
            with self.subTest(mode=mode, p_rank=p_rank, d_rank=d_rank):
                pipe = self.stack(mode=mode, reserve="oracle_full")
                warm = self.start(pipe, "warm", (1, 2), prompt=32)
                self.handoff(pipe, warm)
                self.finish(pipe, warm)
                follow = self.start(pipe, "follow", (1, 2, 3), prompt=50, p_rank=p_rank, d_rank=d_rank)
                self.assertEqual((follow.p_hit_tokens, follow.d_hit_tokens), expected)
                self.handoff(pipe, follow, chunk_tokens=7, cached_last=True)
                if mode == "pd":
                    domain = self.domain(self.decode, d_rank)
                    self.assertEqual(self.ledger.domain(domain).occupied_bytes, 51 * self.token_bytes)
                    self.assertEqual(len(self.decode.prefix_cache.holders[domain, follow.id]), 3)
                self.finish(pipe, follow)
                self.assert_clean(pipe)

    def test_prefill_pin_survives_early_cached_read_completion(self):
        pipe = self.stack(mode="p_only", p_capacity=49)
        keys = self.seed(self.prefill, (1, 2, 3))
        record = self.start(pipe, "hit", (1, 2, 3))
        self.settle(pipe, self.transfers(pipe, record))
        cache = self.prefill.prefix_cache
        domain = self.domain(self.prefill)
        self.assertEqual(pipe._p_pin_refs[record.id], 1)
        self.assertEqual(cache.evict_for(domain, 48 * self.token_bytes), 0)
        self.assertEqual(cache.holders[domain, record.id], list(keys))
        self.run_prefill(pipe, record)
        self.assertNotIn((domain, record.id), cache.holders)
        self.settle(pipe, self.transfers(pipe, record))
        self.finish(pipe, record)
        self.assert_clean(pipe)

    def test_cancel_rejects_running_prefill_in_every_cache_mode(self):
        for mode in ("off", "p_only", "pd"):
            with self.subTest(mode=mode):
                pipe = self.stack(mode=mode)
                record = self.start(pipe, "running", ())
                _, batch = pipe._ep_queues["prefill0"].pending.popleft()
                pipe._register_batch_member(self.prefill, record, batch)
                self.assertEqual(record.state, RequestState.PREFILL_RUNNING)
                with self.assertRaises(SimulationError) as error:
                    pipe.cancel(record.id)
                self.assertEqual(error.exception.diagnostics[0].code, ErrorCode.REQ_INVALID_TRANSITION)
                self.assertEqual(record.state, RequestState.PREFILL_RUNNING)

    def test_cancel_timeout_and_oom_leave_inflight_cache_pinned(self):
        for terminal in ("cancel", "timeout", "oom"):
            with self.subTest(terminal=terminal):
                pipe = self.stack(mode="p_only", p_capacity=49)
                self.seed(self.prefill, (1, 2, 3))
                record = self.start(pipe, "hit", (1, 2, 3), deadline=7)
                self.clock.now_ns.return_value = 7
                if terminal == "cancel":
                    self.assertEqual(record.state, RequestState.PENDING_BINDING)
                    self.assertTrue(pipe.cancel(record.id))
                elif terminal == "timeout":
                    pipe._expire(record, 7)
                else:
                    pipe._abort_oom(record, 7, SimulationError([
                        Diagnostic(code=ErrorCode.RES_EXCEEDED, path="test", message="forced failure"),
                    ]))
                self.assertTrue(record.terminal)
                ops = tuple(self.transfers(pipe, record))
                self.assertGreater(len(ops), 1)
                cache = self.prefill.prefix_cache
                domain = self.domain(self.prefill)
                self.assertEqual(pipe._p_pin_refs[record.id], len(ops))
                self.settle(pipe, ops[:-1])
                self.assertEqual(cache.evict_for(domain, 48 * self.token_bytes), 0)
                self.settle(pipe, ops[-1:])
                self.assert_clean(pipe)
                self.assertEqual(cache.evictable_bytes_of(domain), 48 * self.token_bytes)

    def test_reservations_and_pages_evict_idle_blocks_but_keep_decode_pins(self):
        pipe = self.stack(p_capacity=48, d_capacity=64)
        self.seed(self.prefill, (61,))
        stale = self.seed(self.decode, (71, 72))
        record = self.start(pipe, "new", (1, 2, 3))
        self.assertFalse(record.terminal)
        p_cache, d_cache = self.prefill.prefix_cache, self.decode.prefix_cache
        domain = self.domain(self.decode)
        self.assertEqual((p_cache.evictions, d_cache.evictions), (1, 1))
        self.assertIn(stale[0], d_cache.blocks[domain])
        self.assertNotIn(stale[1], d_cache.blocks[domain])
        self.handoff(pipe, record)
        pipe._start_decode_step(record.id, self.clock.now_ns())
        self.assertEqual(d_cache.evictions, 2)
        self.assertEqual(d_cache.evict_for(domain, 16 * self.token_bytes), 0)
        self.assertEqual(len(d_cache.holders[domain, record.id]), 3)
        queued, batch = pipe._ep_queues["decode0"].pending.popleft()
        self.assertIs(queued, record)
        pipe._register_batch_member(self.decode, record, batch)
        pipe._on_decode_layer(batch.id, self.decode.layers[-1], self.clock.now_ns())
        self.assertEqual(record.state, RequestState.FINISHED)
        self.assertFalse(pipe.oom_events)
        self.assert_clean(pipe)

    def test_oom_rolls_back_both_pins_and_private_reservations(self):
        pipe = self.stack(p_capacity=64, d_capacity=32)
        self.seed(self.prefill, (1, 2))
        self.seed(self.decode, (1,))
        record = self.start(pipe, "oom", (1, 2, 3))
        self.assertEqual((record.p_hit_tokens, record.d_hit_tokens), (0, 0))
        stats = pipe.prefix_cache_stats()
        self.assertEqual(stats["p_hit_tokens"], 0)
        self.assertEqual(stats["d_hit_tokens"], 0)
        self.assertEqual(stats["kv_transfer_bytes_saved"], 0)
        self.assertEqual(self.decode.prefix_cache.evictable_bytes_of(self.domain(self.decode)), 16 * self.token_bytes)
        self.assertEqual(record.cancel_reason, "RES_EXCEEDED")
        self.assertEqual(len(pipe.oom_events), 1)
        self.assert_clean(pipe)

    def test_decode_round_releases_eos_before_growing_next_step_in_either_order(self):
        for order in (("a", "b"), ("b", "a")):
            with self.subTest(order=order):
                pipeline = self.stack(mode="off", d_capacity=32)
                batches = {}
                for name, emitted, output in (("a", 16, 18), ("b", 1, 2)):
                    spec = RequestSpec(name, 0, 1, output, "prefill0", "decode0", prefill_rank=0, decode_rank=0)
                    record = pipeline.submit(spec)
                    for state in (RequestState.PENDING_BINDING, RequestState.PREFILL_RUNNING,
                                  RequestState.HANDOFF_WAIT, RequestState.DECODE_READY):
                        record.move(state, 0)
                    for _ in range(emitted):
                        record.emit_token(0)
                    self.assertTrue(pipeline._grow_decode_kv(record, self.decode, 0))
                    batch = BatchSpec(name, 0, 1, phase="decode", context_tokens=1 + emitted)
                    pipeline._register_batch_member(self.decode, record, batch)
                    batches[name] = batch

                queue = pipeline._ep_queues["decode0"]
                queue.running = True
                self.clock.now_ns.return_value = 1
                for name in order:
                    pipeline._on_decode_layer(batches[name].id, self.decode.layers[-1], 1)
                self.assertFalse(queue.pending)
                self.assertEqual(pipeline.records["b"].state, RequestState.FINISHED)
                self.assertEqual(self.ledger.domain(self.domain(self.decode)).free_bytes, 16 * self.token_bytes)

                self.decode.executor.add_batch_hook.call_args.args[0]()
                self.assertFalse(pipeline.oom_events)
                self.assertEqual(pipeline.records["a"].state, RequestState.DECODING)
                self.assertEqual([(record.id, batch.id) for record, batch in queue.continuations], [("a", "a/d17")])
                self.assertEqual(list(queue.pending), [])
                self.assertFalse(queue.running)
                self.assertTrue(queue.scheduled)
                self.assertEqual(self.ledger.domain(self.domain(self.decode)).free_bytes, 0)
                self.assertEqual(self.ledger.check_invariant(), [])

    def test_decode_page_oom_releases_prompt_pins(self):
        pipe = self.stack(d_capacity=48)
        record = self.start(pipe, "oom", (1, 2, 3))
        self.handoff(pipe, record)
        pipe._start_decode_step(record.id, self.clock.now_ns())
        self.assertEqual(record.cancel_reason, "RES_EXCEEDED")
        self.assertEqual(self.decode.prefix_cache.evictions, 0)
        self.assert_clean(pipe)

    def test_same_arrival_deduplicates_concurrent_promotions(self):
        pipe = self.stack()
        one = self.start(pipe, "r1", (1, 2, 3))
        two = self.start(pipe, "r2", (1, 2, 3))
        self.handoff(pipe, one)
        self.handoff(pipe, two)
        domain = self.domain(self.decode)
        self.assertEqual((one.p_hit_tokens, two.p_hit_tokens), (0, 0))
        self.assertEqual(self.prefill.prefix_cache.insertions, 3)
        self.assertEqual(self.decode.prefix_cache.insertions, 3)
        self.assertTrue(all(block.refcount == 2 for block in self.decode.prefix_cache.blocks[domain].values()))
        self.finish(pipe, one)
        self.finish(pipe, two)
        self.assert_clean(pipe)
        self.assertEqual(self.ledger.totals()["occupied_bytes"], 2 * 48 * self.token_bytes)


if __name__ == "__main__":
    unittest.main()
