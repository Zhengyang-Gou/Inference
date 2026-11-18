from pathlib import Path
import shutil
sim=Path('/home/s223/m0nesy/Inference/simulation'); run=sim/'tests/2026-11-17_19-29-46'
def edit(rel,old,new):
 p=sim/rel; text=p.read_text(); assert text.count(old)==1,(str(rel),old[:70],text.count(old)); b=run/'inputs/before'/rel; b.parent.mkdir(parents=True,exist_ok=True)
 if not b.exists(): shutil.copy2(p,b)
 p.write_text(text.replace(old,new))
def newfile(rel,text):
 p=sim/rel; assert not p.exists(),rel; p.write_text(text)
p=Path('src/inference_sim/bridge/clock.py')
edit(p,'                self._tick_guard.observe(time_ns)\n                self.engine.advance_to_ns(time_ns)','                self.engine.advance_to_ns(time_ns)')
edit(p,'        self._tick_guard.observe(target)\n        self.engine.advance_to_ns(target)','        self.engine.advance_to_ns(target)')
edit(p,'                    self.engine.advance_to_ns(deadline_ns)\n                return records','                    self.engine.advance_to_ns(deadline_ns)\n                    self._last_time = deadline_ns\n                return records')
p=Path('src/inference_sim/execution/runner.py')
edit(p,'        self.tp_size = int(tp_size)','        self.tp_size = tp_size')
edit(p,'    # Planning\n    # ------------------------------------------------------------------ #','''    # Planning
    # ------------------------------------------------------------------ #

    def _validate_deployment(self) -> None:
        def fail(message: str, detail: str = "") -> None:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PLAN,
                                         "execution.deployment", message, detail)])
        from ..contracts import instance_id, gpu_id
        mapping = self.layout.instances.get(instance_id(self.instance.id))
        if mapping is None:
            fail("executor instance is absent from the layout", self.instance.id)
        if self.manager.clock is not self.clock or self.manager.layout is not self.layout:
            fail("executor, manager and layout must share the same context")
        p = self.instance.parallel
        gpus = tuple(gpu_id(e.node, gpu) for e in self.instance.placement for gpu in e.gpus)
        if (mapping.model, mapping.role, mapping.topology, mapping.tp, mapping.pp,
            mapping.ep, mapping.dp, mapping.gpus) != (self.instance.model, self.instance.role,
            self.instance.topology, p.tp, p.pp, p.ep, p.dp, gpus):
            fail("instance configuration differs from the validated layout")
        if self.model.id != mapping.model:
            fail("model does not belong to the executor instance")
        if p.ep != 1 or p.dp != 1:
            fail("EP/DP layer execution is not implemented; E supports TP-only execution")
        if (not isinstance(self.stage, int) or isinstance(self.stage, bool)
                or not 0 <= self.stage < p.pp):
            fail("stage outside the instance pipeline range", repr(self.stage))
        if (not isinstance(self.tp_size, int) or isinstance(self.tp_size, bool)
                or self.tp_size != mapping.tp):
            fail("TP size does not match the validated deployment", repr(self.tp_size))
        if self.model.num_layers % p.pp:
            fail("model layers are not divisible by PP")
        width = self.model.num_layers // p.pp
        if not self.layers or any(not isinstance(l, int) or isinstance(l, bool)
                or not self.stage * width <= l < (self.stage + 1) * width for l in self.layers):
            fail("layer outside the executor stage", repr(self.layers))
        if self.tp_size > 1:
            if not self.tp_group:
                fail("tensor parallelism requires a communication group")
            domain = self.layout.domain(self.tp_group)
            expected = tuple(r.rank for r in self.layout.instance_ranks(self.instance.id)
                             if r.pp == self.stage and r.ep == 0 and r.dp == 0)
            if (domain.kind != "tp" or domain.instance != mapping.instance
                    or domain.members != expected or len(domain.members) != self.tp_size):
                fail("TP communication group does not belong to this instance/stage", self.tp_group)
        elif self.tp_group is not None:
            domain = self.layout.domain(self.tp_group)
            if domain.instance != mapping.instance or domain.kind != "tp" or len(domain.members) != 1:
                fail("invalid singleton TP communication group", self.tp_group)

    def submit_vidur_batch(self, batch, *, batch_id_text: str | None = None,
                           stage_send=None) -> ExecutionPlan:
        """Read native Vidur Request/Batch data; request lifecycle is owned by G."""
        from .vidur_adapter import batch_spec
        return self.submit_batch(batch_spec(batch, stage=self.stage, id_text=batch_id_text),
                                 stage_send=stage_send)
''')
edit(p,'    ) -> ExecutionPlan:\n        if batch.stage != self.stage:','    ) -> ExecutionPlan:\n        self._validate_deployment()\n        if batch.stage != self.stage:')
edit(p,'        plan = build_layer_plan(','''        if stage_send is not None:
            source = self.layout.ranks.get(stage_send[0])
            if source is None or source.instance.value != self.instance.id or source.pp != self.stage:
                raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PLAN, "execution.send",
                                             "send source is not owned by this stage")])
        plan = build_layer_plan(''')
# Extract the native FIFO queue so both execution paths use the same mechanism.
newfile('vidur-alibabacloud/vidur/stage_queue.py','''"""Stage-local FIFO shared by native Vidur and the online layer executor.

Blocked entries retain submission order; pop_ready selects the earliest eligible
entry without allowing a blocked batch to stall independent batches.
"""


class StageQueue:
    def __init__(self):
        self._items = []

    def __len__(self):
        return len(self._items)

    def append(self, item):
        self._items.append(item)

    def pop(self, index=0):
        return self._items.pop(index)

    def pop_ready(self, predicate):
        for index, item in enumerate(self._items):
            if predicate(item):
                return self._items.pop(index)
        return None
''')
p=Path('vidur-alibabacloud/vidur/scheduler/replica_stage_scheduler/replica_stage_schduler.py')
edit(p,'from typing import Tuple','from typing import Tuple\nfrom vidur.stage_queue import StageQueue')
edit(p,'        self._batch_queue = []','        self._batch_queue = StageQueue()')
# Lazy exports preserve public imports while importing Request/Batch no longer
# starts the AICB cache (or loads the unused time predictor).
p=Path('vidur-alibabacloud/vidur/entities/__init__.py'); original=(sim/p).read_text()
edit(p,original,'''"""Public entities, imported on demand to avoid unrelated predictor side effects."""
from importlib import import_module

_MODULES = {
    "Batch": "batch", "BatchStage": "batch_stage", "Cluster": "cluster",
    "ExecutionTime": "execution_time", "Replica": "replica", "Request": "request",
    "Task": "task", "Node": "node", "Flow": "flow",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f"vidur.entities.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
''')
newfile('src/inference_sim/execution/vidur_adapter.py','''"""Native Vidur batch input and stage FIFO, without its time predictor.

The source bundled with this SimAI tree is reused in place. This adapter neither
creates request state nor calls Vidur's request/token lifecycle callbacks.
"""
from pathlib import Path
import sys
from ..contracts import Diagnostic, ErrorCode, SimulationError


def _enable_vidur():
    root = Path(__file__).resolve().parents[3] / "vidur-alibabacloud"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def stage_queue():
    _enable_vidur()
    from vidur.stage_queue import StageQueue
    return StageQueue()


def batch_spec(batch, *, stage, id_text=None):
    _enable_vidur()
    from vidur.entities import Batch, Request
    from .graph import BatchSpec
    def invalid(message):
        raise SimulationError([Diagnostic(code=ErrorCode.EXEC_INVALID_BATCH,
            path="execution.vidur_batch", message=message)])
    if not isinstance(batch, Batch):
        invalid("expected a native Vidur Batch")
    requests = tuple(batch.requests)
    counts = tuple(batch.num_tokens)
    if not requests or len(requests) != len(counts):
        invalid("Vidur batch requests and token counts must have equal nonzero length")
    if any(not isinstance(r, Request) for r in requests):
        invalid("Vidur batch contains an invalid Request")
    if len({r.id for r in requests}) != len(requests):
        invalid("Vidur batch contains duplicate Request identities")
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in counts):
        invalid("Vidur token counts must be positive integers")
    if sum(counts) != batch.total_num_tokens:
        invalid("Vidur cached total differs from its token counts")
    phases = {"decode" if r.is_prefill_complete else "prefill" for r in requests}
    if len(phases) != 1:
        invalid("mixed prefill/decode batches are not supported in stage E")
    for request, count in zip(requests, counts):
        if request.completed or (not request.is_prefill_complete and count >
                request.num_prefill_tokens - request.num_processed_tokens):
            invalid("Vidur token count exceeds the remaining request work")
        if request.is_prefill_complete and count != 1:
            invalid("stage E decode batches execute one token per request")
    return BatchSpec(id=id_text or f"vidur/{batch.replica_id}/{batch.id}", stage=stage,
                     tokens=sum(counts), phase=next(iter(phases)),
                     vidur_batch_id=batch.id, vidur_request_ids=tuple(r.id for r in requests),
                     vidur_num_tokens=counts)
''')
p=Path('src/inference_sim/execution/graph.py')
edit(p,'    request: Identity | None = None','''    request: Identity | None = None
    vidur_batch_id: int | None = None
    vidur_request_ids: tuple[int, ...] = ()
    vidur_num_tokens: tuple[int, ...] = ()''')
edit(p,'        return document\n\n\n@dataclass(frozen=True)\nclass Segment:', '''        if self.vidur_batch_id is not None:
            document["vidur"] = {"batch_id": self.vidur_batch_id,
                "request_ids": list(self.vidur_request_ids), "num_tokens": list(self.vidur_num_tokens)}
        return document


@dataclass(frozen=True)
class Segment:''')
p=Path('src/inference_sim/execution/runner.py')
edit(p,'        self._plans: list[ExecutionPlan] = []','''        from .vidur_adapter import stage_queue
        self._ready_queue = stage_queue()
        self._plans: list[ExecutionPlan] = []''')
edit(p,'            self._order.append(node)','            self._order.append(node)\n            self._ready_queue.append(node)')
text=(sim/p).read_text(); start=text.index('    def _dispatch(self) -> None:'); end=text.index('    def _start(',start)
edit(p,text[start:end],'''    def _dispatch(self) -> None:
        def eligible(node):
            return (node.state == "pending" and self._deps_done(node)
                    and (not node.segment.is_compute or self._compute_available()))
        while True:
            node = self._ready_queue.pop_ready(eligible)
            if node is None:
                return
            self._start(node)

''')
print('Applied execution deployment validation and native Vidur batch/FIFO adapter')
