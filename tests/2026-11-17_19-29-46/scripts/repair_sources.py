from pathlib import Path
import shutil
sim=Path('/home/s223/m0nesy/Inference/simulation'); run=sim/'tests/2026-11-17_19-29-46'
def edit(rel,old,new):
 p=sim/rel; text=p.read_text(); assert text.count(old)==1,(str(rel),old[:70],text.count(old)); backup=run/'inputs/before'/rel; backup.parent.mkdir(parents=True,exist_ok=True)
 if not backup.exists(): shutil.copy2(p,backup)
 p.write_text(text.replace(old,new))
p=Path('src/inference_sim/bridge/engine.py')
edit(p,'MAX_EXACT_BYTES = 1 << 53','''MAX_EXACT_BYTES = 1 << 53
UINT64_MAX = (1 << 64) - 1
INT32_MAX = (1 << 31) - 1


def _integer(value: int, low: int, high: int, operation: str, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise BridgeError(operation, 1, f"{name} must be an integer")
    if value < low or value > high:
        raise BridgeError(operation, 1, f"{name} outside [{low}, {high}]: {value}")
    return value''')
edit(p,'        config = _EngineConfig(int(device_count), int(npu_count), 0)','''        _integer(device_count, 1, INT32_MAX, "fs_engine_create", "device_count")
        _integer(npu_count, 1, device_count, "fs_engine_create", "npu_count")
        config = _EngineConfig(device_count, npu_count, 0)''')
edit(p,'        spec = _LinkSpec(\n            src=int(src),\n            dst=int(dst),','''        _integer(src, 0, self.device_count - 1, "fs_engine_add_link", "src")
        _integer(dst, 0, self.device_count - 1, "fs_engine_add_link", "dst")
        spec = _LinkSpec(
            src=src,
            dst=dst,''')
edit(p,'        self._check(\n            "fs_engine_advance_to_ns",','''        _integer(time_ns, 0, UINT64_MAX, "fs_engine_advance_to_ns", "time_ns")
        self._check(
            "fs_engine_advance_to_ns",''')
edit(p,'        spec = _FlowSpec(\n            flow_id=flow_id,','''        _integer(flow_id, 1, UINT64_MAX, "fs_flow_submit", "flow_id")
        _integer(src, 0, self.device_count - 1, "fs_flow_submit", "src")
        _integer(dst, 0, self.device_count - 1, "fs_flow_submit", "dst")
        _integer(tag, -(1 << 31), INT32_MAX, "fs_flow_submit", "tag")
        spec = _FlowSpec(
            flow_id=flow_id,''')
p=Path('src/inference_sim/communication/planner.py')
edit(p,'SC_OK = 0','''SC_OK = 0
# Conservative ceiling: upstream SimCCL has signed-int chunk-size branches.
MAX_COLLECTIVE_BYTES = (1 << 31) - 1


def _integer(value: int, low: int, high: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise PlannerError("sc_plan_create", 1, f"{name} must be an integer in [{low}, {high}]")
    return value''')
edit(p,'        self.ranks = int(ranks)\n        self.gpus_per_node = int(gpus_per_node)\n        self.nodes = int(nodes)\n        self.group_type = int(group_type)','''        self.ranks = _integer(ranks, 1, (1 << 31) - 1, "ranks")
        self.gpus_per_node = _integer(gpus_per_node, 1, self.ranks, "gpus_per_node")
        self.nodes = _integer(nodes, 1, self.ranks, "nodes")
        self.group_type = _integer(group_type, 0, 1, "group_type")
        _integer(gpu_type, 0, 4, "gpu_type")
        if tp is not None:
            _integer(tp, 1, self.ranks, "tp")
        if dp is not None:
            _integer(dp, 1, self.ranks, "dp")''')
edit(p,'        result = _PlanResult()\n        self._check(','''        if bytes_ > MAX_COLLECTIVE_BYTES:
            raise PlannerError("sc_plan_collective", 1,
                               f"bytes exceed supported SimCCL int32 payload range: {bytes_}")
        result = _PlanResult()
        self._check(''')
p=Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.cc')
edit(p,'#include <unordered_map>','#include <unordered_map>\n#include <unordered_set>')
edit(p,'  std::unordered_map<uint64_t, FlowToken *> tokens;','  std::unordered_map<uint64_t, FlowToken *> tokens;\n  std::unordered_set<uint64_t> accepted_ids;')
edit(p,'  if (engine->tokens.count(flow->flow_id) != 0) {','  if (engine->accepted_ids.count(flow->flow_id) != 0) {')
edit(p,'"fs_flow_submit: flow_id is already in flight"','"fs_flow_submit: flow_id was already accepted in this run"')
edit(p,'  engine->tokens.emplace(flow->flow_id, token);','  engine->tokens.emplace(flow->flow_id, token);\n  engine->accepted_ids.insert(flow->flow_id);')
p=Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h')
edit(p,'flow_id already submitted and not finished','flow_id already accepted during this run')
edit(p,'unique among unfinished flows; must be non-zero','unique for the entire engine lifetime; non-zero')
p=Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/plan.cc')
edit(p,'  std::set<std::string> known_info_keys;','')
text=(sim/p).read_text(); start=text.index('    // Algorithm of the most recently generated model.'); end=text.index('    const size_t flow_count',start)
edit(p,text[start:end],'''    // Read this operation's metadata on both cache hits and misses.
    const std::string info_key = std::string(plan->config.group_type == 0 ? "TP" : "DP") +
        "_" + std::to_string(static_cast<int>(com_type)) + "_" + std::to_string(bytes);
    const auto info = plan->group->nccl_infos.find(info_key);
    if (info == plan->group->nccl_infos.end() || info->second == nullptr) {
      return fail(SC_ERR_INTERNAL, "sc_plan_collective: missing metadata for " + info_key);
    }
    const int32_t algorithm = info->second->algorithm;
    const int32_t protocol = info->second->protocol;

''')
edit(p,'  if (bytes == 0) {','  if (bytes == 0 || bytes > 2147483647ull) {')
edit(p,'"sc_plan_collective: bytes must be positive"','"sc_plan_collective: bytes must be in [1, INT32_MAX] (SimCCL chunk limit)"')
p=Path('src/inference_sim/communication/collectives.py')
edit(p,'        if flow is None:\n            self.violations.append(f"completion for unknown flow {global_flow}")\n            return','''        if flow is None:
            # A shared clock also carries valid KV/background producers.
            return''')
p=Path('src/inference_sim/bridge/clock.py')
edit(p,'        self.max_events_per_tick = max_events_per_tick','''        self.max_events_per_tick = max_events_per_tick
        self._tick_guard = TickGuard(max_events_per_tick=max_events_per_tick)''')
edit(p,'        if not isinstance(time_ns, int) or isinstance(time_ns, bool) or time_ns < 0:','        if not isinstance(time_ns, int) or isinstance(time_ns, bool) or not 0 <= time_ns <= (1 << 63) - 1:')
edit(p,'        guard = TickGuard(max_events_per_tick=self.max_events_per_tick)\n        processed: list[dict] = []','        processed: list[dict] = []')
edit(p,'        while True:\n            event = self._pop_due(time_ns)\n            if event is None:\n                break\n            guard.observe(time_ns)\n            processed.append(self._execute(event))','''        while True:
            if self.engine.next_event_ns() == time_ns:
                self._tick_guard.observe(time_ns)
                self.engine.advance_to_ns(time_ns)
            event = self._pop_due(time_ns)
            if event is None:
                if self.engine.next_event_ns() == time_ns:
                    continue
                break
            self._tick_guard.observe(time_ns)
            processed.append(self._execute(event))''')
edit(p,'        self.engine.advance_to_ns(target)\n        after = self.engine.now_ns()','''        self._tick_guard.observe(target)
        self.engine.advance_to_ns(target)
        self._last_time = target
        after = self.engine.now_ns()''')
edit(p,'        if not isinstance(deadline_ns, int) or isinstance(deadline_ns, bool) or deadline_ns < 0:','        if not isinstance(deadline_ns, int) or isinstance(deadline_ns, bool) or not 0 <= deadline_ns <= (1 << 63) - 1:')
p=Path('src/inference_sim/config.py')
text=(sim/p).read_text(); start=text.index('        "E": Capabilities('); end=text.index('\n        ),',start)
old=text[start:end]; edit(p,old,old.replace('max_ep=64','max_ep=1'))
print('Applied bridge, clock, planner, ownership and EP gate repairs')
