from pathlib import Path
import shutil
sim=Path('/home/s223/m0nesy/Inference/simulation'); run=sim/'tests/2026-11-17_19-29-46'
def edit(rel,old,new):
 p=sim/rel; t=p.read_text(); assert t.count(old)==1,(str(rel),old[:65],t.count(old)); b=run/'inputs/before'/rel; b.parent.mkdir(parents=True,exist_ok=True)
 if not b.exists(): shutil.copy2(p,b)
 p.write_text(t.replace(old,new))
p=Path('src/inference_sim/bridge/engine.py')
edit(p,'        _integer(src, 0, self.device_count - 1, "fs_flow_submit", "src")','        _integer(src, 0, (1 << 32) - 1, "fs_flow_submit", "src")')
edit(p,'        _integer(dst, 0, self.device_count - 1, "fs_flow_submit", "dst")','        _integer(dst, 0, (1 << 32) - 1, "fs_flow_submit", "dst")')
p=Path('SimCCL/src/mock/v2.30/MockNcclGroup.h')
text=(sim/p).read_text(); start=text.index('     private:\n') if '     private:\n' in text else text.index('    private:\n')
# Insert an accessor in the public section, directly before the class private block.
old=text[start:start+len('     private:\n')] if text[start:].startswith('     private:\n') else '    private:\n'
edit(p,old,'''      // Online planner provenance; reuses the exact native cache/selection path.
      const ncclInfo* getPlanInfo(GroupType type, int rank, AstraSim::ComType op,
                                  uint64_t bytes) {
        return get_algo_proto_info(type, rank, op, bytes);
      }
'''+old)
p=Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/plan.cc')
text=(sim/p).read_text(); start=text.index('    // Read this operation'); end=text.index('    const size_t flow_count',start)
edit(p,text[start:end],'''    // Query the native selection/cache path even when CSV dumping is disabled.
    const auto* info = plan->group->getPlanInfo(group_type, 0, com_type, bytes);
    if (info == nullptr) {
      return fail(SC_ERR_INTERNAL, "sc_plan_collective: missing operation metadata");
    }
    const int32_t algorithm = info->algorithm;
    const int32_t protocol = info->protocol;

''')
p=Path('src/inference_sim/execution/runner.py')
edit(p,'        return plan\n\n    # ------------------------------------------------------------------ #\n    # Dispatch','''        if self._dispatched:
            self.clock.schedule_at(self.clock.now_ns(), event_class=EventClass.DECIDE,
                                   callback=self._dispatch)
        return plan

    # ------------------------------------------------------------------ #
    # Dispatch''')
edit(p,'    EventKind,\n    Identity,','    EventKind,\n    EventClass,\n    Identity,')
p=Path('src/inference_sim/execution/graph.py')
edit(p,'from .profile import INT64_MAX, LinearComputeProfile','from .profile import INT64_MAX, LinearComputeProfile\nfrom ..communication.planner import MAX_COLLECTIVE_BYTES')
edit(p,'    payload = collective_bytes(model.hidden_size, batch.tokens, model.dtype) if tp_size > 1 else 0','''    payload = collective_bytes(model.hidden_size, batch.tokens, model.dtype) if tp_size > 1 else 0
    if payload > MAX_COLLECTIVE_BYTES:
        raise SimulationError([_diag(ErrorCode.EXEC_OVERFLOW, "plan.collective_bytes",
                                     "payload exceeds supported SimCCL int32 range", str(payload))])''')
edit(p,'        if send_bytes <= 0 or send_bytes > INT64_MAX:','        if not isinstance(send_bytes, int) or isinstance(send_bytes, bool) or not 0 < send_bytes <= (1 << 53):')
# The API exposes uint32 counts, while the actual Topology constructor uses int.
p=Path('astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.cc')
edit(p,'      config->npu_count > config->device_count) {','      config->npu_count > config->device_count || config->device_count > 2147483647u) {')
print('Completed native provenance accessor, early payload checks and dynamic-batch dispatch')
