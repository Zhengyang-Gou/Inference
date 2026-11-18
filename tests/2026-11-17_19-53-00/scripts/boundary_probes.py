
import sys,json,time,traceback,importlib.util,hashlib,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path('/home/s223/m0nesy/Inference'); sim=root/'simulation'; run=sim/'tests/2026-11-17_19-53-00'
sys.path.insert(0,str(sim/'src'))
from inference_sim.bridge import FlowEngine,UnifiedClock
from inference_sim.contracts import EventKind,EventClass
from inference_sim.communication import SimCclPlanner
from inference_sim.execution import StageExecutor,BatchSpec
from inference_sim.metrics.source_manifest import build_source_manifest
build=sim/'tests/2026-11-17_19-40-39/build/flowsim'
bridge=build/'simai_flowsim/libflowsim_bridge.so'; planlib=build/'simai_flowsim/libsimccl_plan.so'
fixture=sim/'tests/2026-11-17_18-57-00/scripts/run_stage_e.py'
spec=importlib.util.spec_from_file_location('stage_e_fixtures',fixture); e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
env=e.Env(run,build)
def write(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=str)+'\n')
def engine():
 eng=FlowEngine(bridge,device_count=2,npu_count=2); eng.add_link(0,1,bandwidth_gbps=8,latency_us=0); eng.start(); return eng
cases=[
 ('P01','B','Time beyond uint64 must reject before conversion'),
 ('P02','B','Endpoint beyond uint32 must reject instead of aliasing GPU 0'),
 ('P03','B','Flow identity beyond uint64 must reject rather than change callback identity'),
 ('P04','B','Completed flow identity may not be reused within one run'),
 ('P05','D','A legal non-collective flow must not contaminate manager violations'),
 ('P06','E','Executor TP must match the validated deployment'),
 ('P07','E','Executor must reject a TP group owned by another instance'),
 ('P08','D','Repeated identical collective plans must retain algorithm/protocol metadata'),
 ('P09','D','Collective bytes beyond uint64 must reject rather than wrap'),
 ('P10','B','Same-tick zero-latency completion created in READY must settle before DECIDE')]
write(run/'inputs/boundary_plan.json',[{'case_id':i,'stage':s,'expected':d,'mandatory':True,'tolerance':0} for i,s,d in cases])
results=[]
def run_case(cid,fn):
 start=time.perf_counter()
 try:
  passed,obs=fn(); row={'case_id':cid,'executed':True,'status':'passed' if passed else 'failed','observation':obs}
 except Exception as exc: row={'case_id':cid,'executed':True,'status':'error','exception':repr(exc),'traceback':traceback.format_exc()}
 row['wall_clock_s']=time.perf_counter()-start; results.append(row); write(run/'results/boundary_results.json',results); print(json.dumps(row,default=str),flush=True)
def p01():
 with engine() as eng:
  try: eng.advance_to_ns((1<<64)+7)
  except Exception as exc: return True,{'rejected':repr(exc)}
  return False,{'requested':(1<<64)+7,'actual_time_ns':eng.now_ns()}
def p02():
 with engine() as eng:
  try: eng.submit_flow(1,1<<32,1,8)
  except Exception as exc: return True,{'rejected':repr(exc)}
  UnifiedClock(eng).drain(); return False,{'requested_src':1<<32,'stats':eng.stats(),'callbacks':eng.ledger.records}
def p03():
 with engine() as eng:
  try: eng.submit_flow((1<<64)+7,0,1,8)
  except Exception as exc: return True,{'rejected':repr(exc)}
  UnifiedClock(eng).drain(); return False,{'submitted_identity':(1<<64)+7,'callbacks':eng.ledger.records}
def p04():
 with engine() as eng:
  clock=UnifiedClock(eng); clock.submit_flow(1,0,1,8); clock.drain()
  try: clock.submit_flow(1,0,1,8)
  except Exception as exc: return True,{'rejected':repr(exc)}
  clock.drain(); return False,{'ledger':eng.ledger.summary(),'stats':eng.stats()}
def p05():
 bundle,layout=env.layout_for('probe-p05',gpus=4,tp=2)
 with e.runtime(env,layout,flow_start=100) as rt:
  rt.submit_competitor(1,'node0/gpu0','node0/gpu1',1024)
  op=rt.manager.submit('p0/tp/dp0-pp0-ep0','allreduce',1024); rt.clock.drain()
  return not rt.manager.violations,{'operation_state':op.state,'manager_stats':rt.manager.stats(),'engine_stats':rt.engine.stats()}
def p06():
 bundle,layout=env.layout_for('probe-p06',gpus=4,tp=2)
 with e.runtime(env,layout) as rt:
  try:
   ex=e.executor(rt,bundle,instance_id_text='p0',layers=[0],tp=1); ex.submit_batch(BatchSpec('mismatch-tp',0,1)); ex.run()
  except Exception as exc: return True,{'rejected':repr(exc)}
  report=ex.report().to_document(); write(run/'results/p06_report.json',report)
  return False,{'deployment_tp':bundle.instance('p0').parallel.tp,'supplied_tp':1,'operations':len(report['operations']),'finish_ns':report['totals']['finish_ns']}
def p07():
 bundle,layout=env.layout_for('probe-p07',gpus=4,tp=2)
 with e.runtime(env,layout) as rt:
  ins=bundle.instance('p0')
  try:
   ex=StageExecutor(clock=rt.clock,layout=layout,manager=rt.manager,instance=ins,model=bundle.model(ins.model),stage=0,layers=[0],profile=e.PROFILE,tp_size=2,tp_group='d0/tp/dp0-pp0-ep0')
   ex.submit_batch(BatchSpec('foreign-group',0,1)); ex.run()
  except Exception as exc: return True,{'rejected':repr(exc)}
  report=ex.report().to_document(); write(run/'results/p07_report.json',report)
  return False,{'executor_instance':'p0','operation_groups':[o['group'] for o in report['operations']],'flow_gpus':[[f['src_gpu'],f['dst_gpu']] for o in report['operations'] for f in o['flows']]}
def p08():
 with SimCclPlanner(planlib,ranks=2,gpus_per_node=2,nodes=1,group_type=0) as planner:
  plans=[planner.plan('allreduce',1024) for _ in range(2)]
  obs=[{'algorithm':p.algorithm,'protocol':p.protocol,'flows':len(p.flows)} for p in plans]
  return obs[0]==obs[1],obs
def p09():
 with SimCclPlanner(planlib,ranks=2,gpus_per_node=2,nodes=1,group_type=0) as planner:
  try: p=planner.plan('allreduce',(1<<64)+1024)
  except Exception as exc: return True,{'rejected':repr(exc)}
  return False,{'requested_bytes':p.bytes,'planned_flow_bytes':sum(f.bytes for f in p.flows),'flows':len(p.flows)}
def p10():
 with engine() as eng:
  clock=UnifiedClock(eng); seen=[]
  clock.schedule_at(0,EventKind.REQUEST_ARRIVAL,callback=lambda:clock.submit_flow(1,0,0,0))
  clock.schedule_at(0,event_class=EventClass.DECIDE,callback=lambda:seen.append(eng.ledger.count_of(1)))
  clock.drain(); write(run/'results/p10_steps.json',clock.step_documents())
  return seen==[1],{'callbacks_seen_at_decide':seen,'final_callbacks':eng.ledger.count_of(1),'steps':clock.step_documents()}
started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
for cid,fn in [('P01',p01),('P02',p02),('P03',p03),('P04',p04),('P05',p05),('P06',p06),('P07',p07),('P08',p08),('P09',p09),('P10',p10)]: run_case(cid,fn)
paths=[]
for folder in [sim/'src/inference_sim',sim/'astra-sim-alibabacloud/astra-sim/network_frontend/flowsim',sim/'SimCCL',sim/'configs',sim/'profiles',sim/'vidur-alibabacloud/vidur']:
 paths += [p.relative_to(root) for p in folder.rglob('*') if p.is_file() and p.suffix in ['.py','.h','.hh','.hpp','.cc','.cpp','.cmake','.txt','.yaml','.json'] and '__pycache__' not in p.parts and 'build' not in p.parts]
paths += [Path('simulation/astra-sim-alibabacloud/CMakeLists.txt'),Path('simulation/scripts/build_flowsim.sh'),Path('simulation/scripts/build.sh'),Path('simulation/astra-sim-alibabacloud/astra-sim/system/Sys.cc'),Path('simulation/astra-sim-alibabacloud/astra-sim/system/AstraNetworkAPI.hh')]
manifest=build_source_manifest(repo=root,source_paths=paths,notes=['Independent reacceptance includes compiled flowSim/SimCCL sources, Python, templates, and profiles; no functional source changes made.'])
manifest['simai_head']=subprocess.check_output(['git','-C',str(sim),'rev-parse','HEAD'],text=True).strip()
manifest['simai_submodules']=subprocess.check_output(['git','-C',str(sim),'submodule','status'],text=True)
manifest['binary_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [bridge,planlib]}
write(run/'source_manifest.json',manifest)
write(run/'results/boundary_summary.json',{'started_at':started,'finished_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'planned':len(cases),'executed':len(results),'passed':sum(r['status']=='passed' for r in results),'failed':sum(r['status']=='failed' for r in results),'errors':sum(r['status']=='error' for r in results),'skipped':0,'not_executed':0})
