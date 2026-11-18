import sys,os,json,time,traceback,importlib.util,dataclasses
from pathlib import Path
run=Path(__file__).resolve().parents[1]; sim=run.parents[1]; root=sim.parent
sys.path.insert(0,str(sim/'src'))
from inference_sim.bridge import FlowEngine, UnifiedClock, BridgeError
from inference_sim.communication import SimCclPlanner, PlannerError
from inference_sim.communication.planner import MAX_COLLECTIVE_BYTES
from inference_sim.contracts import EventClass, EventKind, SimulationError
from inference_sim.execution import BatchSpec, StageExecutor
from inference_sim.config import load_scenario
from inference_sim.cluster import build_layout
build=sim/'tests/2026-11-17_19-40-39/build/flowsim'; lib=build/'simai_flowsim/libflowsim_bridge.so'; planlib=build/'simai_flowsim/libsimccl_plan.so'
spec=importlib.util.spec_from_file_location('e_fixtures',sim/'tests/2026-11-17_18-57-00/scripts/run_stage_e.py'); e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e); env=e.Env(run,build)
CASES=[]; results=[]
def add(name,purpose,fn): CASES.append((name,purpose,fn))
def require_error(fn,kind,code=None):
 try: fn()
 except kind as exc:
  if code is not None:
   actual=exc.code if isinstance(exc,(BridgeError,PlannerError)) else [d.code.value for d in exc.diagnostics]
   assert actual==code or isinstance(actual,list) and code in actual,(code,actual)
  return exc.as_dict() if hasattr(exc,'as_dict') else str(exc)
 raise AssertionError('expected error was not raised')
def engine():
 eng=FlowEngine(lib,device_count=2,npu_count=2); eng.add_link(0,1,bandwidth_gbps=8,latency_us=0); eng.start(); return eng
def bad_flow(field,value):
 with engine() as eng:
  kw=dict(flow_id=1,src=0,dst=1,bytes_=8,tag=0); kw[field]=value
  error=require_error(lambda:eng.submit_flow(**kw),BridgeError)
  assert eng.stats()['submitted']==eng.stats()['completed']==0
  return {'error':error,'submitted':0}
for field,values in {
 'flow_id':[0,-1,True,1.5,1<<64],
 'src':[-1,True,1.5,1<<32,9],
 'dst':[-1,True,1<<32],
 'bytes_':[-1,True,1.5,(1<<53)+1],
 'tag':[True,1.5,-(1<<31)-1,1<<31],
}.items():
 for i,value in enumerate(values): add(f'wire_{field}_{i}',f'Reject {field}={value!r} before acceptance',lambda f=field,v=value:bad_flow(f,v))
def bad_time(value):
 with engine() as eng:
  error=require_error(lambda:eng.advance_to_ns(value),BridgeError)
  assert eng.now_ns()==0; return {'error':error,'clock_ns':0}
for i,value in enumerate([-1,True,1.5,'7',1<<64]): add(f'time_{i}','Reject invalid engine time without changing clock',lambda v=value:bad_time(v))
def bounds():
 with engine() as eng:
  clock=UnifiedClock(eng)
  eng.submit_flow((1<<64)-1,0,1,8,tag=(1<<31)-1)
  eng.submit_flow(1,0,1,8,tag=-(1<<31))
  clock.drain()
  assert eng.ledger.flow_ids==(1,(1<<64)-1) and not eng.ledger.duplicates
  assert eng.stats()['submitted']==eng.stats()['completed']==2
  return {'callbacks':eng.ledger.records,'stats':eng.stats()}
add('wire_exact_bounds','Preserve uint64 flow identity and both int32 tag bounds',bounds)
def time_bound():
 with engine() as eng:
  eng.advance_to_ns((1<<64)-1); assert eng.now_ns()==(1<<64)-1
  return {'clock_ns':eng.now_ns()}
add('time_uint64_max','Low-level empty engine preserves exact uint64 maximum',time_bound)
def byte_bound():
 eng=engine(); eng.submit_flow(1,0,1,1<<53); assert eng.stats()['bytes_submitted']==1<<53
 stats=eng.destroy(); assert stats['aborted']==1 and stats['completed']==0
 return {'destroy_stats':stats,'reason':'Intentional unfinished-boundary test; no completion is claimed.'}
add('bytes_exact_bound','Accept exactly 2^53 bytes and explicitly account intentional abort',byte_bound)
def bad_create(values):
 return require_error(lambda:FlowEngine(lib,**values),BridgeError)
for i,values in enumerate([{'device_count':True,'npu_count':1},{'device_count':1<<32,'npu_count':1},{'device_count':2,'npu_count':3},{'device_count':0,'npu_count':0}]):
 add(f'engine_config_{i}','Reject invalid device counts without allocating a context',lambda v=values:bad_create(v))
def planner_bad(value):
 with SimCclPlanner(planlib,ranks=2,gpus_per_node=2,nodes=1,group_type=0) as planner:
  return require_error(lambda:planner.plan('allreduce',value),PlannerError,'SC_ERR_ARGUMENT')
for i,value in enumerate([-1,True,1.5,0,MAX_COLLECTIVE_BYTES+1,(1<<64)+1024]):
 add(f'planner_payload_{i}','Reject invalid or unsupported collective payload',lambda v=value:planner_bad(v))
def planner_config():
 return require_error(lambda:SimCclPlanner(planlib,ranks=(1<<32)+2,gpus_per_node=2,nodes=1,group_type=0),PlannerError,'SC_ERR_ARGUMENT')
add('planner_config_wrap','Reject planner group count that would alias two ranks',planner_config)
def repeated_plans():
 with SimCclPlanner(planlib,ranks=2,gpus_per_node=2,nodes=1,group_type=0) as planner:
  records=[]
  for op in ['allreduce','allgather','reducescatter','alltoall']:
   plans=[planner.plan(op,n) for n in [1024,2048,1024]]
   assert plans[0].algorithm==plans[2].algorithm>=0
   assert plans[0].protocol==plans[2].protocol>=0
   assert [(f.src,f.dst,f.bytes) for f in plans[0].flows]==[(f.src,f.dst,f.bytes) for f in plans[2].flows]
   records.append({'op':op,'algorithms':[p.algorithm for p in plans],'protocols':[p.protocol for p in plans],'flow_counts':[len(p.flows) for p in plans]})
  return records
add('planner_interleaved_cache','Retain provenance when operation and payload cache keys interleave',repeated_plans)
def same_tick_decide():
 with engine() as eng:
  clock=UnifiedClock(eng); seen=[]
  clock.schedule_at(0,event_class=EventClass.DECIDE,callback=lambda:clock.submit_flow(1,0,0,0))
  clock.schedule_at(0,event_class=EventClass.DECIDE,callback=lambda:seen.append(eng.ledger.count_of(1)))
  clock.drain(); assert seen==[1]
  return {'seen':seen,'steps':clock.step_documents()}
add('clock_decide_fixpoint','A DECIDE-produced local completion settles before the next DECIDE',same_tick_decide)
def same_tick_loop():
 with engine() as eng:
  clock=UnifiedClock(eng,max_events_per_tick=8); next_id=[0]
  def again(*args):
   next_id[0]+=1; clock.submit_flow(next_id[0],0,0,0)
  clock.add_flow_completion_hook(again); clock.schedule_at(0,event_class=EventClass.DECIDE,callback=again)
  error=require_error(lambda:clock.run(max_steps=100),SimulationError,'CONTRACT_CAUSAL_LOOP')
  assert eng.now_ns()==0 and next_id[0]<=9
  return {'error':error,'submissions':eng.stats()['submitted'],'clock_ns':0}
add('clock_cross_queue_loop','Bound a zero-time loop alternating Python and network queues',same_tick_loop)
def invalid_clock_time():
 with engine() as eng:
  clock=UnifiedClock(eng); error=require_error(lambda:clock.schedule_at(1<<63),SimulationError,'CONTRACT_INVALID_VALUE')
  assert clock.pending_python==0; return {'error':error}
add('clock_int64_limit','Reject Python events beyond signed-int64 before enqueueing',invalid_clock_time)
def invalid_executor(which):
 bundle,layout=env.layout_for('extended-'+which,gpus=4,tp=2)
 with e.runtime(env,layout) as rt:
  instance=bundle.instance('p0'); kw=dict(clock=rt.clock,layout=layout,manager=rt.manager,instance=instance,model=bundle.model(instance.model),stage=0,layers=[0],profile=e.PROFILE,tp_size=2,tp_group='p0/tp/dp0-pp0-ep0')
  if which=='stage': kw['stage']=1
  if which=='layer': kw['layers']=[32]
  if which=='negative_layer': kw['layers']=[-1]
  if which=='boolean_layer': kw['layers']=[True]
  if which=='string_layer': kw['layers']=['0']
  if which=='model': kw['model']=dataclasses.replace(kw['model'],id='wrong-model')
  if which=='tp_boolean': kw['tp_size']=True
  if which=='instance': kw['instance']=dataclasses.replace(instance,role='decode')
  ex=StageExecutor(**kw)
  error=require_error(lambda:ex.submit_batch(BatchSpec('invalid',kw['stage'],1)),SimulationError,'EXEC_INVALID_PLAN')
  assert rt.engine.stats()['submitted']==0 and not ex.report().plans
  return {'error':error,'submitted':0}
for which in ['stage','layer','negative_layer','boolean_layer','string_layer','model','tp_boolean','instance']:
 add('executor_'+which,'Reject deployment mismatch before accepting a plan or submitting flows',lambda w=which:invalid_executor(w))
def ep_reject():
 dep=e.tp2_deployment()
 for inst in dep['instances']: inst['parallel']={'tp':1,'pp':1,'ep':2,'dp':1}
 path=env.scenario('ep-execution-rejected',topology=e.single_node_topology(4),deployment=dep)
 config_error=require_error(lambda:load_scenario(path,stage='E'),SimulationError,'CONFIG_UNSUPPORTED_FEATURE')
 bundle=load_scenario(path,stage='E',validate_supported=False); layout=build_layout(bundle)
 with e.runtime(env,layout) as rt:
  ex=e.executor(rt,bundle,instance_id_text='p0',layers=[0],tp=1)
  error=require_error(lambda:ex.submit_batch(BatchSpec('ep',0,1)),SimulationError,'EXEC_INVALID_PLAN')
  assert rt.engine.stats()['submitted']==0
  return {'config_error':config_error,'executor_error':error,'mapping_ranks':len(layout.ranks)}
add('ep_explicit_rejection','Reject EP execution at loader and executor while retaining C mapping',ep_reject)
def dynamic_batch():
 bundle,layout=env.layout_for('dynamic-batch',gpus=2,tp=1)
 with e.runtime(env,layout) as rt:
  ex=e.executor(rt,bundle,instance_id_text='p0',layers=[0],tp=1)
  ex.submit_batch(BatchSpec('first',0,1))
  rt.clock.schedule_at(10000,callback=lambda:ex.submit_batch(BatchSpec('arrived',0,1)))
  ex.run(); report=ex.report().to_document()
  assert not ex.pending() and report['totals']['finish_ns']==13000
  return {'finish_ns':13000,'segments':report['segments']}
add('dynamic_batch','Dispatch a batch arriving after the previous batch fully drained',dynamic_batch)
def native_batch(phase='prefill'):
 from inference_sim.execution.vidur_adapter import _enable_vidur
 _enable_vidur()
 from vidur.entities import Request,Batch
 requests=[Request(0,8,4),Request(0,4,4)]
 if phase=='decode':
  for req in requests: req.on_batch_schedule(0); req.on_batch_end(1,req.num_prefill_tokens)
 counts=[8,4] if phase=='prefill' else [1,1]
 batch=Batch(0,requests,counts)
 before=[(r.num_processed_tokens,r.scheduled,r.completed,r.request_type) for r in requests]
 bundle,layout=env.layout_for('vidur-'+phase,gpus=2,tp=1)
 with e.runtime(env,layout) as rt:
  ex=e.executor(rt,bundle,instance_id_text='p0',layers=[0],tp=1,profile=e.SCALED_PROFILE)
  plan=ex.submit_vidur_batch(batch); ex.run(); report=ex.report().to_document()
  expected=3000+750*sum(counts)
  assert report['totals']['finish_ns']==expected and plan.batch.tokens==sum(counts)
  assert plan.batch.vidur_request_ids==tuple(r.id for r in requests)
  assert plan.batch.vidur_num_tokens==tuple(counts)
  assert before==[(r.num_processed_tokens,r.scheduled,r.completed,r.request_type) for r in requests]
  assert 'vidur.entities.execution_time' not in sys.modules
  return {'phase':phase,'native_batch':batch.id,'request_ids':batch.request_ids,'counts':counts,'expected_ns':expected,'report':report,'request_state_unchanged':True,'predictor_imported':False}
add('vidur_prefill_batch','Execute actual native multi-request Prefill batch with pure-compute timing',native_batch)
add('vidur_decode_batch','Execute actual native Decode batch without modifying request lifecycle',lambda:native_batch('decode'))
def malformed_vidur(which):
 from inference_sim.execution.vidur_adapter import _enable_vidur,batch_spec
 _enable_vidur(); from vidur.entities import Request,Batch
 req=Request(0,8,4)
 if which=='duplicate': batch=Batch(0,[req,req],[4,4])
 if which=='length': batch=Batch(0,[req],[4,4])
 if which=='boolean': batch=Batch(0,[req],[True])
 if which=='remaining': batch=Batch(0,[req],[9])
 if which=='mixed':
  decoded=Request(0,8,4); decoded.on_batch_schedule(0); decoded.on_batch_end(1,8)
  batch=Batch(0,[req,decoded],[8,1])
 return require_error(lambda:batch_spec(batch,stage=0),SimulationError,'EXEC_INVALID_BATCH')
for which in ['duplicate','length','boolean','remaining','mixed']:
 add('vidur_invalid_'+which,'Reject malformed native batch explicitly',lambda w=which:malformed_vidur(w))
def fifo_shared():
 from inference_sim.execution.vidur_adapter import stage_queue
 queue=stage_queue(); queue.append('blocked'); queue.append('ready'); queue.append('later')
 assert queue.pop_ready(lambda x:x!='blocked')=='ready'
 assert queue.pop(0)=='blocked' and queue.pop(0)=='later' and not len(queue)
 native=(sim/'vidur-alibabacloud/vidur/scheduler/replica_stage_scheduler/replica_stage_schduler.py').read_text()
 assert 'self._batch_queue = StageQueue()' in native
 return {'implementation':type(queue).__module__,'native_scheduler_reuses_same_queue':True}
add('vidur_shared_fifo','Native scheduler and online executor use the same FIFO implementation',fifo_shared)
(run/'inputs/extended_plan.json').write_text(json.dumps([{'case_id':name,'purpose':purpose,'expected':'passed','mandatory':True} for name,purpose,fn in CASES],indent=2))
started=time.time()
for name,purpose,fn in CASES:
 tick=time.perf_counter()
 try: obs=fn(); row={'case_id':name,'executed':True,'status':'passed','observation':obs}
 except Exception as exc: row={'case_id':name,'executed':True,'status':'failed','error':repr(exc),'traceback':traceback.format_exc()}
 row['wall_clock_s']=time.perf_counter()-tick; results.append(row)
 (run/'results/extended_results.json').write_text(json.dumps(results,indent=2,default=str))
 print(name,row['status'],flush=True)
summary={'planned':len(CASES),'executed':len(results),'passed':sum(r['status']=='passed' for r in results),'failed':sum(r['status']=='failed' for r in results),'skipped':0,'not_executed':0,'started_wall_epoch':started,'finished_wall_epoch':time.time(),'flow_totals':FlowEngine.totals()}
(run/'results/extended_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary),flush=True)
sys.exit(0 if summary['failed']==0 else 1)
