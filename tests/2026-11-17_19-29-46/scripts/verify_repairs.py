from pathlib import Path
import json,hashlib,sys,subprocess,platform,datetime,csv
from zoneinfo import ZoneInfo
sim=Path('/home/s223/m0nesy/Inference/simulation');root=sim.parent;main=sim/'tests/2026-11-17_19-29-46';boundary=Path(json.loads((main/'results/final_boundary_run.json').read_text())['run_dir']);native=Path(json.loads((main/'results/native_run.json').read_text())['run_dir'])
checks=[]
def ck(name,ok,detail=None):checks.append({'name':name,'passed':bool(ok),'detail':detail})
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
started=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
for stem,count in [('boundary',10),('extended',62)]:
 plan=read(boundary/'inputs'/f'{stem}_plan.json');rows=read(boundary/'results'/f'{stem}_results.json');summary=read(boundary/'results'/f'{stem}_summary.json')
 ck(stem+'_exact_case_identity',len(plan)==len(rows)==count and len({r['case_id'] for r in rows})==count and {r['case_id'] for r in plan}=={r['case_id'] for r in rows})
 ck(stem+'_all_executed_passed',all(r['executed'] and r['status']=='passed' for r in rows) and summary['planned']==summary['executed']==summary['passed']==count and summary['failed']==summary['skipped']==summary['not_executed']==0)
b={r['case_id']:r['observation'] for r in read(boundary/'results/boundary_results.json')};x={r['case_id']:r['observation'] for r in read(boundary/'results/extended_results.json')}
for name in ['P01','P02','P03','P09']:ck(name+'_range_rejected', 'ERR_ARGUMENT' in b[name]['rejected'])
ck('P04_lifetime_identity','FS_ERR_DUPLICATE_FLOW' in b['P04']['rejected'])
ck('P05_external_flow_shared_engine',b['P05']['manager_stats']['violations']==[] and b['P05']['engine_stats']['submitted']==b['P05']['engine_stats']['completed']==9 and b['P05']['manager_stats']['flows_finished']==8)
for name in ['P06','P07']:ck(name+'_deployment_rejected','EXEC_INVALID_PLAN' in b[name]['rejected'])
ck('P08_metadata_retained',all(v['algorithm']>=0 and v['protocol']>=0 and v['flows']==8 for v in b['P08']) and b['P08'][0]==b['P08'][1])
ck('P10_ready_completion_before_decide',b['P10']['callbacks_seen_at_decide']==[1] and [r['event_class'] for r in b['P10']['steps'][0]['python_events']]==['READY','SETTLE','DECIDE'])
ck('decide_network_fixpoint',[r['event_class'] for r in x['clock_decide_fixpoint']['steps'][0]['python_events']]==['DECIDE','SETTLE','DECIDE'] and x['clock_decide_fixpoint']['seen']==[1])
ck('uint64_identity_round_trip',x['wire_exact_bounds']['callbacks']==[{'flow_id':2**64-1,'finish_ns':16},{'flow_id':1,'finish_ns':16}])
ck('uint64_time_round_trip',x['time_uint64_max']['clock_ns']==2**64-1)
ck('cross_queue_guard',x['clock_cross_queue_loop']['clock_ns']==0 and x['clock_cross_queue_loop']['submissions']==8 and x['clock_cross_queue_loop']['error']['diagnostics'][0]['code']=='CONTRACT_CAUSAL_LOOP')
for row in x['planner_interleaved_cache']:
 ck('cache_'+row['op'],len(row['algorithms'])==3 and len(set(row['algorithms']))==1 and min(row['algorithms'])>=0 and min(row['protocols'])>=0 and row['flow_counts'][0]==row['flow_counts'][2]>0)
for phase in ['prefill','decode']:
 o=x['vidur_'+phase+'_batch']; report=o['report']; counts=[8,4] if phase=='prefill' else [1,1];expected=3000+750*sum(counts)
 ck('vidur_'+phase+'_formula',o['counts']==counts and o['expected_ns']==report['totals']['finish_ns']==report['totals']['compute_ns']==expected and report['totals']['communication_ns']==0)
 ck('vidur_'+phase+'_provenance',report['batches'][0]['vidur']=={'batch_id':o['native_batch'],'request_ids':o['request_ids'],'num_tokens':counts} and len(set(o['request_ids']))==2)
 ck('vidur_'+phase+'_no_lifecycle_or_predictor',o['request_state_unchanged'] is True and o['predictor_imported'] is False and report['profile']['includes_communication'] is False)
ck('EP_explicit_scope',x['ep_explicit_rejection']['mapping_ranks']==4 and all('not implemented' in r['detail'] for r in x['ep_explicit_rejection']['config_error']['diagnostics']) and x['ep_explicit_rejection']['executor_error']['diagnostics'][0]['code']=='EXEC_INVALID_PLAN')
ck('shared_vidur_queue',x['vidur_shared_fifo']['implementation']=='vidur.stage_queue' and x['vidur_shared_fifo']['native_scheduler_reuses_same_queue'] is True)
# Re-read original native outputs, including counters rather than accepting process status alone.
a=read(native/'results/api-results-final.json');expected={'receive-first-fifo':(2,2,2,2),'late-receive':(1,1,1,1),'partial-match':(2,2,2,1),'64bit-api':(1,1,1,1),'unmatched-receive':(0,0,0,0),'online-run-until':(2,2,2,0),'callback-reentrancy':(2,2,2,2),'event-cancel':(0,0,1,0),'zero-api':(1,1,1,1),'time-units':(0,0,1,0)}
ck('native_api_exact_list',len(a['cases'])==10 and {r['name'] for r in a['cases']}==set(expected) and a['build_exit_code']==0)
for r in a['cases']:
 o=json.loads((native/'logs/api-final'/f"{r['name']}.log").read_text());ck('native_api_'+r['name'],o['passed'] and tuple(o[k] for k in ['submitted','completed','sender_callbacks','receiver_callbacks'])==expected[r['name']] and r['exit_code']==0)
c=read(native/'results/collective-extra-results-03.json');ck('native_collective_count',c['executed']==c['passed']==len(c['cases'])==8 and c['failed']==c['skipped']==0)
for r in c['cases']:
 if r['name']=='ep-kv-contention': ck('native_EP_KV_contention',r['mixed_collective_finish_ns']>r['baseline_collective_finish_ns']);continue
 folder=native/'collective-extra-03'/r['name']
 if r['negative_case']:ck('native_'+r['name'],r['exit_code']!=0 and 'flowSim error:' in (folder/'run.log').read_text());continue
 out=read(folder/'results/backend_summary.json');ck('native_'+r['name'],r['exit_code']==0 and out['complete'] and out['collective_submitted']==out['collective_completed']==out['send_callbacks']==out['receive_callbacks']>0 and out['submitted_flows']==out['completed_flows'] and out['max_link_capacity_excess_bytes_per_ns']<=1e-8)
 if r['name']=='simccl-nvls':ck('native_NVLS_algorithm',4 in {int(row['algorithm']) for row in csv.DictReader((folder/'results/collective_flows.csv').open())})
manifest=read(boundary/'source_manifest.json');current={k:digest(root/k) for k in manifest['source_hashes']};ck('source_identity_unchanged',current==manifest['source_hashes'],{'files':len(current)})
ck('binary_identity_unchanged',all(digest(Path(p))==h for p,h in manifest['binary_hashes'].items()))
current['simulation/pyproject.toml']=digest(sim/'pyproject.toml');write(main/'source_manifest.json',{'repo':str(root),'git_head':manifest['git_head'],'simai_head':manifest['simai_head'],'simai_submodules':manifest['simai_submodules'],'source_hashes':current,'binary_hashes':manifest['binary_hashes'],'notes':['Repair source identity after diagnostic correction. Functional sources were changed by the authorized repair; git HEAD alone does not identify them. All builds and tests ran remotely.'],'environment':{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'networkx':subprocess.check_output([sys.executable,'-c','import networkx;print(networkx.__version__)'],text=True).strip()}})
report={'purpose':'Independent evidence verification without importing inference_sim','started_at':started,'finished_at':datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'checks_total':len(checks),'checks_passed':sum(c['passed'] for c in checks),'failed':[c for c in checks if not c['passed']],'checks':checks};write(main/'results/independent_repair_checks.json',report)
for r,counts in [(boundary,{'planned':72,'executed':72,'passed':72,'failed':0,'skipped':0,'not_executed':0}),(native,{'planned':18,'executed':18,'passed':18,'failed':0,'skipped':0,'not_executed':0})]:
 write(r/'summary.json',{'status':'passed' if not report['failed'] else 'failed','actual_counts':counts,'independent_verification':str(main/'results/independent_repair_checks.json')});m=read(r/'meta.json');m.update(status='completed',finished_at=report['finished_at'],actual_counts=counts,source_identity=str(main/'source_manifest.json'),environment=read(main/'source_manifest.json')['environment']);write(r/'meta.json',m)
print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2));raise SystemExit(bool(report['failed']))
