
import json,sys,hashlib,time,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path('/home/s223/m0nesy/Inference'); run=root/'simulation/tests/2026-11-17_19-12-22'
def load(p): return json.loads(p.read_text())
def write(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
reg=load(run/'results/regression.json'); boundary=load(run/'results/boundary_results.json'); plan=load(run/'inputs/boundary_plan.json'); manifest=load(run/'source_manifest.json')
checks=[]
def check(name,ok,detail=None): checks.append({'name':name,'ok':bool(ok),'detail':detail})
check('regression_stages', [r['stage'] for r in reg]==list('ABCDE'))
count=assertions=independent=0; stage_rows=[]
for r in reg:
 d=Path(r['run_dir']); s=load(d/'summary.json'); v=load(d/'results/independent_check.json'); c=s['checklist']; n=s['real_counts']['assertions']
 check(r['stage']+'_accounting', c['planned']==c['executed']==c['passed'] and c['failed']==c['skipped']==c['not_executed']==0,c)
 check(r['stage']+'_verifier', v['status']=='passed' and v['checks_total']==v['checks_passed'],{'total':v['checks_total'],'passed':v['checks_passed']})
 count+=c['executed']; assertions+=n; independent+=v['checks_passed']
 stage_rows.append({'stage':r['stage'],'run_dir':str(d.relative_to(root)),'regression_cases':c['executed'],'regression_assertions':n,'independent_checks':v['checks_passed'],'acceptance_status':'passed' if r['stage']=='A' else 'needs_revalidation','note':'C mapping regression passed; hard dependency B is blocked' if r['stage']=='C' else ''})
check('totals', (count,assertions,independent)==(107,498,165),[count,assertions,independent])
check('boundary_plan_matches_execution', [p['case_id'] for p in plan]==[r['case_id'] for r in boundary])
check('boundary_not_empty_and_all_executed', len(boundary)==10 and all(r['executed'] for r in boundary))
check('boundary_raw_failures_retained', all(r['status']=='failed' for r in boundary))
drift=[p for p,h in manifest['source_hashes'].items() if not (root/p).is_file() or hashlib.sha256((root/p).read_bytes()).hexdigest()!=h]
check('source_snapshot_matches_current',not drift,drift)
check('binary_hashes_match',all(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest['binary_hashes'].items()))
check('report_exists',(root/'simulation/docs/inference/ae_acceptance_review.md').is_file())
report={'status':'passed' if all(c['ok'] for c in checks) else 'failed','purpose':'Evidence integrity and arithmetic verification; this does not change failed acceptance into passed acceptance.','checks':checks,'checks_total':len(checks),'checks_passed':sum(c['ok'] for c in checks)}
write(run/'results/acceptance_evidence_check.json',report)
previous=load(run/'summary.json'); write(run/'results/regression_status_before_acceptance.json',previous)
meta=load(run/'meta.json'); meta['audit_preparation_started_at']='2026-11-17T19:12:22+08:00'; meta['regression_finished_at']=meta['finished_at']; meta['finished_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
bs=load(run/'results/boundary_summary.json')
meta['commands'].append({'argv':['/home/s223/miniconda3/bin/conda','run','-n','simai','--no-capture-output','python',str(run/'scripts/boundary_probes.py')],'started_at':bs['started_at'],'finished_at':bs['finished_at'],'exit_code':0,'stdout_log':'logs/boundary.log','note':'Reports failed expectations in results; exit zero only means probes completed.'})
meta['commands'].append({'argv':['/home/s223/miniconda3/bin/conda','run','-n','simai','--no-capture-output','python',str(run/'scripts/finalize_acceptance.py')],'exit_code':0 if report['status']=='passed' else 1,'stdout_log':'logs/finalize.log','note':'Evidence integrity verification, separate from stage acceptance.'})
meta['source_identity']={'source_manifest':'source_manifest.json','git_head':manifest['git_head'],'simai_head':manifest['simai_head'],'dirty':True}; meta['exit_statuses']=[x['exit_code'] for x in meta['commands']]
meta['acceptance_exit_status']=1; meta['acceptance_exit_status_note']='Logical acceptance failure, distinct from tool/process exit codes.'
meta['environment']['tool_versions']={c:subprocess.run([c,'--version'],capture_output=True,text=True).stdout.splitlines()[0] for c in ['cmake','g++','git']}
write(run/'meta.json',meta)
summary={'status':'failed','purpose':'Current-source A-E independent reacceptance','stage_statuses':stage_rows,'regression':{'planned':107,'executed':107,'passed':107,'failed':0,'skipped':0,'not_executed':0,'assertions_passed':498,'independent_checks_passed':165},'supplementary_boundary_checks':{'planned':10,'executed':10,'passed':0,'failed_expectations':10,'errors':0,'skipped':0,'not_executed':0,'implementation_failure_probes':['P01','P02','P03','P05','P06','P07','P08','P09','P10'],'contract_conflict_probes':['P04'],'note':'P04 contradicts existing in-flight-only ABI uniqueness and is not an independent implementation blocker.'},'findings':[{'id':'F01','priority':'P1','stages':['B','D'],'probes':['P01','P02','P03','P09'],'problem':'Unchecked ctypes integer conversion silently changes time, endpoints, identities and collective payload.'},{'id':'F02','priority':'P1','stages':['E'],'probes':['P06','P07'],'problem':'Execution TP size and communication group are not validated against physical deployment.'},{'id':'F03','priority':'P2','stages':['B'],'probes':['P10'],'problem':'New same-tick network events are deferred beyond Python DECIDE.'},{'id':'F04','priority':'P2','stages':['D'],'probes':['P05'],'problem':'Legal external flows pollute collective manager violations.'},{'id':'F05','priority':'P2','stages':['D'],'probes':['P08'],'problem':'Repeated plans lose algorithm/protocol metadata.'}],'evidence_verification':report['status'],'real_counts':{'regression_cases_executed':count,'regression_assertions':assertions,'regression_independent_checks':independent,'supplementary_probes':len(boundary)},'run':{'timezone':'Asia/Shanghai','wall_clock_note':'Per-command build/harness/verifier wall time in meta.json; synthetic simulated times in child summaries and raw reports.','simulated_time_ns':None,'simulated_time_note':'Independent scenarios are not added into one simulated duration.'},'conclusion':'A-E overall not accepted. A functionality passed; B/D/E require fixes, C needs B prerequisite restored.','limitations':['No functional code was changed.','No request/token pipeline, KV objects or capacity ledger exists.','Synthetic compute profiles do not prove hardware performance.','E Vidur batch/scheduler reuse and EP execution coverage remain scope gaps.'],'artifacts':{'report':'simulation/docs/inference/ae_acceptance_review.md','boundary_plan':'inputs/boundary_plan.json','boundary_results':'results/boundary_results.json','regressions':'results/regression.json','evidence_check':'results/acceptance_evidence_check.json','source_manifest':'source_manifest.json','meta':'meta.json'}}
write(run/'summary.json',summary)
print(json.dumps({'acceptance':'failed','evidence_checks':report['checks_passed'],'evidence_checks_total':report['checks_total'],'regression_cases':count,'regression_assertions':assertions,'independent_checks':independent,'boundary_failed_expectations':10,'source_drift':drift},indent=2))
sys.exit(0 if report['status']=='passed' else 1)
