
import os,sys,json,subprocess,shutil,time,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path('/home/s223/m0nesy/Inference'); sim=root/'simulation'; tests=sim/'tests'
run=tests/'2026-11-17_19-29-46'
def stamp(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def newdir():
 p=tests/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
 if p.exists(): p=tests/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S-%f')
 p.mkdir(); return p
conda=['/home/s223/miniconda3/bin/conda','run','-n','simai','--no-capture-output']
meta={'purpose':'A-E repair regression: fresh builds and original acceptance harnesses','started_at':stamp(),'timezone':'Asia/Shanghai','workdir':str(root),'environment':{'python':sys.version,'executable':sys.executable},'commands':[]}
write(run/'final_regression_meta.json',meta)
rows=[]
previous={'A':'18-58-00','B':'18-58-20','C':'18-58-11','D':'18-59-11','E':'18-57-00'}
def command(argv,log):
 start=stamp(); tick=time.perf_counter()
 with log.open('w') as f: ret=subprocess.run(conda+argv,cwd=(sim if argv[0] == "bash" else log.parent.parent),stdout=f,stderr=subprocess.STDOUT).returncode
 item={'argv':conda+argv,'started_at':start,'finished_at':stamp(),'exit_code':ret,'wall_clock_s':time.perf_counter()-tick,'log':str(log.relative_to(tests))}
 meta['commands'].append(item); write(run/'final_regression_meta.json',meta)
 return ret
for stage,old in previous.items():
 d=newdir()
 for n in ['scripts','inputs','logs','results']: (d/n).mkdir()
 for prefix in ['run','verify']: shutil.copy2(tests/('2026-11-17_'+old)/'scripts'/f'{prefix}_stage_{stage.lower()}.py',d/'scripts')
 print('START',stage,d.name,flush=True)
 argv=['python',str(d/'scripts'/f'run_stage_{stage.lower()}.py'),'--run-dir',str(d)]
 build_ret=None
 if stage in 'BDE':
  b=d/'build/flowsim'
  build_ret=command(['bash','scripts/build.sh','-c','flowsim','--build-dir',str(b),'--jobs','4'],d/'logs/build-attempt-1.log')
  argv+=['--build-dir',str(b)]
 if build_ret not in [None,0]:
  write(d/'meta.json',{'purpose':stage+' build failed','commands':meta['commands'][-1:]}); write(d/'summary.json',{'status':'failed','build_exit_code':build_ret}); rows.append({'stage':stage,'run_dir':str(d),'status':'failed'}); continue
 ret=command(argv,d/'logs/stdout.log')
 verify=command(['python',str(d/'scripts'/f'verify_stage_{stage.lower()}.py'),'--run-dir',str(d),'--repo',str(root),'--harness-exit-code',str(ret)],d/'logs/verify.log')
 summary=json.loads((d/'summary.json').read_text())
 rows.append({'stage':stage,'run_dir':str(d),'harness_exit_code':ret,'verifier_exit_code':verify,'status':summary['status'],'checklist':summary.get('checklist'),'real_counts':summary.get('real_counts')})
 write(run/'results/regression_final_verified.json',rows)
 print('DONE',stage,ret,verify,summary['status'],flush=True)
meta['finished_at']=stamp(); write(run/'final_regression_meta.json',meta)
write(run/'final_regression_summary.json',{'status':'regression_passed_pending_adversarial_review' if all(r['status']=='passed' for r in rows) else 'failed','regressions':rows,'limitations':['Final stage acceptance additionally requires source review and independent boundary probes.']})
print('ALL REGRESSIONS DONE',str(run),flush=True)
