from pathlib import Path
import subprocess,json,time,shutil
RUN=Path(__file__).resolve().parent;ROOT=RUN.parent.parent
folder=RUN/'analytical-acceptance';folder.mkdir(exist_ok=True);(folder/'results').mkdir(exist_ok=True)
# Analytical upstream resolves ratio inputs against its working directory.
shutil.copytree(ROOT/'astra-sim-alibabacloud/inputs/ratio',folder/'astra-sim-alibabacloud/inputs/ratio',dirs_exist_ok=True)
workload=folder/'workload.txt';shutil.copy2(ROOT/'example/microAllReduce.txt',workload)
cmd=[str(RUN/'build/analytical/simai_analytical/SimAI_analytical'),'-w',str(workload),'-g','8','-g_p_s','8','-nv','360','-nic','48.5','-n_p_s','8','-r','analytical-regression']
start=time.perf_counter();p=subprocess.run(cmd,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
(folder/'run.log').write_text(p.stdout)
outputs=[{'path':str(path.relative_to(RUN)),'bytes':path.stat().st_size} for path in folder.rglob('*.csv') if 'ratio' not in path.parts]
passed=p.returncode==0 and 'SimAI-Analytical finished.' in p.stdout and 'all passes finished' in p.stdout and len(outputs)>0 and all(x['bytes']>0 for x in outputs)
record={'name':'analytical-regression','command':cmd,'cwd':str(folder),'exit_code':p.returncode,'wall_seconds':time.perf_counter()-start,'workload_layers':int(workload.read_text().splitlines()[1]),'outputs':outputs,'status':'passed' if passed else 'failed'}
(RUN/'analytical-results-final.json').write_text(json.dumps({'executed':1,'passed':int(passed),'failed':int(not passed),'skipped':0,'cases':[record]},indent=2)+'\n')
print('analytical-regression',record['status'],flush=True)
if not passed:print(p.stdout[-1500:],flush=True)
raise SystemExit(not passed)
