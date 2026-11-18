from pathlib import Path
import subprocess,json,os,time
RUN=Path(__file__).resolve().parents[1];ROOT=Path('/home/s223/m0nesy/Inference/simulation');BUILD=Path('/home/s223/m0nesy/Inference/simulation/tests/2026-11-17_19-40-39/build/flowsim');SRC=ROOT/'astra-sim-alibabacloud/astra-sim/network_frontend/flowsim'
compiler=next(line.split('=',1)[1] for line in (BUILD/'CMakeCache.txt').read_text().splitlines() if line.startswith('CMAKE_CXX_COMPILER:FILEPATH='))
command=[compiler,'-std=c++17','-g','-I'+str(SRC),'-I'+str(ROOT/'astra-sim-alibabacloud'),'-I'+str(ROOT),'-I'+str(BUILD),str(RUN/'inputs/api_cases.cc'),'-Wl,--start-group',str(BUILD/'simai_flowsim/libFlowSimNetwork.a'),str(BUILD/'simai_flowsim/libFlowSimEngine.a'),str(BUILD/'AstraSim/libAstraSim.a'),'-Wl,--end-group','-pthread','-o',str(RUN/'build/api_cases_final')]
with (RUN/'logs/api-build-final.log').open('w') as log: build=subprocess.run(command,cwd=RUN,stdout=log,stderr=subprocess.STDOUT)
if build.returncode: raise SystemExit(build.returncode)
records=[]; folder=RUN/'logs/api-final';folder.mkdir(exist_ok=True)
for name in ['receive-first-fifo','late-receive','partial-match','64bit-api','unmatched-receive','online-run-until','callback-reentrancy','event-cancel','zero-api','time-units']:
 cmd=[str(RUN/'build/api_cases_final'),name];begin=time.perf_counter()
 p=subprocess.run(cmd,cwd=RUN,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,AS_SEND_LAT='0'),timeout=30)
 (folder/(name+'.log')).write_text(p.stdout)
 result={'name':name,'command':cmd,'exit_code':p.returncode,'status':'passed' if p.returncode==0 else 'failed','wall_seconds':time.perf_counter()-begin}
 if p.returncode==0: result['observed']=json.loads(p.stdout)
 else:result['error']=p.stdout
 records.append(result);print(name,result['status'],flush=True)
(RUN/'results/api-results-final.json').write_text(json.dumps({'build_command':command,'build_exit_code':build.returncode,'executed':len(records),'passed':sum(r['status']=='passed' for r in records),'failed':sum(r['status']=='failed' for r in records),'skipped':0,'cases':records},indent=2)+'\n')
raise SystemExit(any(r['status']=='failed' for r in records))
