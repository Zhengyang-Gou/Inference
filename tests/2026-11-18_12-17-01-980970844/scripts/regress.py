from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter_ns
import traceback

batch=Path(sys.argv[1]); sim=Path.cwd(); native=sim/'tests/2026-11-18_12-00-53/build/flowsim'
ns3=sim/'tests/2026-11-18_10-20-30/build/ns3'
origins={
    'a':'2026-11-18_10-24-12','b':'2026-11-17_20-24-38','c':'2026-11-17_20-23-21','d':'2026-11-17_20-25-44',
    'e':'2026-11-17_20-23-31','f':'2026-11-18_10-43-21','g':'2026-11-18_10-17-08-714531906',
    'h':'2026-11-18_10-17-08','i':'2026-11-18_10-17-08-722654512','j':'2026-11-18_10-17-08-725725583',
    'k':'2026-11-18_10-36-50','l':'2026-11-18_10-37-02',
}


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


def run_one(stage,origin):
    started=datetime.now().astimezone(); run=sim/'tests'/started.strftime('%Y-%m-%d_%H-%M-%S-%f')
    run.mkdir(); old=sim/'tests'/origin; commands=[]
    for d in ('logs','results','build','scripts'):
        (run/d).mkdir()
    (run/'build/flowsim').symlink_to(native,target_is_directory=True)
    if stage=='l':
        (run/'build/ns3').symlink_to(ns3,target_is_directory=True)
    ignored_inputs = shutil.ignore_patterns('scenarios') if stage in ('k', 'l') else None
    shutil.copytree(old/'inputs',run/'inputs',ignore=ignored_inputs)
    if stage in 'bdeh':
        build_log = native.parent.parent/'logs/build.log'
        (run/'logs/build-attempt-1.log').write_text(
            f'Reused the native build recorded in {build_log}\n' + build_log.read_text())
    (run/'inputs/native-build-origin.txt').write_text(str(native)+'\n')
    try:
        def execute(label,script,args):
            for item in (old/'scripts').glob('*.py'):
                if not (run/'scripts'/item.name).exists():
                    shutil.copyfile(item,run/'scripts'/item.name)
            argv=[sys.executable,str(run/'scripts'/script), *args]
            before=perf_counter_ns()
            with (run/'logs'/f'{label}.log').open('w') as log:
                proc=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            commands.append({'label':label,'argv':argv,'exit_code':proc.returncode,'wall_ns':perf_counter_ns()-before})
            return proc.returncode

        if stage in ('k','l'):
            suite=execute('suite',f'run_{stage}.py',[str(run)])
            verify=execute('verify',f'verify_{stage}.py',[str(run)])
        else:
            args=['--run-dir',str(run)]
            if stage in 'bdeghij':
                args.extend(('--build-dir',str(native)))
            suite=execute('suite',f'run_stage_{stage}.py',args)
            if stage in ('i','j'):
                args=[str(run)]
            else:
                args=['--run-dir',str(run)]
                if stage!='h':
                    args.extend(('--repo',str(sim.parent),'--harness-exit-code',str(suite)))
            verify=execute('verify',f'verify_stage_{stage}.py',args)
        summary_file=run/'summary.json'
        actual=read(summary_file) if summary_file.is_file() else {}
        files=[path for path in (run/'results').glob('*.json') if 'verif' in path.name]
        independent={p.name:read(p) for p in files}
        outcome=dict(stage=stage.upper(),origin=origin,run=run.name,runner_exit=suite,verifier_exit=verify,
                     status='passed' if suite==verify==0 else 'failed',summary=actual,independent=independent)
    except Exception:
        outcome=dict(stage=stage.upper(),origin=origin,run=run.name,status='failed',error=traceback.format_exc())
    suite_meta = run/'meta.json'
    metadata = read(suite_meta) if suite_meta.is_file() else {}
    metadata['regression'] = {'purpose':f'M regression for {stage.upper()}','started_at':started.isoformat(),
      'finished_at':datetime.now().astimezone().isoformat(),'origin':str(old),'commands':commands,
      'python':sys.executable,'environment':'simai','build_dir':str(native),'source_manifest':str(batch/'source_manifest.json'),
      'status':outcome['status']}
    write(suite_meta, metadata)
    if not (run/'summary.json').is_file():
        write(run/'summary.json',outcome)
    write(batch/'results'/f'{stage.upper()}.json',outcome)
    print(stage.upper(),run.name,outcome['status'],flush=True)
    return outcome

started=datetime.now().astimezone().isoformat()
paths=[p for d in (sim/'src/inference_sim',sim/'astra-sim-alibabacloud/astra-sim/network_frontend/flowsim')
       for p in d.rglob('*') if p.is_file() and p.suffix in ('.py','.h','.cc')]
write(batch/'source_manifest.json',{str(p.relative_to(sim)):sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})
with ThreadPoolExecutor(max_workers=4) as executor:
    states=list(executor.map(lambda row:run_one(*row),origins.items()))
pass_count=sum(s['status']=='passed' for s in states)
write(batch/'summary.json',{'planned':len(origins),'executed':len(states),'passed':pass_count,
      'failed':len(states)-pass_count,'skipped':0,'unexecuted':len(origins)-len(states),
      'stages':[{**{k:v for k,v in s.items() if k in ('stage','run','status','runner_exit','verifier_exit')},
                 'suite_summary':s.get('summary',{}),
                 'independent':{name:{key:val for key,val in data.items() if key in ('status','checks_passed','checks_total','passed','failed','total')}
                                for name,data in s.get('independent',{}).items()}} for s in states]})
write(batch/'meta.json',{'purpose':'A through L regression after 64 GPU EP/multi-hop integration','started_at':started,
      'finished_at':datetime.now().astimezone().isoformat(),'python':sys.executable,'environment':'simai','build_dir':str(native),
      'head':subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
      'native_libraries':{p.name:sha256(p.read_bytes()).hexdigest() for p in native.glob('simai_flowsim/*.so')},
      'exit_code':int(pass_count!=len(origins))})
raise SystemExit(int(pass_count!=len(origins)))
