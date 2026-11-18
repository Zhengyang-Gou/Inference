import json,subprocess,os,sys
from pathlib import Path
run=Path('/home/s223/m0nesy/Inference/simulation/tests/2026-11-17_19-49-19')
env=dict(os.environ,SIMAI_DUMP_DETAILED_FLOWS='0'); commands=[]
for name in ['boundary_probes','extended_checks']:
 cmd=['/home/s223/miniconda3/bin/conda','run','-n','simai','--no-capture-output','python',str(run/'scripts'/f'{name}.py')]
 with (run/'logs'/f'{name}.log').open('w') as log: cp=subprocess.run(cmd,cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT)
 commands.append({'command':cmd,'cwd':str(run),'exit_code':cp.returncode});print(name,cp.returncode,flush=True)
meta=json.loads((run/'meta.json').read_text());meta['commands']=commands;(run/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
for name in ['boundary','extended']:
 p=run/'results'/f'{name}_summary.json'; print(p.read_text() if p.exists() else str(p)+' missing',flush=True)
