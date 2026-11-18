import json,subprocess,os
from pathlib import Path
run=Path('/home/s223/m0nesy/Inference/simulation/tests/2026-11-17_19-50-19');meta=json.loads((run/'meta.json').read_text())
for name in ['validate_api','validate_collectives']:
 cmd=['/home/s223/miniconda3/bin/conda','run','-n','simai','--no-capture-output','python',str(run/'scripts'/f'{name}.py')]
 with (run/'logs'/f'{name}.log').open('w') as log: p=subprocess.run(cmd,cwd=run,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,SIMAI_DUMP_DETAILED_FLOWS='0'))
 meta['commands'].append({'command':cmd,'cwd':str(run),'exit_code':p.returncode}); (run/'meta.json').write_text(json.dumps(meta,indent=2));print(name,p.returncode,flush=True)
 if p.returncode:print((run/'logs'/f'{name}.log').read_text()[-3000:],flush=True)
for name in ['api-results-final','collective-extra-results-03']:
 p=run/'results'/f'{name}.json'
 if p.exists():
  d=json.loads(p.read_text());print(name,{k:v for k,v in d.items() if k not in ['cases','build_command']},flush=True)
