from pathlib import Path
import sys,subprocess,time,json
run=Path(__file__).resolve().parent
label=sys.argv[1]; command=sys.argv[2:]
meta=json.loads((run/'meta.json').read_text())
entry={'argv':command,'cwd':str(run),'log':label+'.log','started_wall':time.time()}
meta['commands'].append(entry)
(run/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
with (run/(label+'.log')).open('w') as log:
 result=subprocess.run(command,cwd=run,stdout=log,stderr=subprocess.STDOUT)
entry['exit_code']=result.returncode;entry['wall_seconds']=time.time()-entry['started_wall']
(run/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
print(label,'exit=',result.returncode,'wall_seconds=',entry['wall_seconds'],flush=True)
sys.exit(result.returncode)
