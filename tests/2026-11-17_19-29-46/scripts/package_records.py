from pathlib import Path
import json,tarfile,hashlib
sim=Path('/home/s223/m0nesy/Inference/simulation');root=sim.parent;main=sim/'tests/2026-11-17_19-29-46';m=json.loads((main/'source_manifest.json').read_text());bad=[k for k,h in m['source_hashes'].items() if hashlib.sha256((root/k).read_bytes()).hexdigest()!=h];assert not bad,bad
summary=json.loads((main/'summary.json').read_text()); runs=[Path(r['run_dir']) for r in summary['regressions']]+[Path(summary['boundary_run']),Path(summary['native_run'])]
selected=set()
def add(p):
 if p.is_file():selected.add(p)
for name in ['meta.json','summary.json','source_manifest.json','final_regression_meta.json','final_regression_summary.json','rerun_meta.json','rerun_summary.json']:add(main/name)
for sub in ['scripts','results']:
 for p in (main/sub).glob('*'):
  if p.is_file() and p.stat().st_size<500000:add(p)
for run in runs:
 for name in ['meta.json','summary.json','source_manifest.json']:add(run/name)
 for name in ['case_results.json','independent_check.json','independent_checks.json','boundary_results.json','boundary_summary.json','extended_results.json','extended_summary.json','api-results-final.json','collective-extra-results-03.json']:add(run/'results'/name)
 for p in (run/'inputs').glob('*plan*.json'):add(p)
 add(run/'inputs/planned_cases.json')
 for p in (run/'scripts').glob('*.py'):add(p)
 for p in (run/'logs').glob('*.log'):
  if p.stat().st_size<100000 and 'build' not in p.name:add(p)
 for p in (run/'logs/api-final').glob('*.log'):add(p)
for name in ['2026-11-17_19-42-46','2026-11-17_19-49-19','2026-11-17_19-52-24','2026-11-17_19-52-35','2026-11-17_19-52-40']:
 run=sim/'tests'/name
 for f in ['meta.json','summary.json','logs/verify.log','logs/record_note.json','logs/install-networkx.log','results/extended_summary.json']:add(run/f)
archive=main/'review_records.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for p in sorted(selected):tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
index={'files':len(selected),'uncompressed_bytes':sum(p.stat().st_size for p in selected),'archive_bytes':archive.stat().st_size,'source_hashes_verified':len(m['source_hashes']),'paths':[str(p.relative_to(root)) for p in sorted(selected)]};(main/'results/local_sync_index.json').write_text(json.dumps(index,indent=2));print({k:v for k,v in index.items() if k!='paths'})
