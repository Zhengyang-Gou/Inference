import datetime
import json
import os
import platform
import sys
from pathlib import Path

from inference_sim.metrics.source_manifest import hash_file

run = Path(sys.argv[1])
reference = Path(sys.argv[2])
start, code = sys.argv[3], int(sys.argv[4])
raw = run / "run_summary.json"
doc = json.loads(raw.read_text()) if raw.exists() else {}
ok = (code == 0 and len(doc.get("requests_detail", [])) == doc.get("finished") == 2
      and doc["complete"] and not doc["violations"] and len(doc["ledger"]["invariant_problems"]) == 0)
summary = {"status": "passed" if ok else "failed", "stage": "K", "planned": 1,
           "executed": 1, "passed": int(ok), "failed": int(not ok), "skipped": 0,
           "not_executed": 0, "actual_requests_finished": doc.get("finished")}
meta = {"purpose": "Run the reusable two-prefill/two-decode scenario", "timezone": "Asia/Shanghai",
        "started_at": start, "finished_at": datetime.datetime.now().astimezone().isoformat(),
        "command": (run / "logs/smoke.command").read_text().strip(), "exit_code": code,
        "source_manifest": str(reference), "source_manifest_sha256": hash_file(reference),
        "environment": {"python_executable": sys.executable, "conda_prefix": os.environ["CONDA_PREFIX"],
                        "host": platform.node()}, "log": "logs/smoke.log",
        "inputs": {str(path.relative_to(run)): hash_file(path)
                   for path in sorted((run / "inputs").rglob("*.yaml"))}}
for name, content in (("meta.json", meta), ("summary.json", summary)):
    (run / name).write_text(json.dumps(content, indent=2) + "\n")
print(summary)
sys.exit(int(not ok))
