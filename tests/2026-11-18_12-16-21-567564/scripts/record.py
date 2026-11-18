"""Record the suite, build, and independent audit for a time-directory run."""

import datetime
import json
import os
import platform
import shlex
import sys
from pathlib import Path

from inference_sim.metrics.source_manifest import build_source_manifest, hash_file
from fixtures import read, write

root = Path(sys.argv[1]).resolve()
stage = sys.argv[2]
repo = root.parents[2]
sim = repo / "simulation"
flowsim = sim / "astra-sim-alibabacloud/astra-sim/network_frontend/flowsim"
tracked = list((sim / "src/inference_sim").rglob("*.py"))
tracked += [p for p in flowsim.rglob("*") if p.suffix in (".cc", ".h", ".txt")]
tracked += [sim / "scripts/build.sh", sim / "astra-sim-alibabacloud/build/simai_flowsim/CMakeLists.txt"]
manifest = build_source_manifest(repo=repo, source_paths=tracked, build_options={"stage": stage})
manifest["simai"] = build_source_manifest(repo=sim, source_paths=[])
write(root / "source_manifest.json", manifest)
commands = []
for file in sorted((root / "logs").glob("*.command")):
    status = file.with_suffix(".exit")
    commands.append({"argv": shlex.split(file.read_text()),
                     "exit_code": int(status.read_text()) if status.exists() else None,
                     "log": f"logs/{file.stem}.log"})
summary = read(root / "summary.json") if (root / "summary.json").exists() else {
    "stage": stage, "planned": len(read(root / "inputs/planned_cases.json")),
    "executed": 0, "passed": 0, "failed": 0, "skipped": 0,
}
verify = root / "results/independent.json"
summary["independent_verification"] = read(verify) if verify.exists() else None
summary["status"] = "passed" if (
    summary.get("status") == "passed" and summary["planned"] == summary["executed"] == summary["passed"]
    and summary["failed"] == summary["skipped"] == 0 and summary["independent_verification"]
    and summary["independent_verification"]["failed"] == 0
    and all(cmd["exit_code"] == 0 for cmd in commands)
) else "failed"
write(root / "summary.json", summary)
recorded = [file for directory in ("inputs", "scripts") for file in (root / directory).rglob("*")
            if file.is_file() and "__pycache__" not in file.parts]
native_libraries = {str(file.relative_to(root)): hash_file(file)
                    for file in (root / "build/flowsim").rglob("*.so") if file.is_file()}
write(root / "meta.json", {
    "stage": stage, "purpose": {"K": "window joint binding", "L": "calibration and policy evaluation"}[stage],
    "timezone": "Asia/Shanghai", "started_at": (root / "logs/started.txt").read_text().strip(),
    "finished_at": datetime.datetime.now().astimezone().isoformat(),
    "environment": {"host": platform.node(), "platform": platform.platform(),
                    "python": sys.version, "python_executable": sys.executable,
                    "conda_prefix": os.environ["CONDA_PREFIX"]},
    "commands": commands, "source_manifest": "source_manifest.json", "native_libraries": native_libraries,
    "inputs": {str(file.relative_to(root)): hash_file(file) for file in sorted(recorded)},
})
print(stage, summary["status"], summary["passed"], "/", summary["executed"])
sys.exit(int(summary["status"] != "passed"))
