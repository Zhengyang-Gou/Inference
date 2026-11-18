import json
import os
import platform
import shlex
import sys
from pathlib import Path

root = Path(sys.argv[1])
stage, seed_run = sys.argv[2:4]
build_rc, suite_rc, verify_rc = map(int, sys.argv[4:7])
start, finish = sys.argv[7:9]

def load(path, default):
    file = root / path
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else default

def save(path, value):
    file = root / path
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(file)

commands = []
for line in (root / "logs/commands.tsv").read_text().splitlines():
    name, began, ended, status = line.split("\t")
    command = (root / f"logs/{name}.command").read_text().strip()
    commands.append({
        "name": name, "argv": shlex.split(command), "started_at": began,
        "finished_at": ended, "exit_code": int(status), "log": f"logs/{name}.log",
    })

meta = load("meta.json", {
    "stage": stage.upper(), "purpose": "Prerequisite regression for I/J reacceptance on current SimAI sources",
    "started_at": start, "finished_at": finish, "timezone": "Asia/Shanghai",
    "environment": {
        "host": platform.node(), "python_executable": sys.executable,
        "conda_prefix": os.environ.get("CONDA_PREFIX"), "python_version": sys.version,
    },
    "source_identity": {"git_head": (root / "logs/simai-head.txt").read_text().strip()},
})
meta["reacceptance"] = {
    "test_origin": f"simulation/tests/{seed_run}", "started_at": start, "finished_at": finish,
    "simai_head_log": "logs/simai-head.txt", "submodule_log": "logs/submodules.txt",
    "test_script_hashes": "inputs/script-sha256.txt", "commands": commands,
}
save("meta.json", meta)

summary = load("summary.json", {
    "status": "failed", "stage": stage.upper(),
    "checklist": {"planned": 18, "executed": 0, "passed": 0, "failed": 0, "skipped": 0, "not_executed": 18},
    "reason": "The stage runner did not produce a summary. See the command logs.",
})
verify = load("results/independent_check.json", {})
verify["checks_failed"] = verify.get("checks_total", 1) - verify.get("checks_passed", 0)
checklist = summary["checklist"]
checklist_ok = (
    checklist["planned"] == checklist["executed"] == checklist["passed"] == 18
    and checklist["failed"] == checklist["skipped"] == checklist["not_executed"] == 0
)
verify_ok = (
    verify.get("checks_failed") == 0
    and verify.get("checks_passed") == verify.get("checks_total")
    and verify.get("checks_total", 0) > 0
)
overall = (
    build_rc == suite_rc == verify_rc == 0 and summary.get("status") == "passed"
    and checklist_ok and verify_ok
)
summary["reacceptance"] = {
    "status": "passed" if overall else "failed",
    "build_exit_code": build_rc, "suite_exit_code": suite_rc, "verifier_exit_code": verify_rc,
    "verifier": "results/independent_check.json" if "checks_total" in verify else None,
    "independent_checks": {key: verify.get(key) for key in ("checks_total", "checks_passed", "checks_failed")},
}
save("summary.json", summary)
print(json.dumps({
    "directory": str(root), "stage": stage.upper(),
    "checklist": {key: checklist[key] for key in ("planned", "executed", "passed", "failed", "skipped", "not_executed")},
    "assertions": summary.get("real_counts", {}).get("assertions"),
    "reacceptance": summary["reacceptance"],
}, ensure_ascii=False))
sys.exit(0 if overall else 1)
