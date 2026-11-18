#!/usr/bin/env bash
set -uo pipefail
run="$1"
build="$PWD/tests/2026-11-18_12-00-53/build/flowsim"
cmd=(/home/s223/miniconda3/bin/conda run -n simai --no-capture-output python -m inference_sim run --stage M --scenario "$run/inputs/configs/scenarios/moe64-fifo.json" --run-dir "$run/results/fifo" --build-dir "$build" --profile "$run/inputs/profile.json" --predict)
printf '%s\n' "${cmd[*]}" > "$run/logs/command.txt"
git rev-parse HEAD > "$run/logs/head.txt"
find src/inference_sim -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$run/logs/inference-source.sha256"
sha256sum "$build"/simai_flowsim/*.so > "$run/logs/native-libraries.sha256"
"${cmd[@]}" > "$run/logs/fifo.log" 2>&1
code=$?
/usr/bin/python3 - "$run" "$code" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1]); code = int(sys.argv[2]); p = root / 'results/fifo/run_summary.json'
requests = json.loads(p.read_text()).get('finished', 0) if p.exists() else 0
(root / 'meta.json').write_text(json.dumps({'purpose': 'first 64 GPU EP32 FIFO integration trial','timezone':'Asia/Shanghai','environment':'simai','command':(root/'logs/command.txt').read_text().strip(),'head':(root/'logs/head.txt').read_text().strip(),'exit_code':code},indent=2)+'\n')
(root / 'summary.json').write_text(json.dumps({'planned':1,'executed':1,'passed':int(code==0 and requests==3),'failed':int(code!=0 or requests!=3),'requests_finished':requests,'exit_code':code},indent=2)+'\n')
PY
cat "$run/logs/fifo.log"
exit "$code"
