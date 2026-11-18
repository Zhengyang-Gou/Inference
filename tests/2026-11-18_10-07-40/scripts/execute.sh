#!/usr/bin/env bash
set -u
cd /home/s223/m0nesy/Inference/simulation || exit 2
export TZ=Asia/Shanghai PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
run="$1"
stage="$2"
conda=(/home/s223/miniconda3/bin/conda run -n simai --no-capture-output)
step() {
    label="$1"
    shift
    printf '%q ' "${conda[@]}" "$@" > "$run/logs/$label.command"
    result=0
    "${conda[@]}" "$@" > "$run/logs/$label.log" 2>&1 || result=$?
    printf '%s\n' "$result" > "$run/logs/$label.exit"
}
step suite python "$run/scripts/run_$stage.py" "$run"
step verify python "$run/scripts/verify_$stage.py" "$run"
"${conda[@]}" python "$run/scripts/record.py" "$run" "${stage^^}"
