#!/usr/bin/env bash
set -u
stage=$1
seed_run=$2
run_dir=$3
cd /home/s223/m0nesy/Inference/simulation || exit 2
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
run_in_env=(/home/s223/miniconda3/bin/conda run -n simai --no-capture-output)
steps="$run_dir/logs/commands.tsv"
started_at=$(date --iso-8601=seconds)

run_step() {
    local name=$1
    shift
    local command_started command_finished step_status
    command_started=$(date --iso-8601=seconds)
    printf '%q ' "$@" > "$run_dir/logs/$name.command"
    printf '\n' >> "$run_dir/logs/$name.command"
    "$@" > "$run_dir/logs/$name.log" 2>&1
    step_status=$?
    command_finished=$(date --iso-8601=seconds)
    printf '%s\t%s\t%s\t%s\n' "$name" "$command_started" "$command_finished" "$step_status" >> "$steps"
    return "$step_status"
}

git rev-parse HEAD > "$run_dir/logs/simai-head.txt"
git submodule status --recursive > "$run_dir/logs/submodules.txt"
sha256sum "$run_dir"/scripts/* > "$run_dir/inputs/script-sha256.txt"
run_step build-attempt-1 "${run_in_env[@]}" bash scripts/build.sh -c flowsim --build-dir "$run_dir/build/flowsim" --jobs 8
build_status=$?
run_status=125
verify_status=125
if (( build_status == 0 )); then
    run_step stdout "${run_in_env[@]}" python "$run_dir/scripts/run_stage_$stage.py" --run-dir "$run_dir" --build-dir "$run_dir/build/flowsim"
    run_status=$?
    if [[ -s "$run_dir/summary.json" ]]; then
        if [[ "$stage" == g ]]; then
            verify_args=(--run-dir "$run_dir" --repo "/home/s223/m0nesy/Inference" --harness-exit-code "$run_status")
        else
            verify_args=(--run-dir "$run_dir")
        fi
        run_step verify-stdout "${run_in_env[@]}" python "$run_dir/scripts/verify_stage_$stage.py" "${verify_args[@]}"
        verify_status=$?
    fi
fi
finished_at=$(date --iso-8601=seconds)

"${run_in_env[@]}" python "$run_dir/scripts/record_reacceptance.py" "$run_dir" "$stage" "$seed_run" "$build_status" "$run_status" "$verify_status" "$started_at" "$finished_at"
