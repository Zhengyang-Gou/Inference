#!/usr/bin/env bash
set -u
cd /home/s223/m0nesy/Inference/simulation || exit 2
run="$1"
stage_env=(/home/s223/miniconda3/bin/conda run -n simai --no-capture-output)
step() {
    local label="$1" code=0
    shift
    printf '%q ' "${stage_env[@]}" "$@" > "$run/logs/$label.command"
    "${stage_env[@]}" "$@" > "$run/logs/$label.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$run/logs/$label.exit"
    return "$code"
}
step build bash scripts/build.sh -c flowsim --build-dir "$run/build/flowsim" --jobs 10 &
flow_pid=$!
cd "$run/build/ns3" || exit 2
step ns3-config ./ns3 configure --enable-modules=point-to-point --disable-tests --disable-examples --disable-python-bindings --disable-werror --build-profile=optimized || exit $?
step ns3-build ./ns3 build link-reference -j 12 || exit $?
wait "$flow_pid"
