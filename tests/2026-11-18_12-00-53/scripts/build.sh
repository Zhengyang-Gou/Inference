#!/usr/bin/env bash
set -uo pipefail
cd /home/s223/m0nesy/Inference/simulation || exit 2
run="$1"
conda=/home/s223/miniconda3/bin/conda
command=("$conda" run -n simai --no-capture-output bash scripts/build.sh -c flowsim --build-dir "$run/build/flowsim" --jobs 12)
printf '%s\n' "${command[*]}" > "$run/logs/command.txt"
git rev-parse HEAD > "$run/logs/head.txt"
git submodule status --recursive > "$run/logs/submodules.txt"
find astra-sim-alibabacloud/astra-sim/network_frontend/flowsim astra-sim-alibabacloud/build/simai_flowsim -type f -print0 | sort -z | xargs -0 sha256sum > "$run/logs/native-source.sha256"
"${command[@]}" > "$run/logs/build.log" 2>&1
status=$?
if [ "$status" = 0 ]; then sha256sum "$run"/build/flowsim/simai_flowsim/*.so > "$run/logs/native-libraries.sha256"; fi
printf '%d\n' "$status" > "$run/logs/exit.txt"
exit "$status"
