#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
BUILD_DIR=""
JOBS=4
while (($#)); do
  case "$1" in
    --build-dir) BUILD_DIR=${2:?Missing build directory}; shift 2;;
    --jobs) JOBS=${2:?Missing job count}; shift 2;;
    *) printf 'Usage: %s --build-dir simulation/tests/TIMESTAMP/build/flowsim [--jobs N]\n' "$0" >&2; exit 2;;
  esac
done
[[ -n "$BUILD_DIR" ]] || { printf 'An explicit --build-dir under simulation/tests/TIMESTAMP/ is required.\n' >&2; exit 2; }
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid job count.\n' >&2; exit 2; }
BUILD_DIR=$(realpath -m -- "$BUILD_DIR")
case "$BUILD_DIR" in "$ROOT_DIR"/tests/*/*) ;; *) printf 'Build directory must be inside simulation/tests/TIMESTAMP/.\n' >&2; exit 2;; esac
cmake -S "$ROOT_DIR/astra-sim-alibabacloud/build/simai_flowsim" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --parallel "$JOBS"
printf 'flowSim bridge: %s/simai_flowsim/libflowsim_bridge.so\n' "$BUILD_DIR"
printf 'SimCCL planner: %s/simai_flowsim/libsimccl_plan.so\n' "$BUILD_DIR"
