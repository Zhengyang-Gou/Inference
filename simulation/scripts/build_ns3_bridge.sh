#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
BUILD_DIR=""
JOBS=4
while (($#)); do
  case "$1" in
    --build-dir) BUILD_DIR=${2:?Missing build directory}; shift 2;;
    --jobs) JOBS=${2:?Missing job count}; shift 2;;
    *) printf 'Usage: %s --build-dir simulation/tests/TIMESTAMP/build/ns3 [--jobs N]\n' "$0" >&2; exit 2;;
  esac
done
[[ -n "$BUILD_DIR" ]] || { printf 'An explicit --build-dir is required.\n' >&2; exit 2; }
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { printf 'Invalid job count.\n' >&2; exit 2; }
BUILD_DIR=$(realpath -m -- "$BUILD_DIR")
run_path=${BUILD_DIR#"$ROOT_DIR/tests/"}
if [[ "$run_path" == "$BUILD_DIR" || "$run_path" != */* ||
      ! "${run_path%%/*}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}(-[0-9]{1,9})?$ ]]; then
  printf 'Build directory must be inside simulation/tests/YYYY-MM-DD_HH-mm-ss/.\n' >&2
  exit 2
fi

cmake -S "$ROOT_DIR/astra-sim-alibabacloud/build/simai_ns3_bridge" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --parallel "$JOBS" --target ns3_bridge SimCCLPlan
printf 'ns-3 bridge: %s/libns3_bridge.so\n' "$BUILD_DIR"
printf 'SimCCL planner: %s/libsimccl_plan.so\n' "$BUILD_DIR"
