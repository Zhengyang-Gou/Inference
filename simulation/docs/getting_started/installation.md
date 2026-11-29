# Build the simulator

[中文版](../CN/getting_started/installation.md)

On s223, use the existing `simai` environment. The build uses Bash, CMake, a C++17 compiler and the pinned ns-3 submodule. The request-level CLI uses Python 3.10 or newer and PyYAML for YAML inputs.

From the Inference checkout root, initialize the pinned dependency and create a run directory.

```bash
git submodule update --init --recursive
cd simulation
RUN="$PWD/tests/$(TZ=Asia/Shanghai date +%Y-%m-%d_%H-%M-%S)"
mkdir "$RUN"
CONDA=/home/s223/miniconda3/bin/conda
"$CONDA" run -n simai --no-capture-output \
  bash scripts/build.sh -c flowsim --build-dir "$RUN/build/flowsim" --jobs 4
"$CONDA" run -n simai --no-capture-output \
  bash scripts/build.sh -c ns3_bridge --build-dir "$RUN/build/ns3" --jobs 4
```

Use [the build options](../configuration/build-options.md) to locate the shared libraries. Continue with the [request-level quick start](quickstart.md) or run the [versioned scheduling regression](../../tests/README.md), which can build both backends itself.

For the standalone SimCCL flow planner, see the [bundled SimCCL documentation](../../SimCCL/README.md).
