# Backend build targets

[中文版](../CN/configuration/build-options.md)

Run the commands from `simulation/`. Set `RUN` to a new timestamped directory as shown in the [build guide](../getting_started/installation.md).

| Backend | Dispatcher command | Request-level libraries |
|---|---|---|
| flowSim | `bash scripts/build.sh -c flowsim --build-dir "$RUN/build/flowsim"` | `"$RUN/build/flowsim/simai_flowsim/"` contains `libflowsim_bridge.so` and `libsimccl_plan.so`. |
| ns-3 | `bash scripts/build.sh -c ns3_bridge --build-dir "$RUN/build/ns3"` | `"$RUN/build/ns3/"` contains `libns3_bridge.so` and `libsimccl_plan.so`. |

`-c` and `--compile` are equivalent. `--jobs N` sets the positive parallel job count for either build and defaults to 4. The dispatcher forwards options to `scripts/build_flowsim.sh` and `scripts/build_ns3_bridge.sh` respectively. `bash scripts/build.sh --help` lists the supported targets. For CLI runs, set `--network-backend flowsim` or `--network-backend ns3` and pass the corresponding directory to `--build-dir`.
