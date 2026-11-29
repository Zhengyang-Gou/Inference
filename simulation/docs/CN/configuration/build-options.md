# 后端构建目标

[English](../../configuration/build-options.md)

以下命令在 `simulation/` 下运行。按[构建指南](../getting_started/installation.md)创建本轮时间戳目录 `RUN`。

| 后端 | 构建命令 | 请求级共享库 |
|---|---|---|
| flowSim | `bash scripts/build.sh -c flowsim --build-dir "$RUN/build/flowsim"` | `"$RUN/build/flowsim/simai_flowsim/"` 下的 `libflowsim_bridge.so` 和 `libsimccl_plan.so`。 |
| ns-3 | `bash scripts/build.sh -c ns3_bridge --build-dir "$RUN/build/ns3"` | `"$RUN/build/ns3/"` 下的 `libns3_bridge.so` 和 `libsimccl_plan.so`。 |

`-c` 与 `--compile` 等价。`--jobs N` 指定单个构建的并行任务数，默认为 4。入口分别转发给 `scripts/build_flowsim.sh` 和 `scripts/build_ns3_bridge.sh`。用 `bash scripts/build.sh --help` 查看支持的目标。运行请求级 CLI 时使用 `--network-backend flowsim` 或 `--network-backend ns3`，并通过 `--build-dir` 传递对应目录。
