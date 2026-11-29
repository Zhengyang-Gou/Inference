# 请求级推理仿真开发文档

通过 `python -m inference_sim run` 在 flowSim 或 ns-3 上运行同一请求级场景。P/D 绑定支持 `fixed`、`rank_round_robin`、`least_loaded` 和 `window_joint`。逐层 KV 可就绪直发，也可用 EDF 或 P-FFLS 调度。Stage M 连接逐层 MoE 执行、KV 传输与多跳网络。[构建与运行](../CN/getting_started/installation.md) · [架构](architecture.md) · [调度回归](../../tests/README.md)

各阶段的历史实现和运行证据见 [验收记录](acceptance_log.md)。当前入口与配置见 [接口约定](interfaces.md)。TP 执行与 Vidur 批次接入的历史复验见 [A–E 修复报告](ae_repair.md)，64 GPU 的 Stage M 证据见 [MoE 验收](moe64_acceptance.md)。

| 建议阅读顺序 | 文档 | 内容 |
| --- | --- | --- |
| 1 | [开发顺序与阶段交付](implementation_plan.md) | A～L 的硬前置、开发内容、交付结果、阶段状态与证据 |
| 2 | [开发细则](development_rules.md) | 远程开发流程、模块所有权、时间/身份/单位、资源和建模约束 |
| 3 | [验收要求](validation.md) | 分阶段必验场景、不变量、指标、证据格式和通过条件 |
| 4 | [目录约定](directory_layout.md) | 源码、配置、性能数据、文档与测试的放置位置 |
| 5 | [架构](architecture.md) | 请求、计算、通信、KV 与资源闭环 |
| 6 | [接口约定](interfaces.md) | 已实现的配置/身份/事件/记录契约与后续待实现接口 |
| 7 | [flowSim 后端](../flowsim_backend.md)、[ns-3 桥接](../../astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/README.md) | 后端建模、接口与运行方式 |

研究目标依据本地 `Inference/design/01-proposal/joint_scheduling_explanation.md`。源码位于 `simulation/src/inference_sim/`，原生接口位于 flowSim 和 ns-3 各自的 `bridge/`。文档中标注“待实现”的部分不代表功能已实现，也不构成自动安装、构建或运行授权。
