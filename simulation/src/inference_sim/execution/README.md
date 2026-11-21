# 逐层计算与本地批执行

状态：2026-11-17 修复后重新验收通过。实际范围为 E：TP 层执行、部署绑定、原生 Vidur 批次输入与共用本地队列，EP/DP 层执行拒绝。详见 [修复报告](../../../docs/inference/ae_repair.md)，总证据 `simulation/tests/2026-11-17_19-29-46/`；历史记录保留。

## 组成

| 文件 | 职责 |
| --- | --- |
| `profile.py` | 纯计算 profile：`ns = base + per_token * tokens`，整数纳秒，显式不含通信分量 |
| `graph.py` | `build_layer_plan`：把一批 token 展开成片段 DAG |
| `vidur_adapter.py` | 原生 Vidur Request/Batch 输入校验与共享 StageQueue 接入 |
| `runner.py` | `StageExecutor`：依赖驱动推进、计算资源容量 1、层就绪事件 |

## 关键约定

- **计算与通信分开**：profile 只给纯计算耗时；通信等待来自 flowSim 的完成事件。任何把 TP/PP 通信折进 profile 的做法都会重复计时，文档加载时直接拒绝。
- **依赖**：片段只有在全部声明依赖完成后才开始。层内顺序为 `attention → [AllReduce] → mlp → [AllReduce]`，层间依赖上一层的终点。
- **计算资源**：一个 stage 同时只跑一个计算片段，按就绪顺序 FIFO 选择；不会让两个批次的计算片段在同一个 GPU 上重叠。
- **重叠策略**：`none` 表示计算结束后仍占住 GPU 直到本批次的集合通信完成（批次之间严格串行）；`across_batches` 表示计算一结束就释放 GPU，其他批次可以使用。批次内部的依赖在两种策略下完全相同。
- **层就绪**：使用 `LAYER_READY`（`layer` 身份为 `<instance>/s<stage>/l<layer>`）。绑定具体 KV 块是 F 阶段的事，此处不伪造 KV 身份。
- **流水线发送**：`stage_send` 生成一条真实 p2p 流，与集合通信共用全局流号/tag 分配器。

## 边界

- 一个执行器只驱动一个 stage；多 stage 编排与请求调度属于 G。
- 计算资源不做抢占、不做多流优先级。
- 合成 profile 只证明依赖与记录正确，不构成硬件性能结论。
- 原生 Vidur Request/Batch 只作为输入读取，不接管请求生命周期；不包含 KV 对象和容量账本。
- 原生 Vidur 输入依赖 networkx>=3.1，可通过项目的 vidur 可选依赖安装；远程验证使用 networkx==3.1。
- EP/DP 层执行显式拒绝（ep=dp=1）；未接入 Vidur 时间预测器。

接口与限制详见 `simulation/docs/inference/interfaces.md` 第 10 节。
