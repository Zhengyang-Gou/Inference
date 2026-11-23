# 逐层计算与本地批执行

| 文件 | 职责 |
| --- | --- |
| `profile.py` | 计算 profile 和整数纳秒耗时 |
| `graph.py` | 将批次展开为计算、通信和层就绪的依赖图 |
| `runner.py` | 按依赖计数和计算 rank 调度片段，发布层就绪事件 |
| `vidur_adapter.py` | 将原生 Vidur Request 和 Batch 转成在线执行器的批次输入 |

执行器通过反向依赖释放就绪片段，并用提交顺序决定同等就绪时的优先级。`none` 在后继通信完成前保留相应计算 rank。`across_batches` 在计算结束时释放 rank。通信耗时由 flowSim 完成事件决定。

Stage E 的验收覆盖 TP 层执行和原生 Vidur 批次输入。Stage M 执行 MoE Attention 和 EP 轮次，共享 Attention/EP 的部署每个 rank 独立占用计算资源。Vidur 批次适配依赖可选的 `networkx>=3.1`。

现行接口见 [执行接口](../../../docs/inference/interfaces.md)。阶段用例见 [验收记录](../../../docs/inference/acceptance_log.md)。
