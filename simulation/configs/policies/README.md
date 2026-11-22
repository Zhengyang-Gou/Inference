# policies 输入模板

用途：绑定方式、KV 门控与预测开关。A 阶段模板为 `fixed-ready.yaml`。

- `binding.mode` 支持 `fixed`、`window`（K/L 和 Stage M 共享 Attention/EP）及 `rank_round_robin`（Stage M 共享 Attention/EP）。
- `kv_gate.mode`：`ready`（A 阶段唯一支持）、`fifo`（H）、`slo`（J）。
- `prediction.enabled`：A 阶段必须为 `false`，I 阶段实现后才能开启。
- `kv_gate` 其余参数（`block_bytes`、`budget_window_ms`、`concurrency`、`safety_margin`）在 A 阶段只做校验与默认值记录，不参与执行；门控语义在 H 阶段实现。

模板故意写全所有字段，使后续阶段每次只改变一个决策变量，而不是重定义 schema。省略字段会使用默认值并记入场景快照的 `defaults_applied`。

Stage M 的 [rank-window](rank-window.yaml) 按节点、rank 和路径负载筛选可达候选，再用窗口调度器的影子预测评价 TTFT、交接和最大 ITL。候选搜索使用 `--binding-budget` 限定评估次数。 [rank-round-robin](rank-round-robin.yaml) 按请求到达顺序和节点、rank 顺序循环分配 P/D worker。同一到达时刻保持 trace 顺序。
