# policies 输入模板

用途：绑定方式、KV 门控与预测开关。A 阶段模板为 `fixed-ready.yaml`。

- `binding.mode`：`fixed`（A 阶段唯一支持）或 `window`（K 阶段）。
- `kv_gate.mode`：`ready`（A 阶段唯一支持）、`fifo`（H）、`slo`（J）。
- `prediction.enabled`：A 阶段必须为 `false`，I 阶段实现后才能开启。
- `kv_gate` 其余参数（`block_bytes`、`budget_window_ms`、`concurrency`、`safety_margin`）在 A 阶段只做校验与默认值记录，不参与执行；门控语义在 H 阶段实现。

模板故意写全所有字段，使后续阶段每次只改变一个决策变量，而不是重定义 schema。省略字段会使用默认值并记入场景快照的 `defaults_applied`。
