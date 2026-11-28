# policies 输入模板

- `binding.mode: fixed` 从场景的 `bindings` 读取每个请求的 P/D 位置。
- `binding.mode: rank_round_robin` 按到达顺序和节点、rank 顺序循环分配 P/D worker。Stage M 共享 Attention/EP 场景使用 [轮询模板](rank-round-robin.yaml)，同刻到达保持 trace 顺序。
- `kv_gate.mode: ready` 使逐层 KV 写完后即可提交。`kv_gate.block_bytes` 控制逐层传输的块大小，默认 1 MiB。
- `prediction.enabled` 的配置能力从 I 阶段起开放，运行预测使用 `--predict`。

场景快照继续记录 v1 模板中的历史窗口和预算字段，以便对照已有基线。
