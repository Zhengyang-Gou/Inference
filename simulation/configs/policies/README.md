# policies 输入模板

- `binding.mode: fixed` 从场景的 `bindings` 读取每个请求的 P/D 位置。
- `binding.mode: rank_round_robin` 按到达顺序和节点、rank 顺序循环分配 P/D worker。Stage M 共享 Attention/EP 场景使用 [轮询模板](rank-round-robin.yaml)，同刻到达保持 trace 顺序。
- `kv_gate.mode: ready` 使逐层 KV 写完后即可提交。`kv_gate.block_bytes` 控制逐层传输的块大小，默认 1 MiB。
- `prediction.enabled` 的配置能力从 I 阶段起开放，运行预测使用 `--predict`。

场景快照继续记录 v1 模板中的历史窗口和预算字段，以便对照已有基线。

## 论文路由基线

Stage M 的 6P2D 场景可在策略文件中设置 `binding.mode`，或在 `inference_sim run` 中使用
`--binding-mode llm_d_topology_aware` 或 `--binding-mode dynamo_load_aware`。
场景引用现有 [6P2D 部署](../deployments/pd-6p2d-ep8-ep16-qwen3-235b.json)。
两条策略逐请求选 P，再从跨节点 `decode0` EP16 实例的 16 个 Attention DP rank 中选 D。
两者使用 `dynamic_paged` 预留，准入沿用 prompt KV 容量检查与 P/D 绑定。D 的目的端在 P
开始前确定，以便首层 KV 就绪即可向目标 rank 传输。同一仿真时刻后续请求可见先前准入的投影。
可继续使用原有 `kv_gate.mode`、EP 网络优先级与统计选项，flowSim 和 ns-3 使用同一套绑定逻辑。

### llm-d Topology-Aware

- 本适配采用 prefill-first。P 的容量检查按缺失 prompt token 计算，候选按
  `2.0 × (P 命中 token / prompt token) + 1.0 × queue_score` 排序。排队数包含待启动和等待
  后续 chunk 的请求，分数在可行 rank 中做反向 min-max 归一化。排队数相同时分数为 1。
  `off` 下仍按最短队列排序，等分按阶段轮转。
- D 继续按 `1.0 × topology_affinity + 1.0 × (1 − KV 利用率)` 排序。GPU 所在节点对应 host，
  所在 NIC Leaf 对应 rack。同 host 得 1.00，同 Leaf 得 0.20，跨 Leaf 得 0.00。
  KV 利用率使用占用与预留之和扣除可淘汰的闲置缓存。D 命中通过减少容量增量和传输量体现。
- P 的两个权重取自 [llm-d-router v1.0.0 的拓扑示例配置](https://github.com/llm-d/llm-d-router/blob/v1.0.0/deploy/config/pd-topology-epp-config.yaml)。
  D 的 affinity 和负载信号参照
  [拓扑 scorer](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/scheduling/scorer/topologyaffinity/scorer.go)
  与 [KV 利用率 scorer](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization/kvcache_utilization.go)。

### NVIDIA Dynamo Load-Aware

- P 成本为 `1.0 × (活跃未命中 token + 新请求未命中 token) / 页大小`。派发时计入
  各请求的缺失 token，到 P 产生首 token 或请求终止时移除。分块 Prefill 的中间进度保留这一项。
- D 成本为 `活跃完整 prompt 块 + 新请求未命中 prompt 块`，每条请求按 16-token 页向下取整。
  绑定后到请求终态前均按完整 prompt 块计入活跃 D 负载（不因缓存命中归零），尾块及输出 KV 页
  由内存账本管理。两侧成本使用已知的 prompt 和本地命中。温度为 0，场景 seed 决定等分选择。
- `off` 模式的缺失量是完整 prompt。Phase 2 使用 v1.4.0 负载评分中的本地重叠项，
  取 1.0 倍 Prefill 负载。本适配使用 GPU 本地缓存，活跃 D 负载按完整 prompt 块追踪以防热卡雪崩。
  [负载评分实现](https://github.com/ai-dynamo/dynamo/blob/v1.4.0/lib/kv-router/src/scheduling/selector.rs)
  · [分离式路由](https://github.com/ai-dynamo/dynamo/blob/v1.4.0/lib/llm/src/kv_router/prefill_router/mod.rs)
