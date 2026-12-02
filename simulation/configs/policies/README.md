# policies 输入模板

- `binding.mode: fixed` 从场景的 `bindings` 读取每个请求的 P/D 位置。
- `binding.mode: rank_round_robin` 按到达顺序和节点、rank 顺序循环分配 P/D worker。Stage M 共享 Attention/EP 场景使用 [轮询模板](rank-round-robin.yaml)，同刻到达保持 trace 顺序。
- `kv_gate.mode: ready` 使逐层 KV 写完后即可提交。`kv_gate.block_bytes` 控制逐层传输的块大小，默认 1 MiB。
- `prediction.enabled` 的配置能力从 I 阶段起开放，运行预测使用 `--predict`。

场景快照继续记录 v1 模板中的历史窗口和预算字段，以便对照已有基线。

## 论文路由基线

Stage M 的 [6P2D 部署](../deployments/pd-6p2d-ep8-ep16-qwen3-235b.json)有六个 DP8+EP8
Prefill 实例和一个跨节点的 DP16+EP16 Decode 实例。用 `binding.mode` 或 CLI 的 `--binding-mode`
选择下述基线。每条请求先选 P，再从可达的 D rank 中选择目的端。两端都以
`physical_bytes + (prompt_tokens − hit) × shard_token_bytes ≤ capacity_bytes` 检查容量，
`physical_bytes` 已扣除可淘汰的闲置缓存。基线均使用 `dynamic_paged`，绑定时只计入 prompt KV。
同一仿真时刻的后续请求可见前次准入投影。flowSim 和 ns-3 共用此绑定逻辑，`--prefix-cache-mode pd`
启用两端 GPU 本地 LRU 前缀缓存。

### llm-d Topology-Aware · `llm_d_topology_aware`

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

### llm-d P/D 默认权重 · `llm_d_default`

- P 分数为 `3.0 × (p_hit / prompt_tokens) + 2.0 × queue_score + 2.0 × kv_free_score`。
  排队数满足 `prefill_active and not prefill_running`。在可行 P rank 中计算
  `queue_score = 1 − (waiting − min_waiting) / (max_waiting − min_waiting)`，
  排队数全相同时取 `1.0`。队列和 KV 项的总权重为 4，可以共同压过前缀项的最大分数 3。
- D 分数为 `kv_free_score`。P、D 两侧的 `kv_free_score = 1.0 − physical_bytes / capacity_bytes`。
  两侧均取最高分，等分时各自轮转。D 评分不含 host 或 Leaf 亲和性。
- P 权重来自 llm-d 的 P/D Prefill 评分配置，rank 粒度沿用 Wide-EP 的 per-DP-rank 端点。
  D 的单项评分针对本仿真的非阻塞 Leaf-Spine。[P/D Prefill 配置](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/deploy_models_using_distributed_inference_with_llm-d/deploying-models-topology-selector_topology-selector)
  · [llm-d Wide-EP 路由](https://github.com/llm-d/llm-d/blob/main/docs/architecture/disaggregation/wide-expert-parallelism.md)

### NVIDIA Dynamo · `dynamo_load_aware` / `dynamo_ep_aware`

- CLI 参数 `--dynamo-overlap-credit` 和 `--dynamo-overlap-decay` 接受有限非负浮点数，
  默认分别为 `1.0` 和 `0.0`。最小化 P 成本，公式如下。

  ```text
  min_active       = min(active[p] for p in feasible_prefill_ranks)
  excess_blocks    = (active[p] − min_active) / page_tokens
  effective_credit = credit / (1 + decay × excess_blocks)
  P_cost           = max(0, active[p] + prompt_tokens − effective_credit × p_hit) / page_tokens
  ```

- `dynamo_load_aware` 的 `active[p]` 是该 rank 已分配请求的未命中 prompt token 数。每条请求从
  派发计入，到 P 产生首 token 或请求终止时移除，分块 Prefill 的中间进度保留这一项。
  默认参数的 P 成本为 `(活跃未命中 token + 新请求未命中 token) / page_tokens`。
- `dynamo_ep_aware` 把 `active[p]` 替换为单 rank 活跃负载与所在实例所有 rank 均值的较大值
  `max(rank_active[p], sum(rank_active[r] for r in group_ranks) / len(group_ranks))`，
  既感知同 EP 实例拥塞又不稀释本 rank 积压，保留本 rank 的命中 credit。
  相同成本先选单 rank 活跃负载较小者，再由场景 seed 决定。`dynamo_load_aware` 的等分直接用场景 seed。
- 两者的 D 成本均为 `active_decode_blocks[d] + (prompt_tokens − d_hit) // page_tokens`。
  每条已绑定且未终止的请求以 `prompt_tokens // page_tokens` 贡献活跃块，P/D 页大小默认 16 token。
  尾块和实际生成的输出 KV 由内存账本管理。D 等分使用场景 seed。
- P 成本参照 Dynamo 的本地前缀重叠 credit 与衰减。本仿真的 decay 按超额活跃页计量。
  v1.4.0 上游还把超额页数除以新请求的页数，调参时需使用相应口径。
  [v1.4.0 负载评分](https://github.com/ai-dynamo/dynamo/blob/v1.4.0/lib/kv-router/src/scheduling/selector.rs)
  · [v1.4.0 分离式路由](https://github.com/ai-dynamo/dynamo/blob/v1.4.0/lib/llm/src/kv_router/prefill_router/mod.rs)

### Mooncake Conductor 风格 · `min_ttft`

- P 对每个可行 rank 调用和 `window_joint` 相同的
  `AnalyticalPredictor.predict_prefill(state, p, req, now_ns, p_hit_tokens=p_hit)`。
  按 `(ttft, p_done, tokens + running_tokens, instance, rank)` 从小到大选择。
- D 按 `(physical_bytes, len(contexts), instance, rank)` 从小到大选择。路由只看当前物理 KV、
  P 的预测 TTFT 和逐请求准入投影。Handoff 诊断使用静态链路速率与零排队，路由不使用
  `ΔExt_P`、窗口交换、网络拥塞预测或未来输出长度。
  [Mooncake FAST ’25，Conductor 与 Local Cache-Aware 对照](https://www.usenix.org/conference/fast25/presentation/qin)

### SGLang 双阈值缓存路由 · `sglang_cache_aware`

- `load[p]` 计入等待和运行中的 Prefill 请求。对可行 P rank，若
  `max_load − min_load > 32` 且 `(min_load == 0 or max_load > 1.5 × min_load)`，选最小负载。
- 负载均衡且存在 `p_hit / prompt_tokens > 0.5` 时，取最高命中比例，再比较负载。
  其余情况取最小负载。所有剩余等分按 P 侧轮转。
- D 先最小化 `len(contexts)`，再最小化 `physical_bytes`，仍相等则轮转。
- 双阈值来自 SGLang Gateway。本仿真按完整 prompt 的缓存哈希链匹配 GPU 本地前缀，
  低命中时回退至最短队列。v0.5.9 的近似树路由在低命中时比较树大小。
  [SGLang v0.5.9 cache_aware.rs](https://github.com/sgl-project/sglang/blob/v0.5.9/sgl-model-gateway/src/policies/cache_aware.rs)

### 本地前缀亲和下界 · `prefix_only`

- P 最大化 `p_hit`。等分时最小化 `group_load = sum(tokens + running_tokens for rank in group)`，
  然后最小化该 rank 的 `tokens + running_tokens`，仍相等则轮转。
- D 最大化 `d_hit`，等分先最小化 `physical_bytes`，再轮转。

## 逐层 KV 门控

`kv_gate.mode` 和 `--kv-gate-mode` 支持 `ready`、`srpt`、`edf`、`p_ffls`。
`srpt` 在每次门控决策按 `remaining = (prompt_tokens − d_hit) × token_bytes − completed_kv_bytes`
从小到大放行已就绪的块。未完成的在途块继续计入剩余量，已提交块继续传输至完成。
普通流量使用 PG3 并遵守两端在途窗口，继承已降级请求的 PG4 和保底服务规则。
[Schrage，Shortest Remaining Processing Time](https://doi.org/10.1287/opre.16.3.687)

在 `simulation/` 下运行 `tests/scheduling/run.py --prefix-smoke` 可单独复现 Stage M 的 6P2D 双后端 `pd` 冒烟。
