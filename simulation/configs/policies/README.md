# policies 输入模板

- `binding.mode: fixed` 从场景的 `bindings` 读取每个请求的 P/D 位置。
- `binding.mode: rank_round_robin` 按到达顺序和节点、rank 顺序循环分配 P/D worker。Stage M 共享 Attention/EP 场景使用 [轮询模板](rank-round-robin.yaml)，同刻到达保持 trace 顺序。
- `kv_gate.mode: ready` 使逐层 KV 写完后即可提交。`kv_gate.block_bytes` 控制逐层传输的块大小，默认 1 MiB。
- `prediction.enabled` 的配置能力从 I 阶段起开放，运行预测使用 `--predict`。

场景快照继续记录 v1 模板中的历史窗口和预算字段，以便对照已有基线。

## 论文路由基线

Stage M 的 [6P2D 部署](../deployments/pd-6p2d-ep8-ep16-qwen3-235b.json)有六个 DP8+EP8
Prefill 实例和一个跨节点 DP16+EP16 Decode 实例。使用 `binding.mode` 或 `--binding-mode`
选模式。即时基线先筛可行 Prefill rank，再从所选 P 可达的 Decode rank 中选择。
两端硬准入检查 `physical_bytes + prompt 私有字节 + 新锁定缓存的增量 ≤ capacity_bytes`。
`physical_bytes` 包含占用和预留，扣除可淘汰缓存。同刻的后续请求可见前一笔准入投影。
三个上游路由和 `min_ttft` 使用 `dynamic_paged`，绑定时按 prompt 容量准入。
flowSim 和 ns-3 共用路由实现。`--prefix-cache-mode pd` 启用两端 GPU 本地 LRU 前缀缓存。

### llm-d P/D · `llm_d_default`

版本锚定为指南 `a2c4f1a` 与 Router `0a380e4`。

- P 绑定时按与 `token-load-scorer` 一致的口径计入 `prompt_tokens − min(routing_hit, 131,072 向下对齐块)`
  （使用重算末 token 前的完整缓存命中，避免 100% 命中多记 1 token），运行及续算 chunk 期间保留全量，
  首 token（首响应字节的仿真映射）或终态时释放。同刻有新绑定时立即投影。
- 前缀亲和先选块命中率 `≥0.8` 的候选；查找最多覆盖 131,072 token，查询尾部不足一块也计入
  分母。存在命中候选和其他候选时，分别用组内最小在途未命中 token 除以当前场景 compute profile
  自动校准的单 rank 峰值 Prefill 吞吐（可用 `--llm-d-peak-prefill-tps` 显式覆盖）比较积压时间。
  若命中组比其他组慢 **严格超过 18 秒**，保留全体候选；否则只保留命中组。
  没有命中候选时保留全体。命中来自 GPU 本地完整块，映射上游近似索引。此信号不估算 EP peer 的同步等待。
- `token-load-scorer` 取最大 `1 − min(既有在途未命中 token + 新请求候选未命中 token, 4_194_304) / 4_194_304`。
  新请求命中与在途记账均采用重算末 token 前的亲和查询命中量，保持与上游 `inflight-load-producer` 一致。
- D 使用绑定至终态的活跃请求数。在候选内反向 min-max 归一化，全等为 `1.0`。
  上游 scorer 按最大值归一化，并对零请求候选给 `1.0`。它是 D 唯一的 scorer，两种归一化选点及同分一致。
- P/D 同分候选按 `(instance, rank)` 排序，使用完整候选池的独立计数器轮转。计数器随每次选点推进，
  包括只有一个最高分候选时。

[上游 P/D 配置](https://github.com/llm-d/llm-d/blob/a2c4f1a3b6ecf535387e6739f53e889a79453563/guides/pd-disaggregation/router/pd-disaggregation.values.yaml) · [亲和过滤](https://github.com/llm-d/llm-d-router/blob/0a380e4dcfd2e00ab6adeec90dcf0bc7b79384e4/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity/plugin.go) · [活跃请求 scorer](https://github.com/llm-d/llm-d-router/blob/0a380e4dcfd2e00ab6adeec90dcf0bc7b79384e4/pkg/epp/framework/plugins/scheduling/scorer/activerequest/active_request.go) · [picker](https://github.com/llm-d/llm-d-router/blob/0a380e4dcfd2e00ab6adeec90dcf0bc7b79384e4/pkg/epp/framework/plugins/scheduling/picker/maxscore/picker.go)

### NVIDIA Dynamo · `dynamo_ep_aware`

版本口径为 NVIDIA Dynamo `v1.7.1` 发布线，公式与 picker 锚定到 `main 2ca07f6`（模式标识符保持历史名称 `dynamo_ep_aware`，内部完全对齐上游原版 Dynamo P/D 路由）。

- P 从绑定至首 token 或终态，静态计入单个 rank 自身的 `prompt − routing_hit`（使用重算末 token 前的完整缓存命中），
  按本 rank 在途负载 `active = rank_active` 评分，不施加自定义 EP 组均值代理。
- `P_page` 来自 workload 的 `prefix_block_tokens`（即使关闭缓存也保留此粒度），缺省为 16 token。
  `D_page` 来自 Decode 动态分配页（16 token）。两者独立。

  ```text
  request_blocks   = max(1, ceil(prompt / P_page))
  excess_blocks    = (active − min_active) / P_page
  effective_credit = credit / (1 + decay × excess_blocks / request_blocks)
  P_cost           = max(0, active + prompt − effective_credit × routing_hit) / P_page
  ```

  `min_active` 取可行 Prefill rank。CLI `--dynamo-overlap-credit`、`--dynamo-overlap-decay`
  分别默认 `1.0` 和 `0.0`。以本地 GPU 未命中量刻画 Prefill，不计多层或跨节点缓存 credit。
- D 对齐上游普通 P/D 覆盖（`assume_kv_reuse = false`、`overlap_score_credit = 0`、`track_prefill_tokens = false`）：
  不做活跃共享块去重，每条绑定至终态的活跃请求独立计 `floor(prompt / D_page)` 个完整块，候选请求计
  `ceil(prompt / D_page)`，总成本为 `Σ floor(已绑定 prompt / D_page) + ceil(候选 prompt / D_page)`。
  空闲 LRU 命中与活跃共享前缀均不扣减 D 成本；候选 15、16、17、31 token 分别计 1、1、2、2 页，
  绑定后分别追踪 0、1、1、1 个完整页。输出页不进入成本。
- P/D 同分均用场景 seed 随机选择。仿真从 P/D 绑定起预占 D，作为上游 D 派发前预占的映射。

[上游负载模型](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/routing-concepts) · [评分](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/selector/reference.rs#L232-L304) · [D 候选尾块](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/types.rs#L556-L572) · [分离式 D 覆盖](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/host/src/prefill_router/mod.rs#L687-L703)

### SGLang Router · `sglang_cache_aware`

版本口径为 `sgl-router v0.1.0`，源码锚定到 `main fd42f76` 的
`--chat-routing reorg --policy cache_aware --affinity-mode balanced`，D 使用 `power_of_two`。

- P 以 GPU 本地 token/block 命中筛选亲和候选。默认匹配 `≥1024` token，可用
  `--sglang-cache-affinity-min-matched-tokens` 调整，或用
  `--sglang-cache-affinity-min-match-ratio` 加入 `≥` 的比例门槛，默认无比例限制。
  筛选用执行重算最后一 token 前的缓存命中量。命中候选依次按本请求未命中 token、
  Prefill 压力、`(instance, rank)` 升序排序。
- Prefill 压力元组采用 `(排队未命中 token + 当前运行 chunk 的未完成 token, 等待 Prefill 请求数, 运行中 Prefill 请求数)`，
  对齐上游 `compare_prefill_engines` 的负载比较次序（以 chunk 完成事件扣减 token，首 token 或终态时释放）。
  从亲和首选之外的合格候选抽取至多两个，按该 Prefill 压力元组取低者为备选，完全同分取样本内先出现者。
  若无匹配，直接用备选。`balanced` 比较时分别给首选和备选的待处理 token 加上本请求的未命中 token，
  仅当首选**严格超过**备选的 2 倍且差值**严格超过** 1024 token 才切换。
  P 压力采用 rank 快照，未加入同步组等待、外部索引、queue-time feed 或上游其他 admission 信号。
- D 从有容量且所选 P 可达的 rank 中无放回抽两个，只有一个时直接选。依次比较等待进入
  Decode 的已绑定请求数、已进入 `DECODING` 的活跃序列数、`physical_bytes / capacity_bytes`、
  `physical_bytes`。已绑定但尚未进入首次 Decode 波次的请求（包括 KV 交接中及 `DECODE_READY`）
  计为等待。已开始 Decode 的序列在步间仍计为运行中，终态释放。完全同分取样本内先出现者。
  P/D 的抽样均使用场景 seed。

[现行架构](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/ARCHITECTURE.md) · [缓存排序与回退](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/src/policies_reorg/cache_aware.rs) · [balanced 比较](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/src/policies_reorg/affinity.rs#L44-L68) · [Decode 负载比较](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/src/state/load_monitor/engine_ranking.rs#L85-L100)

### 本地最小预测 TTFT · `min_ttft`

P 对每个可行 rank 调用和 `window_joint` 相同的 `AnalyticalPredictor.predict_prefill`，按
`(ttft, p_done, tokens + running_tokens, instance, rank)` 选择。D 按
`(physical_bytes, len(contexts), instance, rank)` 选择。Handoff 诊断使用静态链路速率与零排队。
该对照采用 Mooncake 的缓存感知最小 TTFT 思路，并使用本项目的 EP 预测和 Decode 排序。
[Mooncake FAST ’25](https://www.usenix.org/conference/fast25/presentation/qin)

### 本地最小负载 · `least_loaded`

P 依次比较 EP 组排队与运行中 token 总和、rank 的同口径 token 数、rank 请求数、实例名和 rank。
D 依次比较 `effective_bytes`、实例名和 rank。在默认动态页与滚动预测下，
`effective_bytes` 含预计尚未分配的 Decode 增长。硬准入仍按 prompt 物理容量。
本地缓存用于准入、预测以及准入后的投影。

## 逐层 KV 门控

`kv_gate.mode` 和 `--kv-gate-mode` 支持 `ready`、`srpt`、`edf`、`p_ffls`。
`srpt` 在每次门控决策按 `remaining = (prompt_tokens − d_hit) × token_bytes − completed_kv_bytes`
从小到大放行已就绪的块。未完成的在途块继续计入剩余量，已提交块继续传输至完成。
普通流量使用 PG3 并遵守两端在途窗口，继承已降级请求的 PG4 和保底服务规则。
[Schrage，Shortest Remaining Processing Time](https://doi.org/10.1287/opre.16.3.687)

在 `simulation/` 下运行 `tests/scheduling/run.py --prefix-smoke` 可单独复现 Stage M 的 6P2D 双后端 `pd` 冒烟。
