# 基线算法核验报告

- 核验日期：2026-12-05（Asia/Shanghai）
- 源码工作区：`s223:/home/s223/m0nesy/Inference/simulation`
- 审计提交：`a86a26860f4620bd4afa01b0d8cf8d616939a2c3`

**三个带上游名称的模式都存在会改变选点的差异。** `llm_d_default` 的 Prefill 权重能追溯到 llm-d v0.8.0 P/D 指南，但 Decode 与历史、现行指南均不同。`dynamo_ep_aware` 保留了 Dynamo 默认的静态 Prefill 记账，差异集中在 decay 归一化和 Decode 块投影。`sglang_cache_aware` 复现了旧 Model Gateway 的双阈值框架，采用官方调参示例的阈值，缓存信号和 Decode 选择仍是本地实现。`min_ttft` 和 `least_loaded` 适合作为本地对照。

对照了[仓库调度审计](scheduling_algorithm_audit.md)第 159–184 行、[策略说明](../../configs/policies/README.md)第 10–75 行、两个测试文件和官方源码。两份测试共 **31 项通过，另有 33 个子测试通过**。审计和测试期间工作区无改动。

## 1. 逐项源码对照

以下本地行号以 `src/inference_sim/scheduling/` 为基准。五个模式共用即时准入与同刻投影。`paper_baselines.py:131–156` 先筛有容量、且能组成可达 P/D 对的 rank，再先选 P、后选 D。`macro_binder.py:51–79,93–133` 的容量检查包含新 prompt 私有字节及锁定缓存带来的增量。`state.py:289–335,366–373` 的 `physical_bytes` 计入已占用与已预留字节，扣除可淘汰缓存。Prefill 命中最多计 `prompt−1`，Decode 可以全命中。四个 paper 模式的 D `contexts` 从绑定起就包含该请求，即使它还在 Prefill 或等待 KV 交接，见 `pipeline.py:132–173`。

### `llm_d_default`

- **上游版本。** llm-d **v0.8.0** P/D 指南锁定 EPP **v0.9.0**。P 使用 `prefix-cache-scorer : queue-scorer : kv-cache-utilization-scorer = 3:2:2`，D 使用 `active-request-scorer : prefix-cache-scorer = 2:3`。现行指南 `a2c4f1a` 与 Router `0a380e4` 在 P 使用前缀亲和过滤和 `token-load-scorer`，D 使用 `active-request-scorer`。现行 P token 分数计既有在途未命中工作和新请求的候选未命中量，按默认 `4,194,304` token 截顶归一化。指南的亲和过滤使用 `33,821 token/s` 校准值。P 侧在派发时计入，首响应字节释放，配置 KV 事件时可更早释放。D 请求数随响应生命周期释放。[历史 P/D 配置](https://github.com/llm-d/llm-d/blob/v0.8.0/guides/pd-disaggregation/router/pd-disaggregation.values.yaml#L14-L42) · [历史依赖版本](https://github.com/llm-d/llm-d/blob/v0.8.0/guides/env.sh) · [现行 P/D 配置](https://github.com/llm-d/llm-d/blob/a2c4f1a3b6ecf535387e6739f53e889a79453563/guides/pd-disaggregation/router/pd-disaggregation.values.yaml#L19-L60) · [现行 token scorer](https://github.com/llm-d/llm-d-router/blob/0a380e4dcfd2e00ab6adeec90dcf0bc7b79384e4/pkg/epp/framework/plugins/scheduling/scorer/tokenload/token_load.go#L94-L128) · [在途负载生命周期](https://github.com/llm-d/llm-d-router/blob/0a380e4dcfd2e00ab6adeec90dcf0bc7b79384e4/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/producer.go#L656-L715)
- **本地实现。** `paper_baselines.py:42–48,74–85` 只数同 rank 已绑定、Prefill 尚未结束、当前没有运行 chunk 的请求。chunk 开跑离开队列计数，完成后若待续算就重新计入，首 token 后移除，见 `pipeline.py:273–295,333–337`。队列反向 min-max 归一化、全等给 `1.0`，与历史 scorer 一致。本地前缀项用 `hit_tokens/prompt_tokens`，上游用匹配块数除以总块数。本地 KV 项用仿真账本的空闲比例，上游读取引擎上报的 KV 利用率。`paper_baselines.py:119–122` 的 D 只取 KV 最空闲的 rank。本地 P/D 各用一个跨请求计数器在并列集合中轮转（`66–72`）。历史 EPP v0.9.0 随机打破同分，现行 Router 先按 endpoint 名排序，再按候选池计数器轮转。[历史前缀 scorer](https://github.com/llm-d/llm-d-router/blob/v0.9.0/pkg/epp/framework/plugins/scheduling/scorer/prefix/plugin.go#L105-L122) · [历史队列 scorer](https://github.com/llm-d/llm-d-router/blob/v0.9.0/pkg/epp/framework/plugins/scheduling/scorer/queuedepth/queue.go#L77-L107) · [历史 picker](https://github.com/llm-d/llm-d-router/blob/v0.9.0/pkg/epp/framework/plugins/scheduling/picker/maxscore/picker.go#L85-L101) · [现行 picker](https://github.com/llm-d/llm-d-router/blob/0a380e4dcfd2e00ab6adeec90dcf0bc7b79384e4/pkg/epp/framework/plugins/scheduling/picker/maxscore/picker.go#L89-L121)
- **EP8 偏差。** DP rank 作为端点有官方 Wide-EP 先例。同一个 `queue=0` 可能表示整个实例空闲，也可能表示同组正在跑一轮、该 rank 当前无排队。后者仍受组同步约束。热 rank 正在运行时也可能显示 `queue=0`，命中分或轮转足以把请求送进忙组。[Wide-EP 端点与组同步](https://github.com/llm-d/llm-d/blob/a2c4f1a3b6ecf535387e6739f53e889a79453563/docs/architecture/disaggregation/wide-expert-parallelism.md#dp-aware-routing)

### `dynamo_ep_aware`

- **上游版本与公式。** 核对 NVIDIA Dynamo **v1.7.1** 发布线和官方 `main` `2ca07f6`，以下实现细节以该 commit 为准。默认静态模型把已分配请求的未命中 Prefill 工作全额记到 Prefill 完成信号，AIS 是可选模型。基础成本为 `prefill_load_scale × max(0, 原始 P 块 − 各层缓存 credit) + projected_decode_blocks + decode_active_request_weight × active_requests`。默认 overlap credit 为 `1`、decay 为 `0`、active-request weight 为 `0`，输出块跟踪关闭。普通 P/D 路径对 D 强制关闭 Prefill 跟踪、overlap credit 和 KV reuse 假设。条件解耦可以保留 D 的 overlap credit，走 `max(0, projected_decode_blocks − credit) + active_request_cost` 分支。[v1.7.1](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1) · [负载模型](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/routing-concepts) · [评分源码](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/selector/reference.rs#L232-L304) · [P/D Decode 覆盖](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/host/src/prefill_router/mod.rs#L687-L703)
- **本地 P。** `paper_baselines.py:42–64,87–99` 从绑定到首 token 对每条请求全额计 `prompt−p_hit`，跨 chunk 保持该值，与上游默认静态模型同类。选点用 `max(rank_active, EP组均值)`，保留 rank 本身的积压，但一个繁忙 rank 对七个空闲 peer 各只传递 `1/8` 的负载，仍看不到整组阻塞时长。`decay>0` 时，本地只把超额 token 除以页大小，上游还要再除以 `max(1, ceil(本请求 token/块大小))`。例如新请求 64 token、块长 16、超额负载 32 token，`decay=1` 时本地有效 credit 是原来的 `1/3`，上游是 `2/3`。本地把 `decode_page_tokens` 传给 P 成本（`pipeline.py:34–39`），上游可使用 Prefill worker 自己上报的块大小。[decay 归一化](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/selector/reference.rs#L150-L165) · [decay 公式](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/selector/reference.rs#L232-L250) · [Prefill 块大小](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/host/src/prefill_router/activation.rs#L340-L386)
- **本地 D 与同分。** `paper_baselines.py:49–54,123–124` 从 P/D 绑定到终态计 `Σ floor(已绑定 prompt/B)`，候选再加 `floor((prompt−d_hit)/B)`。上游按照**与活跃序列共享的块**计算新增活跃块，空闲缓存里命中的块仍可能成为新增活跃块。上游还用 `ceil(ISL/B)` 补候选中未被哈希追踪的尾块。以 16-token 页为例，本地给 15-token 冷请求的候选增量为 `0`，上游为 `1`。上游已绑定序列的跟踪 hash 仍基于完整块，因此应分开处理候选尾块和已绑定块。D 同分用场景 seed 随机选择，与上游零温随机同分类似。P 在随机前多比较一次本 rank 原始负载，上游默认 picker 对等成本直接随机。[活跃块投影](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/slot-tracker/src/prompt_registry.rs#L27-L45) · [候选尾块](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/types.rs#L556-L572) · [完整块跟踪](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/scheduler/src/tracking_hash.rs#L170-L195) · [picker](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/worker-selection/src/reference_picker.rs#L55-L118)

### `sglang_cache_aware`

- **旧 Model Gateway。** `sglang v0.5.23` 的 Rust CLI 和 Python 参数默认是 **`0.3 / 64 / 1.5`**。本地 **`0.5 / 32 / 1.5`** 是官方调参示例。旧 HTTP 策略用在途请求数作负载，派发时通过 `WorkerLoadGuard` 计入，随处理或响应流生命周期释放。两项失衡判断都用严格 `>`，与本地一致。平衡时，上游按近似 radix tree 的**文本字符**命中比例选树返回的 tenant，同深度可复用树节点缓存的 tenant。失衡或低命中时在最小负载 worker 中随机选。P/D 指南显式配置 D 为 `power_of_two`，随机抽两个 worker 比较负载，两者同分取先抽到者。未指定角色策略时可以继承主策略。[CLI 默认](https://github.com/sgl-project/sglang/blob/v0.5.23/sgl-model-gateway/src/main.rs#L148-L167) · [调参示例](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/sgl_model_gateway.mdx#L892-L900) · [缓存策略](https://github.com/sgl-project/sglang/blob/v0.5.23/sgl-model-gateway/src/policies/cache_aware.rs#L386-L471) · [树内同分](https://github.com/sgl-project/sglang/blob/v0.5.23/sgl-model-gateway/src/policies/tree.rs#L566-L599) · [HTTP P/D 负载生命周期](https://github.com/sgl-project/sglang/blob/v0.5.23/sgl-model-gateway/src/routers/http/pd_router.rs#L678-L748) · [Decode 抽样](https://github.com/sgl-project/sglang/blob/v0.5.23/sgl-model-gateway/src/policies/power_of_two.rs#L106-L131)
- **现行 `sgl-router`。** SGLang **v1.0.0** 移除了 Model Gateway，由 `sgl-router` **v0.1.0** 接替。核对 `main` `fd42f76` 时，CLI 仍有 `legacy` 和显式 `--chat-routing reorg` 两条路径，D 默认 `power_of_two`。`reorg` 的 `cache_aware` 用 token/block 前缀索引，默认最少匹配 `1024` token，可加比例门槛，门槛用 `>=`。命中候选依次按未命中 token、Prefill 压力、worker ID 排序。`balanced` 比较前缀拥有者和抽样备选，默认用待处理未命中 token，倍数 `2`、差值 `1024` token。D 抽两个候选，依次比较等待请求、运行请求、KV 利用率等，完全同分取样本内先出现者。[v1.0.0 迁移](https://github.com/sgl-project/sglang/issues/50045) · [现行 CLI](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/src/config/cli.rs#L261-L294) · [亲和规则](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/ARCHITECTURE.md) · [缓存候选排序](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/src/policies_reorg/cache_aware.rs#L135-L146) · [Decode 负载比较](https://github.com/sgl-project/sglang/blob/fd42f76c3dddea5387e58e8045846c8fd6304980/sgl-router/src/state/load_monitor/engine_ranking.rs#L85-L100)
- **本地实现。** `paper_baselines.py:11–13,109–115` 用 rank 上等待、运行、待续算的 Prefill 请求数。单个 chunk 完成只更新剩余工作，首 token 才移除这个请求。平衡且最大实际 GPU token 命中率 `>0.5` 时，按最高命中、最少请求排序。其余情况全候选取最少请求。`127–128` 的 D 在全候选取最小的 `(已绑定 contexts 数, physical_bytes)`。两侧最终同分均轮转（`66–72`）。本地没有组同步信号，只要可行 rank 的请求数极差 `≤32`，绝对失衡分支就不会触发，即使某个 EP 组已持续拖慢空闲 peer。另有一处文档可纠正：`configs/policies/README.md:73–75` 引用的 v0.5.9 实现实际在低命中分支取最小 `worker.load()`，文件头关于树大小的说明与代码不同。[v0.5.9 低命中分支](https://github.com/sgl-project/sglang/blob/v0.5.9/sgl-model-gateway/src/policies/cache_aware.rs#L398-L420)

### `min_ttft`

- **上游口径。** 本地说明引用 Mooncake FAST ’25。论文的 Local Cache-Aware 策略同样以缓存感知的 Prefill 执行时间和排队时间估计 TTFT。完整 Conductor 的 Algorithm 1 还考虑远端 KV 迁移、Decode TBT 和 SLO 拒绝。现行开源 Conductor 提供全局前缀索引，本地则以 `(physical_bytes, contexts)` 排序选 D。[Mooncake FAST ’25 §4.1 与 Algorithm 1](https://www.usenix.org/system/files/fast25-qin.pdf#page=8) · [开源 Conductor 架构](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/conductor/conductor-architecture-design.md)
- **本地实现。** `paper_baselines.py:101–107,125–126` 对每个可行 P rank 用实际候选命中调用和 `window_joint` 共用的 `AnalyticalPredictor.predict_prefill`。P 同分依次比较 `p_done`、`queued+running tokens`、实例名和 rank。D 比较 `physical_bytes`、context 数、实例名和 rank。`predictor.py:127–169` 将 EP 组运行截止时间、peer 和 chunk 波次纳入预测。`macro_binder.py:117–133` 中的线速、零积压 Handoff 估计是绑定后的诊断值。该模式可保留为 **Mooncake 启发的本地最小预测 TTFT 对照**。

### `least_loaded`

`macro_binder.py:138–153` 的 P 排序键依次是 `Σ组内(queued+running tokens)`、本 rank `queued+running tokens`、请求数、实例名、rank。`pipeline.py:132–156,273–295,333–337` 让运行 chunk 与待续算 token 各计一次，已完成 chunk 从剩余 token 中退出。缓存命中影响容量、预测和准入后的工作投影，P 选点没有命中奖励。D 取 `(effective_bytes, instance, rank)` 最小。默认 `dynamic_paged` 加滚动预测时，`effective_bytes` 包含物理压力和预计尚未分配的输出页，硬准入仍看 prompt 物理容量，见 `pipeline.py:117–130,159–173` 及 `state.py:280–283`。这是仓库自定义的 EP 组感知负载对照。组内 token 总量可以反映忙组，但无法区分总量相等、最慢 rank 不同的两组。

## 2. 必须对齐的口径与合理适配

| 优先级 | 建议 |
|---|---|
| **先修版本与命名** | 实验表和 `configs/policies/README.md` 应注明 llm-d 的历史 P 权重与本地 KV-free D，以及 SGLang 的旧 Gateway 调参示例和本地 D。现有模式可继续用于复现实验。若结果要标为官方 P/D，另设版本锁定的对照。llm-d 复刻所选版本的 P/D 两份 profile。SGLang 明确选择旧 Gateway 的 `cache_aware + power_of_two`，或现行 `sgl-router` 的具体路径与参数。 |
| **优先修 Dynamo 的忠实度** | 上游对照按新请求块数归一化 decay，并明确 P/D 各自块大小。普通 P/D Decode 按活跃块投影定价，去掉直接用空闲缓存命中抵扣 D 成本的规则，补上候选尾块。用 `15/16/17/31` token、仅命中空闲缓存、命中活跃共享前缀三类输入锁定边界。已有活跃序列保持所选上游版本的完整块跟踪口径。 |
| **保留并披露 EP 适配** | DP rank 的缓存、可达性与容量筛选，Dynamo 的组均值代理，以及 `min_ttft` 的 EP 波次预测都有明确用途。`llm_d_default` 的忙组 `queue=0` 和 SGLang 的 rank-only 负载是 EP8 实验的已知盲区。可用独立的组忙碌感知对照量化影响，保留历史结果的可复现性。`min_ttft` 和 `least_loaded` 无需为了上游忠实度修改。 |

## 3. 远端测试结果

| 文件 | 结果 |
|---|---:|
| [`tests/scheduling/test_prefix_scheduling.py`](../../tests/scheduling/test_prefix_scheduling.py) | 21 passed |
| [`tests/scheduling/test_audit_regressions.py`](../../tests/scheduling/test_audit_regressions.py) | 10 passed |
| **合计** | **31 passed，33 subtests passed，0 failed，0 skipped** |

首次收集时 `simai` 未安装 `inference_sim`，补上 `PYTHONPATH=src` 后正常执行。远端 Python 为 3.12.16，pytest 为 9.2.0，最终执行耗时 0.67 秒。没有安装依赖或修改配置。

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 \
  /home/s223/miniconda3/bin/conda run -n simai --no-capture-output \
  python -B -m pytest -p no:cacheprovider -vv \
  tests/scheduling/test_prefix_scheduling.py \
  tests/scheduling/test_audit_regressions.py
```

这些测试锁定了本地选择，包括 llm-d 的 KV-free D、Dynamo 的本地 decay、SGLang 的 `0.5/32/1.5` 和 `min_ttft` 的预测入口。审计回归 `test_audit_regressions.py:155–197` 也验证了五种基线的缓存 pin 容量检查。**上游忠实度结论来自固定版本的源码对照，尚未做上游运行时的同输入决策回放。**

待确认是否新增版本锁定的 llm-d／SGLang 对照，以及是否将 Dynamo 的 decay 与 Decode 投影作为第一批实现修正。

升级闭环（2026-12-05）：三项基线的实现、配置说明和回归测试见提交 `b488ea739db2146172ce8ca37232880cf3e2858b`。
