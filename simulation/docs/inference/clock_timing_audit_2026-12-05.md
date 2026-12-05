# 仿真器时钟与耗时审计

- 审计日期：2026-12-05（Asia/Shanghai）
- 远端工作区：`s223:/home/s223/m0nesy/Inference/simulation`
- 受审版本：`64a15a764cb4dcb44c8556979cc38d0168957463`（`main`），运行环境为 `simai`
- 比较对象：`window_joint + p_ffls`，以及 `llm_d_default`、`dynamo_ep_aware`、`sglang_cache_aware` 各配 `ready`

## 总体结论

**建议修复两处问题后，再跑正式的 2 负载 × 4 网卡 × 3 RPS × 4 策略，共 96 组。** 三个 `ready` 基线在 Prefill 容量释放后可能漏掉绑定重试，实测把一条请求的 TTFT 多拖了约 **99 ms**。`window_joint` 和 `p_ffls` 都可能留下失效定时事件，拖长 `drain_end_ns`。前者会影响稳态 SLO 和 Goodput，后者会影响全程 Goodput 和排空时长。

基础时钟和 token 记账通过本次核验。flowSim 单请求的 TTFT、Handoff ITL 和 Subsequent ITL 与解析值均相差 **0 ns**。flowSim 和 ns-3 混合模式下，`--full-telemetry` 与 `--summary-only` 的逐请求结果也相差 **0 ns**。并发轨迹通过时钟单调性和请求因果检查。审计期间未修改源码或配置，远端 `/tmp` 临时目录已清理。

## 问题分级

| 级别 | 发现 | 对实验的影响 |
|---|---|---|
| **P0** | **三个 `ready` 基线漏掉 Prefill 容量释放后的重试。** KV 发完已释放 Prefill 显存，但传输完成钩子仅在原请求已终态时唤醒宏调度。首次绑定失败后，基线没有自己的重试定时。 | 结果依赖后续到达和上一请求的 Decode 长度。三个基线均实测受影响，会改变 TTFT 和 SLO 达标率。 [scheduling/macro_binder.py:106](../../src/inference_sim/scheduling/macro_binder.py#L106) · [scheduling/pipeline.py:319](../../src/inference_sim/scheduling/pipeline.py#L319) · [scheduling/pipeline.py:360](../../src/inference_sim/scheduling/pipeline.py#L360) |
| **P0** | **失效的窗口回调会进入排空时长。** 紧急到达把窗口提前，旧回调仍在堆里。时钟先推进到旧回调的时刻，回调随后才判断自己已失效。 | 实测全程 Goodput 排名翻转。固定 `[20s, 45s)` 统计的分母独立于排空时刻。 [scheduling/pipeline.py:177](../../src/inference_sim/scheduling/pipeline.py#L177) · [bridge/clock.py:340](../../src/inference_sim/bridge/clock.py#L340) · [__main__.py:479](../../src/inference_sim/__main__.py#L479) |
| **P1** | **`p_ffls` 的公平性唤醒也会失效后留堆。** 最小组件复验中，3 个块于 `3,000 ns` 全部完成，待发队列已空，时钟仍推进到 `50,000,000 ns`。 | 与窗口回调有相同的排空风险。该数值来自真实时钟和微调度器、配合可控的传输完成回调。 [scheduling/micro_kv.py:136](../../src/inference_sim/scheduling/micro_kv.py#L136) · [scheduling/micro_kv.py:185](../../src/inference_sim/scheduling/micro_kv.py#L185) |
| **P1** | **延迟分位数仅使用实际观测样本。** 提前失败的请求可能只有 TTFT，或连 TTFT 都没有。已解析的 `drain_timeout_ms` 目前也没有接入执行循环。 | 只报 p99 或丢弃退出码 `2`、`4` 会掩盖过载。步数预算耗尽可使运行在写出汇总前退出。 [scheduling/metrics.py:22](../../src/inference_sim/scheduling/metrics.py#L22) · [config.py:1928](../../src/inference_sim/config.py#L1928) · [bridge/clock.py:522](../../src/inference_sim/bridge/clock.py#L522) · [__main__.py:587](../../src/inference_sim/__main__.py#L587) |
| **P2** | `window_joint` 的有意窗口等待、`p_ffls` 的端口门控、EP8 波次屏障、网络传输和整数纳秒量化都属于当前模型。 | 这些路径会改变真实模拟延迟。后端、链路仲裁和 KV 块大小改变时，策略效果也可能随之变化。 [scheduling/pipeline.py:113](../../src/inference_sim/scheduling/pipeline.py#L113) · [scheduling/micro_kv.py:195](../../src/inference_sim/scheduling/micro_kv.py#L195) · [execution/graph.py:478](../../src/inference_sim/execution/graph.py#L478) |

## 1. 时钟单调性、同刻顺序与后端对齐

`UnifiedClock.now_ns()` 在执行同一时刻的 Python 回调期间读取 `_tick_time`，退出该轮时清除缓存，其他时候读取后端时钟。常规步进取 Python 与网络下一事件的最早时刻。ns-3 快进以未来 Python 事件为上界，可在最早的网络完成处提前返回，并收尽该刻的原生事件。常规详细路径还校验后端到达了预定时刻。精简路径依赖相同的原生步进契约，本次探针也覆盖了这一路径。 [bridge/clock.py:295](../../src/inference_sim/bridge/clock.py#L295) · [bridge/clock.py:381](../../src/inference_sim/bridge/clock.py#L381) · [bridge/clock.py:423](../../src/inference_sim/bridge/clock.py#L423) · [bridge/clock.py:598](../../src/inference_sim/bridge/clock.py#L598) · [bridge/ns3_engine.py:343](../../src/inference_sim/bridge/ns3_engine.py#L343)

同刻事件按 `(ns, EventClass, seq)` 出堆。`SETTLE` 先结算已完成的计算、流和 token，`READY` 再处理到达及就绪，`DECIDE` 做绑定、开批和传输调度。同类按入堆次序处理，回调生成的同刻事件会参加下一次排序。完成与超时同刻时，已完成的终态先结算。同刻到达可以看到已排队结算的容量释放。实测未发现分派额外损失一个波次，或 Decode 提前读取尚未提交的 KV。 [bridge/clock.py:165](../../src/inference_sim/bridge/clock.py#L165) · [bridge/clock.py:349](../../src/inference_sim/bridge/clock.py#L349) · [contracts.py:841](../../src/inference_sim/contracts.py#L841) · [contracts.py:884](../../src/inference_sim/contracts.py#L884)

两个后端对 Python 都暴露整数 ns。工作负载时间用十进制半入取整，链路传播时延向上取整，flowSim 的传输完成也有整 ns 量化。`--ns3-fast-intranode` 把符合条件的机内流级事件放在 ns-3 的同一个原生时钟上，跨节点走包级队列。传播、分包、串行化和 ACK 可以产生不同的完成时刻。直接探针在目标 `1、9、10、19 ns` 均准确停步，两个后端的同刻机内流均在 `20 ns` 完成，跨节点流分别在 `810 ns` 和 `952 ns` 完成。ns-3 开关快进的事件序列和结束时刻一致。未发现两个时钟之间的漂移或跨界空隙。 [contracts.py:669](../../src/inference_sim/contracts.py#L669) · [cluster/layout.py:636](../../src/inference_sim/cluster/layout.py#L636) · [network_frontend/flowsim/Topology.cc:620](../../astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/Topology.cc#L620) · [ns3/bridge/api.cc:835](../../astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/api.cc#L835) · [ns3/bridge/api.cc:1346](../../astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/api.cc#L1346) · [ns3/bridge/api.cc:1673](../../astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/api.cc#L1673)

## 2. 宿主机墙钟与观测者效应

`perf_counter_ns()` 测得的选点、求解及决策耗时只进入诊断统计。四个策略均未把这段 Python 耗时加到仿真时钟。`moe_traffic.py` 与 `ns3_traffic.py` 的 `perf_counter()` 控制打印频率，事件日志和 `collect_details` 控制记录与留存。源码追踪未发现这些路径修改 RNG 或仿真队列。实测也确认，开关全量遥测后，路由端点、时钟步数和 token 文件内容一致。 [scheduling/macro_binder.py:106](../../src/inference_sim/scheduling/macro_binder.py#L106) · [scheduling/pipeline.py:189](../../src/inference_sim/scheduling/pipeline.py#L189) · [metrics/moe_traffic.py:144](../../src/inference_sim/metrics/moe_traffic.py#L144) · [metrics/ns3_traffic.py:67](../../src/inference_sim/metrics/ns3_traffic.py#L67) · [metrics/eventlog.py:87](../../src/inference_sim/metrics/eventlog.py#L87)

`--predict` 在受支持的固定绑定或轮转场景中，先跑独立预测再执行正式事件流。flowSim 单请求开关该选项，逐 token 时间和 `125,444,421 ns` 的排空时刻完全一致。正式四种在线策略都会被 CLI 拒绝与 `--predict` 混用。另有显式网络参数 `--kv-queue-delay-ns`，默认 `0`，非零会在 flowSim 的 KV/EP 共链路条件下加延迟，且 ns-3 拒绝该参数。 [__main__.py:142](../../src/inference_sim/__main__.py#L142) · [__main__.py:175](../../src/inference_sim/__main__.py#L175) · [__main__.py:429](../../src/inference_sim/__main__.py#L429) · [network_frontend/flowsim/Topology.cc:279](../../astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/Topology.cc#L279)

## 3. 调度器等待与定时器

三个基线都在原 `arrival_ns` 同刻尝试绑定。有容量时，实测绑定等待均为 `0 ns`。`window_joint` 按窗口或紧急截止线触发，保留原始到达时间，因此等待和后续重试都计入 TTFT。并发实测的窗口等待落在 `0–15,000,000 ns` 内。`ready` 在 KV 可读回调中同刻提交传输，网络竞争随后由后端处理。`p_ffls` 按入队、完成和公平性截止点唤醒，没有固定轮询间隔。端口水位、优先级与公平性截止点会有意推迟部分块。 [scheduling/pipeline.py:80](../../src/inference_sim/scheduling/pipeline.py#L80) · [requests/pipeline.py:542](../../src/inference_sim/requests/pipeline.py#L542) · [scheduling/micro_kv.py:61](../../src/inference_sim/scheduling/micro_kv.py#L61) · [scheduling/micro_kv.py:176](../../src/inference_sim/scheduling/micro_kv.py#L176)

### 容量释放复验

用 EP8 fixture 将 Prefill 容量限制为只够一个 64-token 请求，两个请求分别在 `0 ns` 和 `1 ns` 到达。账本确认完整的 `12,320,768 B` 槽位随最后一层 KV 完成释放。额外加入一条 `70,000,000 ns` 的到达后，三个基线便在该刻绑定了先前 deferred 的请求，原请求此时仍在 Decode。第二条请求的 TTFT 缩短约 99 ms。 [requests/pipeline.py:713](../../src/inference_sim/requests/pipeline.py#L713) · [scheduling/pipeline.py:319](../../src/inference_sim/scheduling/pipeline.py#L319)

| 策略 | Prefill 完整槽位释放 ns | 两请求时第二条绑定 ns | 释放至绑定 ns | 加一次到达后第二条绑定 ns |
|---|---:|---:|---:|---:|
| `llm_d_default + ready` | 58,765,102 | 169,324,840 | 110,559,738 | 70,000,000 |
| `dynamo_ep_aware + ready` | 58,767,102 | 169,270,240 | 110,503,138 | 70,000,000 |
| `sglang_cache_aware + ready` | 58,765,102 | 169,324,840 | 110,559,738 | 70,000,000 |
| `window_joint + p_ffls` | 73,765,102 | 75,000,000 | 1,234,898 | 75,000,000 |

### 窗口拖尾复验

设窗口为 `500 ms`，在 `1 ms` 注入一条紧急请求，两条请求均提前至 `1 ms` 绑定。两个后端在最后一条请求和所有网络流都结束后，仍走到了原窗口时刻。此场景专门用于复现失效定时器，常规 `15 ms` 并发样本未触发拖尾。 [scheduling/pipeline.py:177](../../src/inference_sim/scheduling/pipeline.py#L177) · [scheduling/metrics.py:69](../../src/inference_sim/scheduling/metrics.py#L69)

| 后端 | 最后一条请求结束 ns | `drain_end_ns` | 空转 ns | 全程 Goodput，窗口策略 / llm-d |
|---|---:|---:|---:|---:|
| flowSim | 128,394,064 | 500,000,000 | 371,605,936 | 4.00 / 6.12 req/s |
| ns-3 混合 | 131,283,372 | 500,000,000 | 368,716,628 | 4.00 / 6.05 req/s |

两组中窗口策略都更早完成全部请求，也多完成一条满足全部 SLO 的请求。表中的全程 Goodput 排名由拖尾改写。

## 4. TTFT、Handoff、Subsequent ITL 与 EP8 屏障

| 指标 | 实际记账 |
|---|---|
| `ttft_ns` | `token_ns[0] - arrival_ns`。涵盖绑定窗口、deferred、Prefill 排队，以及全部 Prefill chunk 的执行与 EP 通信。覆盖整个 prompt 的前缀命中会在 Prefill 端重算最后 1 token，计入同一公式。 [requests/state.py:129](../../src/inference_sim/requests/state.py#L129) · [requests/pipeline.py:315](../../src/inference_sim/requests/pipeline.py#L315) · [requests/pipeline.py:629](../../src/inference_sim/requests/pipeline.py#L629) |
| `handoff_ns` | `token_ns[1] - token_ns[0]`。Decode 同时等 Prefill 结束和所有 KV 到达并提交。已与 Prefill 重叠的 KV 时间只经过一次，尾部 KV、Decode 排队以及第一步 Decode 的计算和通信体现在差值里。 [requests/pipeline.py:677](../../src/inference_sim/requests/pipeline.py#L677) · [requests/pipeline.py:737](../../src/inference_sim/requests/pipeline.py#L737) · [requests/pipeline.py:760](../../src/inference_sim/requests/pipeline.py#L760) |
| `subseq_itl_ns` / `max_itl_ns` | Subsequent 取 `i >= 2` 的相邻 token 差，`max_itl_ns` 取其中最大值，涵盖实际 Decode 步、通信及步间排队。目标输出 1 token 时，两类 ITL 都不适用。目标输出 2 token 时只有 Handoff 适用。缺失值为 `None`，不会生成假零。 [requests/state.py:137](../../src/inference_sim/requests/state.py#L137) · [requests/pipeline.py:781](../../src/inference_sim/requests/pipeline.py#L781) · [metrics/run_artifacts.py:52](../../src/inference_sim/metrics/run_artifacts.py#L52) · [scheduling/metrics.py:29](../../src/inference_sim/scheduling/metrics.py#L29) |

EP8 的屏障由同一仿真时钟上的 DAG 依赖实现。某 rank 的 attention 完成后可以先发送该 rank 已生成的 KV。token 和后续层仍等待组内依赖，包括 dispatch、专家计算、combine、post 和最后一层的 head/join。并发轨迹中，KV 提交均晚于或等于对应层的 KV 就绪时刻，Decode 均晚于或等于该请求的 `decode_ready`，组内相邻波次没有越过前一波的末层。执行报告的各 rank 工时之和可用于统计工作量，计算请求延迟应使用实际里程碑的时间差。 [execution/graph.py:438](../../src/inference_sim/execution/graph.py#L438) · [execution/graph.py:556](../../src/inference_sim/execution/graph.py#L556) · [execution/runner.py:522](../../src/inference_sim/execution/runner.py#L522) · [communication/collectives.py:741](../../src/inference_sim/communication/collectives.py#L741)

### 单请求解析对账

flowSim，固定绑定 + `ready`，两层 TP1，64-token prompt、4-token 输出。每层 attention 和 MLP 的计算表分别为 `1,000 + 10N` 与 `2,000 + 20N` ns。链路 `450 Gb/s`、传播 `500 ns`，每层 KV `262,144 B`，单层传输耗时 `ceil(262144 × 8 / 450) + 500 = 5,161 ns`。首层传输的串行化在下一层就绪前完成，第二层的传输仍完整留在 Handoff 内。

| 指标 | 手算 ns | 仿真 ns | 误差 ns |
|---|---:|---:|---:|
| TTFT | `2 × 4,920 = 9,840` | 9,840 | 0 |
| Handoff ITL | `5,161 + 6,060 = 11,221` | 11,221 | 0 |
| 两步 Subsequent ITL | `6,060 / 6,060` | `6,060 / 6,060` | `0 / 0` |
| 热缓存 TTFT、Handoff、两步 Subsequent ITL | 四项均 6,060 | 四项均 6,060 | 四项均 0 |

热缓存复验中，Prefill 命中 `63` token、Decode 命中 `64` token，Prefill 重算末 token，无 KV 传输。另用 H800 profile 做了 EP8 单请求补测。flowSim 与 ns-3 混合模式的 TTFT 同为 `59,903,308 ns`，纯 ns-3 为 `60,009,484 ns`。两种 ns-3 模式的 Handoff 同为 `22,748,468 ns`，flowSim 为 `21,786,868 ns`。因此正式扫频要固定后端和机内模式。

## 5. 稳态、失败请求与排空分母

`[20s, 45s)` 按**原始到达时刻**归属，正好在 `45s` 到达的请求在窗外。窗内到达且在 `45s` 后完成的请求使用排空后的最终结果。稳态 offered RPS 的口径是窗内到达数除以 `25 s`，稳态 Goodput 是满足全部适用 SLO 且正常完成的请求数除以 `25 s`。全程 Goodput 从 `0` 起算，分母覆盖排空时刻和最后一次到达。 [scheduling/metrics.py:22](../../src/inference_sim/scheduling/metrics.py#L22) · [scheduling/metrics.py:49](../../src/inference_sim/scheduling/metrics.py#L49) · [scheduling/metrics.py:69](../../src/inference_sim/scheduling/metrics.py#L69)

用含窗边界、OOM、部分输出后超时、未完成与短输出的记录复验，稳态共 **7 条到达、4 条全部达标、`0.16 req/s`**。TTFT、Handoff、Subsequent ITL 的观测数与适用数分别为 **`5/7`、`4/6`、`3/5`**。失败请求保留在全项达标率的分母中，单项达标率按该指标是否适用确定分母，部分完成的请求可对单项贡献已观测的值。因此报告分位数时应同时给出 `samples/applicable`、终态计数和内部错误。 [scheduling/metrics.py:29](../../src/inference_sim/scheduling/metrics.py#L29)

最后一条请求的 `finish_ns` 与物理排空也需要分别记录。请求超时后，已投递的工作及持有源 KV 的在途读可能仍需结算，这段时间属于真实资源释放。宏窗口和微调度的失效唤醒则应在推进时钟前被剔除。已有请求截止事件使用 `cancel_if`，可沿用同一机制处理这两类定时器。 [requests/pipeline.py:272](../../src/inference_sim/requests/pipeline.py#L272) · [requests/pipeline.py:706](../../src/inference_sim/requests/pipeline.py#L706) · [requests/pipeline.py:976](../../src/inference_sim/requests/pipeline.py#L976) · [bridge/clock.py:340](../../src/inference_sim/bridge/clock.py#L340)

## 6. 观测者一致性与并发因果实测

同一 EP8 fixture 使用 Qwen3-235B、H800 profile、50G、seed `29` 和 `1 MiB` KV block。8 条请求包含同刻到达及 1、2-token 短输出。两种策略、两个后端、每组两档遥测，共 8 次运行。

| 后端 | 策略 | 全量事件数 | `drain_end_ns` = 最后请求完成 ns | 全量与精简逐请求差值 |
|---|---|---:|---:|---:|
| flowSim | `window_joint + p_ffls` | 78,820 | 185,562,201 | 0 ns |
| flowSim | `llm_d_default + ready` | 78,195 | 222,570,922 | 0 ns |
| ns-3 混合 | `window_joint + p_ffls` | 78,820 | 189,563,363 | 0 ns |
| ns-3 混合 | `llm_d_default + ready` | 78,195 | 228,436,540 | 0 ns |

比较覆盖 `drain_end_ns`、每条请求的 TTFT、Handoff、`max_itl_ns`、全部 token 时间与缺失值。四份全量事件流单调不减，已完成请求均满足 `arrival_ns <= bind_ns <= prefill_start_ns <= token_ns[0] < token_ns[1] < …`，两策略的 `arrival_ns` 列表逐项相同。另将每 rank 的 Prefill 波次预算固定为 64，强制两个 flowSim 策略各执行 6 个续算 chunk，全部因果检查仍通过，排空均等于最后请求完成时刻。

## 正式扫频建议

1. **先修唤醒与取消。** 实际释放绑定所需容量后，对有 pending 的宏调度安排一次同刻、合并后的重试。对被替换或已无服务对象的窗口和 pump 使用可取消事件。回归应覆盖三个 baseline 的容量用例、`500 ms` 提前窗口、`p_ffls` 公平唤醒和正常取消后仍有在途流的场景。
2. **显式固定共用参数。** 对每个 workload / NIC / RPS 单元，四种策略复用同一份带原始到达次序的 trace、seed、profile、拓扑、EP/P–D 布局、Prefill 波次和 chunk 预算、Decode context 口径、`dynamic_paged` 和 KV page/block 大小。若采用本次验证的块大小，四种都设 `--kv-block-bytes 1048576`。统一缓存模式和预热，使用逐层 KV，保持 `--kv-queue-delay-ns 0`，正式运行使用 `--summary-only`，不启用 `--predict`。 [__main__.py:175](../../src/inference_sim/__main__.py#L175) · [__main__.py:227](../../src/inference_sim/__main__.py#L227) · [kv/transfer.py:23](../../src/inference_sim/kv/transfer.py#L23)
3. **固定网络口径并保留失败格点。** 显式给出 `--bandwidth-mode`，Stage M 的 flowSim 和 ns-3 默认值不同。若用 ns-3，固定 `--ns3-fast-intranode`、MTU、ACK、ECN/PFC 和 PG 仲裁。`p_ffls` 的 PG 标签在 ns-3 可参与实际仲裁，flowSim 的 KV 分类粒度不同。主表用固定 25 秒的 offered RPS、Goodput 和 SLO 达标率，附带 OOM、超时、未完成和样本覆盖率。另列最后请求终态、最后实际资源释放和原始 `drain_end_ns`，便于核对全程统计。 [__main__.py:236](../../src/inference_sim/__main__.py#L236) · [bridge/clock.py:244](../../src/inference_sim/bridge/clock.py#L244) · [bridge/ns3_engine.py:395](../../src/inference_sim/bridge/ns3_engine.py#L395)
