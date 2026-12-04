# 推理调度算法、微观 KV 与五个基线只读审计

审计环境为 `s223:/home/s223/m0nesy/Inference/simulation`，提交为 `f2c0b3cf4753775f74e9305d69f0b07ecaf8a594`，起始工作区干净。日期为 2026-12-04（Asia/Shanghai），验算解释器为 `/home/s223/miniconda3/envs/simai/bin/python`（3.12.16）。所有代码定位相对于 `simulation/`。验算仅使用源码阅读、内存中的函数调用与事件反例、已有 trace 的离线统计及已有回归摘要。没有启动仿真、构建或修改源码。

## 总体结论

**状态账本和分层调度的主干成立，但该版本尚不能支持“严格零先知、硬约束全局成立、PG4 保底必达、完整开环”的论文结论。** 发现 8 个 P0。五个基线以同一物理执行器和同一 SLO 评分函数运行，同纳秒冷缓存容量投影一致通过。五者共同受前缀 pin 容量高估影响，队列与负载信号又各有差别。`min_ttft` 使用同一 Prefill 预测器。`llm_d_default`、`sglang_cache_aware`、`dynamo_ep_aware` 的忠实度应按上游版本与实际代理信号披露。

**400G 的 PG4 有明确的运行期触发链。** `demoted_count` 只统计宏观 `BindDecision.demoted`。P-FFLS 可单独把原为 `SLO_ACTIVE` 的请求永久切到 Tier 3，随后提交的块按 PG4 汇总。小例子复现了宏观未降级而有 PG4 字节。现有可读摘要未定位到题述 5.6%–9.2% 对应的正式运行配置或逐块日志，因而该百分比沿用题述观测，无法把占比按请求或触发时点拆分。详见模块三。

分级按请求中的语义使用。P0 为可构造反例的硬错误或消融契约失效，P1 为可决策偏移的模型或基线风险，P2 为可披露的工程取舍。验算中的 stub 只构造状态和成本，涉及的真实函数及适用边界逐项说明。

## 模块一｜零先知与解析预测器

### P0-01｜rolling 策略直接路径无窥视，执行器向容量状态提前泄露单 token 真值

- **定位与代码事实**。`src/inference_sim/scheduling/pipeline.py:78-88,111-168,342-345`。`rolling` 下 `PendingRequest` 只给调度器 prompt、prefix hashes、SLO、运行中的已发 token 数及滚动估计。只有显式 `oracle` 分支读取 `spec.max_output_tokens`。但同一入口的 `src/inference_sim/requests/pipeline.py:361-379` 在 Prefill 开始前，用真实 `spec.max_output_tokens > 1` 决定是否 pin D 缓存、预留 D prompt；`422-433,615-621,671-690` 用它决定首 token 以前是否提交 KV。`src/inference_sim/scheduling/state.py:262-265,284-291` 与 `src/inference_sim/scheduling/pipeline.py:132-168` 将实际分配/保留及缓存反映给下一次绑定，`src/inference_sim/scheduling/micro_kv.py:57-80,138-159` 接收不同的真实块就绪流。
- **反例与影响**。两条尚未发 token、其余已观测属性完全相同的到达，真实输出为 1 与 2 时，冷 D 的 prompt reservation 分别是 0 与 `prompt × shard_token_bytes`；有 D 命中时 pin 状态也可能不同。随后抵达的请求可经 `_fits_prompt`、显存评分或端口积压观察到差异，即使算法函数从未显式读取该字段。适用于方案和五基线，路由对不同信号的敏感度不同。离线 trace 中 Conv 有 72 条、Tool 有 110 条单 token 样本，正式预处理后的占比仍取决于实际 workload。另一个配置分支允许 `window_joint` 和 `least_loaded` 显式采用 `--decode-reserve-mode oracle_full`，即使 length estimator 仍是 rolling，分配仍用真实全量输出。四个 `PaperBaselineBinder` 模式会拒绝此组合。定位 `src/inference_sim/__main__.py:166-176,677-679`、`src/inference_sim/requests/pipeline.py:373-379,924-935`。
- **建议**。明确单 token 上限是否为用户提供且在线可见。如果 workload 字段代表历史真实完成长度，默认统一预留/投影至首 token 后获知是否结束，或单独提供显式公开停止上限。将 oracle reserve 比较从零先知实验中隔离并写入配置核验。日志完整记录 trace 可保留给执行与评分，调度状态需使用因果可见字段。

### P1-01｜混合先验偏置工具型请求，极尾回退可能跳升

- **定位**。`src/inference_sim/scheduling/state.py:10-30`、`src/inference_sim/scheduling/config.py:46-51`、`src/inference_sim/scheduling/pipeline.py:117-130,159-167,342-345`、`src/inference_sim/requests/pipeline.py:124,771-778`。
- **公式与反例**。窗口是最后 256 条 FINISHED 长度。样本不足 5 条时并入均值 333、标准差 120 的截断整数正态 32 个分位点。估计是长度严格大于已发数的条件算术均值并四舍五入。尾样本小于 5 时用 `max(32,max(samples)//4)`。冷启动 `e=0,256,500,550,800` 对应剩余 `333,127,147,147,147`，条件剩余随存活群变化可以非单调，回退直接用全局最大值则可在人为阈值处跳升。代码投影总输出 KV 为 `ceil(max(0,e+E[R|e]-1)/16)×16`，已实际分配页从未来增长项扣除，且增长项下界为零。
- **实测输入统计**。只读解析 `/home/s223/m0nesy/traces/mooncake_{conversation,toolagent}_trace.jsonl` 的正 input/output 行，按原行序取最后 256 条作为固定验算样本，真实运行完成序可能不同。

| 原始 trace | 样本数 | Prompt 中位 | 输出均值 / P50 / P90 | 该 256 样本 `E[R\|0]` | `E[R\|1000]` / 尾样本数 |
|---|---:|---:|---:|---:|---:|
| Conv | 12,031 | 6,909 | 342.62 / 350 / 597 | 321 | 296 / 2 |
| Tool | 23,608 | 6,346 | 182.13 / 30 / 507 | 173 | 296 / 1 |

- **影响与建议**。Qwen3 TP1 为 192,512 B/token，冷估 336 token 页即 61.69 MiB/请求，Tool 的 30 token 中位样本实际仅约 5.88 MiB，Tool 离线窗口估计 176 token 页仍为 32.31 MiB，Conv 中位样本 352 token 页约 64.63 MiB。反方向上，冷估少于两类 P90。靠近容量门槛时会把可接 Tool 暂缓，也可低估长尾；将这一部分标作**逻辑投影**，实际 HBM 峰值以物理账本为准。建议仅按在线已知类别做分层先验、对尾部平滑回退、分开校准完成样本的选择偏差与页内余量。模型字节口径见 `configs/models/qwen3-235b-a22b.json:10-22`、`src/inference_sim/kv/catalog.py:86-118`。

### P1-02｜Prefill 预测与实际 Work-Conserving 波次存在可决策偏差

| 检查 | 代码事实、推导、影响与建议 |
|---|---|
| 无显式 chunk | `src/inference_sim/scheduling/predictor.py:99-152` 用 `max(本 rank 排队 tokens,ceil(组排队 tokens/ranks))` 折为一条冷序列，再加候选单跑耗时。实际 `src/inference_sim/requests/batching.py:75-93,95-148,150-232` 即使无 chunk，也可按 token/请求/专家预算拆分和同步排波。若 7 个 peer 各有 4,096、目标 rank 空闲，公式给约 3,584 tokens 的候选前置排队，真实波次可让该 rank 同轮参与。已运行尾部也只是预计最慢时间。建议按至少一个真实快照波次计算等待与共批，再对长尾聚合。 |
| 启用 Work-Conserving | `src/inference_sim/requests/batching.py:150-301` 按 continuation 优先、逐请求专家额度、跨 rank 水填和回填决定实际 chunk。`src/inference_sim/scheduling/predictor.py:134-142,154-219,225-248` 以 rank 聚合长度与典型上下文估算；只用 solo cap 推导波数，无全组专家分配。请求槽位设 1、rank cap 4,096、chunk 512、同 rank 一个旧和一个新请求各 8,192 的例子中，真实第一波只取旧 4,096，第二波仍必须先完成旧请求。测得旧单跑 1,518.96 ms，预测新请求在 607.46 ms 就开始，且模型随后允许共享。建议复用当前队列头、真实请求槽位与 expert budget 做有限步预测。 |
| `ΔExt_P` | `src/inference_sim/scheduling/predictor.py:195-223` 将同卡共享比例乘候选**全请求**单跑耗时，再加 `0.5×` peer 权重项；共享比例按 `shared_tokens/(waves×shared_per_wave)`，权重仍取该 rank 所有请求。H800 profile 列表验算中，同卡旧 100、新 16,384、cap 4,096 / chunk 1,024，真实波次选 `(100,3996)`，旧请求在首波完成，预测仍把约 4,102 ms 全量耗时的 20%（约 0.832 个 1s TTFT 预算）记为同卡外部性。只需要影响一个波次即可拖慢旧短单，方向与大小应按有/无候选时旧单完成时间的差量估计。该结构可高估并促成长请求隔离，也可能漏计未建模的后续 peer 拥塞。 |
| 层级计算 | `src/inference_sim/scheduling/predictor.py:30-58,66-97` 以 max EP 分配因子、代表性跨节点比例和最慢链路流体时间估算；`src/inference_sim/execution/graph.py:354-415,420-437,449-538,556-578` 按真实请求/offset/layer 路由、rank attention 与 future dependency 建图。后者还含 TP collective（`480-493,540-553`），预测器没有对应项。批内各 rank 发 token 要过 join，单跑/固定倍率只能做近似。异构 P 的预测复用键还省略 `_ep_cross_ratio`（`src/inference_sim/scheduling/predictor.py:43-64,102-103`）。建议用放置签名校验近似边界、同时按队列形态校准。 |

### P1-03｜Decode 步长有正确的 profile 内核，候选上下文与波次口径有差

`src/inference_sim/scheduling/predictor.py:250-331` 与 `src/inference_sim/execution/profile.py:229-242,275-286` 共用同一注意力 profile，均支持 mean/max 2D grid 及 fallback。对当前快照取每组最慢 rank 再取全局最大，单组 `decode_options` 用 top/other attention 复用这部分计算。`src/inference_sim/scheduling/pipeline.py:156-168` 让所有非终态已绑定请求进入 D 快照，包括尚未 Prefill 完成或等待 KV 的请求。`src/inference_sim/scheduling/macro_binder.py:99-101,237-245,339-342` 对新请求加 `prompt`，真实第一个 D step 的 context 为 `prompt+1`，后续随已发 token 增长。实际 executor 按 `decode_requests_per_rank` 把成员分波，可能受运行中的 round 余量和 EP/网络竞争影响。定位 `src/inference_sim/requests/pipeline.py:475-511,526-534,750-784`、`src/inference_sim/requests/batching.py:78-101,114-127`。

例如 rank 有 40 个在途/预留 context、decode cap 为 32 时预测可拿 40 作为单波批大小，真实至少分批。快照在未就绪请求多时可偏保守，首次 context 差 1 及一步以后增长又会低估边界。建议同口径加 `prompt+1`、区分 ready/reserved projection，按真实批容量和当前波次估计首次等待与持续 ITL。

### P1-04｜Handoff 预发字节量正确，完成时点是双向有误差的流体近似

- **核对公式**。`src/inference_sim/scheduling/macro_binder.py:108-111,307-310,345-349` 和 `src/inference_sim/scheduling/predictor.py:333-361`。每 shard 传量 `B=(N-d_hit)×G_shard`，缓存 `C=max(0,p_hit-d_hit)×G_shard`，新算 `W=B-C`。每条 route 在 `r=min(path,res_src,res_dst)`、`q=max(src_backlog,dst_backlog)/r` 下取 `max(p_done,p_done+W/(rL),max(now+q+C/r,p_start)+W/r)`，再加 `ceil(1.5×step)`。在传输模型内，`p_hit>d_hit` 的缓存段确实可以从绑定时预发，完全不必等到 `p_start`，且无重复加字节。已知 D 全命中时只返回估计的 Decode 对齐和计算。
- **与执行器差异**。`src/inference_sim/requests/pipeline.py:409-434,588-621,671-690,740-744,750-784`、`src/inference_sim/execution/graph.py:463-475,556-574`。真实 cached 块在 pin 和 reservation 成功后进入同一门控；computed KV 按 chunk/layer 注意力完成（EP）或 layer 完成时间就绪，尤其最后波的 bytes/L 不是全量 `W/L`。路径延迟、2 MiB 分块、双端门控、多源争用、PG 与已运行 Decode round 剩余时间均未显式建模。真实 `max(0,kv_done-p_done)+D排队+D计算`。系数 1.5 隐含半个波次的平均对齐等待，不能代表瞬时排队。
- **小例验算**。令两层、速率 1 B/ns、`B=8,C=4,now=p_start=0,p_done=20`，函数返回 KV done 22；若缓存 0–4 ns 已预发，两个计算块在 10、15 ns 各就绪 2 B，实际 17 ns 交付完，首 token 后的网络等待为 0。反例方向也可相反，若计算数据直到末时点集中就绪，水位/争用亦可让真实尾巴显著更长。`--kv-after-prefill` 只在允许的 ready 比较中可用，预测依然流体 layer-ready，故应单列（`src/inference_sim/__main__.py:138-143,177-179,357-358`、`src/inference_sim/requests/pipeline.py:641-649`）。建议用缓存 release 时刻、最近 chunk 的层进度和独立的 Decode queue residual 重估，保留端到端对照与分误差方向。

### 核验通过

- **调度函数的直接信息边界**。未来 workload 虽由主程序预装为事件/records，`src/inference_sim/requests/pipeline.py:187-203` 只在 arrival callbacks 投入待绑定队列。`src/inference_sim/scheduling/pipeline.py:78-88,111-130,132-168,182-202,342-345`、`src/inference_sim/scheduling/paper_baselines.py:74-157` 只取已到达请求、已绑活跃状态、缓存与已完成样本；P-FFLS/EDF/SRPT 只用登记的传输量、deadline、事件进度和端口观测（`src/inference_sim/scheduling/micro_kv.py:37-80,228-263`）。执行状态的间接泄漏见 P0-01。
- **TTFT 的时轴**。无 chunk 和 chunk 的返回量都以 `p_done-arrival` 计入窗口等待。执行器首 token 在 P 完工发出，和 KV 交接等待分开。定位 `src/inference_sim/scheduling/predictor.py:143-152,195-223`、`src/inference_sim/requests/pipeline.py:671-690`。

## 模块二｜WindowJointBinder 的约束、投影和代价

### P0-02｜空闲缓存容量与同一份前缀命中被双重使用

`src/inference_sim/scheduling/state.py:271-291` 用 `used=occupied+reserved-evictable`，`src/inference_sim/scheduling/macro_binder.py:48-74,81-82,123-148,228-234,272-276,330-338` 和 `src/inference_sim/scheduling/paper_baselines.py:131-157` 再只加 miss。实际 reserve 是先 pin 命中，再 evict 并开私有 KV（`src/inference_sim/requests/pipeline.py:313-329,349-392`、`src/inference_sim/kv/prefix_cache.py:63-95,107-128`）。这会同时使用“命中块可释放”和“命中块必须留下”这两份互斥信用。真实 ledger/cache 小例的容量是 100 B，其他占用 70 B，空闲命中 30 B，新请求 prompt 50 B。预测 `70+20=90`，实际 pin 后 `70+30+20=120`，得到 `RES_EXCEEDED`。对 D 的 95% 安全线同样成立。后续同纳秒请求还可能看见将被前一个 commit 驱逐的命中。影响所有五基线和 WindowJoint，方向依赖路线的命中偏好。建议用逐 domain 的临时 pin/evict 事务计算新变为不可回收的块字节，按窗口顺序去重共享 block；提交仍重新验证，失败时重选或回队列。

### P0-03｜冷 admit_max 令可达标热请求过早进入 SLO_DEMOTED

`src/inference_sim/scheduling/pipeline.py:82-88,111-115` 取 `admit_max=arrival+budget-cold_base`。`src/inference_sim/scheduling/macro_binder.py:156-165,194-220,289-315` 先按严格 `now < admit_max` 分池，已过期分支即使当前成本预测达标也给 `demoted=True`。例如 `budget=1,000 ms`，`cold=700 ms`，`now=350 ms`、热 rank 单跑 `120 ms`。冷阈值 300 ms 已过，实际候选 TTFT 470 ms 且可以满足其他 SLO，仍进入 `SLO_DEMOTED`，如有 KV 则直接走 Tier 3。边界 `now=300 ms` 冷路径预测恰等于预算也被先排除。建议用当前可行候选的最乐观合法 Prefill 下界判失效，在最终降级前走一次活单路径并统一等号口径。

### P0-04｜空闲窗口把未评估的过期请求一并取消

`src/inference_sim/scheduling/config.py:47-48`、`src/inference_sim/scheduling/macro_binder.py:163-171,209-220` 每轮过期只评估前 8 条并将尾部一起附为 deferred。`src/inference_sim/scheduling/pipeline.py:198-226` 在没有未来截止、active 或旧在途传输时直接取消全部 deferred，包括尾部。生产函数反例用 1 对 P/D slot，前八条 prompt 均超容量，第九条单独调用 binder 能走 demoted admission，同一窗口调用真实 `_solve` 时走进九条 `_reject`。影响是错误拒绝可执行请求，终态检查和分母仍会把它显示为失败。建议区分未评估和静态不可行，idle 时继续评估余尾，或安排有进展保证的后继窗口。不可行头部要有明确拒绝原因且从评估队列移除。

### P0-05｜全局 ITL 取最大计算步，只与新请求阈值比较

`src/inference_sim/scheduling/macro_binder.py:173-182,228-245,325-342,374-389` 在 Phase 1 和 `_price` 都用当前候选的 `req.slo.itl_ns-5 ms` 比较全局模拟步长；`src/inference_sim/scheduling/pipeline.py:132-168` 的活跃 D 快照只有 contexts/未来增长，`src/inference_sim/scheduling/state.py:112-125` 也不保存既有请求 SLO。验算中现场全局步 50 ms、旧单 SLO 60 ms、新单 SLO 125 ms，加入后全局 80 ms。新单阈值 120 ms，通过，旧单已被破坏。Phase 2 后追加降级单也只检查该降级单的阈值。对于同一阈值、固定预测模型的顺序投影，最后一笔的校验会覆盖该轮最终预测全局步。混合 SLO、实际步行时及后续 context 增长无法据此承诺。建议随活跃/候选集维护每个组最紧有效 guard，重放结束执行一次最终统一校验，并保留延迟偏差裕量。

### P1-05｜候选降维保留最佳命中，仍会漏掉次热且实际可行的 rank

- **P 侧事实与影响**。`src/inference_sim/scheduling/macro_binder.py:263-306` 在实例内保留一张按 `(发射积压,rank.tokens,rank.requests)` 最小的 rank、以及一张按 `(-p_hit,同样的负载键)` 最小的 rank。最高命中 rank 即使积压较大，仍会被评估，前提是内存和可达性过滤通过；最高命中与最低积压之外的 rank 可能被漏。生产 `_best` 的三 rank 例使用 `(hit,backlog,TTFT)=(0,0,120),(5,10,50),(10,20,110)`，预算 100，访问 rank 0、2 并返回无解，只有 rank 1 可行。多路径时又以所有源端口最小积压筛 rank，未限制到这次有资格的目的路径。建议保留缓存、排队、可达路径上的 Pareto 前沿，或在两候选无解时扫描其余 rank。Phase 2 的其他普通 P relocation 只取跨实例最佳，单独再选一张有命中 rank（`446-478`），不能恢复 Phase 1 被暂缓的请求。
- **D 侧事实与影响**。`src/inference_sim/scheduling/state.py:160-185` 的 `uniform_dest_ports` 需要一 shard、同路径速率、全路由可达、源宿均稳定。`src/inference_sim/scheduling/macro_binder.py:228-262,297-306` 键含全局 step、**加权**显存差量加 count、`d_hit` 和端口完整 signals。不同 D 命中无法被误并，验算 0 与 6 均被定价；不同物理占用/容量或 context 只要此刻键值一致仍可合并，两者可对后续请求的缓存、容量和路由造成不同状态。在无 uniform 时每个 P 对单 shard 另做等价签名，逻辑类似。建议将其界定为即时边际等价，若声称窗口级等价，需加入后继状态或在候选失败时展开代表。

### P1-06｜局部优化只对顺序代理目标成立，过期队列仅在部分释放事件重试

- **Phase 1 / Phase 2**。`src/inference_sim/scheduling/macro_binder.py:156-222,325-424` 先按 `max(admit_max-now,1ms)×(N/4096)^0.7` 从小到大，再贪心选该请求可行最低代价。Phase 2 仅对已录取活单、围绕当前最高价尝试 relocate / 交换 P 或 D。`_objective=(-#meets,Σcost)`，字典序严格下降。同一达标数时代价必降，达标数增加时代价允许上升；实际初始活单都通过 TTFT 和 handoff，所以当前搜索中常只剩同数量降成本。重放从第一个改动位置重估后缀，前缀保留旧代价；实际会同步共批、共享端口，后入者也可影响之前的报价。已准入的更严格 SLO 还存在 P0-05。建议在论文中精确称“顺序边际代理目标”，若要声称窗口级硬目标则对最终并发计划重新评分。
- **保底与唤醒**。`src/inference_sim/scheduling/macro_binder.py:163-171` 过期队列按是否已等满三倍 TTFT 预算、到达、ID 排序，超过阈值只优先尝试，仍受 P/D 容量与 ITL 限制。`src/inference_sim/scheduling/pipeline.py:205-216,308-322,324-356` `_remove` 会在请求结束或清理后唤醒，终态残留传输完成也会；非终态的 KV 完成、首 token 及层/chunk 完毕只更新资源或微观状态，不立即唤醒全过期池。可出现源端空间已于交接腾出，窗口仍等到该长 Decode 结束。有限且正常完成的活单提供最终重试，P0-04 仍可使可接尾部落单。建议在相关容量、上下文或端口状态解除硬约束时合并触发重试，结合有限扫描进度保证。

### P1-07｜代价量纲一致，带宽档位和障碍边缘导致相对权重剧变

`src/inference_sim/scheduling/macro_binder.py:77-78,224-252,266-315,345-359`、`src/inference_sim/scheduling/config.py:9-21,25-49`、`src/inference_sim/scheduling/predictor.py:353-361`。默认五项为
\[
\left[f(T/B_T),\ f(H/B_H),\ 0.5\Delta\mathrm{Ext}_P,\ 0.4\Delta\frac{u}{1-u+0.05},\ 0.6\frac{\pi x(2\tau+x)}{B_H^2}\right]
\]
其中 `x` 是整笔每 shard 传输 ns，`τ` 是 D backlog 的 drain ns，`f(r)=r²/(1-r+.05)` 当 `r<1`。另有 `0.25(2n+1)/100`，为 rank Decode count 的边际惩罚。各项无量纲，Ext 的权重是反 TTFT 预算 ns，网络用 `B_H²` 消去时间平方。

验算取源码 6P2D NVLink 50G / 400G 拓扑（`configs/topologies/leaf-spine-64gpu-nvlink-8x50g.json:2-8`、`configs/topologies/leaf-spine-64gpu-nvlink-8x400g.json:2-8`），H800 measured profile，Qwen3 TP1、94 层；不是测得的分布均值。用两个 trace 的 prompt P50、冷增长 336 token、D 60 GiB 与安全水位 50%（以 95% 容量为基数）、D 各 rank 四条 context 4096、源宿各 4 MiB backlog、起始残余 90%，P 的同 rank/peer 有 512/1,024 tokens 各一单、TTFT 权重各 `1/(1s)`，候选到达后 15 ms 估价，rank cap 4,096 / chunk 1,024、无 cache hit、默认 SLO。调用真实 predictor 得下表。

| NIC / trace | TTFT / 预算 ms | Handoff / D 步 ms | TTFT 障碍 | Handoff 障碍 | Ext | Mem | Net | Count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50G Conv | 1298.47 / 3319.41 | 64.23 / 41.14 | .2323 | .1124 | .6065 | .0330 | .7847 | .0225 |
| 50G Tool | 1157.66 / 2915.19 | 63.94 / 41.09 | .2415 | .1112 | .5361 | .0303 | .6624 | .0225 |
| 400G Conv | 1298.47 / 3319.41 | 56.81 / 37.67 | .2323 | .0842 | .6065 | .0330 | .0116 | .0225 |
| 400G Tool | 1157.66 / 2915.19 | 56.70 / 37.61 | .2415 | .0838 | .5361 | .0303 | .0098 | .0225 |

50G 的 Net 项占总成本约 41%–44%，400G 约 1%–1.2%，且小于 count，D 的 NIC 差别很可能被其余项压过。与 8 倍速率带来的时间平方缩放相符，若目标是不同档位保持同样的排序灵敏度，需要按档位校准。显存项在安全占用约 `u=.96→.9828` 时升至 1.58，可反过来主导。障碍在 `r→1^-` 收敛到 20，但 `r==1` 立即跳到 1,000,000，且 `>` 的硬拒绝允许等号。结果可由 1 ns 边界主导，建议使同一可行域上的障碍连续，并记录生产配置下各项边际和近边界敏感度。

### P2-01｜限额、确定性代表与轻量搜索是工程取舍

`src/inference_sim/scheduling/macro_binder.py:156-171,194-222,391-478`。活单 16、过期 8、两轮只优化最贵请求及局部换位。例中排在第 17 的活单即使可行本窗仍等，搜索也不保证全局最优；硬错误是随后的 idle 拒绝 P0-04。候选价格调用有上界，整池仍扫描排序，时间复杂度包括 `O(N log N)`，不宜把注释中的 `O(1)` 用于整个求解器。

### P2-02｜重放有浮点舍入与零键，物理整数守恒

`src/inference_sim/scheduling/macro_binder.py:48-75,367-389,391-419`。P prompt miss 的物理/排队字节、tokens、count，D miss 的物理、reserve miss 的有效字节、逐 rank context tuple，P group tokens，以及端口 forecast 字节均有相反整数操作。Forecast 对每 shard 的 src、dst 各一次；闭环普通档按 `int(0.7×B_shard)`，丢弃 demoted forecast，开环两者按全字节。P running tokens/until、容量和 live telemetry 都未修改。撤销按全序反向，D context 正确 LIFO。数值小例两次正、两次反后，整数及原 context `(7,)` 恢复，初始 `1e-9` 的 P/组权重差约 `-2.07e-25`，forecast 原空字典留下两个 0 键。生产 `_improve` 强制交换用例与从空白状态独立重建得到相同整数状态及等价积压。`src/inference_sim/scheduling/state.py:244-265` 下窗清空 forecast 并从实际状态重建。影响是微量舍入或数值边界 tie；若要求逐字段完全等同，可用快照恢复或零键删除、从离散权重账本重算。

### 核验通过

- **普通状态重放与等价签名**。`src/inference_sim/scheduling/macro_binder.py:48-75,257-262,363-424` 验证 P/D 整数与 context 守恒、等达标数成本严格下降、不同 D 前缀命中各自计价。现行 mem/ITL 校验在每次 `_price` 中都被调用，缺口见 P0-02、P0-05。
- **排序和阶段边界**。`src/inference_sim/scheduling/macro_binder.py:158-165,194-222` 已到达请求先评活单及局部改进，再处理老化过期单。动态退化只在受约束的可行 slot 生效，既有绑定不被 Phase 2 移动。

## 模块三｜400G PG4、双端门控与闭环账本

### P0-06｜预测负 slack 会永久降级，400G 也能误降级

**触发链。** `src/inference_sim/scheduling/pipeline.py:228-242,264-286,324-328` 注册 `D_i^kv = p_done_est + T_ho − ceil(1.5×step_est)`。宏观步长在这个决定之后不再刷新。Prefill 开始每一波用单请求剩余耗时估计，chunk 完成再估，首 token 用实测 P 完工时间并锁定时钟偏移。`src/inference_sim/scheduling/micro_kv.py:37-55,138-159,228-245` 将 P 更新量等额加到 deadline，用 `S_dl=D_i^kv−now−B_rem/(S×min(r_path,r_s,r_d))`，`S_eff=S_dl+.5×max(0,p_done−now−net)`。首次 `S_dl < -10 ms` 就命中降级；headroom 只影响可行请求排序。`105-121,201-215` 置 `request.demoted=True`，以后返回的 demote 条件含这个旧值，无 Tier 3 回升分支。`request.locked` 控制 P 完工预测是否还能更新，`request.demoted` 才是降级粘滞位。

**400G 数值复现。** 用生产 `PfflsKvScheduler`，来源为 active（宏观降级标志为 false）。400G 即 50 B/ns，启动残余估计为 45 B/ns。令 `T_ho=220 ms`、已预计的全局 D 步 120 ms、`p_done=0`（相对时间），则 `D_i^kv=40 ms`。`now=33 ms`、尚未完成 `1 GiB` 时 `τ_net=23.860929 ms`，`S_dl=-16.860929 ms`。提交的 2 MiB 块计入 PG4。若实际下一 D 服务只用 70 ms 且剩余网络按 45 B/ns 交付，首 token 后约 126.86 ms 即能发第二 token。回调随后把 `p_done_est` 上调，新的 slack 即使转正仍挂在 PG4。该反例证明规则不能推导出“物理上已不可达标”。另一个方向也存在：没有其它流排队成本且使用预测吞吐，正 slack 不能保证实际可达标。

**误判来源与影响。** `prefill_remaining_ns` 用单跑 cap 忽略当前 EP expert 配额及未来波次，可能在 chunk 起点把预计完工拉早；chunk 结束与首 token 可能再移动。残余速率低估、部分传完的在途整块仍按全字节、所有 shard 一刀切、一次全局 D 步加 0.5 倍对齐假设也会偏保守；多源积压和流体近似反向可使判据偏乐观。任何一项让 slack 恶化超过门槛即可永远锁档。首 token 前已提交 PG2/3 的块保留自身网络标记，随后提交的余量变 PG4。大请求剩余字节较多时，少数请求可贡献显著字节比例。建议把基于预测的降档做成可逆，至少允许在 P 预测更新和队列/带宽持续恢复时重新评估；若要永久降档，用物理速率上界、已知未发和在途下界以及经证实的 deadline 形成单独的不可行证明。

**观测口径。** `src/inference_sim/__main__.py:548-568`、`src/inference_sim/scheduling/metrics.py:45-48,62-63` 和 `src/inference_sim/scheduling/pipeline.py:358-387` 分别输出宏观降级请求数与微观变档次数、提交字节和字节占比。`src/inference_sim/scheduling/micro_kv.py:202-205` 按提交时 PG 累加，含之后可能 timeout 的已提交块，也不是按网卡包重传统计。ready 路径还可由 ns-3 backend 的全局 PG 标记产生 PG4，见 `src/inference_sim/scheduling/pipeline.py:294-305`，要用该次配置的 `kv_gate_mode` 解释。本次能直接读到的历史摘要是 Stage M 小型回归，已核对的 ready/SRPT 项均无 PG4，未定位题述 400G 正式格点的逐块记录。对该格点的独立归因需对齐 `config_snapshot.json`、`scheduling_summary.json` 及带 request/块标记的日志，并记录首次降档时 `deadline/now/remaining/rate/p_done/step`。

### P0-07｜“20 块或 50 ms”是试放行资格，严格 Tier 1 可长期饿死 PG4

1. **顺序与限制**。`src/inference_sim/scheduling/micro_kv.py:138-200,208-226` 对队首检查任一端口累计高档提交 ≥20，或 `now−max(enqueued,last_demoted_serve)≥50ms`。排序为 Tier 1、到期 Tier 3、Tier 2、非到期 Tier 3。到期 Tier 3 遇水位封锁时标记端口 draining，但只阻 Tier 2；Tier 1 可以先填回同一 D 容量。PG4 发一块会重置两端计数和时间，多个源共享同一个 D 时它们共享 D 预算和时钟。计数是发块次数而非已完成块次数。
2. **多源验算与影响**。用真实门控（EDF 固定生成持续 Tier 1，P-FFLS 共用相同的 `_pump_ports`），两个源打同一个 D、cap 8 MiB。一个源持有已降级 2 MiB 块，另一源每当完成 1 个高优块立即补发。运行 64 个小事件（64 ms），D 已计 68 块高优提交，PG4 仍为 0，D 水位反复回到 8 MiB。持续负载下该安排可无限重复。有限高优流最终耗尽且完成回调可用时，门控会重试，无证据表明空闲端口自身活锁。绝对保底仍被反例推翻。建议给逾期 PG4 一个有上限的真实配额，或为其在最长等待后保留一个块的 D 预算，跨源轮转；明确该保障和紧急 KV 优先之间的权衡。
3. **水位与滞回**。`src/inference_sim/scheduling/config.py:35-45,57-59`、`src/inference_sim/scheduling/micro_kv.py:105-121,190-215` 只有源和宿同时过检查才提交，条件是当前 `I < ρC` 加上非空时提交后不超过硬 `C`，因此水位允许单块越过软阈值。实测 2 MiB/块时，4 MiB cap 的 Tier 3 可以从 0 发 1 块，`2≥1.6` 后停；8 MiB cap 可以发 2 块，`4≥3.2` 后停。FlowSim 非 ep_priority、跨节点 EP 正运行时 D cap 减半（`src/inference_sim/scheduling/pipeline.py:51-58,74-76`）。Tier 2→1 阈值 `0.25T_ho`，1→2 是 `>0.35T_ho`，`T_ho=220 ms` 时为 55/77 ms；处于间隙保持旧档。非到期 PG4 避让两端有等待的较高层，符合软门槛的保留通道意图。

### P0-08｜open-loop 保留了带字节的微观回传

`src/inference_sim/scheduling/state.py:207-242` 的 open-loop 使用线速，取消类别权重，但 `backlog = q_urg+q_norm+q_dem`、压力依赖同一和，二者都来自当前微观入队与完成。真实 `port_signals` 验算从空端口加一个 2 MiB PG4，50 B/ns、8 MiB cap 时宏观输入从 `(50,0,1.0)` 变成 `(50,2097152,1.03125)`。这还会影响 P rank 降维和 D 路由价（`src/inference_sim/scheduling/macro_binder.py:255-280,307-315`）。微观 P-FFLS 自身继续用实时 EWMA（`src/inference_sim/scheduling/micro_kv.py:228-244`），属于本地控制保留。若消融契约为切断直连微观→宏观遥测，应给宏观独立的预测 backlog 或置实时项为零，只保留同约束下的可观察物理资源；若刻意保留未分层实测队列，应将实验明确命名为“静态带宽 + 未分类积压”。

### P1-08｜EWMA 样本排除 PG4，但跨窗大块的分子和分母归属不一致

- **账本事实**。`src/inference_sim/scheduling/micro_kv.py:68-80,105-121,201-215` 在发流时以 tier<3 把 transfer ID 放入 sampled 集合，完成时从这个集合取值，后续请求重分档不改历史采样身份。`src/inference_sim/scheduling/state.py:63-89` 只用未被排除的 flow 活跃并集，从第一个 active flow 开始，直到 20 ms 到达后有完成回调，或 active 集合变空。空闲区不计时，零完成字节不更新。吞吐 clamp 到 `[0.40,1]×线速`、EWMA α=.25。PG4 的完成字节与纯 PG4 活跃时段不进入采样，重叠时对高优实际交付的物理影响仍会反映在高优吞吐里。
- **反例与建议**。A 从 0 活跃至 20 ms，B 从 5 活跃至 21 ms。两者同为 600 MB，50 B/ns 端口时 EWMA 从 45→41.25→43.4375 B/ns。后一次用 B 整块除以 1 ms 并夹到线速，B 跨窗工作的 15 ms 对应字节被全归入下一窗。真实门控 MiB 级块使同类型偏差缩小，但 PG/EP 抢占可延长其持续时间。建议按实际交付时片增量归窗，或等高优并集归零结算并对极长 busy cycle 另用可采样速率。报告注明 clamp 会遮蔽实测低于线速 40% 的区间。

### P1-09｜SRPT 和 EDF 是受相同门控、不同分档的策略代理

- **SRPT**。`src/inference_sim/scheduling/micro_kv.py:37-45,68-80,138-159,165-222,256-263` 按请求尚未完成的全部 KV 字节排序，D 命中已扣除，未来 chunk 的应传数据仍计入，已提交块只在 completion 扣除；ready 块必属 normal（除宏观 demoted），没有普通从 Tier 2 晋升。它是非抢占的块提交近似。例如 A 余 3 MiB、其中 2 MiB 已在途，B 全部 2 MiB 未提交，代码选 B；若参照是“最短待提交服务量”，就应选 A。若参照是“剩余完成服务量”，仍需扣实际已传的部分，而不是粗粒度按整块。比较应固定这个口径，说明 SRPT normal 上限 `0.75C` 不等于 EDF/P-FFLS 可以用到的 urgent `C`。建议另做同档、同水位、相同 preemption 模式的排序对照。
- **EDF**。`src/inference_sim/scheduling/micro_kv.py:105-121,138-159,247-252` 用绝对 `deadline_ns` 做同档排序，`now+0.25T_ho+τ_net` 控制 urgent，且继承宏观 demote，不自行做 P-FFLS 可行性淘汰。生产门控验算 `t=100 ms`，A deadline 200 ms、net 20 ms，B deadline 210 ms、net 70 ms，`T_ho=220 ms`。A normal、B urgent，实际顺序 B/PG2 → A/PG3，即较晚绝对截止先发。用户若希望标准全局 EDF，应把绝对截止置于共同的 eligible 选择层，用相同档位作为对照；现行为分层 EDF 与保底服务组合。现有差异有明确代码原因，无法仅据此推断有意削弱基线。

### 核验通过

- **字节分区**。`src/inference_sim/requests/pipeline.py:400,422-433,588-621,652-669,696-744`、`src/inference_sim/kv/transfer.py:23-34,46-74`。缓存区间仅为 `[d_hit,p_hit)` 且 `p_hit>d_hit`，计算区间逐 chunk 为 `[max(chunk_start,d_hit),chunk_end)`。二者无重叠，并集 `[d_hit,N)`。`src/inference_sim/scheduling/pipeline.py:244-259` 在真实 D 命中不同且尚未发流时改正、创建或退休微观记录。4,096 token、每层 stride 2,048 B、任意 700 token chunk 的小例验算，`(p_hit,d_hit)=(2560,640)` 得缓存/计算字节 `3,932,160/3,145,728`，`(512,2304)` 得 `0/3,670,016`，`(1024,1024)` 得 `0/6,291,456`；`N=1024,(1023,1024)` 得 0。ID 唯一及合法完成不负。真实输出为一 token 时没有传输，登记后可在终态移除，该执行分支的先知问题见 P0-01。
- **在途定义与生命周期守恒**。`src/inference_sim/scheduling/micro_kv.py:57-100,105-121,201-215`。精确实现为 `remaining = 总应传 − 已完成`，等价于未来就绪 + 队列待发 + 尚未完成的在途整块。若 `b_ready` 指待发队列，必须显式加在途项。分档 backlog 是待发+在途，单独的 `I_s/I_d` 跟踪已提交。在每个端点，入队加字节；改档按该 request 的端点聚合量从旧 tier 挪到新 tier；发流 backlog 不动并增加 in-flight；完成同额减去 in-flight 和当前 tier；取消只删未发队列，留已提交块等待完成。验算中撤一块后两端各保留 2 MiB，实际完成后所有 in-flight、q、sample counter 均归零。网络标记与账本归档可以在变档后不同，采样仍以提交时 PG 为准。
- **timeout/OOM 与 pin 引用**。`src/inference_sim/scheduling/pipeline.py:308-356` 先 discard 等待块并结束读取或 drop cache pin，再走基类释放；已提交块保留记录和读取，直到 completion。`src/inference_sim/requests/pipeline.py:336-347,696-744,835-871,937-1026`。预约 OOM 会回滚开放 transaction、撤销 pin，增长 OOM 会回滚部分页，终态移除幂等；常规客户端 cancel 只在 Prefill 前，执行中 timeout 才走已提交块收尾路径。上述守恒以合法提交与完成回调为前提。原生提交若抛异常会使运行失败，`src/inference_sim/scheduling/micro_kv.py:201-209` 的 pop/submit 缺少局部失败回滚，不能把异常运行算作正常取消证明。
- **方向独立**。`src/inference_sim/scheduling/state.py:188-205` 和 `src/inference_sim/scheduling/micro_kv.py:62-65,167-196` 将 NIC tx/rx 分账，多源共享目的端同一个 telemetry 对象。`4 MiB@50/100G`、`8 MiB@200/400G` 的生产阈值验算与设计边界一致。

## 模块四｜五个正式基线的公平性与忠实度

入口共有五个。`src/inference_sim/config.py:114-120` 把 `least_loaded` 和四个 `PaperBaselineBinder` 模式合为宏观入口，`src/inference_sim/scheduling/pipeline.py:27-51` 按配置给它们挂同一物理执行/微观实现。`src/inference_sim/__main__.py:156-179,341-363` 默认在线模式用 dynamic_paged，四个 paper 模式强制该选项。实验结果要逐项对齐 cache mode、backend/PG、gate、chunk/token/request budget、SLO、timeout、流量与输入顺序。若比较的是完整系统，window 与 gate 是方案因素；若只比较路由，同一 gate 和 reserve 契约才使差值可归因。

### P1-10｜四个路由分值的代理差异可影响比较

| 基线 | 定位、状态追踪与候选选择 | 公平性／忠实度和建议 |
|---|---|---|
| `least_loaded` | `src/inference_sim/scheduling/macro_binder.py:120-148`。P 先比较全 EP 实例各 rank `Σ(queued+running)`，再选本 rank 同口径 tokens、request count。D 按 effective bytes（有滚动的未来页）最小。缓存用于可行性，未主动优选最高 hit。`src/inference_sim/scheduling/pipeline.py:132-168,264-287,324-356` 在 chunk 起止区分 queued/running，空余与续算只算一次。 | group-aware，排序用 token 数当计算量，冷长短、expert path 与上下文差异仍会误估。比其他四基线多一个滚动未来增长信号，容量硬检查仍为物理 prompt；同一 rank 剩 16 token 空间、冷 prompt 16 时 `_fits_prompt` 可过，首 D 步再申请 16 token 动态页可 OOM。建议把该情况标为投影允许的后续物理风险，给所有基线统一最低可运行页检查，同时保留策略各自排序。 |
| `llm_d_default` | `src/inference_sim/scheduling/paper_baselines.py:16-18,38-48,74-85,119-122`。P 按 `3×hit比例+2×相对等待队列分+2×物理空闲比例` 最大化，D 按 KV free。只数同 rank 排队未在跑的请求。运行 chunk 验算计数 0，变成待续算计数 1。 | EP8 的 busy group 中，空 rank 可以和真正空闲的 EP8 rank 都显示 queue=0。P 命中比或 id tie 会选前者，需等同组波次。物理空闲分基于可回收 cache 修正，同上游 Pod 发布的利用率未必等价。上游当前 P/D 指南的推荐配置使用 Prefill prefix-affinity filter 与 token-load scorer、Decode active-request scorer。项目未固定对照的上游版本及 Pod→rank 映射，应将其标为本地复刻，或锁具体版本、配置和信号定义后重新对照。 [llm-d 官方 P/D 指南](https://github.com/llm-d/llm-d/blob/main/guides/pd-disaggregation/README.md) |
| `dynamo_ep_aware` | `src/inference_sim/scheduling/paper_baselines.py:42-72,87-99,123-124,155-157`。P 保留每个 prefill-active 请求整个未命中 prompt，直到首 token，不因 chunk 续算扣减；排序使用 `max(local,group_mean)`，不会把拥挤 rank 稀释，但不会建模最慢成员和跨 rank 专家配额。D 按 `Σ floor(prompt/16)+floor((new_prompt-d_hit)/16)`，已绑请求从绑定到终态持续计整 prompt 块。 | NVIDIA 官方静态 Prefill load 本来就全量计至首 token，默认 D 只计 prompt blocks，因此保持全 P 未命中量、忽略输出页均有原型依据。版本可配置输出 blocks 等，当前实现额外引入 EP group proxy、两阶段选择、不同的可选 decay 归一化，并按 floor 忽略最后不足一页（例如 31 token 活跃只记 1，15 记 0）。同组只有一个重负载 rank、其余轻载时，peer 只获得 1/8 的组平均警告，真实组仍同步。建议披露为 EP-aware adapter，按相关上游版本验证块取整与候选 overlap 口径，按需另设用实际活跃物理块的对照。 [NVIDIA Dynamo 路由成本及负载模型](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/routing-concepts) [NVIDIA Dynamo 调参定义](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/configuration-and-tuning) |
| `sglang_cache_aware` | `src/inference_sim/scheduling/paper_baselines.py:11-13,109-115,127-128`。P 用本 rank prefill requests（运行+排队+待续算），两阈值绝对差 >32 且相对 >1.5；不失衡且 max cache ratio >.5 才偏缓存，否则按请求数最少。D 按 context 数、physical bytes。 | 没有 EP group 同步感知；所有 P rank 深度 ≤32 时从不触发绝对失衡，即使当前最热 rank 负载远高于 peer。SGLang 有多条 router 版本线，公开 Model Gateway Python 参数当前列 `.3/64/1.5`，旧指南也展示过可显式设 32，另一个当前 `sgl-router` 有不同 cache affinity 与 Decode 策略。这些都说明需要标版本和自定阈值，不能把 0.5/32/1.5 泛称全版本默认。建议做同组负载敏感性，保留原代理以便复现。 [SGLang Model Gateway 参数源码](https://github.com/sgl-project/sglang/blob/main/sgl-model-gateway/bindings/python/src/sglang_router/router_args.py) [SGLang Router 官方说明](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md) |
| `min_ttft` | `src/inference_sim/scheduling/paper_baselines.py:28,101-107,125-126,131-157` 与 `src/inference_sim/scheduling/macro_binder.py:97-111,289-295,343-349`。同一 `AnalyticalPredictor.predict_prefill` 调用，传入相同类型状态与实际候选 P hit。它搜索所有能 fit 且可达 D 的 P，再按 D 物理字节、contexts 选 D。 | **Prefill 预测内核核验通过**，并且搜索 P 候选比 WindowJoint 的降维更完整。立即绑定与窗口、缓存后候选排行、增长影子预留和 D 策略是比较的因素；记录的预测 Handoff 刻意以线速/零积压估，不影响其 P/D 路由排序。PFFLS deadline 用 SLO Handoff 和 D step，`BindDecision.handoff_ns` 的这一区别不会直接进入微观判据（`src/inference_sim/scheduling/pipeline.py:235-242`）。建议把 “预测相同” 限定为给定 P 候选快照的 TTFT 内核，Handoff 预测误差横向比较时统一观测输入。 |

### P1-11｜增长余量、排队信号与分层参数须分别归因

`src/inference_sim/scheduling/pipeline.py:117-130,136-168`。四个纸面代理不计未来增长，LeastLoaded 和 WindowJoint 的 growth 取 rolling，且只有 WindowJoint 把有效容量与 5% margin 当硬准入。举例两个 D rank 现有物理各 10 GiB，一边承载更多短 prompt/生成中的请求，可在物理等分而增长估计显著不同的情况下分叉。这个差异是算法比较的部分，也会让“同一硬安全线下只比较路由”的说法失效。反过来，四个纸面代理没有受未来估计虚高的暂缓，可更早接收请求。建议分别给出原策略结果、统一最小 D 页安全线的敏感性对照，并按动态页 OOM、预约 OOM、准入暂缓与实际 HBM 峰值解释。已复现的 P0-02 是共享实现问题，应先于公平性数值结论修正。

### P2-03｜即时基线的确定性排序与 tie 策略可披露

`src/inference_sim/scheduling/paper_baselines.py:32-36,66-72,101-107`、`src/inference_sim/scheduling/macro_binder.py:126-132`。Dynamo 用场景 seed 随机同分，llm-d / SGL 等在当前并列集合按计数轮转，LeastLoaded 和 MinTTFT 有确定性 rank/id tie。可复现，且不同 tie 和输入初序会带来冷缓存下的布局差。报告保存种子并对齐可比较策略的输入顺序即可。

### 核验通过

- **同纳秒的基础容量投影**。`src/inference_sim/contracts.py:845-852,884-890`、`src/inference_sim/bridge/clock.py:179-208,381-421` 的同刻排序先 settle/ready 再 decide。`src/inference_sim/scheduling/pipeline.py:111-115,170-202` 将同刻 arrivals 入 pending，再用一次 `_sync`。`src/inference_sim/scheduling/macro_binder.py:48-75,81-115` 让后续请求看见前一笔的 P/D prompt-miss 字节、tokens、requests 和 contexts。`forecast=False` 不让 ImmediateBinder 的准入影响宏观端口影子账本。五者实际 binder 函数以 P/D 容量各 100、两条同刻冷 prompt 各 60 验算，均收第 1 条、暂缓第 2 条，最终 P/D 物理投影各 60。cache pin 和下一页仍有上面的边界。
- **状态重建与终态清理**。`src/inference_sim/scheduling/pipeline.py:132-168,244-286,324-356` 清空并从 active 非终态重建 paper 计数，实际 cache hit 在 reserve 后覆盖 snapshot；同窗 `track_load` 在选择后加一笔（`src/inference_sim/scheduling/paper_baselines.py:38-54,149-157`），下一次重建不会重复加。`_prefill_remaining` 在开始登记、chunk 完成更新、首 token 移除，`_running_prefill` 在实际 dispatch/完成更新，取消或 OOM 清掉 active。`src/inference_sim/requests/pipeline.py:475-511,623-650,860-871,985-1026` 对排队中已终态请求不形成下轮活跃负载（终态过滤见 `src/inference_sim/requests/batching.py:100-105,155-164`）。llm-d 忽略正在运行 chunk、Dynamo 不按进度释放 prompt 属于指标定义，未发现对应 live membership 漏计或双计；MinTTFT、SGLang 与 LeastLoaded 用 shared state，不消费这两个 Counter。

## 模块五｜SLO、goodput 和失败口径

### P1-12｜总体 SLO 无幸存者偏差，分项率与 full RPS 需按各自分母解释

- **分项完成口径。** `src/inference_sim/scheduling/metrics.py:22-48,49-64` 用到达成员、真实目标输出长度判定适用项。TTFT 对所有请求；Handoff 对目标输出 >1；Subsequent ITL 对目标 >2，并采用已观测 subsequent 间隔的最大值。适用但完全无观测项计失败。一个要发 4 token 的请求若第 3 个 token 后 timeout，而已有一个 subsequent ITL 达标，分项 ITL 仍记成功；前缀 TTFT/Handoff 同理可以达标。`all_met` 起始要求 FINISHED，所以总体正常扣除 OOM/取消/超时/未终态。若对外称“全程 subsequent ITL 达标率”，应让未完成的适用请求无法凭通过的部分间隔计该项成功，或明确名称为“已观测间隔检验（含缺失惩罚）”。P50/P99 只对非空观测取值，必须配合 `samples/applicable`；同样 `demoted_max_completion_ms` 只对宏观降级且完成的请求取最大。
- **Full RPS。** `src/inference_sim/scheduling/metrics.py:53-71` 使用 `max(clock drain end,last_arrival+1)-0`。同一 cohort、同样 100 个达标请求，两策略 drain 到 45 s / 60 s 会分别报约 2.22 / 1.67 RPS。差异可能合理反映整段 makespan，也可能源于迟完成、超时或 stale 事件。稳态 `[20,45)` 的 25 s 是固定的，适合跨策略固定 offered window。汇总自动标出异常退出（`src/inference_sim/__main__.py:465-468,509-525,577-592`），`incomplete` 或失败运行的摘要仍应进入报告，筛掉非零退出的格点会在 repo 外人为引入幸存者偏差。
- **SLO 定义/降级公平**。`src/inference_sim/__main__.py:104-127,180-200,548-568`、`src/inference_sim/scheduling/config.py:9-21` 的 prompt-aware TTFT 为 `max(ttft_min,round(ttft_scale×冷Prefill估计))`，与 `src/inference_sim/scheduling/metrics.py:28-34` 一致。相同 model/profile/chunk/topology/SLO 覆盖时基线和方案完全共享实际评分；冷 budget 用第一个 P 实例作为统一锚（`src/inference_sim/scheduling/predictor.py:19-21,99-108`），改变执行配置或实例异构会改变 budget，需要对照配置或锁评估锚。`demoted_count` 只统计宏观决策，不能当跨 gate 的动态降级或失败率。建议单表同时报宏观 demoted、微观唯一降级请求、字节比例、OOM/timeout，以及相同固定 arrival 窗的达标率。

### P2-04｜按到达 cohort 计分是合理评估口径

`src/inference_sim/scheduling/metrics.py:15-32,49-71`、`src/inference_sim/requests/state.py:125-141`。窗内到达窗外完成仍计对应 arrival cohort，刚好 20 s 纳入，45 s 排除。Handoff 是首到第二 token 的间隔，Subsequent 是其后 token 间隔的最大值，因此无需按层就绪时间代替输出 SLO。若研究输出阶段的吞吐可另用送达窗统计，当前到达窗宜注明。Decode HBM peak 为全运行 ledger peak，在 full/steady 都重复输出（`src/inference_sim/__main__.py:548-557`、`src/inference_sim/scheduling/metrics.py:13,64-66`），应标“全运行峰值”，勿称稳态峰值。

### 核验通过

- **真实请求分母与边界**。`src/inference_sim/requests/pipeline.py:1032-1039`、`src/inference_sim/__main__.py:398-413,465-468,548-558`、`src/inference_sim/scheduling/metrics.py:22-71`。验算构造 5 条：20s 到达 46s 完成且达标、45s 到达且达标、21s OOM、22s 第三个 token 后 timeout、23s 单 token 成功。`steady` 4 条、总体达标 2（50%，.08 RPS），`full` 5 条、总体达标 3（60%，3/46 RPS）；稳态 TTFT 为 3/4，Handoff/后续 ITL 均 2/3，OOM=1，宏观 demoted=1。如实展示了分项率和总体率的区别。结束时间基于真实 drain；`full` 用 max 防止最晚到达点因半开区间丢失。`oom_events` 是按成员归属的事件数量，在本实现一次 OOM 后请求终止。
- **同一汇总函数**。`src/inference_sim/__main__.py:553-569` 对所有策略使用同一个分析对象、请求记录和评分函数；未出现按策略改变 metric 分母或以预测值代替实际值。`src/inference_sim/scheduling/metrics.py:33` 对预定指标适用性使用 trace 输出长度发生在仿真结束后的评估，和 P0-01 的在线执行前使用不同。

## 验算记录与覆盖限制

验算通过 SSH 在源码根目录执行 `PYTHONPATH=src /home/s223/miniconda3/envs/simai/bin/python -B -`，案例以 stdin 输入，避免解释器写缓存。使用三组小型脚本。第一组读两份 trace 与真实 6P2D/Qwen3/H800 数据，只运行 predictor 和 Prefill 排波。第二组调用生产 ledger、cache、门控、window 和评分函数，带内存期间的 timeout/完成事件等价操作。第三组调用五个即时 binder、D 去重、以可控候选代价驱动实际 Swap 重放、EDF bucket 切换，读取既有小型回归摘要。各条结果都归于相应模块；没有重放端到端网络，也未验证题述历史字节比例的原始运行归因。

关键复现输入可直接重建。以下为报告中两个硬反例的独立最小脚本，仍通过同一远端解释器运行。

```python
from types import SimpleNamespace as NS
from inference_sim.contracts import SimulationError
from inference_sim.kv import KvGeometry, LocalPrefixCache
from inference_sim.kv.transfer import KvTransfer
from inference_sim.resources.ledger import MemoryLedger
from inference_sim.scheduling.config import JointSchedulingConfig
from inference_sim.scheduling.micro_kv import PfflsKvScheduler
from inference_sim.scheduling.state import PortTelemetry

ledger = MemoryLedger({"gpu": 100})
ledger.commit(ledger.reserve("gpu", 70, "other").id)
cache = LocalPrefixCache(ledger, KvGeometry(1, 1, 1, 1, 1), 5)
keys = cache.chain_keys((11, 12, 13), max_tokens=25)
assert cache.insert_blocks("gpu", keys) == 3
assert 100 - cache.evictable_bytes_of("gpu") + 20 == 90
cache.pin_blocks("gpu", keys, "r")
cache.evict_for("gpu", 20)
try:
    ledger.reserve("gpu", 20, "r")
except SimulationError as error:
    assert error.diagnostics[0].code.value == "RES_EXCEEDED"
else:
    raise AssertionError("expected physical capacity failure")

mib = 2**20
src, dst = ("p", "tx"), ("d", "rx")
clock = NS(now_ns=lambda: 33_000_000, schedule_at=lambda *a, **k: None)
state = NS(config=JointSchedulingConfig(), token_bytes=1,
           ports={p: PortTelemetry(50, 8*mib) for p in (src, dst)})
gate = PfflsKvScheduler(state, clock)
gate.register_request(NS(id="r", prompt_tokens=1024*mib), ((src, dst, 50),),
                      0, 40_000_000, False, handoff_ns=220_000_000)
gate.enqueue_transfer("r", KvTransfer("r", (0,), 0, 2*mib), lambda *a, **k: None)
gate._pump_ports(clock.now_ns())
assert gate.bytes_by_pg[4] == 2*mib
gate.on_prefill_progress("r", 100_000_000)
score, still_demoted = gate._score(gate.requests["r"], clock.now_ns())
assert score > 0 and still_demoted
```
