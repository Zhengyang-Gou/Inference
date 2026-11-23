# 接口与事件约定

状态：2026-11-17 验收问题修复后，A～E 按本文实际范围重新验收通过。总证据 `tests/2026-11-17_19-29-46/`，详见 [修复报告](ae_repair.md)。历史 [独立复验报告](ae_acceptance_review.md) 及失败记录保留。E 仅支持 TP 层执行。此后 **F（KV 目录与容量账本）、G（固定绑定请求闭环与正式入口）与 H（网络观测、预算与 FIFO 门控）已实现并验收**：F `tests/2026-11-17_20-24-28/`，G `tests/2026-11-17_20-21-42/`，H `tests/2026-11-17_22-07-22/`。I～L 仍为设计边界，未实现、未验收。

本文只描述**已存在**的 Python 接口，以及尚未实现部分的目标边界。签名以源码为准：`simulation/src/inference_sim/contracts.py`、`config.py`、`metrics/`。

## 1. 单位与数值域

| 项目 | 规则 | 实现 |
| --- | --- | --- |
| 仿真时间 | 有符号 64 位整数纳秒，`0 <= t <= 2**63-1` | `contracts.validate_ns` |
| 字节 | 无符号 64 位整数，`0 <= n <= 2**64-1` | `contracts.validate_bytes` |
| 时间单位 | `ns/us/ms/s`，只允许出现在配置边界 | `contracts.time_to_ns` |
| 换算舍入 | `Decimal(str(value)) * factor`，`ROUND_HALF_UP` | `time_to_ns` |
| 带宽 | 有向十进制：`bytes_per_ns = gbps / 8`，8 Gbps 恰为 1 byte/ns | `bytes_per_ns_from_gbps` |
| dtype 宽度 | `fp32=4, fp16/bf16=2, fp8_*/int8=1` | `contracts.dtype_nbytes` |

`time_to_ns` 对负数、非数字、非有限浮点和超出 64 位的换算结果分别报 `CONFIG_OUT_OF_RANGE`、`CONFIG_INVALID_TYPE`；非法单位报 `CONFIG_INVALID_UNIT`，诊断含允许集合。不存在模块内部的隐式单位换算。

## 2. 身份

身份是 `(kind, value)` 的冻结对象，`value` 受 `[A-Za-z0-9][A-Za-z0-9_.:/#@-]{0,191}` 约束。`Identity.token` 提供 `kind:value` 的 JSONL 形式。

已定义的 kind：`request, instance, node, gpu, rank, batch, communicator, operation, layer, kv_block, flow`。

关键约束：

- **局部 rank 不是身份。** 必须用 `rank_id(instance, local_rank)` 构造 `rank:p0/r0` 形式；两个实例的 `r0` 不会混淆（A18 用例）。
- `gpu_id(node, index)` 生成 `gpu:node0/gpu3`，与部署中的 `placement` 对应。
- `IdentityRegistry` 为跨语言映射分配稠密 31 位索引；重复 `intern` 报 `CONTRACT_DUPLICATE_IDENTITY`，不做静默覆盖。

## 3. 事件

### 3.1 类别与同刻规则

```python
class EventClass(IntEnum):
    SETTLE = 0   # 已完成工作的结算：完成、释放、token 输出
    READY = 1    # 就绪与到达：到达、层 KV 就绪、D 就绪、超时检查
    DECIDE = 2   # 决策与提交：绑定、批次、集合通信/流提交、KV 启动
```

`EventKind` 到类别的映射固定在 `contracts._EVENT_CLASS`，记录里同时写出 `event_class` 并由 `kind` 校验一致。一个时刻的处理规则：

1. 已存在事件按 `SETTLE -> READY -> DECIDE` 处理，同类内按 `seq` 升序；
2. 处理过程中新产生的事件追加到日志，再按同一规则处理，直到该时刻稳定；
3. 日志保存**实际处理顺序**，不是排序后的视图；`tick_order()` 只对同一时刻的候选批次排序，跨时刻输入直接报错；
4. 禁止时间回退（`CONTRACT_TIME_ROLLBACK`）与未来因果（`cause_seq >= seq` 被拒绝）；
5. 同一时刻无限自触发由 `TickGuard` 以 `CONTRACT_CAUSAL_LOOP` 截断，默认上限 100000 事件/时刻。

### 3.2 记录形状

`EventRecord` 字段：`seq, sim_time_ns, kind, payload, request, instance, flow, operation, layer, kv_block, batch, cause_seq`。

- `seq` 由日志分配，从 0 稠密递增；
- 每类事件有必需的归属身份（如 `token_emit` 必须有 `request`，`flow_submit` 必须有 `flow`）；缺失或 kind 不符在构造时即失败；
- `payload` 被冻结为不可变快照，键必须是字符串，值必须 JSON 可序列化且浮点有限；
- 请求的终止事件只有 `request_finish / request_cancel / timeout` 三种，每个请求至多一个（`EventLog.validate()` 检出）。

### 3.3 超时

`TimeoutContract(request, deadline_ns)`：截止时刻的超时事件属于 `READY`，而同一时刻的完成属于 `SETTLE`，因此**同刻完成优先**。判定为 `completion is None or completion > deadline`。这一规则与 3.1 的类别顺序一致，并由 A22 用例验证。

## 4. 配置

### 4.1 文档种类

每种文档都有 `kind, schema_version(=1), id`，可选 `description`；`model/topology/deployment/workload` 必须有 `source`（`type ∈ synthetic|public_model_card|measured|derived|assumed` + `reference`），`slo/policy` 缺省为 `assumed/user-authored` 并记入默认值清单。

| kind | 关键字段 |
| --- | --- |
| `model` | `num_layers, hidden_size, num_attention_heads, num_kv_heads, head_dim, vocab_size, max_context_tokens, dtype, kv_dtype` |
| `topology` | `nodes[{id, rack, gpus[{index, memory_bytes}]}]`，`links[{src, dst, bandwidth_gbps, latency_us}]`（有向，端点 `node` / `node/gpuN`） |
| `deployment` | `instances[{id, role(prefill|decode), model, topology, placement[{node, gpus[]}], parallel{tp,pp,ep,dp}}]` |
| `workload` | `seed, time_unit, arrival_model(explicit), slo, requests[{id, arrival, prompt_tokens, max_output_tokens, slo?}]` |
| `slo` | `ttft_ms, itl_ms`（毫秒，正数；`ttft_ns/itl_ns` 供内部使用） |
| `policy` | `binding{mode, window_ms, max_wait_ms}`，`kv_gate{mode, block_bytes, budget_window_ms, concurrency, safety_margin}`，`prediction{enabled}` |
| `scenario` | `stage, seed, includes[], workload, policy, bindings[{request, prefill_instance, decode_instance}], run{drain_timeout_ms}` |

`scenario.includes` 按路径加载其他文档，`(kind, id)` 重复即 `CONFIG_DUPLICATE_ID`。

### 4.2 校验与诊断

`load_config(path)` / `load_document(doc)` / `load_scenario(path, stage="A")` 返回类型化对象；失败抛 `SimulationError`，其 `diagnostics` 含全部问题，每项有 `code/path/message/detail`。已实现的错误码：

```
CONFIG_INVALID_DOCUMENT / CONFIG_MISSING_FIELD / CONFIG_INVALID_TYPE /
CONFIG_INVALID_UNIT / CONFIG_OUT_OF_RANGE / CONFIG_DUPLICATE_ID /
CONFIG_UNRESOLVED_REFERENCE / CONFIG_UNSUPPORTED_FEATURE /
CONFIG_UNSUPPORTED_SCHEMA_VERSION / CONFIG_IO_ERROR
```

结构校验（字段、类型、范围、单位）与**能力门控**分离：`policy.binding.mode=window`、`kv_gate.mode=fifo|slo`、`pp>1`、`dp>1`、`ep>1`、`prediction.enabled=true` 在 A 阶段均解析通过但被 `validate_capabilities` 拒绝，诊断写明所需阶段（E/D/H/J/K/I）。这样后续阶段只需扩展 `STAGE_CAPABILITIES`，不重定义 schema。

### 4.3 默认值、快照与身份

- 默认值逐项记录到 `defaults_applied[{path, value, reason}]`，包含来源文件前缀；`load_scenario` 合并各 include 的记录。
- 缺字段直接报错；只有显式声明理由的字段才允许默认值，避免"字段没写就当 0"。
- `ScenarioBundle.snapshot()` 输出规范化文档、能力集合、输入哈希和默认值；`digest` 是快照的规范 JSON（`sort_keys`、无空格分隔符）SHA-256。
- `dump_config` 写出规范 JSON；`dump(load(dump(load(x))))` 与 `dump(load(x))` 字节一致（A02）。

## 5. 记录

### 5.1 事件日志

`metrics.EventLog(run_id, config_digest)`：

| 方法 | 作用 |
| --- | --- |
| `begin_run/end_run` | 写入 `run_start/run_end`，`run_start` 携带配置摘要 |
| `append(t, kind, ids..., payload, cause)` | 追加记录，校验时间、因果、身份归属 |
| `tick(t)` | 返回该时刻按类别排序的记录 |
| `validate()` | 返回结构、时间、终止唯一性违规列表 |
| `outcomes()` | 已完成/取消/超时的互斥计数 |
| `to_jsonl/from_jsonl` | JSONL 往返，重放时校验 seq 连续与时间单调 |

日志只追加，不修改仿真状态，也不承担调度因果。

### 5.2 运行记录与用例对账

- `metrics.runinfo.build_meta`：运行 ID、阶段、目的、起止时间（Asia/Shanghai）、墙钟、工作目录、环境、命令及退出码、源码身份、输入哈希、随机种子。
- `metrics.source_manifest.build_source_manifest`：git HEAD、`git status --porcelain`（含未提交的 flowSim 接入改动）、子模块提交、自有源码/配置哈希、构建选项。
- `metrics.checklist.Checklist`：计划用例先落盘再执行；强制 `planned = executed + not_executed`、`executed = passed + failed + skipped`；未记录的计划项不会被算作跳过；声明 `expectation="error:CODE"` 的用例若观察到的诊断码不符会被降级为 `failed`。
- `metrics.summary.build_summary`：汇总对账、不变量、真实计数、仿真时间与墙钟、结论与限制；对账不一致时自动把 `passed` 降级。

`simulated_time_ns` 与 `wall_clock_s` 是独立字段；A 阶段没有运行时，仿真时间显式为 `null` 并附原因，不用 0 冒充。

## 6. 命令行

```bash
# 仅校验配置，不是仿真运行入口
PYTHONPATH=simulation/src python -m inference_sim.config check \
    simulation/configs/scenarios/stage-a-smoke.yaml --stage A \
    --snapshot /tmp/scenario_snapshot.json
```

成功输出 `ok: true` 与场景摘要、输入文档清单、默认值数量、规范摘要；失败输出逐条诊断并以退出码 2 结束。实际运行使用 `python -m inference_sim run`，参数见第 12 节。

## 7. 在线桥接（B 已实现）

实现位置：`simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/{api.h,api.cc}`，构建目标 `FlowSimBridge`（共享库 `libflowsim_bridge.so`）。Python 适配：`inference_sim/bridge/{engine.py,clock.py}`。

### 7.1 C ABI v1

| 函数 | 语义 |
| --- | --- |
| `fs_bridge_abi_version()` | 返回 `1`；适配器在导入时校验，不匹配即拒绝加载 |
| `fs_bridge_last_error()` | 线程本地最近失败消息；成功调用清空 |
| `fs_engine_create(config, cb, user, &engine)` | 建立唯一活动上下文；`1 <= npu_count <= device_count`；已有活动上下文时返回 `FS_ERR_STATE` |
| `fs_engine_add_link(spec)` | 有向链路，`bidirectional=1` 时同时添加反向；仅 start 前允许；Gbps→bytes/ns（`gbps/8`）、µs→ns（`×1000`） |
| `fs_engine_start()` | 构建 Topology 并 `FlowSim::Init`；每引擎一次 |
| `fs_engine_now_ns()` / `fs_engine_next_event_ns()` | 创建后即可读；队列为空时 `has_event=0`，时间为当前时钟 |
| `fs_engine_advance_to_ns(t)` | 处理所有 `time <= t` 的网络事件并把时钟置为 `t`；`t < now` 拒绝；同一时刻由完成回调产生的事件在该调用内处理 |
| `fs_flow_submit(spec)` | `flow_id` 非零且在同一引擎生命周期内全程唯一，完成后也不得复用；`bytes <= 2^53`；端点越界 `FS_ERR_ARGUMENT`，无路由 `FS_ERR_ROUTE`，重复 `FS_ERR_DUPLICATE_FLOW` |
| `fs_engine_stats_get(&stats)` | 提交/完成/字节/在途/回调/中止/失败提交/重复提交/当前时钟/推进次数 |
| `fs_engine_destroy(engine, &stats)` | 释放上下文；未完成流计为 `aborted`，`stats.outstanding = 0`；可传 `NULL` |

批量接口通过可选 ABI v1 符号提供。`fs_flow_submit_batch` 按数组顺序提交，首个错误发生时返回已受理前缀长度。前缀继续参与仿真，失败位置的流 ID 可以修正后重试。连续已受理 ID 使用闭区间记录，防重范围覆盖单个引擎的整个生命周期。

`fs_engine_advance_to_ns_batch` 返回按原生完成顺序排列的 `fs_flow_completion`（16 字节）、下一网络事件时刻和存在标志。完成记录由引擎持有，有效期到下一次批量推进或引擎销毁。发生推进错误时，已完成的前缀仍会返回。统一时钟在进入 Python 事件阶段前按序投递这些记录。适配器也可加载仅提供单流提交和回调的旧库。

状态码：`FS_OK, FS_ERR_ARGUMENT, FS_ERR_STATE, FS_ERR_ROUTE, FS_ERR_DUPLICATE_FLOW, FS_ERR_OVERFLOW, FS_ERR_NETWORK, FS_ERR_INTERNAL`。C++ 异常不会穿过 ABI：全部入口捕获后写回消息并返回状态码。Python 适配把非零状态转换为 `BridgeError`，其中含 `operation/code/message`。

结构体布局在 C++（`static_assert`）和 ctypes（导入时校验 `sizeof`）两侧同时固定：`fs_engine_config=12`、`fs_link_spec=32`、`fs_flow_spec=32`、`fs_engine_stats=88` 字节。

### 7.2 统一时钟语义

`UnifiedClock` 是唯一推进仿真时间的地方：

1. 每一步取 `min(下一个 Python 事件, 下一个网络事件)`；
2. 网络侧推进到该时刻，处理该时刻**全部**网络事件（完成、激活的定点）；
3. 每处理一个 Python 事件前重新检查同刻网络队列，先结算新产生的同刻网络事件，再按 `SETTLE → READY → DECIDE` 选取下一个 Python 事件，直到两侧均无同刻事件；
4. Python 队列为空不会结束仍有网络事件的运行；
5. 完成记录按原生顺序写入账本并投递 `FLOW_COMPLETE` 事件。完成通知只负责记录与入队；
6. Python 事件数按同一时刻持续累计，由 `TickGuard` 限制（默认 100000），不能通过反复调用 step 重置上限；超出报 `CONTRACT_CAUSAL_LOOP`。网络完成均投递成 Python 事件；原生激活事件不额外占用 Python 事件配额。

因此：同一时刻的网络完成先于 Python 到达/决策；Python 决策在 `t` 提交的流，其事件最早出现在 `t`（同刻）或更晚，不会回填到过去。推进轨迹（`StepRecord`）记录每次的 `time/source/clock_before/clock_after/python_events/completion_count`。


原生队列连续的同刻普通流激活可以一次登记并求解带宽。遇到即时完成事件时停止收集，已有完成定在该时刻或存在零纳秒舍入风险时逐条处理。每条流保留自己的身份、路径及完成事件。

Python 在构造 ctypes 参数前检查整数类型和范围（布尔值不作整数使用）：低层引擎时间为 `uint64`，统一时钟事件为非负 `int64`；流号为正 `uint64`，端点为 `uint32` 后再由原生层检查物理范围，tag 为有符号 `int32`，设备数量受原生 Topology 的正 `int32` 限制。不可通过整数截断改变输入。

### 7.3 支持范围与限制

- **单进程单活动上下文**：flowSim 的 `EventQueue/Topology/FlowSim` 是静态状态，第二个引擎被显式拒绝，销毁后才可重建。这不是多引擎隔离。
- **单线程**：ABI 无锁；调用方不得并发调用。
- flowSim 仍是流级 max-min 流体模型：没有包队列、PFC/DCQCN、重传；`bytes > 2^53` 因剩余量使用 double 而被拒绝。
- **同设备传输**（`src == dst`）在网络中没有代价，完成于提交时刻；本地 KV 拷贝开销必须由后续阶段另行建模。
- 零字节跨设备传输只消耗传播时延（`ceil(latency_us*1000)` ns）。
- 拓扑目前来自显式链路 API；配置文件到物理拓扑的映射属于 C 阶段，B 不实现。
- 不包含请求状态机、KV 对象、资源账本与调度；这些在 G/F/H/J 之前不存在。

## 8. 部署映射（C 已实现）

实现位置：`simulation/src/inference_sim/cluster/layout.py`，入口 `build_layout(bundle, version=1)`。

### 8.1 数据模型

| 类型 | 内容 |
| --- | --- |
| `RankBinding` | 实例、局部 rank、`(dp,pp,ep,tp)` 坐标、物理 GPU、节点、机架、内存域 id；`rank` 属性给出 `rank:<instance>/r<n>` |
| `MemoryDomain` | `mem:<gpu>`、GPU、节点、机架、容量字节、所属实例；容量只读 |
| `CommunicationDomain` | `id`、实例、种类（`world/tp/pp/ep/dp`）、成员 rank、GPU、节点、机架、`cross_node/cross_rack`、`reachable` 与不可达对 |
| `PathHop` | `link:<topology>:<src>-><dst>`、带宽 Gbps、时延 ns、bytes/ns |
| `TransferPath` | 源/目标 GPU、跳列表、总时延、瓶颈 bytes/ns、跨节点/跨机架标记 |
| `ClusterLayout` | 版本、场景、bundle 摘要、拓扑与链路索引、实例/rank/GPU 属主、域、内存域、KV 分片路径 |

`ClusterLayout` 是冻结 dataclass，所有映射以只读视图保存；`snapshot()` 每次生成新的 JSON 文档（含 `digest`），调用方修改返回文档不会影响布局。

### 8.2 Rank 与 GPU

局部 rank 以 `tp` 最快、依次 `ep`、`pp`、`dp` 编号：

```
local_rank = ((dp * PP + pp) * EP + ep) * TP + tp
```

第 n 个 rank 使用 `placement` 展平后的第 n 个 GPU。同一局部 rank 在不同实例中是不同的身份（`rank:p0/r0` 与 `rank:d0/r0`），物理归属由 `gpu_owner` 唯一确定。

### 8.3 通信域与可达性

- `world`：实例全部 rank，不要求全互通（含流水线阶段）。
- `tp`、`ep`：同一 `(dp,pp,ep)` / `(dp,pp,tp)` 下按维度展开，要求成员间**双向直连可达**（集合通信需要 all-to-all）。
- `pp`：同一 `(dp,ep,tp)` 的相邻阶段要求前向可达。
- `dp`：副本相互独立，不要求互通。

域 id 形如 `p0/tp/dp0-pp0-ep0`，与物理位置分开存储。不可达域在构建时直接失败（`CLUSTER_UNREACHABLE`），不会返回"部分可用"的布局。

### 8.4 KV 分片路径

对每个固定的 P/D 对：要求同模型、`tp` 相同、`num_kv_heads % tp == 0`，否则 `CLUSTER_KV_SHARDING`。分片 s 的源为 P 实例最后一个流水线阶段的第 s 个 TP rank，目标为 D 实例第一个阶段的第 s 个 TP rank；路径解析不到时 `CLUSTER_UNREACHABLE`。

### 8.5 校验与错误码

构建时校验：`world == tp*pp*ep*dp == len(gpus)`、`num_layers % pp == 0`、`num_kv_heads % tp == 0`、GPU 存在于所引用拓扑、GPU 独占（共享部署拒绝）、域可达、KV 分片兼容。诊断累积后一次抛出：

`CLUSTER_UNREACHABLE`、`CLUSTER_PARALLEL`、`CLUSTER_KV_SHARDING`、`CLUSTER_UNSUPPORTED_SHARING`、`CLUSTER_INVALID_REFERENCE`。

### 8.6 支持范围与限制

- 只解析**单跳有向链路**：flowSim 禁止穿过中间 NPU，当前拓扑 schema 也只能表达 GPU 端点；交换机/NIC 多跳拓扑需要扩展 schema，留待 H。
- `pp>1`、`ep>1` 可映射与校验，但**不能执行**；执行能力属于 D/E，C 不据此声称可运行。
- 容量只读；占用、预留、回滚属于 F。
- 只记录路径与逐链路属性，不计算传输时间；KV 字节量与就绪时刻属于 E/F。
- 不改变实例部署位置：构建只读场景，不回写。

## 9. 集合通信（D 已实现）

实现位置：`simulation/src/inference_sim/communication/{planner.py,collectives.py}`，原生规划库 `flowsim/bridge/plan.{h,cc}`（构建目标 `SimCCLPlan`，共享库 `libsimccl_plan.so`）。

### 9.1 规划库 ABI（SC v1）

| 函数 | 语义 |
| --- | --- |
| `sc_plan_abi_version()` | 返回 1；适配器导入时校验 |
| `sc_plan_create(config, &plan)` | 一个通信组的规划上下文；`ranks = nodes * gpus_per_node`、`tp * dp = ranks`，否则 `SC_ERR_ARGUMENT` |
| `sc_plan_collective(plan, op, bytes, &result)` | 返回去重后的流动列表、依赖边、算法/协议与组类型 |
| `sc_plan_result_free(&result)` | 释放本次结果 |
| `sc_plan_destroy(plan)` | 释放上下文 |

`op`：0 AllReduce、1 AllGather、2 ReduceScatter、3 AllToAll。状态码：`SC_OK / ARGUMENT / STATE / UNSUPPORTED / EMPTY / INTERNAL`。结构体布局在 C++（`static_assert`）与 ctypes（导入校验）两侧固定：`sc_plan_config=48`、`sc_flow=40`、`sc_edge=8`、`sc_plan_result=48`。

算法以 NCCL id 记录（1=Ring、6=PAT 等），由 SimCCL 选择；本层不重新实现算法选择。

### 9.2 通信组形状

`CommunicationManager` 从 C 阶段通信域推导规划形状：

- `ranks = 域成员数`；
- 按域成员所在节点统计 `gpus_per_node`，要求每个节点数量一致；
- 成员全在同一节点（或每节点多 GPU 且只有一节点）→ `group_type=TP`（节点内 ring）；
- 跨节点且每节点 1 GPU → `group_type=DP`（PAT 仅在此形状下由 SimCCL 自行选择）；
- **跨节点且每节点多于 1 GPU 直接拒绝**（SimCCL 的 TP 组是节点内组），报 `COMM_UNSUPPORTED_GROUP`。

域内局部 rank 按 C 阶段成员顺序映射到物理 GPU；局部 rank 从不作为全局身份。

### 9.3 流与依赖

SimCCL 输出按 `(channel, chunk)` 拆分的点对点流：每条流有 `flow_id/src/dst/bytes/channel_id/chunk_id/chunk_count`。依赖：

- `parent_flow_id`（分块顺序）导出为调度边，子流必须等父流完成才提交；
- `prev`（环形数据前驱）只作为信息记录，**不参与门控**：4 rank 环的 `prev` 关系成环，flowSim 又没有数据就绪模型，用它门控会死锁。

同一操作的去重规则：跨 rank 取并集、按 `flow_id` 去重；同一 id 若端点/字节/分块不一致即 `SC_ERR_INTERNAL`。

### 9.4 操作、流与 tag 的全局身份

- 操作 id：`<domain>#<序号>`，对应 `operation:<id>` 身份；事件日志用 `collective_submit/collective_complete`。
- 流号与原生 `tag` 来自同一全局计数器，保证跨实例唯一；`flow_start` 允许调用方让出区间（例如先提交 KV 流）。
- `tag` 必须落在 31 位内有符号整数范围；耗尽报 `COMM_TAG_EXHAUSTED`。
- 两个组可以拥有相同的 SimCCL 局部 flow id（都从 0 开始），但全局流号/tag 不重叠。

操作完成条件：该操作**全部**流完成，完成时刻取最后一条流的完成时刻；不等待全网排空。顺序依赖通过 `submit(..., deps=[op_id])` 表达，依赖未完成时操作保持 `waiting`。

### 9.5 支持范围与限制

- 支持 AllReduce / AllGather / ReduceScatter / AllToAll；Broadcast、NVLS/tree 选择未暴露。
- PAT 完全由 SimCCL 按其规则选择；本层不对 PAT 做额外承诺，仅记录算法 id。
- 集合通信不建模 NCCL 的协议开销与包级行为；flowSim 仍是流级 max-min 模型。
- 不包含请求、KV 对象与容量账本；这些属于 F/G。
- 证据：`simulation/tests/2026-11-17_20-25-44/`（18 个用例、83 条断言、独立复算 31 项）。

## 10. 逐层执行（E 已实现）

实现位置：`simulation/src/inference_sim/execution/{profile.py,graph.py,runner.py}`。

### 10.1 纯计算 profile

`LinearComputeProfile` 只回答"一个计算片段耗时多少"，且**不含任何通信分量**：

```
attention_ns = attention_base_ns + attention_per_token_ns * tokens
mlp_ns       = mlp_base_ns       + mlp_per_token_ns       * tokens
```

- 全部为整数纳秒；超出 `int64` 报 `EXEC_OVERFLOW`，不做浮点回退。
- `includes_communication` 恒为 `False`，不可配置：把网络时间折进 profile 会在 flowSim 上线后重复计时。文档加载时给出该字段为真即 `EXEC_INVALID_PROFILE`。
- `load_compute_profile(document)` 拒绝未知字段和缺失字段，便于把实测数据作为数据替换而不改代码。
- 模板 `simulation/profiles/compute/linear-synthetic.json` 明确标记 `synthetic`，不得用于硬件性能结论。

### 10.2 片段 DAG

`build_layer_plan(...)` 把一个批次在一个 stage 上展开为：

```
attention -> [AllReduce] -> mlp -> [AllReduce] -> 层终点
```

方括号表示仅当 `tp > 1`。层 `l` 的终点即该层的就绪点；层 `l+1` 依赖层 `l` 的终点。可选 stage 末尾 `p2p` 发送（流水线激活传输），字节数为 `hidden_size * tokens * dtype_bytes`。片段 id 形如 `<batch>/s<stage>/l<layer>/attention`，同一 stage 内唯一；重复批次 id 报 `EXEC_INVALID_BATCH`。

### 10.3 执行语义

`StageExecutor` 是唯一决定片段何时开始的模块：

- 片段只有在**全部声明依赖完成**后才能开始；
- 计算片段还需要该 stage 的计算资源，容量为 1（一个 stage 的 GPU 同时只跑一个计算）；
- 集合通信交给 D 阶段的 `CommunicationManager`，按自己的最后一条流完成，不做全局排空；
- 计算完成事件带 `batch` 身份，层就绪事件 `LAYER_READY` 带 `layer` 身份（`<instance>/s<stage>/l<layer>`）。

### 10.4 重叠策略

`overlap` 只有两个取值，决定**计算资源何时释放**，不改变批次内部的依赖：

| 取值 | 语义 | 结果 |
| --- | --- | --- |
| `none`（默认） | 计算结束后仍占住 GPU，直到本批次紧随的集合通信完成 | 两个批次严格串行 |
| `across_batches` | 计算一结束就释放 GPU，本批次仍等自己的通信，其他批次可以使用 GPU | 通信与另一批次的计算重叠 |

同一批次内部，后继永远等前驱完成，因此该策略不可能让本批次的数据提前可用。未知取值报 `EXEC_UNSUPPORTED_OVERLAP`。

### 10.5 层就绪

层就绪使用 `LAYER_READY` 事件（`layer` 身份 + `batch` 载荷），含义是"该层计算与其本地 KV 写入已完成"。**不**在 E 阶段生成 `LAYER_KV_READY`：那需要真实 KV 块身份，属于 F 阶段；凭空造一个块身份会伪造尚未存在的资源。

### 10.6 支持范围与限制

- 批次接受前核对实例配置与布局、模型身份、stage、层范围、TP 大小、通信组成员和实例/stage 归属；执行器、通信管理器与布局必须处于同一上下文。
- E 的层执行只支持 `ep=dp=1`；配置能力门控和执行器均拒绝 EP/DP 层执行。C 的 EP 映射与 D 的独立 AllToAll 规划仍保留，不据此声称具备 EP 层执行。
- 集合通信 payload 暂限制 `1..2^31-1 B`，因为上游 SimCCL 含有符号 int 分块分支；Python 和 C ABI 两侧均拒绝更大值。E 在接受批次时检查该范围，不等计算启动后才报错。此限制与 flowSim 单流 `<=2^53 B` 的能力不同。
- `StageExecutor.submit_vidur_batch(batch, batch_id_text=None, stage_send=None)` 接收原生 Vidur `Batch`/`Request`，保留原生批次/请求身份和逐请求 token 数，校验数量、重复身份、已完成请求、剩余 token 和混合 phase。不调用其预测器，不修改请求/token 生命周期；生命周期仍由 G 实现。
- 在线执行器通过反向依赖和就绪堆调度片段。就绪且资源可用时按提交顺序选取，等待资源的片段保留原提交顺序。原生 Vidur Batch 和 Request 仍按需导入并适配为执行器输入。

- 一个执行器驱动一个 stage；多 stage 流水线编排与请求调度属于 G。
- 计算资源按 FIFO 顺序选择就绪片段，不做抢占或多流优先级。
- 不建模包级协议；网络等待完全来自 flowSim。
- 合成 profile 只证明依赖与记录正确，不构成硬件性能结论。
- 证据：`simulation/tests/2026-11-17_20-23-31/`（18 个用例、82 条断言、独立复算 44 项）。

## 11. KV 目录与容量账本（F 已实现）

实现位置：`simulation/src/inference_sim/kv/{catalog.py,budget.py}`、`resources/ledger.py`。

### 11.1 分片几何

```
bytes_per_token_layer_shard = 2 * (kv_heads / shards) * head_dim * element_bytes
token_bytes                 = layers * shards * bytes_per_token_layer_shard
```

`KvGeometry.from_model(model, shards)` 从模型与 TP 分片推导；`kv_heads % shards != 0` 直接拒绝（`KV_INVALID_OBJECT`）。`token_bytes()` 与 A 阶段 `kv_bytes_per_token` 必须一致，F01 用例对二者做了交叉核对。

### 11.2 账本

`MemoryLedger` 是**唯一**写入占用和预留的模块，每个内存域满足 `occupied + reserved + new <= capacity`：

| 操作 | 语义 | 失败 |
| --- | --- | --- |
| `reserve(domain, bytes, owner)` | 原子预留，超出即拒绝且不改状态 | `RES_EXCEEDED` |
| `commit(id)` | `R -= b; O += b` | 非 reserved → `RES_INVALID_TRANSITION` |
| `rollback(id)` | `R -= b`，O 不变 | 非 reserved → `RES_INVALID_TRANSITION` |
| `release(id)` | `O -= b`，要求已提交且不欠账 | 未提交 → `RES_INVALID_TRANSITION`；欠账 → `RES_UNDERFLOW` |

每次转换写入审计日志；`check_invariant()` 校验非负与容量上界。

### 11.3 KV 对象

`KvCatalog.open(...)` 生成对象（身份 `kv:<instance>/l<layer>/s<shard>/<tag>`），同时向账本预留；状态 `reserved → ready`（`mark_ready`）或 `reserved → aborted`（`abort`），最终 `ready → released`。

- 共享前缀：`kind="prefix"` 的对象可有多个持有者，物理上仍是一份分配，账本只计一次；私有对象拒绝共享。
- 在途读：`begin_read/end_read` 计数；`reads > 0` 时释放报 `KV_READ_BUSY`，即使源端 prefill 已完成。
- 释放要求无持有者且无读，否则 `KV_INVALID_STATE`；重复提交/释放同样被拒。
- `KvTransaction` 是原子组：任一 `open` 失败会回滚已打开的条目；`commit_layer(layer)` 只转换该层，供逐层写就绪使用（G 使用）。

### 11.4 P/D 预算

`plan_prefill` 预留增量 KV 与缓冲；`plan_decode` 预留缺失输入 KV（`missing_layers` 可指定已到达层）、`max_output_tokens-1` 增长与缓冲。缓冲是账本条目，不是 KV 对象。

### 11.5 边界

- 不做前缀匹配、不做 KV 重分片、不做跨实例去重。
- 账本在内存中，无持久化或恢复。
- 容量来自 C 阶段的内存域；账本不改变布局。
- 证据：`simulation/tests/2026-11-17_20-24-28/`（18 用例、95 断言、独立复算 41 项）。

## 12. 请求闭环（G 已实现）

实现位置：`simulation/src/inference_sim/requests/{state.py,pipeline.py}`、`__main__.py`。

### 12.1 状态机

```
arrived → pending_binding → prefill_running → handoff_wait → decode_ready → decoding → finished
                              ↘（仅需首 token）finished
任意非终态 → cancelled / timed_out
```

非法边报 `REQ_INVALID_TRANSITION`。`RequestRecord` 记录到达、首 token、每 token 时刻、prefill/decode 起点与历史。

### 12.2 时间线

1. 到达即固定绑定（`binding_commit`）；
2. P 侧按层执行，每层完成时提交该层 KV 的 p2p 传输（`kv_transfer_start/complete`，携带 KV 块身份）；
3. P 最后一层完成 → 产生首 token（`token_emit`，`source=prefill`）；
4. D 侧在**P 完成、全部必需 KV 到达、交接信息、D 资源已转换**四条同时满足后进入 `decode_ready` 并开始解码，每步一个 token；
5. token 数达到 `max_output_tokens` → `request_finish`，释放两侧 KV。

单个 token 的请求不建立 decode 预留，也不产生任何传输。

### 12.3 入口

```
python -m inference_sim run --scenario <path> --run-dir <dir> --build-dir <dir> \
    [--stage G|H] [--profile <json>] [--request-timeout-ns <n>] \
    [--gate-window-ns <n>] [--gate-safety-milli <n>] \
    [--gate-reserve-milli <n>] [--gate-concurrency <n>]
```

输出 `config_snapshot.json`、`requests.json`、`tokens.jsonl`、`results/event_log.jsonl`、`run_summary.json`。退出码：0 全部完成；2 有请求未达终态；3 内部违规；4 有取消/超时。

### 12.4 边界

- 单一固定 P/D 对、`pp=1`；窗口式绑定属 K。
- 解码每步一个 token，无跨请求连续批处理。
- 取消仅在 prefill 开始前支持；超时后已完成层保留、未写入的预留被回滚。
- 证据：`simulation/tests/2026-11-17_20-21-42/`（18 用例、87 断言、独立复算 47 项）；H 改动后复验 `simulation/tests/2026-11-17_22-17-58-330144944/`（47/47）。

## 13. 网络观测与 FIFO 启动门控（H，已实现并验收）

### 13.1 原生只读观测

`flowsim/bridge/api.h` 在 ABI v1 上新增 64 字节 `fs_link_observation` 与 `fs_engine_observe_link(fs_engine*, int32_t src, int32_t dst, fs_link_observation* out)`。该入口是纯读：不推进时钟、不结算完成、不重算速率、不排程事件。字段与单位为：

| 字段 | 单位 / 含义 |
| --- | --- |
| `bandwidth_milli_bytes_per_ns` | 链路带宽，milli-byte/ns（450 Gbps → 56250） |
| `share_milli_bytes_per_ns` | 当前已授予活跃分块的速率之和，milli-byte/ns |
| `in_flight_bytes` | 活跃剩余字节 + 已提交未激活字节，整字节 |
| `pending_bytes` / `pending_flows` | 已提交但仍在链路时延中的字节/流数 |
| `active_flows` | 活跃流与 pending 流之和 |
| `latency_ns` | 链路单向时延，整纳秒 |

Python 适配器校验结构体尺寸并用 `FlowEngine.observe_link()` / `observe_links_batch()` / `observe_kv_links_batch()` 读取链路状态；`NetworkObserver` 负责 GPU 身份到设备号映射，提供 `observe()`、`observe_batch()`、`observe_kv_batch()`、`path()`、`port()`、`snapshot()`。`PathStat.bottleneck` 取剩余速率最小的有向 hop。Stage M 在 GPU、NIC 与交换机组成的路径上核算多跳竞争。

### 13.2 预算与门控

`GatePolicy(window_ns, safety_margin_milli, collective_reserve_milli, max_concurrent_flows)` 把速率、在途字节与并发分开核算：

```text
usable_milli = free_milli * (1000 - safety - reserve) // 1000
usable_bytes = usable_milli * window_ns // 1000
available    = max(0, usable_bytes - max(observed_in_flight, granted))
```

`KvStartGate` 只决定 `KvBlock` 是否可以从 pending 进入 active；`set_start_handler()` 安装真正提交 flowSim 流的回调，完成调用 `complete()`，取消/超时调用 `cancel()`。`GateDecision` 记录时间、瓶颈、额度前后值、并发、请求字节、许可与原因。FIFO 严格按顺序处理：队首不满足预算或并发时停止本轮，不允许后来的块越过。集合通信保护只是软启动余量，flowSim 仍执行 max-min 公平共享，不宣称硬带宽保留或原生优先级。


`inference_sim run` 默认读取场景声明的 `stage`。显式 `--stage` 须与场景一致。Stage M 的时钟步上限默认为 100,000,000，其他阶段默认为 1,000,000，均可用 `--max-clock-steps` 覆盖。Stage M 的 `--build-dir` 需要提供支持批量提交和批量完成的 flowSim 构建。

Stage M 常规运行默认输出请求、token、账本峰值和聚合网络指标，并聚合 KV 门控与排序记录（不写 `ledger_audit.json` 与逐块 `gate.blocks` 明细）。`--full-telemetry` 输出逐事件、逐流与完整账本审计明细，`--detailed-kv-telemetry` 可单独开启逐次 KV 判定、排序与逐块状态。`--summary-only` 与 `--compact-kv-telemetry` 也可显式选择紧凑输出。`--predict` 使用完整事件输出。

SLO 门控在同刻且原生网络版本相同时复用链路预算，KV 放行后失效对应路径的缓存。在聚合模式下，等待队列和排序输入同样保持一致时，跳过上次未放行任何块的检查。`skipped_unchanged_polls` 记录跳过次数，`decision_counts` 统计实际执行的逐块判定。显式明细模式记录每次检查。

配置能力表新增阶段 `H`：固定绑定下允许 `ready` 与 `fifo` KV gate，`slo` gate 仍属 J。证据：`simulation/tests/2026-11-17_22-07-22/`（18 用例、96 断言、独立复算 96 项）。

## 14. 预测与运行时策略

固定绑定预测通过 `prediction/` 在隔离的影子仿真中重放请求。在线 SLO 门控从等待块和当前链路预算计算交接余量。窗口绑定从在线观测建立增量资源投影。覆盖范围和复验记录见 [阶段验收记录](acceptance_log.md)。

预测（I）必须使用只读快照或隔离模型，不得推进、重置真实引擎，也不得读取决策时尚未发生的到达、输出长度或完成时刻。A 阶段的所有契约都是后续模块的输入；改变语义必须先更新本文并重新验证受影响用例。

## K 窗口联合绑定接口

K 阶段以可达 P/D 实例对为候选，M 阶段以可达 Attention rank 对为候选。窗口开始时读取队列、链路和容量状态，接纳候选后立即更新投影。窗口结束时在统一时钟和账本中提交整组预留。候选和已承诺请求使用已知输出预算，分别记录请求到达、绑定和派发时刻。相同派发组在同一 P 实例上的完整相同提示可共用不可变 KV 对象，D 保留每请求独立预留。

正式入口使用 python -m inference_sim run --stage K --scenario configs/scenarios/stage-k-smoke.yaml --run-dir "$RUN" --build-dir "$RUN/build/flowsim"。使用现有测试构建时，build-dir 可指向已登记的原生库目录。

| 字段或参数 | 用途 |
| --- | --- |
| binding.mode=window | 启用联合绑定，场景 bindings 为空 |
| binding.window_ms / binding.max_wait_ms | 相邻窗口及单请求等待上限 |
| --binding-early-ns | TTFT 截止前提前触发的时间 |
| --binding-dispatch-ns | 决策提交后、计算派发前注入的模拟耗时 |
| --binding-budget | 每条请求优先详细评估的候选数 |
| --binding-prefixes | 请求 ID 到完全相同提示标识的 JSON 映射 |
| --binding-no-protection | 关闭已有承诺保护，用于对照 |
| binding_decisions.json | 记录方案、版本、选择、时间、预测与决策结果 |
