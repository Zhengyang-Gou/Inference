# 架构与模块职责

当前入口 `python -m inference_sim run` 支持固定、轮询、最少负载和窗口联合 P/D 绑定。请求经过 P 侧组批、逐层计算与 EP 通信、KV 写入和传输，再进入 D 侧组批。调度目标与约束见本地 `Inference/design/01-proposal/joint_scheduling_explanation.md`。

## 四层模块划分

### 1. 基础设施与网络桥接层

| 模块 | 主要职责 |
| --- | --- |
| `bridge/` | flowSim 和 ns-3 的 C ABI v1 在线接口（`engine.py`、`ns3_engine.py`）、统一纳秒时钟（`clock.py`）与链路带宽仲裁配置（`bandwidth.py`） |
| `cluster/` | 场景部署、实例/GPU/NIC/交换机拓扑、路由表与共享资源快照 |

### 2. 模型执行与资源层

| 模块 | 主要职责 |
| --- | --- |
| `execution/` | 纯计算 profile（Qwen3 场景默认使用 H800 PCIe BF16 实测 profile）、逐层依赖图与执行器 |
| `communication/` | 多实例通信组、TP 集合通信与 EP `dispatch`/`combine` 交换 |
| `kv/` | KV 目录、写入范围与分块传输 |
| `resources/` | 内存域占用、预留、原子提交、回滚与释放账本 |

### 3. 请求运行时与调度预测层

| 模块 | 主要职责 |
| --- | --- |
| `requests/` | 实例运行时（`runtime.py`）、P/D 各自组批（`batching.py`）、请求生命周期与交接（`pipeline.py`、`state.py`） |
| `network/` | 只读链路观测（`observer.py`） |
| `scheduling/` | `macro_binder.py` 负责 P/D 绑定与准入，`micro_kv.py` 负责 EDF / P-FFLS，`predictor.py` 提供在线计算与交接预测，`state.py` 维护调度视图，`pipeline.py` 接入请求事件 |
| `prediction/` | `--predict` 的独立影子仿真和 ns-3 回放，用于固定或轮询基线的 TTFT、交接间隔和后续 ITL 对照 |

### 4. 入口与观测层

| 模块 | 主要职责 |
| --- | --- |
| `__main__.py`、`config.py`、`contracts.py` | CLI 入口、场景配置校验、事件契约、单位换算与对象身份定义 |
| `metrics/` | 事件日志、MoE 流量与链路利用率统计（`moe_traffic.py`）、请求/Token/预测误差产物写出（`run_artifacts.py`）与源码清单 |

## 核心交互不变量

每个物理内存域的容量账本由 `resources/` 统一维护；`cluster/` 提供拓扑快照，`kv/` 提供对象与依赖事实。

网络传输由 flowSim 引擎结合 `bridge/bandwidth.py` 计算真实带宽共享，支持三种仲裁模式：`per_flow`（按流平分）、`class_fair`（Stage M 默认，单次 EP 操作与每条有向 KV 连接按 `ep_weight : kv_weight` 竞争）与 `ep_priority`（EP 抢占余量分给 KV），并支持可选的 `kv_queue_delay_ns` 启动排队延迟代理。`network/` 只读观测链路 active/pending 状态。ns-3 后端使用包级 RDMA、ECMP、PG 仲裁和可配置的 DCQCN / PFC。默认在每层 KV 写入后提交传输，启用 EDF 或 P-FFLS 时先交给微观调度器。`--kv-after-prefill` 可在 `ready` 模式下将整份 KV 安排在 Prefill 完成后传输。通信等待由完成事件反馈，纯计算耗时由计算 profile 负责，二者不重复计费。

在线仿真与预测的影子仿真均通过 `requests.runtime` 构造执行器和 KV 目录，共用相同的模型、计算 profile 与 P/D 队列规则，各自维护时钟、通信管理器和容量账本。`__main__.py` 组装上述四层模块，运行结果与遥测记录由 `metrics/run_artifacts.py` 与 `metrics/moe_traffic.py` 统一写出。

仓库包含 64 GPU 的固定与轮询场景，也有覆盖 6P2D（EP8 Prefill、EP16 Decode）的调度回归。两者使用 `profiles/compute/qwen3-235b-h800-bf16.json`。部署与时序见 [64 GPU 部署](topology_64gpu.md)，调度接入见 [回归入口](../../tests/README.md)。
