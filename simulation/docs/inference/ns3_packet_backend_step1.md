# 包级网络仿真（ns-3）解耦接入开发文档 —— Step 1：C++ 在线桥接库 (`libns3_bridge.so`)

> 本文记录接入时期的设计。当前支持的构建目标与命令见[构建指南](../CN/getting_started/installation.md)。

## 0. 文档定位与多步开发总览

本设计旨在现有 `Inference/simulation` 框架基础上，基于仓库内已有的 `ns-3-alibabacloud` 引入**包级 RDMA 网络仿真后端**（原生支持 **ECMP 五元组多路径哈希、交换机 MMU Buffer 排队、8 级硬件优先级队列 Priority Group / DSCP、PFC 反压与 ECN/DCQCN 拥塞控制**），并做到**与现有流级后端（`flowSim`）100% 解耦**，同时最大化复用现有的 Python 推理运行时、计算 Profile、SimCCL 集合通信规划和统一时钟。

整体开发拆分为 4 个独立步骤，**本文档仅授权并详细定义 Step 1 的开发与验收**：

| 步骤 | 范围 | 状态 |
| :--- | :--- | :--- |
| **Step 1（当前步骤）** | **C++ 包级在线桥接动态库 (`libns3_bridge.so`)、独立构建脚本 (`build_ns3_bridge.sh`) 及 ctypes 基础机制验收（单流、双流竞争、Leaf–Spine ECMP、Priority Group 优先级队列）** | **待执行（本文档）** |
| Step 2（后续） | Python 侧 `Ns3PacketEngine` (`src/inference_sim/bridge/ns3_engine.py`) 与 `--network-backend {flowsim,ns3}` CLI 切换，跑通 64 GPU Qwen3 Stage M 端到端推理 | 待后续展开 |
| Step 3（后续） | 包级原生 KV SLO 调度器（基于端点门控 + RMLQ Defer-and-Promote + RDMA Priority Group 硬件队列） | 待后续展开 |
| Step 4（后续） | 面向 ECMP 与端点队列观测的轻量正交降维 P/D 联合绑定器 | 待后续展开 |

---

## 1. 执行环境与零耦合红线（Agent 必读）

### 1.1 执行位置与环境
- 所有开发、编译、测试均通过 `ssh s223` 在远端服务器 `/home/s223/m0nesy/Inference/simulation` 下完成。
- 编译与运行统一使用 `/home/s223/miniconda3/bin/conda run -n simai --no-capture-output <命令>`。
- 严格遵守仓库 `/home/s223/m0nesy/Inference/AGENTS.md` 中的测试目录规范：每次构建与测试必须在 `simulation/tests/YYYY-MM-DD_HH-mm-ss/`（使用 `Asia/Shanghai` 真实启动时间）下进行，所有 `.so` 构建产物、日志、测试脚本和 `summary.json` 均放入该时间目录，**严禁在源码树内遗留编译产物或新建 `bin/` 软链接**。

### 1.2 零耦合红线（严禁修改的文件）
为确保流级仿真（`flowSim`）随时可独立运行回归，**Step 1 严禁修改以下任何现有文件**：
1. `simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/**`（含 `flowsim/bridge/*`）
2. `simulation/astra-sim-alibabacloud/build/simai_flowsim/**`
3. `simulation/scripts/build_flowsim.sh`
4. `simulation/src/inference_sim/**` 下的任何现有 Python 源码（Step 2 才会新增 `bridge/ns3_engine.py`）

---

## 2. Step 1 交付物与目录位置

在远端 `/home/s223/m0nesy/Inference/simulation/` 下新增以下文件：

```text
simulation/
├── scripts/
│   └── build_ns3_bridge.sh                                      # [新增] 独立构建脚本，输出 libns3_bridge.so 到指定测试目录
├── astra-sim-alibabacloud/
│   ├── astra-sim/network_frontend/ns3/
│   │   └── bridge/                                              # [新增] 与 flowsim/bridge 并列的包级 C ABI 桥接目录
│   │       ├── README.md                                        # [新增] 接口说明与包级机制映射约定
│   │       ├── api.h                                            # [新增] C ABI v1 头文件（兼容 flowsim C ABI + 包级扩展）
│   │       └── api.cc                                           # [新增] 基于 ns-3-alibabacloud 的在线步进引擎实现
│   └── build/simai_ns3_bridge/                                  # [新增] 独立 CMake 构建工程配置
│       └── CMakeLists.txt
└── docs/inference/
    └── ns3_packet_backend_step1.md                              # [本文档] 远端开发规范同步副本
```

---

## 3. C ABI 接口规范 (`network_frontend/ns3/bridge/api.h`)

为保证 Step 2 中 Python 侧 `UnifiedClock` (`src/inference_sim/bridge/clock.py`) 和 `NetworkFabric` (`src/inference_sim/cluster/fabric.py`) 能无缝复用，**`libns3_bridge.so` 必须导出与 `flowsim/bridge/api.h` 二进制兼容的全部核心 C ABI v1 符号**，并额外提供 1 个可选的包级参数配置入口 `fs_engine_set_ns3_config`。

### 3.1 必须 100% 保持签名与结构体布局一致的 ABI v1 符号
直接对齐 `astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/bridge/api.h` 中的结构体（`fs_engine_config`, `fs_link_spec`, `fs_flow_spec`, `fs_bandwidth_policy`, `fs_flow_completion`, `fs_link_observation`, `fs_kv_link_observation`, `fs_engine_stats`）与状态码（`FS_OK = 0` 至 `FS_ERR_INTERNAL = 7`），导出：

```c
FS_API uint32_t fs_bridge_abi_version(void); // 返回 1
FS_API const char* fs_bridge_last_error(void);

FS_API fs_status fs_engine_create(const fs_engine_config* config,
                                  fs_completion_fn on_complete,
                                  void* user,
                                  fs_engine** out);

FS_API fs_status fs_engine_add_link(fs_engine* engine, const fs_link_spec* link);

// 兼容入口：在包级后端中，可将 mode == FS_BW_EP_PRIORITY 映射为严格优先级队列区分
FS_API fs_status fs_engine_set_bandwidth_policy(fs_engine* engine, const fs_bandwidth_policy* policy);

FS_API fs_status fs_engine_start(fs_engine* engine);
FS_API fs_status fs_engine_now_ns(fs_engine* engine, uint64_t* out);
FS_API fs_status fs_engine_next_event_ns(fs_engine* engine, uint64_t* out, uint8_t* has_event);

FS_API fs_status fs_engine_advance_to_ns(fs_engine* engine, uint64_t time_ns);
FS_API fs_status fs_engine_advance_to_ns_batch(
    fs_engine* engine, uint64_t time_ns, const fs_flow_completion** completions,
    size_t* completed, uint64_t* next_event_ns, uint8_t* has_next_event);

FS_API fs_status fs_flow_submit(fs_engine* engine, const fs_flow_spec* flow);
FS_API fs_status fs_kv_flow_submit(fs_engine* engine, const fs_flow_spec* flow);
FS_API fs_status fs_flow_submit_batch(fs_engine* engine, const fs_flow_spec* flows,
                                      size_t count, uint8_t kv, size_t* accepted);
FS_API fs_status fs_flow_submit_classified_batch(fs_engine* engine, const fs_flow_spec* flows,
                                                 size_t count, uint32_t traffic_class,
                                                 uint64_t operation_id, size_t* accepted);

FS_API fs_status fs_engine_observe_link(fs_engine* engine, int32_t src, int32_t dst,
                                        fs_link_observation* out);
FS_API fs_status fs_engine_observe_kv_link(fs_engine* engine, int32_t src, int32_t dst,
                                           fs_kv_link_observation* out);
FS_API fs_status fs_engine_observe_links_batch(fs_engine* engine, const int32_t* pairs,
                                               size_t count, fs_link_observation* out);
FS_API fs_status fs_engine_observe_kv_links_batch(fs_engine* engine, const int32_t* pairs,
                                                  size_t count, fs_kv_link_observation* out);

FS_API fs_status fs_engine_stats_get(fs_engine* engine, fs_engine_stats* out);
FS_API fs_status fs_engine_destroy(fs_engine* engine, fs_engine_stats* out);
```

### 3.2 新增包级专属可选配置入口
在 `ns3/bridge/api.h` 末尾新增以下可选配置结构体与函数（仅在 `fs_engine_start` 前调用有效；若不调用则使用默认值）：

```c
typedef struct fs_ns3_config {
  uint32_t cc_mode;              // 拥塞控制模式：1=DCQCN(默认), 3=HPCC, 7=TIMELY, 8=DCTCP, 0=无CC
  uint32_t enable_pfc;           // 1=开启 PFC 无损反压(默认 1), 0=关闭
  uint32_t enable_ecn;           // 1=开启交换机 ECN 标记(默认 1), 0=关闭
  uint32_t packet_payload_bytes; // MTU payload 字节数，默认 1000（可选 4096）
  uint32_t switch_buffer_mib;    // 交换机共享 MMU Buffer 大小（MiB），默认 32
  uint32_t ecmp_seed;            // SwitchNode ECMP 哈希种子，默认 0x13572468
  uint32_t ep_priority_group;    // EP 集合通信流映射的 RDMA Priority Group (1..7)，默认 1（高优）
  uint32_t kv_priority_group;    // 默认 KV 传输流映射的 RDMA Priority Group (1..7)，默认 3（普通）
  uint32_t kv_low_priority_group;// 宽松/退避 KV 流映射的 RDMA Priority Group (1..7)，默认 4（低优）
  uint32_t reserved;
} fs_ns3_config;

FS_API fs_status fs_engine_set_ns3_config(fs_engine* engine, const fs_ns3_config* config);
```

---

## 4. C++ 核心实现细则与避坑指南 (`network_frontend/ns3/bridge/api.cc`)

在封装 `ns-3-alibabacloud` 时，必须严格按以下 5 项设计实现，避免踩入 `ns-3` 原生事件循环与拓扑安装陷阱：

### 4.1 陷阱 1：自定义 `SteppingSimulatorImpl` 实现精确的 `next_event_ns` 与 `advance_to_ns_batch`
- **为什么不能用 `Simulator::Stop(NanoSeconds(delay))`？**
  在 `ns-3` 默认的 `DefaultSimulatorImpl` 中，`Simulator::Stop(delay)` 本质是向事件队列插入一个时间戳为 $t$ 的停止事件，并分配当时的递增 `m_uid`。如果在执行时刻 $t$ 的某个网络事件过程中，内部新派生了一个同刻（delay=0，时间戳仍为 $t$）的子事件，该子事件的 `m_uid` 会**大于** `Stop` 事件的 `m_uid`，导致 `Simulator::Run()` 在处理完 `Stop` 事件后提前退出，漏掉同刻后生成的事件！此外，标准 `ns3::Simulator` 不暴露 `PeekNext()` 接口。
- **标准解法**：
  在 `api.cc` 内部定义一个继承自 `ns3::SimulatorImpl` 的 `SteppingSimulatorImpl`（参考 `ns-3-alibabacloud/simulation/src/core/model/default-simulator-impl.cc`，约 120 行代码），在 `fs_engine_create` 时通过 `ns3::Simulator::SetImplementation(CreateObject<SteppingSimulatorImpl>())` 注入：
  1. **时间分辨率**：`ns-3-alibabacloud` 默认分辨率即 `Time::NS`（`1 TimeStep == 1 ns`）。
  2. **`PeekNextNs(uint64_t* out_ns, bool* has_event)`**：
     先调用 `ProcessEventsWithContext()`，再循环清理堆顶已取消的事件：
     ```cpp
     while (!m_events->IsEmpty() && m_events->PeekNext().impl->IsCancelled()) {
       Scheduler::Event removed = m_events->RemoveNext();
       removed.impl->Unref();
       m_unscheduledEvents--;
     }
     ```
     若 `m_events->IsEmpty()` 则 `*has_event = false`；否则 `*has_event = true, *out_ns = m_events->PeekNext().key.m_ts`。
  3. **`AdvanceToNs(uint64_t target_ns)`**：
     要求 `target_ns >= m_currentTs`（否则返回 `FS_ERR_ARGUMENT`）。
     ```cpp
     ProcessEventsWithContext();
     while (!m_events->IsEmpty() && !m_stop) {
       Scheduler::Event next = m_events->PeekNext();
       if (next.impl->IsCancelled()) {
         Scheduler::Event removed = m_events->RemoveNext();
         removed.impl->Unref();
         m_unscheduledEvents--;
         continue;
       }
       if (next.key.m_ts > target_ns) {
         break;
       }
       ProcessOneEvent(); // 执行该事件（含其在 target_ns 同刻新插入的任何零延迟事件）
     }
     m_currentTs = target_ns; // 将引擎时钟精确推进至 target_ns
     ```

### 4.2 陷阱 2：将 Python 传入的成对有向链路聚合为 `ns-3` 双向 `QbbChannel`
- **背景**：Python 的 `NetworkFabric.start(engine)` 会把拓扑中的每条物理连接拆成两条有向边，分别调用 `fs_engine_add_link(u, v, bw, lat, bidirectional=0)` 和 `fs_engine_add_link(v, u, bw, lat, bidirectional=0)`。
- **陷阱**：`ns-3` 的 `QbbHelper::Install(snode, dnode)` **一次调用就会在 `snode` 和 `dnode` 上各安装一个 `QbbNetDevice` 并连接一条双向 `QbbChannel`**。如果对 `(u, v)` 和 `(v, u)` 各调一次 `qbb.Install`，会在同一对节点间创建两条平行的物理线缆！
- **标准解法**：
  1. `fs_engine_add_link` 只校验参数并将有向边 `(src, dst) -> (bw_gbps, lat_ns)` 存入 `pending_directed_links_` 表（重复添加同一有向边 `(src, dst)` 返回 `FS_ERR_ARGUMENT`）。
  2. 在 `fs_engine_start` 中，按无向边键 `pair_key = {min(u, v), max(u, v)}` 遍历：
     - 若 `bidirectional == 1`，或 `(u, v)` 与 `(v, u)` 均存在于 `pending_directed_links_`，只调用 **一次** `NetDeviceContainer d = qbb.Install(n.Get(u), n.Get(v))`。
     - 若只有单向 `(u, v)` 存在，同样调用 `qbb.Install(n.Get(u), n.Get(v))`，但在路由表构建 (`CalculateRoutes`) 时只允许 `u -> v` 方向入表。

### 4.3 陷阱 3：节点角色映射、ECMP 多路径路由与交换机 MMU 配置
参考 `astra-sim-alibabacloud/astra-sim/network_frontend/ns3/common.h` 的 `SetupNetwork()`，但**全部在内存中通过 API 构建，不读写临时拓扑文件或磁盘日志**：
1. **节点创建**：
   - `0 <= id < config.npu_count`：创建普通端点主机 `CreateObject<Node>()`（`GetNodeType() == 0`），分配 IPv4 地址 `node_id_to_ip(id)`（即 `11.0.(id>>8).(id&0xff)`）。
   - `config.npu_count <= id < config.device_count`：创建交换机 `CreateObject<SwitchNode>()`（`GetNodeType() == 1`），设置 `EcnEnabled = (ns3_cfg.enable_ecn != 0)`，并调用 `sw->SetEcmpSeed(ns3_cfg.ecmp_seed + id)`。
   - **重要说明**：在 Stage M 64-GPU 拓扑中，服务器 NIC（如 `p0/nic0`）、Leaf 交换机（`leaf0..3`）和 Spine 交换机（`spine0..3`）的设备 ID 均 `>= npu_count`，全部作为 `SwitchNode` 建模。这样 `GPU -> NIC -> Leaf -> Spine` 的多跳转发、多 NIC 分流以及 Leaf 到 4 台 Spine 的 **ECMP 等价多路径哈希** 全部由 `SwitchNode` 统一自动完成！
2. **ECN 水位、MMU Headroom 与 Buffer 配置**：
   - 为任意链路速率 `rate_bps` 动态计算 ECN 阈值（避免 `common.h` 中硬编码 `rate2kmin` 查表失败触发 `NS_ASSERT`）：
     - 基准按 `100 Gbps -> kmin=400 KB, kmax=1600 KB`，对于任意速率 `rate_bps`，按比例缩放：
       `kmin_kb = max(100u, uint32_t(400ULL * rate_bps / 100000000000ULL))`
       `kmax_kb = max(400u, uint32_t(1600ULL * rate_bps / 100000000000ULL))`
       `pmax = 0.2`
   - 遍历每个 `SwitchNode` 的每个端口调用 `sw->m_mmu->ConfigEcn(port, kmin_kb, kmax_kb, pmax)`、`ConfigHdrm(port, headroom)`，并调用 `ConfigNPort(sw->GetNDevices() - 1)` 和 `ConfigBufferSize(ns3_cfg.switch_buffer_mib * 1024 * 1024)`。
3. **BFS 等价最短路与 ECMP 转发表构建 (`CalculateRoutes` & `SetRoutingEntries`)**：
   - 对每个目的 GPU 节点 `dst` (`0 <= dst < npu_count`) 做反向 BFS：
     - **注意**：仅允许 `SwitchNode`（`id >= npu_count`）作为中间转发跳，其他 GPU 端点（`id < npu_count`）不得作为中间跳。
     - 当某节点 `u` 到 `dst` 通过邻居 `v` 的跳数 `dist[v] + 1 == dist[u]` 时，将**所有**满足最短跳数的邻居 `v` 加入 `nextHop[u][dst]`（例えば Leaf 交换机到跨机架目的 GPU 会有 4 台 Spine 同时进入 `nextHop`）。
   - 为 `SwitchNode` 调用 `sw->AddTableEntry(dstAddr, interface)`，为源 GPU 节点的 `RdmaHw` 调用 `rdma->AddTableEntry(dstAddr, interface, false)`。
   - 计算全局 `pairRtt[src][dst]` 与 `pairBdp[src][dst]`，供 RDMA QP 窗口设置使用。

### 4.4 陷阱 4：RDMA QP 提交、源端口递增驱动 ECMP、Priority Group 与完成回调
1. **RDMA 协议栈初始化**：
   - 在每个 GPU 端点 (`0 <= i < npu_count`) 上创建 `RdmaHw` 和 `RdmaDriver`，不打开 `fct.txt` / `pfc.txt` 磁盘文件（避免磁盘 I/O 拖慢仿真）。
   - 绑定 `RdmaDriver` 的 `QpComplete` Trace 回调到引擎成员函数 `OnQpComplete(Ptr<RdmaQueuePair> qp)`。
   - 将 `RdmaEgressQueue::ack_q_idx` 设为 `0`（最高优先级队列专用于 ACK/NACK/CNP）。
2. **流提交与 Priority Group (`pg`) 映射**：
   - 当调用 `fs_flow_submit` / `fs_kv_flow_submit` / `fs_flow_submit_batch` / `fs_flow_submit_classified_batch` 时：
     - 校验 `flow_id != 0` 且未重复提交、`0 <= src, dst < npu_count`、`0 < bytes <= (1ULL << 53)`。
     - **同设备短路 (`src == dst`)**：与 `flowSim` 保持一致，不创建 `ns-3` QP，直接安排一个当前时刻 `delay = 0` 的完成事件，在下次 `advance_to_ns` 时触发完成回调。
     - **Priority Group (`pg`) 选择**：
       - `traffic_class == 1`（EP 集合通信）：使用 `ns3_cfg.ep_priority_group`（默认 `pg = 1`，高优先级硬件队列）；
       - `traffic_class == 2`（KV 传输）或 `fs_kv_flow_submit`：使用 `ns3_cfg.kv_priority_group`（默认 `pg = 3`）；
       - `traffic_class >= 10`（为后续 Step 3 的 RMLQ 多级队列预留）：若 `traffic_class` 在 `[10, 17]` 之间，直接映射为 `pg = traffic_class - 10`（夹紧到 `1..7`）；
       - 其他普通流（`traffic_class == 0`）：使用 `pg = 3`。
     - **源端口分配（驱动 ECMP 哈希）**：
       维护每对 `(src, dst)` 的递增计数器 `uint16_t sport = 10000 + (port_counter_[src][dst]++ % 50000);`，目的端口 `dport = 100`。若同一 `(src, dst, sport, dport)` 仍在途，继续递增 `sport` 直至找到空闲四元组。
       **物理意义**：`SwitchNode::GetOutDev` 使用 `(sip, dip, sport, dport, pg)` 计算 ECMP 哈希，递增 `sport` 可确保并发 KV 块与 EP 子流在 4 台 Spine 上均匀哈希散列！
     - **直接通过 `RdmaHw::AddQueuePair` 创建流（无需 `RdmaClientHelper` Application 包装开销）**：
       直接调用源节点 `rdma_driver->m_rdma->AddQueuePair(flow.bytes, pg, serverAddress[src], serverAddress[dst], sport, dport, win, base_rtt, MakeCallback(...))`！
       > **性能提示**：`RdmaHw::AddQueuePair` 的最后一个参数本身就是 `Callback<void>` `notifyAppFinish`！当该 QP 的所有数据包在接收端确认完毕后，`RdmaHw::QpComplete` 会直接调用 `qp->m_notifyAppFinish()`。直接用 `MakeBoundCallback(&EngineContext::OnFlowFinished, this, flow.flow_id)` 绑定 `notifyAppFinish`，连 `(src, dst, sport, dport) -> flow_id` 的二次哈希查找都可以省掉，且天然保证每条 `flow_id` 恰好回调一次！

### 4.5 只读链路观测接口 (`observe_link` / `observe_kv_link`) 的包级实现
为保证现有 `NetworkObserver` 在包级后端下调用不报错，并在观察交换机/网卡链路时返回有意义的包级状态：
- 在引擎内维护每条在途流的元信息 `ActiveFlow { uint64_t flow_id; uint32_t src, dst; uint64_t total_bytes; bool is_kv; Ptr<RdmaQueuePair> qp; }`。
- 对于任意已注册的有向物理链路 `(u, v)`：
  - `bandwidth_milli_bytes_per_ns` = 物理链路速率换算（`1 Gbps = 125 milli-bytes/ns`，如 `400 Gbps = 50000`）。
  - `latency_ns` = 物理链路单向传播时延（ns）。
  - 若 `u` 是 `SwitchNode`（`u >= npu_count`），可直接读取 `u` 对应出端口 `if_idx` 的交换机 MMU 队列积压字节数：`sw->m_mmu->egress_bytes[if_idx][q]`（求和 `q = 0..7`）；若 `u` 是 GPU 端点（`u < npu_count`），累加该端点上所有活跃 `RdmaQueuePair` 的剩余未发送/未确认字节 `qp->GetBytesLeft()`（区分 `is_kv` 与非 KV 流），填入 `in_flight_bytes`、`remaining_kv_bytes` 和 `pending_non_kv_bytes`。
- 观测函数**绝对不能推进 `Simulator` 时钟或触发任何事件**。

---

## 5. 独立构建系统设计 (`build_ns3_bridge.sh` 与 `CMakeLists.txt`)

1. **`simulation/astra-sim-alibabacloud/build/simai_ns3_bridge/CMakeLists.txt`**：
   - 编译 `ns-3-alibabacloud/simulation/src/` 下的核心模块（`core`, `network`, `internet`, `point-to-point`, `applications`）以及 `astra-sim/network_frontend/ns3/bridge/api.cc`，开启 `-O3 -DNDEBUG -fPIC`（Release 模式，大幅加快包级仿真运行速度）。
   - 生成动态库目标 **`libns3_bridge.so`**（输出路径为 `<BUILD_DIR>/simai_ns3_bridge/libns3_bridge.so` 或 `<BUILD_DIR>/libns3_bridge.so`，与 `libflowsim_bridge.so` 发现规则对齐）。
2. **`simulation/scripts/build_ns3_bridge.sh`**：
   - 接口与 `build_flowsim.sh` 完全一致：
     ```bash
     bash scripts/build_ns3_bridge.sh --build-dir "$RUN/build/ns3" --jobs 8
     ```
   - 校验 `--build-dir` 必须位于 `simulation/tests/<TIMESTAMP>/` 下，绝不在源码目录内生成 `build/`。
3. **`simulation/scripts/build.sh`**：
   - 当前构建入口把 `ns3_bridge` 和 `flowsim` 分别转发给对应的后端构建脚本。

---

## 6. Step 1 验收测试与通过判据（Agent 必须执行并留存证据）

在 `s223` 上创建真实上海时间戳测试目录 `RUN=/home/s223/m0nesy/Inference/simulation/tests/$(TZ=Asia/Shanghai date +%Y-%m-%d_%H-%M-%S)`，编译 `libns3_bridge.so`，并编写运行独立验收测试脚本 `$RUN/scripts/test_ns3_bridge_step1.py`（通过 Python `ctypes` 或直接复用 `FlowEngine(Path("$RUN/build/ns3/.../libns3_bridge.so"), ...)` + `UnifiedClock` 测试）：

| 测试编号 | 测试场景 | 验收通过判据（必须全部满足） |
| :--- | :--- | :--- |
| **Test 1：ABI 兼容与单流包级基线** | 2 张 GPU 通过 1 台交换机连接（400 Gbps, 单跳 1000 ns），提交 1 条 `1 MiB (1,048,576 B)` 流，通过 `UnifiedClock` 步进排空 | 1. `FlowEngine` + `UnifiedClock` 无需修改即可直接加载 `libns3_bridge.so`；<br>2. 流恰好完成 1 次，`outstanding == 0, aborted == 0`；<br>3. 完成时间满足包级物理下界（$> 20,971\text{ ns}$ 序列化时间 + 传播与包头/ACK 开销，且在无拥塞合理范围内 `< 35,000 ns`）。 |
| **Test 2：同瓶颈双流包级排队竞争** | `GPU0, GPU1 -> Switch -> GPU2`（瓶颈链路 `Switch -> GPU2` 为 400 Gbps），0 时刻同时提交 `GPU0 -> GPU2` 和 `GPU1 -> GPU2` 各 `4 MiB` 流 | 1. 两条流均正常完成；<br>2. 最晚完成流的耗时约为单条 `4 MiB` 独占流耗时的 **$1.85\times \sim 2.15\times$**（证明包级交换机队列与带宽共享生效，而非无拥塞并发）。 |
| **Test 3：Leaf–Spine 4 路 ECMP 哈希分流** | 构造 2 台 Leaf + 4 台 Spine 的 Clos 拓扑（每台 Leaf 下挂 4 张源/目的 GPU，Leaf 到每台 Spine 各 1 条 400 Gbps 上联，合计跨 Leaf 容量 1.6 Tbps），0 时刻并发提交 16 条跨 Leaf 的 `2 MiB` 流（共 32 MiB） | 1. 16 条流全部完成；<br>2. 由于递增源端口触发 `SwitchNode` ECMP 哈希，4 台 Spine 均分担了流量（可通过 `observe_link` 观察到多条 `Leaf -> Spine` 上联出现过非零队列/流量），且总完成时间显著低于“所有流挤在单条 400 Gbps Spine 上”的串行下界（32 MiB / 50 B/ns = 671,088 ns，ECMP 多路径下应 `< 350,000 ns`）。 |
| **Test 4：Priority Group (PG) 硬件队列抢占** | 同瓶颈拓扑 `GPU0, GPU1 -> Switch -> GPU2`（400 Gbps），0 时刻同时提交 1 条 `4 MiB` 低优 KV 流（`traffic_class=2, pg=3`）与 1 条 `512 KiB` 高优 EP 流（`traffic_class=1, pg=1`） | 1. 高优 EP 流（`pg=1`）在交换机端口优先出队，其完成时间接近独占链路的 `512 KiB` 传输耗时（不被 `4 MiB` 低优 KV 流阻塞到队尾）；<br>2. 对照组：若将两条流都设为相同 `pg=3`，`512 KiB` 流的完成时间明显变慢。 |
| **Test 5：流级 `flowSim` 零回归校验** | 运行现有 `build_flowsim.sh` 及 Stage A/C/K 冒烟验证与 `git status` 检查 | 1. `flowsim/` 目录下零文件改动；<br>2. 现有 `flowSim` 构建与测试 100% 通过。 |

### 验收产物要求
测试完成后，Agent 须在 `$RUN/` 目录下生成：
- `$RUN/meta.json`、`source_manifest.json`、`summary.json`（含上述 5 项测试的精确耗时与断言结果）；
- `$RUN/publication/report.md`（汇总编译耗时、5 项测试定量结果与结论）。
