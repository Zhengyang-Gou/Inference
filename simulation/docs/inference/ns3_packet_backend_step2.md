# 包级网络仿真（ns-3）解耦接入开发文档 —— Step 2：Python `Ns3PacketEngine` 插件化接入与 64 卡 Qwen3 Stage M 端到端运行

## 0. 文档定位与多步开发进度

在 Step 1 中，C++ 包级在线桥接动态库 `libns3_bridge.so` 已通过全部 5 项测试（72/72 断言通过，证据目录 `simulation/tests/2026-11-23_23-04-52/`）。
**本文档定义并授权执行 Step 2**：在 Python 侧实现与 `FlowEngine` 并列解耦的 `Ns3PacketEngine` (`src/inference_sim/bridge/ns3_engine.py`)，在 C++ 桥接层增加**零误差事件跳步加速接口 (`fs_engine_step_until_ns_batch`)** 并统一 `fs_traffic_class` 枚举常量，使 `python -m inference_sim run --network-backend ns3` 能够直接跑通 64 GPU Qwen3-235B Stage M 的全部现有场景（`fixed` / `rank_round_robin` / `window` 绑定、`layer_ready` / `kv_after_prefill` 传输、`class_fair` / `ep_priority` 硬件队列优先级，以及 `fifo` / `slo` KV 门控）。

| 步骤 | 范围 | 状态 |
| :--- | :--- | :--- |
| Step 1 | C++ 包级在线桥接动态库 (`libns3_bridge.so`)、构建脚本 (`build_ns3_bridge.sh`) 及 ctypes 基础机制验收 | **已完成并验收 (`2026-11-23_23-04-52`)** |
| **Step 2（当前步骤）** | **枚举对齐、C++ 跳步加速 (`fs_engine_step_until_ns_batch`)、Python `Ns3PacketEngine` 插件化接入、`--network-backend {flowsim,ns3}` CLI 切换及 64 GPU Qwen3 Stage M 端到端验收** | **待执行（本文档）** |
| Step 3（后续） | 包级原生 KV SLO 调度器（基于端点门控 + RMLQ Defer-and-Promote + RDMA Priority Group 硬件队列） | 待后续展开 |
| Step 4（后续） | 面向 ECMP 与端点队列观测的轻量正交降维 P/D 联合绑定器 | 待后续展开 |

---

## 1. 执行环境与零耦合红线（Agent 必读）

1. **执行位置**：所有开发、编译、测试通过 `ssh s223` 在 `/home/s223/m0nesy/Inference/simulation` 的 `simai` 环境下执行（`/home/s223/miniconda3/bin/conda run -n simai --no-capture-output <命令>`）。
2. **唯一测试目录**：所有编译产物（`.so`）、测试脚本、输入配置、日志和结果报告必须写入真实上海启动时间的 `simulation/tests/YYYY-MM-DD_HH-mm-ss/` 目录，严禁在源码树内生成二进制文件。
3. **流级零耦合红线**：
   - **严禁修改** `simulation/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/**`、`simulation/astra-sim-alibabacloud/build/simai_flowsim/**`、`simulation/scripts/build_flowsim.sh`。
   - **严禁破坏** `src/inference_sim/bridge/engine.py` 中 `FlowEngine` 的任何现有行为；当 `--network-backend flowsim`（默认）时，所有现有流级场景的运行结果与性能必须 100% 不变。

---

## 2. Step 2 交付物与修改文件清单

```text
simulation/
├── astra-sim-alibabacloud/
│   ├── astra-sim/network_frontend/ns3/bridge/
│   │   ├── api.h                                    # [修改] 对齐 FS_TRAFFIC_KV=1, FS_TRAFFIC_EP=2；新增 fs_engine_step_until_ns_batch
│   │   ├── api.cc                                   # [修改] 实现 fs_engine_step_until_ns_batch 与对齐后的枚举映射
│   │   └── README.md                                # [修改] 更新枚举编号与第 22 个导出符号说明
│   └── build/simai_ns3_bridge/
│       └── CMakeLists.txt                           # [修改] 增加 SimCCLPlan (libsimccl_plan.so) 构建目标，使 ns3 构建目录完全自包含
├── scripts/
│   └── build_ns3_bridge.sh                          # [修改] 同时编译 ns3_bridge 与 SimCCLPlan 两个目标
├── src/inference_sim/
│   ├── __main__.py                                  # [修改] 新增 --network-backend {flowsim,ns3} 与 --ns3-* CLI 参数及快照记录
│   ├── bridge/
│   │   ├── __init__.py                              # [修改] 导出 Ns3Config, Ns3PacketEngine, NS3_CC_MODES, load_ns3_library
│   │   ├── clock.py                                 # [修改] 支持可选 engine.step_until_ns_batch 跳步推进（FlowEngine 路径不变）
│   │   └── ns3_engine.py                            # [新增] Ns3Config、Ns3PacketEngine 与 load_ns3_library 实现
│   └── communication/
│       └── planner.py                               # [修改] load_planner_library 兼容 ns3 构建目录下的 libsimccl_plan.so
└── docs/inference/
    └── ns3_packet_backend_step2.md                  # [本文档] 远端开发规范同步副本
```

---

## 3. C++ 桥接层完善细则 (`ns3/bridge/` & `simai_ns3_bridge/`)

### 3.1 统一 `fs_traffic_class` 枚举值（消除与 `flowSim` 的编号差异）
在 `flowsim/bridge/api.h` 和 `src/inference_sim/bridge/engine.py`（`_submit_ep` 固定传 `2`）中，约定为：
```c
typedef enum fs_traffic_class {
  FS_TRAFFIC_DEFAULT = 0,
  FS_TRAFFIC_KV = 1,
  FS_TRAFFIC_EP = 2
} fs_traffic_class;
```
Step 1 的 `ns3/bridge/api.h` 曾将 `EP` 设为 `1`、`KV` 设为 `2`。**在 Step 2 中，必须将 `ns3/bridge/api.h` 与 `ns3/bridge/api.cc` 统一改为 `FS_TRAFFIC_DEFAULT = 0, FS_TRAFFIC_KV = 1, FS_TRAFFIC_EP = 2`**：
- `api.cc` 的 `PriorityGroup(uint32_t traffic_class)` 仍然保持：
  - `traffic_class == FS_TRAFFIC_EP` (`2`) $\to$ `settings.ep_priority_group`（默认 `1`）
  - `traffic_class == FS_TRAFFIC_KV` (`1`) $\to$ `settings.kv_priority_group`（默认 `3`）
  - `traffic_class >= 10 && traffic_class <= 17` $\to$ `std::max(1u, traffic_class - 10)`
  - `traffic_class == FS_TRAFFIC_DEFAULT` (`0`) $\to$ `3`
- 这样 Python 的 `_submit_ep(..., 2, ...)` 无需任何特殊翻译即可在 `flowSim` 和 `ns-3` 下一致代表 `FS_TRAFFIC_EP`。

### 3.2 新增 C++ 内部跳步推进接口 `fs_engine_step_until_ns_batch`（10x~30x 性能加速核心）
- **问题背景**：
  在 `flowSim` 中，C++ 事件队列里只有“流启动/流完成”事件；而在包级 `ns-3` 中，每条 1 MiB 流会被拆成 1,049 个数据包，产生 ~7,300 个交换机转发、ACK 和 DCQCN 定时器内部事件。如果 `UnifiedClock.step()` 每次只按 `fs_engine_next_event_ns()` 推进到下一个 1 KB 数据包事件，Python 和 C++ 之间每条流要跨越 `ctypes` 边界 7,000+ 次，而中间那 7,000 个时刻既没有流完成、也没有 Python 事件！
- **物理不变量**：
  只要在时刻 $t < t_{\text{python}}$ **没有任何流完成 (`completions.empty()`)**，Python 侧在时刻 $t$ 没有任何回调需要执行，也不会改变任何状态。因此，C++ 可以直接在 `-O3` 编译循环内连续处理中间数据包事件，**仅在发生以下两种情况之一时才停下并返回 Python**：
  1. **有流完成**：在某个时刻 $t_{\text{done}} \le \text{limit\_ns}$ 触发了至少一次 `OnFlowFinished`，且 `ns-3` 队列中所有时间戳等于 $t_{\text{done}}$ 的同刻事件已全部处理完毕；
  2. **到达 Python 下一个事件时刻（或队列排空）**：所有 $\le \text{limit\_ns}$ 的 `ns-3` 事件已处理完（期间无流完成）。
- **C ABI 签名（在 `ns3/bridge/api.h` 中新增）**：
  ```c
  // Advance in C++ up to limit_ns, or stop earlier at the first timestamp
  // t <= limit_ns where at least one flow completes (after draining all
  // same-timestamp ns-3 events at t). Writes the resulting engine clock to *reached_ns.
  FS_API fs_status fs_engine_step_until_ns_batch(
      fs_engine* engine, uint64_t limit_ns, uint64_t* reached_ns,
      const fs_flow_completion** completions, size_t* completed,
      uint64_t* next_event_ns, uint8_t* has_next_event);
  ```
- **`api.cc` 中的精确实现规范**：
  1. 校验 `limit_ns >= Now()` 且 `limit_ns <= kMaxTimeNs`，清空 `completions`。
  2. 在 `SteppingSimulatorImpl` 中新增 `uint64_t StepUntilCompletionOrNs(uint64_t limit_ns, const std::vector<fs_flow_completion>& completions)`：
     ```cpp
     uint64_t StepUntilCompletionOrNs(uint64_t limit_ns,
                                      const std::vector<fs_flow_completion>& completions) {
       Require(limit_ns >= current_ts_, FS_ERR_ARGUMENT, "time cannot move backwards");
       while (!stopped_) {
         uint64_t next_ts = 0;
         if (!PeekNextNs(next_ts) || next_ts > limit_ns) {
           break;
         }
         const uint64_t tick_ts = next_ts;
         // Drain every ns-3 event at timestamp tick_ts (including same-tick child events).
         while (!stopped_ && PeekNextNs(next_ts) && next_ts == tick_ts) {
           ProcessOneEvent();
         }
         if (!completions.empty()) {
           // At least one flow completed at tick_ts; stop at tick_ts and return to Python.
           current_context_ = Simulator::NO_CONTEXT;
           return current_ts_;
         }
       }
       // No flow completed up to limit_ns.
       // If caller gave a concrete target timestamp (< kMaxTimeNs), advance the clock to limit_ns.
       // If caller passed kMaxTimeNs (Python heap empty) and ns-3 queue is now empty, stay at current_ts_.
       if (limit_ns < kMaxTimeNs && limit_ns > current_ts_) {
         current_uid_ = EventId::UID::INVALID;
         current_ts_ = limit_ns;
       }
       current_context_ = Simulator::NO_CONTEXT;
       return current_ts_;
     }
     ```
  3. 保留原有的 `fs_engine_advance_to_ns` 和 `fs_engine_advance_to_ns_batch` 行为不变，确保 Step 1 的逐包采样测试 100% 兼容。

### 3.3 在 `simai_ns3_bridge/CMakeLists.txt` 中一并构建 `libsimccl_plan.so`
- Stage M 的 `CommunicationManager` 需要加载 `libsimccl_plan.so` 来规划 EP All-to-All / TP AllReduce。
- 在 `astra-sim-alibabacloud/build/simai_ns3_bridge/CMakeLists.txt` 中增加 `SimCCLPlan` 目标（复用 `astra-sim/network_frontend/flowsim/bridge/plan.cc` 与 `SimCCL/src/mock/v2.30/*.cc`，输出 `libsimccl_plan.so` 到 `${CMAKE_BINARY_DIR}/libsimccl_plan.so`）。
- 更新 `scripts/build_ns3_bridge.sh`：执行 `cmake --build "$BUILD_DIR" --parallel "$JOBS" --target ns3_bridge SimCCLPlan`，使 `--build-dir "$RUN/build/ns3"` 同时包含 `libns3_bridge.so` 和 `libsimccl_plan.so`。
- 更新 `src/inference_sim/communication/planner.py` 中的 `load_planner_library(build_root)`：依次查找 `root / "simai_flowsim" / "libsimccl_plan.so"`、`root / "libsimccl_plan.so"`、`root / "ns3" / "libsimccl_plan.so"`、`root / "flowsim" / "simai_flowsim" / "libsimccl_plan.so"`。

---

## 4. Python 侧 `Ns3PacketEngine` 与 `UnifiedClock` 接入细则

### 4.1 新建 `src/inference_sim/bridge/ns3_engine.py`
1. **`NS3_CC_MODES` 与 `Ns3Config`**：
   ```python
   NS3_CC_MODES: Mapping[str, int] = {
       "none": 0,
       "dcqcn": 1,
       "hpcc": 3,
       "timely": 7,
       "dctcp": 8,
   }
   ```
   `Ns3Config`（frozen dataclass）：
   - 字段：`cc_mode: str = "dcqcn"`, `enable_pfc: bool = True`, `enable_ecn: bool = True`, `packet_payload_bytes: int = 1000`, `switch_buffer_mib: int = 32`, `ecmp_seed: int = 0x13572468`, `ep_priority_group: int = 1`, `kv_priority_group: int = 3`, `kv_low_priority_group: int = 4`。
   - 在 `__post_init__` 中严格校验参数范围，`to_document()` 返回可序列化字典写入 `config_snapshot.json`。
2. **`Ns3PacketEngine(FlowEngine)`**：
   - 继承 `FlowEngine`（复用全部 ABI v1 结构体绑定、完成账本 `CompletionLedger`、批量流提交缓冲、`kv_isolated_plane` 双平面映射与只读链路观测）。
   - 在 `__init__` 中新增参数 `ns3_config: Ns3Config = Ns3Config()` 和 `fast_step: bool = True`：
     - 调用父类 `super().__init__(...)` 完成 `fs_engine_create` 后，立即调用 `fs_engine_set_ns3_config` 应用 `ns3_config`（失败则 `destroy()` 并抛出 `BridgeError`）。
     - 绑定 `fs_engine_step_until_ns_batch`。
   - 实现 `step_until_ns_batch(self, limit_ns: int) -> int`：
     - 当 `self.fast_step` 为 `False` 或底层无该符号时，退化为 `target = min(limit_ns, self.next_event_ns() or limit_ns); self.advance_to_ns_batch(target); return target`。
     - 当 `self.fast_step` 为 `True` 时，调用 C++ `fs_engine_step_until_ns_batch(self._handle, limit_ns, byref(self._reached_raw), byref(self._completion_span), byref(self._completion_count), byref(self._event_time), byref(self._has_event))`，更新 `self._now_cache = self._reached_raw.value` 和 `self._next_event_cache`，按 `advance_to_ns_batch` 相同逻辑分发完成记录，最后返回 `int(self._reached_raw.value)`。
   - 新增 `submit_kv_flow_with_pg(self, flow_id: int, src: int, dst: int, bytes_: int, *, priority_group: int, tag: int = 0)`（以及对应的批量接口）：将 `priority_group` (`1..7`) 编码为 `traffic_class = 10 + priority_group` 调用 `fs_flow_submit_classified_batch`，为 Step 3 的 RMLQ 多级硬件队列调度预留直接入口。
3. **`load_ns3_library(build_root: str | Path) -> Path`**：
   - 在 `build_root` 下依次查找：
     - `root / "libns3_bridge.so"`
     - `root / "ns3" / "libns3_bridge.so"`
     - `root / "simai_ns3_bridge" / "libns3_bridge.so"`
   - 找不到时抛出 `SimulationError` (`ErrorCode.CONFIG_IO_ERROR`)。

### 4.2 `src/inference_sim/bridge/clock.py` (`UnifiedClock`) 跳步支持
在 `UnifiedClock.__init__` 中增加：
```python
self._step_network_until = getattr(engine, "step_until_ns_batch", None)
```
在 `UnifiedClock.step()` 中：
- 原逻辑：先算 `target = min(next_python, next_network)`，再调 `self._advance_network(target)`。
- 扩展逻辑（仅当 `self._step_network_until is not None` 且 `next_network is not None` 且 `(next_python is None or next_network < next_python)` 时触发）：
  - 令 `limit_ns = next_python if next_python is not None else _MAX_TIME_NS`。
  - 调用 `target = self._step_network_until(limit_ns)`（C++ 推进至首个流完成时刻 $\le \text{limit\_ns}$ 或推进至 $\text{limit\_ns}$），直接获得实际到达时刻 `target`！
  - 随后的 `_last_time = target`、`_drain_tick(target)`、`StepRecord` 记录等流程与原逻辑完全一致。
- 在 `UnifiedClock.run(until_ns=...)` 中：
  - 若 `self._step_network_until is not None`，当 `next_network < min(next_python or INF, deadline_ns)` 时，同样通过 `step()` 推进（只需确保 `limit_ns` 不超过 `deadline_ns`）。

### 4.3 `src/inference_sim/__main__.py` CLI 扩展与参数映射规则
1. **新增 CLI 参数**：
   - `--network-backend`: `choices=("flowsim", "ns3")`, `default="flowsim"`
   - `--ns3-cc-mode`: `choices=("dcqcn", "hpcc", "timely", "dctcp", "none")`, `default=None`
   - `--ns3-mtu`: `type=int`, `default=None`
   - `--ns3-buffer-mib`: `type=int`, `default=None`
   - `--ns3-no-pfc`: `action="store_true"`
   - `--ns3-no-ecn`: `action="store_true"`
   - `--ns3-ecmp-seed`: `type=lambda s: int(s, 0)`, `default=None`
   - `--ns3-ep-pg`: `type=int`, `default=None`
   - `--ns3-kv-pg`: `type=int`, `default=None`
   - `--ns3-kv-low-pg`: `type=int`, `default=None`
2. **严格参数互斥校验**：
   - 当 `--network-backend flowsim` 时，若用户显式传入了上述任何 `--ns3-*` 选项，必须立即 `raise SystemExit("--ns3-* options require --network-backend ns3")`。
   - 当 `--network-backend ns3` 且开启 `--predict` 时，立即 `raise SystemExit("--predict uses the flowSim shadow engine and is not supported with --network-backend ns3")`。
3. **`--bandwidth-mode` 到 `ns-3` Priority Group 的默认物理映射**：
   当 `--network-backend ns3` 时：
   - 若用户未显式传 `--ns3-kv-pg`，默认 `kv_pg = 3`。
   - 若用户未显式传 `--ns3-ep-pg`：
     - 当生效的 `bandwidth_policy.mode == "ep_priority"` 时：`ep_pg = 1`（EP 走高优硬件队列 PG1，严格抢占 KV 的 PG3）；
     - 当生效的 `bandwidth_policy.mode in ("class_fair", "per_flow")` 时：`ep_pg = kv_pg`（默认同为 `3`，使 EP 与 KV 在同一交换机硬件队列 PG3 中按包级 FIFO + DCQCN 公平竞争）。
   - 若用户显式传了 `--ns3-ep-pg` 或 `--ns3-kv-pg`，以用户显式传入的值为准。
4. **快照与摘要输出**：
   - 在 `config_snapshot.json` 和 `run_summary.json` 中记录 `"network_backend": network_backend`，并在 `network_backend == "ns3"` 时写入 `"ns3_config": ns3_config.to_document()`。

---

## 5. Step 2 验收测试与通过判据（Agent 必须执行并留存证据）

在 `s223` 上创建真实上海时间戳测试目录 `RUN=/home/s223/m0nesy/Inference/simulation/tests/$(TZ=Asia/Shanghai date +%Y-%m-%d_%H-%M-%S)`，分别构建 `flowsim`（`$RUN/build/flowsim`）和 `ns3_bridge`（`$RUN/build/ns3`），编写并执行验收测试套件 `$RUN/scripts/test_ns3_backend_step2.py`，必须全部通过以下 **6 项测试**：

| 测试编号 | 测试场景 | 验收通过判据（必须全部满足） |
| :--- | :--- | :--- |
| **Test 1：C ABI 符号/枚举统一与 Step 1 全量回归** | 1. 核查 `$RUN/build/ns3/` 同时产出 `libns3_bridge.so`（导出 22 个 `fs_*` 符号）和 `libsimccl_plan.so`；<br>2. 核查 `FS_TRAFFIC_KV == 1, FS_TRAFFIC_EP == 2` 在 `flowsim` 与 `ns3` 的 `api.h` 中一致；<br>3. 运行 Step 1 的全部测试逻辑 | 1. 两个 `.so` 均存在且非空；<br>2. Step 1 的单流、双流竞争、4 路 Clos ECMP、PG1 vs PG3 优先级抢占全部断言 100% 通过。 |
| **Test 2：`step_until_ns_batch` 逐比特等价性与加速比验证** | 在 2 Leaf × 4 Spine Clos 拓扑上构造分批注入（$t=0, 50\mu s, 100\mu s$）+ Python 定时事件的混合场景，分别用 `Ns3PacketEngine(fast_step=True)` 与 `Ns3PacketEngine(fast_step=False)` 运行 | 1. **零误差等价**：两种模式下所有流的完成时间戳 `(flow_id, finish_ns)` **100% 完全一致（0 纳秒偏差）**；<br>2. **显著降步数**：`fast_step=True` 的 `clock.step_count` 相比 `fast_step=False` 减少 **$> 95\%$**，Python 墙钟耗时显著缩短。 |
| **Test 3：64 GPU Qwen3-235B Stage M 包级端到端推理（3 种绑定 + 2 种 KV 模式）** | 使用 `python -m inference_sim run --network-backend ns3 --build-dir "$RUN/build/ns3"` 分别运行：<br>1. `qwen3-235b-64gpu-rank-window.json`（`window` 绑定, 2 条请求）；<br>2. 64 GPU `rank_round_robin --decode-shuffle-seed 29` 下的 `layer_ready` vs `--kv-after-prefill` 对照（如 4 条 1024-token 请求） | 1. 全部运行 `exit == 0`，`complete == True`，`violations == []`，`outstanding == 0, aborted == 0`；<br>2. `config_snapshot.json` 正确记录 `"network_backend": "ns3"` 与 `"ns3_config"`；<br>3. 在包级网络下，`layer_ready` 的首二 token 交接延迟（Handoff ITL）显著低于 `--kv-after-prefill`。 |
| **Test 4：64 GPU Stage M 包级硬件优先级 (`ep_priority` PG1 vs PG3) vs 同队列竞争 (`class_fair` PG3 vs PG3)** | 在 64 GPU **`1×400G`** 拓扑（`leaf-spine-64gpu-1nic.json`）、`rank_round_robin --decode-shuffle-seed 29` 争用负载下，使用 `--network-backend ns3` 对比 `--bandwidth-mode class_fair`（EP=PG3, KV=PG3）与 `--bandwidth-mode ep_priority`（EP=PG1, KV=PG3），以及 `--kv-isolated-plane` 物理隔离基准 | 1. 三组均 100% 完成且 `0` 违规；<br>2. `ep_priority`（PG1 硬件队列抢占）下的 EP 集合通信耗时与请求 TTFT / Decode ITL 显著优于 `class_fair`（同 PG3 竞争），向 `--kv-isolated-plane` 物理隔离基准靠拢。 |
| **Test 5：64 GPU Stage M 包级 `KvStartGate` + `SloKvOrderer` 端到端协同** | 在 64 GPU Stage M 场景下使用 `--network-backend ns3` 分别开启 `--gate-mode fifo --gate-window-ns 800000` 和 `--gate-mode slo --gate-window-ns 800000 --detailed-kv-telemetry` | 1. 两组均 `exit == 0`，`complete == True`，`violations == []`；<br>2. `kv_gate.json` / `kv_schedule.json` 正确记录基于 `ns-3` 链路观测的预算准入决策与 SLO 排序记录。 |
| **Test 6：流级 `flowSim` 默认路径零回归校验** | 不传 `--network-backend`（默认 `flowsim`）运行 Stage A / C / K 冒烟及 Stage M `qwen3-235b-64gpu-rank-window.json` 与 `qwen3-235b-64gpu-ready.json`，并测试非法参数组合（如 `--network-backend flowsim --ns3-mtu 2000`） | 1. 所有 `flowsim` 场景 100% 通过且仿真完成时间与 Step 2 前完全一致；<br>2. 非法参数组合被正确拦截并以非零状态码退出；<br>3. `flowsim/` 目录下零文件改动。 |

### 验收产物要求
测试完成后，Agent 须在 `$RUN/` 目录下生成：
- `$RUN/meta.json`、`source_manifest.json`、`summary.json`（含上述 6 项测试的精确指标与断言结果）；
- `$RUN/publication/report.md`（汇总编译结果、6 项测试定量结果表与结论），并在 `simulation/docs/inference/acceptance_log.md` 追加 Step 2 验收记录。
