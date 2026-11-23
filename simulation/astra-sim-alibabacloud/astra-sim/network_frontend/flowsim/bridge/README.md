# C++ 在线桥接（ABI v1）

状态：B 阶段（2026-11-17）已实现并验收，H 阶段（2026-11-17）新增只读链路观测；构建目标 `FlowSimBridge`（`libflowsim_bridge.so`），导出 `api.h` 中的 C ABI 符号（含批量提交、批量完成与批量只读链路观测）。

## 文件

- `api.h`：窄 C ABI。状态码、引擎/链路/流/统计/64 字节链路观测结构体、回调签名；`FS_API` 在隐藏可见性下显式导出。
- `api.cc`：单活动上下文引擎；`EventQueue`/`FlowSim` 封装；异常捕获与 `fs_bridge_last_error`；每流 64 位 ID 恰好一次回调与销毁统计；只读观测把速率换成 milli-byte/ns、字节保留为整字节。

## 关键约束

- flowSim 的 `EventQueue`/`Topology`/`FlowSim` 是静态状态，因此同一进程只允许一个活动引擎；第二个 `fs_engine_create` 返回 `FS_ERR_STATE`。
- 所有入口单线程、无锁；C++ 异常不穿过 ABI。
- 时间与字节为 `uint64_t`；带宽 `gbps/8` 转 bytes/ns，时延 `us*1000` 转 ns；`bytes > 2^53` 拒绝。
- `advance_to_ns(t)` 处理 `<= t` 的全部网络事件并把时钟置为 `t`；`t < now` 拒绝。
- `fs_engine_observe_link` 是纯读快照：读取 active 与 pending 分块、按当前时钟只读外推在途剩余字节，不推进、不结算、不改速率；不存在的有向链路返回 `FS_ERR_ARGUMENT`。
- `destroy` 返回最终统计（未完成流计入 `aborted`，`outstanding=0`），并通过 `destroying` 标志阻止销毁期回调重入。

Python 适配在 `simulation/src/inference_sim/bridge/`；构建产物写入真实测试时间目录的 `build/`，源码目录不保留二进制。
