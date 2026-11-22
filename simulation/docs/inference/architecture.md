# 架构与模块职责

当前入口 `python -m inference_sim run` 支持固定或窗口式 P/D 绑定。请求经过 P 侧组批、逐层计算与 EP 通信、KV 写入和传输，再进入 D 侧组批。调度目标与约束见本地 `Inference/design/01-研究提案/joint_scheduling_explanation.md`。

| 模块 | 主要职责 |
| --- | --- |
| bridge | flowSim 在线接口与统一时钟 |
| cluster | 场景部署、实例/GPU/路径映射与共享状态快照 |
| execution | 纯计算 profile、逐层依赖图和执行 |
| communication | 多实例通信组、TP 集合通信和 EP 交换 |
| requests | 实例运行时、P/D 各自组批、请求生命周期和交接 |
| kv | KV 目录、写入范围、传输块及共享引用 |
| resources | 占用、预留、原子提交、回滚与释放 |
| network | 共享资源观测、启动预算和集合通信保护 |
| scheduling/kv | 事件驱动的 KV 排序与门控 |
| prediction | TTFT、交接间隔、后续最大 ITL 预测 |
| scheduling/binding | 窗口 P/D 联合绑定与已有请求保护 |
| metrics | 请求级观测与实际完成统计 |

每个物理对象的容量账本由 resources 统一维护；cluster 提供快照，kv 提供对象与依赖事实。flowSim 计算真实带宽共享，network 只读观测 active/pending 链路状态，KvStartGate 只控制未启动块的许可；已启动流继续按 flowSim 的 max-min 公平共享运行。通信等待由完成事件反馈，不重复加到纯计算耗时中。

在线仿真和预测的影子仿真通过 `requests.runtime` 构造各自的执行器和 KV 目录，使用相同的模型、计算 profile 和 P/D 队列规则。组批选择在 `requests.batching`，事件推进在 `requests.pipeline`，KV 字节范围和传输切块在 `kv`。真实执行与预测各自维护时钟、通信管理器和容量账本。

当前 Qwen3 场景为 P/D 各 Attention DP32、EP32，TP 和 PP 均为 1。 [部署和时序](topology_64gpu.md)
