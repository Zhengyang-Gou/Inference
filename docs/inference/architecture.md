# 架构与模块职责

状态：A～H 已实现并验收：配置/契约/记录、在线桥接与统一时钟、部署与物理映射、集合通信、逐层计算、KV/资源事务、固定绑定请求闭环，以及只读网络观测与 FIFO KV 启动门控。I～L 仍为设计骨架。调度目标与约束以根目录 `joint_scheduling_explanation.md` 为依据。

预期执行链为：请求到达 → 固定或窗口 P/D 绑定 → 本地批调度 → 逐层计算与集合通信 → KV 就绪与传输 → D 侧就绪检查与解码 → token、资源和指标反馈。

| 模块 | 主要职责 |
| --- | --- |
| bridge | Vidur—flowSim 在线接口与统一时钟 |
| cluster | 场景部署、实例/GPU/路径映射与共享状态快照 |
| execution | 逐层计算、本地批执行与依赖 |
| communication | 多实例通信组、SimCCL 集合通信与唯一操作标识 |
| requests | 请求生命周期、P 首 token 与 P/D 交接 |
| kv | KV 分块、位置、前缀和共享引用 |
| resources | 占用、预留、原子提交、回滚与释放 |
| network | 共享资源观测、启动预算和集合通信保护 |
| scheduling/kv | 事件驱动的 KV 排序与门控 |
| prediction | TTFT、交接间隔、后续最大 ITL 预测 |
| scheduling/binding | 窗口 P/D 联合绑定与已有请求保护 |
| metrics | 请求级观测与实际完成统计 |

每个物理对象的容量账本由 resources 统一维护；cluster 提供快照，kv 提供对象与依赖事实。flowSim 计算真实带宽共享，network 只读观测 active/pending 链路状态，KvStartGate 只控制未启动块的许可；已启动流继续按 flowSim 的 max-min 公平共享运行。通信等待由完成事件反馈，不重复加到纯计算耗时中。

首版沿用已验证的 TP/EP 与 PP=1 范围，后续补齐多实例独立通信组。共享 Cache、淘汰下沉、PP>1 和 CP/SP 另列扩展任务。
