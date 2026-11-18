# 自有推理仿真源码

状态：A～E 已实现并在 2026-11-17 修复后重新验收通过（见 [修复报告](../../docs/inference/ae_repair.md)）；**F（KV 目录与容量账本）、G（固定绑定请求闭环与正式入口）与 H（网络观测、预算与 FIFO 门控）也已实现并验收**。E 仅支持 TP 层执行，原生 Vidur 批次输入与共用本地队列已接入。I～L 仍为骨架。

## 已实现

- `config.py`：7 类配置文档的加载、校验、默认值溯源、规范往返、场景快照与能力门控；`python -m inference_sim.config check` 仅校验配置，不是仿真入口。
- `contracts.py`：纳秒/字节/带宽单位、64 位边界、11 类身份与注册表、23 种事件与同刻类别、因果与终止唯一性、超时语义、KV 每 token 字节。
- `metrics/`：只追加事件日志、`TickGuard`、用例对账、运行元信息、源码身份清单、汇总降级；不修改仿真状态。
- `bridge/engine.py`：flowSim C ABI v1 的 ctypes 适配（单活动上下文、ABI/结构体校验、完成账本、只读链路观测）。
- `bridge/clock.py`：唯一时间推进点；Python 事件与网络事件按最早时刻协同，同刻 `SETTLE→READY→DECIDE`。
- `cluster/layout.py`：rank→GPU→节点/机架/内存域映射、通信域、KV 分片路径、冻结快照与形状校验。
- `communication/planner.py`：SimCCL 规划库 ABI v1 的 ctypes 适配、ABI/结构体校验。
- `communication/collectives.py`：通信组形状推导、全局操作/流/tag、分块依赖门控、按操作完成、点对点提交与完成监听。
- `execution/`：纯计算 profile、片段 DAG、依赖驱动执行与层就绪钩子。
- `kv/`：分片几何、KV 对象与引用/在途读、原子事务与逐层提交、P/D 预留计划。
- `resources/`：容量账本，唯一写入占用与预留，审计日志与不变量校验。
- `requests/`：请求状态机与固定 P/D 闭环（首 token、逐层 KV 即发、D 四条件门控、可选 KV 启动 gate）。
- `network/`：只读链路/路径观测、按时间窗与在途字节核算启动预算、FIFO `KvStartGate` 决策审计。
- `__main__.py`：`python -m inference_sim run ...` 正式入口，输出配置快照、逐请求/逐 token 记录与未完成退出诊断。
- `execution/profile.py`：纯计算 profile（整数纳秒，显式不含通信分量），文档加载校验。
- `execution/graph.py`：批次→片段 DAG（attention/AllReduce/mlp/AllReduce、可选 p2p）。
- `execution/runner.py`：依赖驱动执行、计算资源容量 1、两种重叠策略、层就绪事件。

## 骨架（未实现）

- `prediction/`：请求级 SLO 预测（I）。
- `scheduling/kv/`：KV 调度与门控（J）。
- `scheduling/binding/`：窗口 P/D 联合绑定（K）。

接口与单位约定见 [接口文档](../../docs/inference/interfaces.md)，开发顺序与阶段状态见 [实施计划](../../docs/inference/implementation_plan.md)。
