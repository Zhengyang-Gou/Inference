# 网络观测、预算与保护

状态：H 阶段（2026-11-17）已实现并验收；证据 `simulation/tests/2026-11-17_22-07-22/`（18 用例、96 断言、独立复算 96 项）。

## 职责

暴露路径、共享资源、活跃流、速率与在途字节，计算 KV 启动预算，并以 FIFO 门控未启动的 KV 块。

- `observer.py`：`NetworkObserver`、`LinkStat`、`PortStat`、`PathStat`；GPU 身份到原生设备号的只读映射，路径瓶颈选取。
- `budget.py`：`GatePolicy`、`Budget`、`compute_budget`；显式时间窗把 milli-byte/ns 的剩余速率换成整字节额度，并扣除观测到的在途字节与本门控已授予字节的较大者。
- `gate.py`：`KvBlock`、`KvStartGate`、`GateDecision`；严格 FIFO 的 pending→active→done/cancelled 状态机，每次许可/拒绝记录瓶颈、额度前后值、并发和原因。

## 边界

复用 flowSim 的带宽共享计算，不另建第二个网络引擎。原生 `fs_engine_observe_link` 是纯读：不推进时钟、不结算完成、不重算速率。pending（已提交但未激活）流计入在途，否则刚提交就被误判为空闲。门控只决定未启动块是否提交给 flowSim；已启动流继续按 max-min 公平共享运行，集合通信保护额度是软启动余量，不宣称硬带宽保留或原生优先级。

传输仍为有向单跳 GPU 链路；`PathStat` 可为预算核算观察显式多段 hop 列表，但不宣称交换机/NIC 多跳路由已实现。SLO 排序、运行时调度与窗口绑定分别属于 J/K。
