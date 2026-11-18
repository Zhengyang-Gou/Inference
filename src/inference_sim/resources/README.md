# 容量账本与原子预留

状态：F 阶段（2026-11-17）已实现并验收。证据见 `simulation/tests/2026-11-17_20-24-28/`。

## 职责

`MemoryLedger` 是**唯一**写入物理占用与预留的模块，每个内存域始终满足 `occupied + reserved <= capacity`。

## 关键约定

- `reserve` 原子检查容量，超出直接拒绝且不改状态；`commit` 等量从 R 转入 O；`rollback` 只减少 R；`release` 只接受已提交条目。
- 状态机 `reserved → committed → released` 或 `reserved → rolled_back`，越界转换报 `RES_INVALID_TRANSITION`；释放多于占用报 `RES_UNDERFLOW`，**不截断到零**。
- 每次转换写入审计日志，`check_invariant()` 校验非负与容量上界；`snapshot()` 供证据核对。

## 边界

- 只记账，不分配真实内存；无持久化或恢复。
- 不决定何时预留——那是 KV 目录与请求流程的职责。

接口与限制详见 `simulation/docs/inference/interfaces.md` 第 11 节。
