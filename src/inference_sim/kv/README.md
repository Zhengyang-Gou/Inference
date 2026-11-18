# KV 对象、分片几何与 P/D 预留

状态：F 阶段（2026-11-17）已实现并验收。证据见 `simulation/tests/2026-11-17_20-24-28/`。

## 组成

| 文件 | 职责 |
| --- | --- |
| `catalog.py` | `KvGeometry` 分片几何、`KvObject` 对象事实、`KvCatalog` 引用与在途读、`KvTransaction` 原子组（支持逐层提交） |
| `budget.py` | P/D 预留计划：`plan_prefill`、`plan_decode` |

## 关键约定

- **对象事实与字节记账分离**：对象只记录层/分片/域/字节/引用/读计数，占用与预留由 `resources.ledger` 统一记录；本目录不维护第二套计数。
- **共享前缀只计一次**：`kind="prefix"` 的对象可有多个持有者，物理上是一份分配；私有对象拒绝共享。
- **在途读保护**：`reads > 0` 时拒绝释放（`KV_READ_BUSY`），源端 prefill 完成不等于可释放。
- **逐层就绪**：`KvTransaction.commit_layer(layer)` 只转换该层，供 G 的即发传输使用；被回滚的事务再调用是幂等的空操作。
- **缓冲不是 KV**：工作缓冲是账本条目，不是可寻址的 KV 对象。

## 边界

- 不做前缀匹配、不做 KV 重分片、不做跨实例去重。
- 无持久化；容量来自 C 阶段内存域。

接口与限制详见 `simulation/docs/inference/interfaces.md` 第 11 节。
