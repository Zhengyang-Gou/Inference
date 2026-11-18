# 运行时集合通信与通信组

状态：2026-11-17 修复后重新验收通过。实际范围为 D：动态集合通信、共享外部流与重复规划元信息。详见 [修复报告](../../../docs/inference/ae_repair.md)，总证据 `simulation/tests/2026-11-17_19-29-46/`；历史记录保留。

## 组成

| 文件 | 职责 |
| --- | --- |
| `planner.py` | SimCCL 规划库（`libsimccl_plan.so`，ABI v1）的 ctypes 适配；结构体尺寸与 ABI 校验；`CollectivePlan` |
| `collectives.py` | 通信域→规划形状、局部 rank→GPU、全局操作/流/tag、分块依赖门控、按操作完成与事件记录 |

## 关键约定

- 规划形状：`ranks=域大小`，按节点统计 `gpus_per_node`；同节点（或单节点多 GPU）用 TP 组，跨节点且每节点 1 GPU 用 DP 组；跨节点且每节点多 GPU 直接拒绝。
- 流依赖：只把 `parent_flow_id`（分块顺序）作为调度边；`prev`（环形数据前驱）只记录不门控，否则 4 rank 环会死锁。
- 全局身份：操作 id、流号、原生 tag 由同一计数器分配，跨实例唯一；`flow_start` 可让出区间给 KV 流；tag 限制 31 位。
- 完成语义：操作的全部流完成才算完成，完成时刻取最后一条流；不等全网排空。操作间依赖用 `deps=` 表达。

## 边界

- 不复制 SimCCL 算法；不按每个操作启动独立进程。
- 不建模包级协议、拥塞控制或 NCCL 协议开销。
- 不包含请求、KV 对象与容量账本（F/G）。

接口与限制详见 `simulation/docs/inference/interfaces.md` 第 9 节。
