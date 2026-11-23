# 指标与记录

本模块负责请求与网络运行记录、预测误差和验收用例对账。

## 已实现

| 模块 | 职责 | 关键约束 |
| --- | --- | --- |
| `eventlog.py` | 只追加事件日志、`TickGuard`、`validate()`、JSONL 往返 | 时间不回退、seq 稠密、因果在前、每请求一个终止事件 |
| `checklist.py` | 计划/执行用例对账 | `planned = executed + not_executed`、`executed = passed + failed + skipped`；未记录不算跳过；预期诊断码不符即降级 |
| `runinfo.py` | `meta.json`：时间、环境、命令与退出码、输入哈希、种子 | 墙钟与仿真时间分列；时间使用 Asia/Shanghai（UTC+08:00） |
| `source_manifest.py` | git HEAD、工作区状态、子模块、逐文件哈希 | HEAD 不能替代脏工作区身份 |
| `summary.py` | 汇总、真实计数、不变量、结论与限制 | 对账不一致或适用不变量失败时自动降级状态 |
| `run_artifacts.py` | 逐请求、逐 token、事件与预测误差 | 与仿真入口使用相同的输出契约 |
| `moe_traffic.py` | Stage M 逐流或聚合链路记录 | 口径由本次记录模式确定 |

## 边界

- 指标模块只观察，不修改仿真状态，也不参与调度因果。
- A 阶段没有运行时，`summary.json` 的 `run.simulated_time_ns` 为 `null` 并注明原因；请求/流/回调/资源不变量标记 `applicable=false` 并写明归属阶段，不用 0 冒充通过。
- 指标口径见 [验收要求](../../../docs/inference/validation.md)。

## 证据

A 的记录样例与独立复算见 `simulation/tests/2026-11-17_20-23-10/`：`results/event_log_recording.jsonl`、`results/event_log_tick_order.jsonl`、`results/independent_check.json`。
