# slos 输入模板

用途：请求 TTFT 与 ITL 阈值。A 阶段模板为 `interactive.yaml`。

- 字段为 `ttft_ms`、`itl_ms`，均为正数毫秒；内部换算为整数纳秒（`ROUND_HALF_UP`）。
- 模板值（300 ms / 60 ms）是 assumed 占位，不是服务合同或实测结果。
- H 与 I 复用 `itl_ms`，F（TTFT）用 `ttft_ms`；`F/H/I` 的定义与适用 token 数见 [验收要求](../docs/inference/validation.md)。

阈值变更会改变 SLO 达标统计，必须与使用它的场景一同记录在测试时间目录。
