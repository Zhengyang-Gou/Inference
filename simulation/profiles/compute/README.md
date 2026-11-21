# 计算性能数据

- `linear-synthetic.json` 提供可手算的依赖测试数据，Attention 为 1000 ns + 250 ns/token，MLP 为 2000 ns + 500 ns/token。
- `qwen3-235b-a5000-bf16.json` 来自 RTX A5000 的 BF16 算子实测。Prefill Attention 按 prompt 长度查询，单 token Decode Attention 按包含当前 token 的上下文长度查询，专家 MLP 按最忙 rank 上的专家分配次数查询。表内使用线性插值。覆盖 Prefill 1～32,768 token、Decode 上下文 1～65,536 token、专家分配 1～8,192 次。超过测量区间的参数会提示错误。
- `vidur-h20-analytical.json` 是当前 Qwen3 场景的默认计算模型。复用 [Vidur 通用 AICB H20 经验公式](../../vidur-alibabacloud/vidur/execution_time_predictor/sklearn_execution_time_predictor.py)，Attention 按每个 rank 的实际组批计费，专家段按最忙 rank 的专家分配次数代入上游 dense MLP 公式。公式直接计算，包含对原生预测表范围以外输入的外推，缺少 Qwen3 EP32 的 H20 专家算子实测校准。
- Qwen3 场景在 `run.compute_profile` 指定默认 profile。CLI 的 `--profile` 可以覆盖该路径。计算数据均排除通信时间，网络由 flowSim 单独计费。

来源、适用条件和验收记录见 [数据清单](../manifest.json) 和 [计算校准报告](../../tests/2026-11-18_14-24-11/report.md)。
