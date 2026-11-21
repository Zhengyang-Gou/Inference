# models 输入模板

用途：模型结构、精度与 KV 几何。A 阶段模板为 `llama-3.1-8b.yaml`。

- 来源：公开模型卡（Llama-3.1-8B-Instruct），2026-11-17 读取；仅结构与 dtype，不含任何实测性能。
- 已校验：`hidden_size = num_attention_heads * head_dim`，`num_attention_heads` 是 `num_kv_heads` 的整数倍。
- 每 token KV 为 131072 字节（`2 * 32 层 * 8 KV heads * 128 * 2 字节`，未按 TP 分片）。

新增模型时同步更新 `source.reference` 并说明精度来源。模板不包含延迟或带宽数据，性能数据属于 `profiles/`。

`qwen3-235b-a22b.json` 对应 Vidur-AlibabaCloud 的 `qwen3-moe-235B`。显式的 `query_projection_size` 允许 Q 投影宽度和模型隐藏维度独立。该字段必须等于 `num_attention_heads * head_dim`，省略时继续按 `hidden_size` 校验。KV 几何使用实际的 `num_kv_heads` 和 `head_dim`。
