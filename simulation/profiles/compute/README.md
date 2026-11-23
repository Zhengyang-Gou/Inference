# 计算性能数据

- `linear-synthetic.json` 提供可手算的依赖测试数据，Attention 为 1000 ns + 250 ns/token，MLP 为 2000 ns + 500 ns/token。
- `qwen3-235b-a5000-bf16.json` 来自 RTX A5000 的 BF16 算子实测。Prefill Attention 按 prompt 长度查询，单 token Decode Attention 按包含当前 token 的上下文长度查询，专家 MLP 按最忙 rank 上的专家分配次数查询。表内使用线性插值。覆盖 Prefill 1～32,768 token、Decode 上下文 1～65,536 token、专家分配 1～8,192 次。超过测量区间的参数会提示错误。
- `qwen3-235b-h20-bf16.json` 是 Qwen3 64 GPU 场景的默认 `MeasuredComputeProfile`。来源标为 `hardware_calibrated`，使用 H20 96 GB 的 BF16 稠密峰值 148 TFLOP/s 和 HBM 峰值 4.0 TB/s。[H20 规格](https://www.jygpu.com/article/707.html) · [MegaScale-Infer 表 3](https://arxiv.org/html/2504.02263v1#S4.T3) · [Qwen3 模型配置](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json)
  - 每个算子取 `max(FLOPs / 算力, HBM 字节 / 带宽)` 并向上取整到纳秒。每个 Attention rank 的 QKV 投影和输出投影分别按整批计费。Attention 核心按每个请求的因果查询对和实际 KV 长度计费，包含 chunked Prefill 的已缓存前缀和 Decode 的当前 token。
  - 专家 MLP 按各 rank 的分配次数计算 gate/up 和 down 投影 FLOPs，按该轮触达的不同专家计算权重字节，取最慢 rank 的时间。相同专家在同一轮的多次分配共享权重读取。
  - 这是使用规格峰值和理想算子内复用的解析估计。模型假设权重从 HBM 读取，未单独估算 kernel launch、归一化、RoPE、softmax 或 SwiGLU 逐元素开销。旧 `vidur-h20` 快照应配合原运行的源码版本复现。
- Qwen3 场景在 `run.compute_profile` 指定默认 profile。CLI 的 `--profile` 可以覆盖该路径。计算数据均排除通信时间，网络由 flowSim 单独计费。

来源、适用条件和验收记录见 [数据清单](../manifest.json) 和 [计算校准报告](../../tests/2026-11-18_14-24-11/report.md)。
