# 计算性能数据

- `linear-synthetic.json` 提供可手算的依赖测试数据（仅用于 Stage A/C/K 单元测试），Attention 为 1000 ns + 250 ns/token，MLP 为 2000 ns + 500 ns/token。
- `qwen3-235b-a800-bf16.json` 是 A800 实测 `MeasuredComputeProfile`，全部来自单张 NVIDIA A800-SXM4-80GB（SM80，PyTorch 2.12.1 + CUDA 13.0）的 BF16 TP1 CUDA-event 实测中位数。核心 1D 与批量表来自 [稳频超精细测量](../../tests/2026-11-24_14-33-46/results/measurements_ultrafine.json)，分块 Prefill、多档 EP 与辅助算子表来自 [全量测量](../../tests/2026-11-24_14-20-14/results/measurements_full.json)。
- `qwen3-235b-h800-bf16.json` 是 Qwen3 64 GPU 场景的默认 `MeasuredComputeProfile`，与 `qwen3-235b-a800-bf16.json` 同构，来自单张 NVIDIA H800 PCIe（SM90，80GB HBM2e，350W，PyTorch 2.12.1 + CUDA 13.0）的 BF16 TP1 稳频 CUDA-event 实测中位数（实测峰值 548.51 TFLOP/s BF16、1.676 TB/s HBM）。完整原始测量归档于 [H800 全量与超精细测量](../../tests/2026-11-26_23-06-51/)。
  - 上述两个 Qwen3 实测 profile 均包含：
    - 一维核心表：`attention_prefill`（1～65,536，103 点）、`attention_decode`（1～131,072，93 点）、`experts`（EP32，1～32,768，140 点）。
    - `batched_decode_2d`：按 `batch_size`（1～128）与单 rank 批内平均 `context_tokens`（128～131,072，均值舍入到整 token）做双线性插值。上下文低于 128 时按下界夹紧，超出二维表时按各请求的一维 Attention 代价求和。历史填充口径可用 `--decode-batch-context max` 重放。
    - `batched_prefill_2d`：按 `batch_size`（1～8）与等效 `seq_len`（128～4,096）双线性插值；长度低于 128 时与 `attention_prefill[bs]` 间平滑插值。
    - `chunked_prefill_2d`：按 `chunk_len`（128～8,192）与 `prefix_len`（0～49,152）双线性插值；带前缀且分块长度低于 128 的尾块在 `(1, attention_decode[prefix+1])` 与二维最小分块点间平滑插值。
    - `experts_by_local_count`：按每 rank 本地专家数（1、2、8、16、32、64，叠加默认 EP32=4）选表，支持 EP2～EP128 任意部署。
    - 辅助算子表：`embedding`、`post_norm_and_router`、`ep_combine_post` 与 `lm_head`，均为按 token 数升序的实测曲线。
- `deepseek-v3-a800-bf16.json` 来自单张 NVIDIA A800-SXM4-80GB 的 DeepSeek-V3-671B BF16 实测（未吸收 MLA Prefill、矩阵吸收 MLA Decode、EP32 路由专家），完整测量见 [A800 DeepSeek-V3 测量](../../tests/2026-11-24_14-44-56/results/measurements_deepseek_v3.json)。
- `deepseek-v3-h800-bf16.json` 来自单张 NVIDIA H800 PCIe 的 DeepSeek-V3-671B BF16 实测（含未吸收 MLA Prefill、矩阵吸收 MLA Decode、2D Batched Decode、EP4～EP256 路由专家及辅助算子曲线），完整测量见 [H800 DeepSeek-V3 测量](../../tests/2026-11-26_23-06-51/deepseek_v3/measurements_deepseek_v3.json)。
- Qwen3 场景在 `run.compute_profile` 指定默认 profile，CLI 的 `--profile` 可覆盖。所有计算数据均不含网络通信，通信由 flowSim 或 ns-3 单独仿真。

数据清单见 [manifest.json](../manifest.json)。
