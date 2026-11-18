# Qwen3-235B-A22B 计算校准与 Attention DP32

Prefill 和 Decode 各占 32 张 GPU。每侧 Attention DP32 和专家 EP32 共用 32 张卡，TP=PP=1，整个拓扑合计 64 张卡。配置快照、通信域和执行记录已按这一口径验证。

## 计算校准

远程单张 RTX A5000 用 CUDA event 测量 BF16 Qwen3 形状的算子，CUDA 12.1、PyTorch 2.5.1。Attention 包含本地投影、归一化、RoPE、KV 写入和 FlashAttention GQA。专家 MLP 采用独立专家权重的 BF16 批量矩阵乘和 SiLU。运行使用随机张量。数据不含网络、请求调度、专家 Router 或完整服务引擎开销。GPU 为共享机器，记录了前后负载。

| 纯计算，中位数，单层 | 1K token 或 1K 上下文 | 16K token 或 16K 上下文 |
| --- | ---: | ---: |
| Prefill Attention | 2.563 ms | 99.763 ms |
| Prefill 专家 MLP，最忙 rank | 0.744 ms | 1.778 ms |
| Decode Attention，输出一步 | 0.292 ms | 0.346 ms |

实际测量 41 个输入形状，每个 9 个样本。35 个形状进表，另外 6 个只用于检查插值，最大相对误差为 8.03%。默认场景加载此计算数据。测量范围为 Prefill 1～32,768 token、Decode 上下文 1～65,536 token、专家分配 1～8,192 次。

## 端到端复验

- 不同 Attention rank 的两个请求同时在模拟时间 0 开始 Attention。逐段核对 1,128 个计算片段的计时和每卡互斥，预测重放与实跑一致。
- 原 1K/16K 争用负载分别完成逐层发和整块发，均完成 3 个请求和 18 个输出 token。两种模式的 KV 字节数相同。
- 接入验收 7 项通过。A～L 回归实际执行 237 个用例，全部通过。

这些值校准了 A5000 上的纯计算段。其他 GPU，以及真实部署的批处理、端口时延和专家通信行为，需要各自的性能数据。

[计算 profile](../../profiles/compute/qwen3-235b-a5000-bf16.json) · [采样摘要](../2026-11-18_14-22-43/summary.json) · [端到端验收](summary.json) · [A～L 回归](../2026-11-18_14-19-38-224908105/summary.json)
