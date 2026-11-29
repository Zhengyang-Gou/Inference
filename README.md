# Inference

面向大模型 Prefill–Decode 分离推理的调度研究，重点是 P/D 联合绑定、逐层 KV 传输、集合通信竞争与请求级 SLO 达标完成吞吐。

`Inference/main` 管理 `simulation/` 的仿真源码、配置、依赖、可复用测试及开发文档。当前基于阿里云 SimAI 提交 `a57d765`，支持 flowSim 和 ns-3 网络后端，提供固定、轮询、最少负载和窗口联合 P/D 绑定，支持逐层与整块 KV 传输及 EDF、P-FFLS 调度。SimCCL 的当前源码及在线计划器改动随仓库维护。

## 源码与实验

| 位置 | 用途 |
| --- | --- |
| `s223:/home/s223/m0nesy/Inference` | 统一 Git 主仓库，承担开发、构建和实验 |
| [构建与运行](simulation/docs/CN/getting_started/installation.md) | flowSim 与 ns-3 构建和快速开始 |
| [调度回归](simulation/tests/README.md) | 可从检出直接运行的双后端回归 |
| [推理仿真开发导航](simulation/docs/inference/README.md) | 模块职责、验收状态和阶段证据 |
| [开发与测试约定](AGENTS.md) | 环境、构建和测试记录要求 |

检出 `main` 后，从仓库根目录初始化固定版本的上游依赖。

```bash
git submodule update --init --recursive
```

在 `s223` 上复用 `simai` 环境。构建与运行记录都放在远端 `simulation/tests/YYYY-MM-DD_HH-mm-ss/`，按 Asia/Shanghai 的实际启动时刻建目录。日志、摘要和原始结果保留在该目录。

## 本地资料

- 调度研究方案、方案图和参考资料在本地 `Inference/design/`，由本机 Git 管理。
- 实验报告和引用的图表在本地 `Inference/experiments/`，由本机 Git 管理。
- 原始运行记录保存在服务器的时间戳目录。该目录由 Git 忽略，供回溯和复现使用。
