# Inference

面向大模型 Prefill–Decode 分离推理的调度研究，重点是 P/D 联合绑定、逐层 KV 传输、集合通信竞争与请求级 SLO 达标完成吞吐。

`Inference/main` 管理研究文档和 `simulation/` 仿真源码。当前基于阿里云 SimAI 提交 `a57d765`，使用 flowSim 和轻量 SLO KV 调度。SimCCL 的当前源码及在线计划器改动随仓库维护。

## 源码与实验

| 位置 | 用途 |
| --- | --- |
| `s223:/home/s223/m0nesy/Inference` | 统一 Git 主仓库，承担开发、构建和实验 |
| [SimAI 中文说明](simulation/README_CN.md) | 上游使用入口 |
| [推理仿真开发导航](simulation/docs/inference/README.md) | 模块职责、验收状态和阶段证据 |
| [开发与测试约定](AGENTS.md) | 环境、构建和测试记录要求 |

检出 `main` 后，从仓库根目录初始化固定版本的上游依赖。

```bash
git submodule update --init --recursive
```

在 `s223` 上复用 `simai` 环境。构建与运行记录都放在远端 `simulation/tests/YYYY-MM-DD_HH-mm-ss/`，按 Asia/Shanghai 的实际启动时刻建目录。日志、摘要和原始结果保留在该目录。

## 研究资料

| 文件 | 用途 |
| --- | --- |
| [联合调度框架说明](joint_scheduling_explanation.md) | P/D 选择、SLO 定义、容量约束与 KV 调度机制 |
| [分层 KV 缓存设想](初步想法.md) | P/D 本地保留与共享 Cache 的后续扩展讨论 |
| [多轮分离推理论文](2602.14516v2.pdf) | Efficient Multi-round LLM Inference over Disaggregated Serving，AMPD 参考论文 |
| [参考拓扑图](assets/04_research_topology.png) | 研究部署与拓扑参考 |

`assets/01_*` 至 `assets/03_*` 是联合调度说明引用的架构、逐层 KV 调度和资源生命周期图。
