<p align="left">
    中文&nbsp ｜ &nbsp<a href="README.md">English</a>
</p>

# SimAI

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![NSDI'25](https://img.shields.io/badge/NSDI'25-SimAI-blue.svg)](https://ennanzhai.github.io/pub/nsdi25spring-simai.pdf)

# 最新动态

### 近期更新

- [2026/08] **SimAI 1.7 正式发布！** 主要更新：
  - [SimCCL](https://github.com/aliyun/SimCCL)：更新到NCCL v2.30，与SimAI主仓库解耦，可独立生成flowmodel用于离线分析。

- [2026/04] **SimAI 1.6 正式发布！** 主要更新：
  - 推理仿真 GPU 显存建模（参数计数与 KV Cache 管理）。
  - Decode 耗时线性插值估算（替代最近邻查找）。
  - PD 分离内存规划（Prefill/Decode 独立预算）。

- [2025/12] **SimAI 1.5 正式发布！** 本版本新增对多请求**推理**工作负载的端到端仿真支持，主要特性包括：

  - **高级推理仿真：** 支持 Prefill/Decode 分离等复杂场景建模。
  - **主流模型支持：** 新增 DeepSeek、Qwen3Moe 和 Qwen3Next 模型。详见 [AICB README](./aicb/README.md)。
  - **请求调度：** 请求调度组件基于微软 [Vidur](https://github.com/microsoft/vidur) 适配，详见 [Vidur-Alibabacloud README](./vidur-alibabacloud/README_CN.md)。

- [2025/11] [AICB](https://github.com/aliyun/aicb/tree/master) 新增对 **DeepSeek**、**Qwen3-MoE** 和 **Qwen3-Next** 的 **prefill/decode** 推理工作负载生成支持。

- [2025/09] [AICB](https://github.com/aliyun/aicb/tree/master) 新增 DeepSeek 训练工作负载生成支持。感谢 [@parthpower](https://github.com/parthpower) 的贡献。

- [2025/06] SimCCL 代码首次在 [SimCCL](https://github.com/aliyun/SimAI/tree/SimCCL) 分支发布，后续将在独立仓库正式开源。

**欢迎社区贡献！** 如有想法，欢迎提交 Issue 讨论或发起 Pull Request。

<div align="center">
🎯 <b>活动与社区</b> 🎯

### 📅 即将举办

| 日期 | 活动 | 地点 | 内容 | 形式 |
|:----:|:----- |:-------- |:------- |:----:|
| --   |       |          |         |      |

### 🌟 往期活动

| 日期             | 活动                                                                     | 地点                    | 内容                                                     | 形式          |
|:----------------:|:------------------------------------------------------------------------ |:----------------------- |:-------------------------------------------------------- |:-------------:|
| Aug 14, 2026      | SimAI 1.7                                                                | 🌐 线上                 | SimAI 1.7 正式发布                                       | 💻 线上发布   |
| Apr 23, 2026     | SimAI 1.6                                                                | 🌐 线上                 | SimAI 1.6 正式发布                                       | 💻 线上发布   |
| Dec 30, 2025     | SimAI 1.5                                                                | 🌐 线上                 | SimAI 1.5 正式发布                                       | 💻 线上发布   |
| Jun 4, 2025      | SimAI 社区第一届研讨会                                                   | 📍 北京大学             | 三场社区贡献者演讲                                       | 🎓 线下       |
| May 24, 2025     | 第 28 届 Chinasys 研讨会                                                 | 📍 重庆大学             | SimAI 受邀演讲                                           | 🎓 线下       |
| Dec 27, 2024     | SimAI 技术分享                                                           | 📍 北京航空航天大学     | SimAI 技术分享与交流                                     | 🎓 线下       |
| Dec 6, 2024      | 香港科技大学技术研讨会                                                   | 📍 香港科技大学（广州） | SimAI 技术分享与交流                                     | 🎓 线下       |
| Dec 5, 2024      | [Bench'24 会议](https://mp.weixin.qq.com/s/STic_E12xMhZRxhzK9wRnw)      | 📍 广州                 | SimAI 教程与深度技术专场                                 | 🎓 线下       |
| Nov 26, 2024     | SimAI 社区直播                                                           | 🌐 线上                 | 互动技术交流与演示（400+ 参与者）                        | 💻 线上发布   |
| Nov 15, 2024     | 技术研讨会                                                               | 📍 千岛湖               | SimAI 线下技术交流                                       | 🎯 线下       |
| Oct 18, 2024     | 嘉宾讲座                                                                 | 📍 复旦大学             | SimAI 教程与公开课                                       | 🎓 线下       |
| Sept 24-26, 2024 | CCF HPC China 2024                                                       | 📍 武汉                 | SimAI 介绍与技术报告                                     | 🎤 会议       |

</div>

---

## 文档

参阅[构建与运行](docs/CN/getting_started/installation.md)、[请求级架构](docs/inference/architecture.md)和[调度回归](tests/README.md)。

---

# 目录

- [SimAI 概述](#simai-概述)
  - [简介](#简介)
  - [组件](#组件)
  - [应用场景](#应用场景)
  - [引用](#引用)
- [快速开始](#快速开始)

# SimAI 概述

## 简介

**SimAI** 是业界首个全栈高精度 AI 大规模**推理**与**训练**模拟器（**Sim**ulator for **AI**）。它对 LLM 训练全流程进行详细建模和仿真，涵盖框架、集合通信、网络层等，提供端到端的性能数据，帮助研究人员：

- 分析推理/训练过程细节
- 评估特定条件下 AI 任务的耗时
- 评估各类算法优化带来的 E2E 性能收益，包括：
  - 框架参数配置
  - 集合通信算法
  - NCCL 环境变量
  - 网络传输协议
  - 拥塞控制算法
  - 自适应路由算法
  - 扩展/集合网络拓扑调整
  - ……

## 组件

当前检出包含 Python 请求级仿真器、AstraSim flowSim 引擎、锁定版本的 ns-3 RDMA 协议栈和随仓 SimCCL 规划器。发布历史中的其他 SimAI 工作流见[上游 SimAI 仓库](https://github.com/aliyun/SimAI)。

## 应用场景

| 后端 | 建模粒度 |
|---|---|
| [flowSim](docs/flowsim_backend.md) | 按流推进，模拟集合通信与 KV 流的带宽共享。 |
| [ns-3](astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/README.md) | 按包模拟 RDMA、ECMP、交换机排队和优先级组。 |

两个后端使用同一请求级 CLI。P/D 绑定支持固定、轮询、最少负载和窗口联合绑定。逐层 KV 支持就绪直发、EDF 和 P-FFLS。

## 引用

SimAI 论文已被 NSDI'25 Spring 接收，详情请参阅：

*SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision.*

[[pdf](https://ennanzhai.github.io/pub/nsdi25spring-simai.pdf)] / [[slides](./docs/SimAI_Intro_Online.pdf)] / [[video](https://n.dingtalk.com/dingding/live-room/index.html?roomId=OF5BkBUXVxmgsK7x&liveUuid=305736cd-aa70-498b-8003-2b471a53decd)]

欢迎基于 SimAI 开展创新研究和功能扩展。欢迎加入社区群或通过邮件联系我们交流，我们可提供技术支持。

# 快速开始

1. [初始化锁定依赖并构建 flowSim 与 ns-3](docs/CN/getting_started/installation.md)。
2. [使用两个后端运行同一个 P/D 场景](docs/CN/getting_started/quickstart.md)。
3. [运行调度回归](tests/README.md)，验证绑定、KV 门控、OOM、超时和双后端行为。

单独分析集合通信流时，参见 [SimCCL 文档](SimCCL/README.md)。

# 致谢

衷心感谢以下人员和机构对本项目的贡献：

<!-- keep-english: contributor names and affiliations must remain in English -->
- TianHao Fu (Peking University) and [TELOS-syslab](https://github.com/TELOS-syslab/)
- Parth Parikh (KEYSIGHT)
- Sarah-Michelle Hammer & Ziyi Wang (TU-Berlin)
- Xinyue Li (BUPT)
- Tong Chen (Zhejiang University)
- Ming Wang (BUPT)
- Tao Jiang (Institute of Computing Technology, Chinese Academy of Sciences)

……以及众多来自社区的个人贡献者（详见 [Contributors to aliyun/SimAI](https://github.com/aliyun/SimAI/graphs/contributors)）。

同时感谢 Chenning Li（MIT CSAIL）发起了将 SimAI 集成到 [M4](https://github.com/netiken/m4) 的合作——M4 是一个新型创新模拟器。

**本项目持续欢迎更多贡献与建议。**

# 贡献指南

欢迎参与贡献！开始前请阅读以下指引：

| | |
|---|---|
| [贡献指南](./CONTRIBUTING.zh-CN.md) | 如何提交 Issue 和 Pull Request |
| [安全政策](./SECURITY_CN.md) | 如何报告安全漏洞 |
| [行为准则](./CODE_OF_CONDUCT_CN.md) | 社区行为规范 |
| [更新日志](./CHANGELOG_CN.md) | v1.5 起的版本历史 |

# 联系我们

如有任何问题，欢迎发送邮件至：Gang Lu（yunding.lg@alibaba-inc.com）、Feiyang Xue（xuefeiyang.xfy@alibaba-inc.com）或 Qingxu Li（qingxu.lqx@alibaba-inc.com）。

欢迎加入 SimAI 社区交流群，左侧为钉钉群，右侧为微信群。

<div style="display: flex; justify-content: flex-start; align-items: center; gap: 20px; margin-left: 20px;">
    <img src="./docs/images/simai_dingtalk.jpg" alt="SimAI 钉钉群" style="width: 300px; height: auto;">
    <img src="./docs/images/simai_wechat.jpeg" alt="SimAI 微信群" style="width: 300px; height: auto;">
</div>
