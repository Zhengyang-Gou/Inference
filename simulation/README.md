<p align="left">
    <a href="README_CN.md">中文</a>&nbsp ｜ &nbspEnglish
</p>

# SimAI

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![NSDI'25](https://img.shields.io/badge/NSDI'25-SimAI-blue.svg)](https://ennanzhai.github.io/pub/nsdi25spring-simai.pdf)

# Latest News

### Recent Updates

- [2026/09] SimAI-CLEM -- Support for running large-scale CCL with a small number of GPUs for performance diagnosis and tuning. For detailed instructions on running SimAI-CLEM, please refer to [https://github.com/aliyun/SimAI-CLEM](https://github.com/aliyun/SimAI-CLEM). The SimAI-CLEM code is divided into the following two parts:
  - The first part is located at https://github.com/aliyun/ns-3-alibabacloud/tree/dev/clem, which contains the incremental development for ns-3.
  - The second part is in SimAI-CLEM, which contains the adaptation for CCL to support running large-scale CCL with a small number of GPUs.

- [2026/08] **SimAI 1.7 Released!** Key updates:
  - [SimCCL](https://github.com/aliyun/SimCCL): Updated to NCCL v2.30, decoupled from the SimAI main repository, and able to generate the flow model standalone for offline analysis.

- [2026/04] **SimAI 1.6 Released!** Key updates:
  - GPU memory modeling for inference simulation (parameter counting & KV cache).
  - Linear interpolation for decode time estimation (replacing nearest-neighbor).
  - Prefill-Decode Disaggregation memory planning (independent budgets for Prefill/Decode).

- [2025/12] **SimAI 1.5 Released!** This release brings end-to-end simulation for multi-request **inference** workloads. Key features include:

  - **Advanced Inference Simulation:** Model complex scenarios with Prefill/Decode separation.
  - **Modern Model Support:** Now includes DeepSeek, Qwen3Moe and Qwen3Next. See [AICB's README](./aicb/README.md) for more detailed information.
  - **Request Scheduling:** Request scheduling is now handled by a component adapted from Microsoft's [Vidur](https://github.com/microsoft/vidur). See [Vidur-Alibabacloud's README](./vidur-alibabacloud/README.md) for more detailed information.

- [2025/11] [AICB](https://github.com/aliyun/aicb/tree/master) now supports generating **prefill/decode** inference workloads for **DeepSeek**, **Qwen3-MoE** and **Qwen3-Next**.

- [2025/09] [AICB](https://github.com/aliyun/aicb/tree/master) now supports generating training workloads for DeepSeek. Thanks to [@parthpower](https://github.com/parthpower) for this contribution.

- [2025/06] The code of SimCCL is first released in the branch [SimCCL](https://github.com/aliyun/SimAI/tree/SimCCL) and will be released in SimCCL repository soon.

**We warmly welcome contributions from the community!** If you are interested in helping shape the future of SimAI, please feel free to open an issue to discuss your ideas or submit a pull request.


<div align="center">
🎯 <b>Events & Community Engagement</b> 🎯

### 📅 Upcoming Events

| Date | Event | Location | Content | Type |
|:----:|:----- |:-------- |:------- |:----:|
| --   |       |          |         |      |

### 🌟 Past Events

| Date             | Event                                                                    | Location                | Content                                                  | Type          |
|:----------------:|:------------------------------------------------------------------------ |:----------------------- |:-------------------------------------------------------- |:-------------:|
| Aug 14, 2026     | SimAI 1.7                                                                | 🌐 Online               | The release of SimAI 1.7                                 | 💻 Virtual    |
| Apr 23, 2026     | SimAI 1.6                                                                | 🌐 Online               | The release of SimAI 1.6                                 | 💻 Virtual    |
| Dec 30, 2025     | SimAI 1.5                                                                | 🌐 Online               | The release of SimAI 1.5                                 | 💻 Virtual    |
| Jun 4, 2025      | The first workshop of the SimAI community                                | 📍 Peking University    | Three talks from community contributors                  | 🎓 On-site    |
| May 24, 2025     | The 28th Chinasys workshop                                               | 📍 Chongqing University | An invited talk about SimAI                              | 🎓 On-site    |
| Dec 27, 2024     | SimAI Technical Presentation                                             | 📍 Beihang University   | SimAI Technical Sharing & Discussion                     | 🎓 On-site    |
| Dec 6, 2024      | HKUST Technical Workshop                                                 | 📍 HKUST(GZ)            | SimAI Technical Sharing & Discussion                     | 🎓 On-site    |
| Dec 5, 2024      | [Bench'24 Conference](https://mp.weixin.qq.com/s/STic_E12xMhZRxhzK9wRnw) | 📍 Guangzhou            | SimAI Tutorial & Deep-dive Session                       | 🎓 On-site    |
| Nov 26, 2024     | SimAI Community Live Stream                                              | 🌐 Online               | Interactive Technical Discussion & Demo (400+ Attendees) | 💻 Virtual    |
| Nov 15, 2024     | Technical Workshop                                                       | 📍 Thousand Island Lake | SimAI Offline Technical Exchange                         | 🎯 On-site    |
| Oct 18, 2024     | Guest Lecture                                                            | 📍 Fudan University     | SimAI Tutorial & Public Course                           | 🎓 On-site    |
| Sept 24-26, 2024 | CCF HPC China 2024                                                       | 📍 Wuhan                | SimAI Introduction & Technical Presentation              | 🎤 Conference |

</div>

---

## Documentation

See [build and run instructions](docs/getting_started/installation.md), the [request-level architecture](docs/inference/architecture.md), and the [scheduling regression](tests/README.md).

---

# Table of Contents

- [SimAI Overview](#simai-overview)
  - [Introduction](#introduction)
  - [Components](#components)
  - [Scenario](#scenario)
  - [Citation](#citation)
- [Quick Start](#quick-start)

# SimAI Overview

## Introduction

**SimAI** is the industry's first full-stack, high-precision **Sim**ulator for **AI** large-scale **inference** and **training**. It provides detailed modeling and simulation of the entire LLM training process, encompassing framework, collective communication, network layers, and more. This comprehensive approach offers end-to-end performance data, enabling researchers to:

- Analyze inference/training process details
- Evaluate the time consumption of AI tasks under specific conditions
- Evaluate E2E performance gains from various algorithmic optimizations including:
  - Framework parameters settings
  - Collective communication algorithms
  - NCCL environment variables
  - Network transmission protocols
  - Congestion control algorithms
  - Adaptive routing algorithms
  - Scale-up/out network topology modifications
  - ...

## Components

This checkout combines the Python request-level simulator with the AstraSim flowSim engine, the pinned ns-3 RDMA stack and the bundled SimCCL planner. The [upstream SimAI repository](https://github.com/aliyun/SimAI) documents the other SimAI workflows described in the release notes.

## Scenario

| Backend | Modeling |
|---|---|
| [flowSim](docs/flowsim_backend.md) | Flow-level progression and bandwidth sharing for collective and KV traffic. |
| [ns-3](astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/README.md) | Packet-level RDMA with ECMP, switch queues and priority groups. |

Both backends run the same request-level CLI. Scenarios can use fixed, rank round-robin, least-loaded or window-joint P/D binding. Layer-ready KV can be submitted immediately, or use EDF or P-FFLS.

## Citation

SimAI work has been accepted by NSDI'25 Spring, for more details, please refer to our paper below:

*SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision.*

[[pdf](https://ennanzhai.github.io/pub/nsdi25spring-simai.pdf)] / [[slides](./docs/SimAI_Intro_Online.pdf)] / [[video](https://n.dingtalk.com/dingding/live-room/index.html?roomId=OF5BkBUXVxmgsK7x&liveUuid=305736cd-aa70-498b-8003-2b471a53decd)]

We encourage innovative research and extensions based on SimAI. Welcome to join our community group or reach out via email for discussion. We may provide technical support.

# Quick Start

1. [Initialize the pinned dependency and build flowSim and ns-3](docs/getting_started/installation.md).
2. [Run the same P/D scenario on both backends](docs/getting_started/quickstart.md).
3. [Run the scheduling regression](tests/README.md) to check binding, KV gating, OOM, timeout and dual-backend behavior.

For standalone collective-flow analysis, see the [SimCCL documentation](SimCCL/README.md).

# Acknowledgments

A huge thanks to the following people and organizations who have contributed to this project:

- TianHao Fu (Peking University) and [TELOS-syslab](https://github.com/TELOS-syslab/)
- Parth Parikh (KEYSIGHT)
- Sarah-Michelle Hammer & Ziyi Wang (TU-Berlin)
- Xinyue Li (BUPT)
- Tong Chen (Zhejiang University)
- Ming Wang (BUPT)
- Tao Jiang (Institute of Computing Technology, Chinese Academy of Sciences)

...and many other individual contributors from the community (See the [Contributors to aliyun/SimAI](https://github.com/aliyun/SimAI/graphs/contributors)).

We also thank Chenning Li (MIT CSAIL) who initiated the cooperation on integrating SimAI into [M4](https://github.com/netiken/m4), a new, innovative simulator.

**This project still welcomes more contributions and suggestions.**

# Contributing

We welcome all contributions! Please read the following guides before getting started:

| | |
|---|---|
| [Contributing Guide](./CONTRIBUTING.md) | How to submit issues and pull requests |
| [Security Policy](./SECURITY.md) | How to report security vulnerabilities |
| [Code of Conduct](./CODE_OF_CONDUCT.md) | Our community standards |
| [Changelog](./CHANGELOG.md) | Version history from v1.5 onwards |

# Contact us

Please email Gang Lu (yunding.lg@alibaba-inc.com), Feiyang Xue (xuefeiyang.xfy@alibaba-inc.com) or Qingxu Li (qingxu.lqx@alibaba-inc.com) if you have any questions.

Welcome to join the SimAI community chat groups, with the DingTalk group on the left and the WeChat group on the right.

<div style="display: flex; justify-content: flex-start; align-items: center; gap: 20px; margin-left: 20px;">
    <img src="./docs/images/simai_dingtalk.jpg" alt="SimAI DingTalk" style="width: 300px; height: auto;">
    <img src="./docs/images/simai_wechat.jpeg" alt="SimAI WeChat" style="width: 300px; height: auto;">
</div>
