# 目录约定

本地根目录：`C:\m0nesy\Inference\simulation`。远端根目录：`/home/s223/m0nesy/Inference/simulation`。源码和文档保持同步；开发、构建、调试、测试与仿真实验通过 `ssh m0nesy` 在现有 `simai` 环境中完成。

```text
simulation/
├── pyproject.toml
├── src/inference_sim/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── contracts.py
│   ├── bridge/
│   ├── cluster/
│   ├── execution/
│   ├── communication/
│   ├── requests/
│   ├── kv/
│   ├── resources/
│   ├── network/
│   ├── prediction/
│   ├── scheduling/
│   │   ├── kv/
│   │   └── binding/
│   └── metrics/
├── configs/
│   ├── models/
│   ├── deployments/
│   ├── topologies/
│   ├── workloads/
│   ├── slos/
│   ├── policies/
│   └── scenarios/
├── profiles/
│   ├── compute/
│   ├── communication/
│   └── manifest.json
├── docs/inference/
│   ├── README.md
│   ├── architecture.md
│   ├── directory_layout.md
│   ├── interfaces.md
│   ├── implementation_plan.md
│   ├── development_rules.md
│   └── validation.md
├── tests/
│   ├── README.md
│   └── YYYY-MM-DD_HH-mm-ss/          # 仅在实际运行时创建
│       ├── meta.json
│       ├── summary.json
│       ├── source_manifest.json
│       ├── scripts/
│       ├── inputs/
│       ├── logs/
│       ├── results/
│       └── build/
└── astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/
    └── bridge/
        ├── README.md
        ├── api.h
        └── api.cc
```

`src/inference_sim/` 中 A 阶段模块（`config.py`、`contracts.py`、`metrics/`）、B 阶段模块（`bridge/`）、C 阶段模块（`cluster/`）、D 阶段模块（`communication/`）、E 阶段模块（`execution/`）、F 阶段模块（`kv/`、`resources/`）、G 阶段模块（`requests/`、`__main__.py`）与 H 阶段模块（`network/`）已实现并验收；C++ `flowsim/bridge/` 已提供 ABI v1（含只读链路观测）并接入 CMake 目标 `FlowSimBridge`；`prediction/`、`scheduling/` 已实现 I～K 的预测、KV 调度和窗口式联合绑定，L 的原始实验位于 tests/。`configs/` 现有 6 类模板与 3 个场景，除模型结构取自公开模型卡外均标记为 synthetic/assumed。`profiles/compute/` 只有一份合成计算 profile，明确不含通信分量。

## 保留的上游目录

`vidur-alibabacloud/`、`SimCCL/`、`aicb/`、`ns-3-alibabacloud/`、`SimAI-CLEM/`、`example/` 及现有 AstraSim/flowSim 源码保留。后续在 Vidur 中添加必要接入点，自有策略集中在本项目源码包中。`scripts/` 保留现有构建与应用入口。

`astra-sim-alibabacloud/build/simai_flowsim/CMakeLists.txt` 为上游布局下的构建配置源码；真正的构建产物统一输出到本次测试时间目录的 `build/`。

## 文件放置规则

- 自有功能与策略放 `src/inference_sim/`；C++ 导出与桥接放 flowSim 的 `bridge/`。
- 公共模板放 `configs/`，性能数据放 `profiles/` 并登记来源；本次临时输入和原始结果进入时间目录。
- 测试脚本、输入快照、日志、结果和构建产物全部进入真实启动时刻的测试目录，不创建字面量 `YYYY-MM-DD_HH-mm-ss/`。
- 既有时间目录保持原样；新测试采用示例布局。本地只同步源码、文档和必要的小型记录。
- 根目录的研究方案、论文和 `assets/` 保留，不迁移或恢复旧实现。
