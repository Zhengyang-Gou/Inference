# 目录约定

开发、构建、调试和验证在远端 `/home/s223/m0nesy/Inference/simulation` 的 `simai` 环境执行。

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

自有模块的边界见 [架构说明](architecture.md)。`requests/` 管理 P/D 队列与请求交接，`execution/` 管理计算和逐层依赖，`kv/` 管理 KV 目录和传输块，`prediction/` 复用请求运行时进行影子仿真。计算 profile 统一放在 `profiles/compute/` 并在清单登记，通信时间由在线后端推进。

## 保留的上游目录

`vidur-alibabacloud/`、`SimCCL/`、`aicb/`、`ns-3-alibabacloud/`、`SimAI-CLEM/`、`example/` 及现有 AstraSim/flowSim 源码保留。后续在 Vidur 中添加必要接入点，自有策略集中在本项目源码包中。`scripts/` 保留现有构建与应用入口。

`astra-sim-alibabacloud/build/simai_flowsim/CMakeLists.txt` 为上游布局下的构建配置源码；真正的构建产物统一输出到本次测试时间目录的 `build/`。

## 文件放置规则

- 自有功能与策略放 `src/inference_sim/`；C++ 导出与桥接放 flowSim 的 `bridge/`。
- 公共模板放 `configs/`，性能数据放 `profiles/` 并登记来源；本次临时输入和原始结果进入时间目录。
- 测试脚本、输入快照、日志、结果和构建产物全部进入真实启动时刻的测试目录，不创建字面量 `YYYY-MM-DD_HH-mm-ss/`。
- 既有时间目录保持原样；新测试采用示例布局。本地只同步源码、文档和必要的小型记录。
- 根目录的研究方案、论文和 `assets/` 保留，不迁移或恢复旧实现。
