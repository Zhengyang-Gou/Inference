# 目录约定

开发、构建、调试和验证在远端 `/home/s223/m0nesy/Inference/simulation` 的 `simai` 环境执行。

```text
simulation/
├── pyproject.toml
├── scripts/
│   ├── build.sh
│   ├── build_flowsim.sh
│   └── generate_workload.py          # 分段泊松到达与真实长度抽样生成器
├── src/inference_sim/
│   ├── __init__.py
│   ├── __main__.py                   # CLI 入口（run / config check）
│   ├── config.py
│   ├── contracts.py
│   ├── bridge/                       # C ABI 桥接、统一时钟与带宽策略（bandwidth.py）
│   ├── cluster/                      # 集群布局与网络拓扑路由
│   ├── execution/                    # 计算 profile、逐层依赖图与执行器
│   ├── communication/                # SimCCL 与 EP All-to-All 通信规划
│   ├── requests/                     # P/D 队列、组批与请求生命周期
│   ├── kv/                           # KV 目录、预算与 1 MiB 分块传输
│   ├── resources/                    # 内存域容量账本
│   ├── network/                      # 链路观测、软预算与 KV 启动门控
│   ├── prediction/                   # 影子仿真器与时延预测
│   ├── scheduling/
│   │   ├── kv/                       # SLO 余量 KV 排序
│   │   └── binding/                  # 窗口 P/D 联合绑定与增量投影
│   └── metrics/                      # 流量汇总、产物序列化（run_artifacts.py）与清单
├── configs/
│   ├── models/
│   ├── deployments/
│   ├── topologies/
│   ├── workloads/
│   ├── slos/
│   ├── policies/
│   └── scenarios/
├── profiles/
│   ├── compute/                      # 含硬件校准 H20 profile（qwen3-235b-h20-bf16.json）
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

自有模块的四层划分与职责边界见 [架构说明](architecture.md)。`requests/` 管理 P/D 队列与请求交接，`execution/` 管理计算和逐层依赖，`kv/` 管理 KV 目录和传输块，`prediction/` 复用请求运行时进行影子仿真。计算 profile 统一放在 `profiles/compute/`（如 `qwen3-235b-h20-bf16.json`）并在 `profiles/manifest.json` 登记，通信时间由在线后端推进。

## 保留的上游目录

`vidur-alibabacloud/`、`SimCCL/`、`aicb/`、`ns-3-alibabacloud/`、`SimAI-CLEM/`、`example/` 及现有 AstraSim/flowSim 源码保留。自有策略集中在本项目 `src/inference_sim/` 中。`scripts/` 保留构建脚本与 `generate_workload.py` 负载生成入口。

`astra-sim-alibabacloud/build/simai_flowsim/CMakeLists.txt` 为上游布局下的构建配置源码；真正的构建产物统一输出到本次测试时间目录的 `build/`。

## 文件放置规则

- 自有功能与策略放 `src/inference_sim/`；C++ 导出与桥接放 flowSim 的 `bridge/`。
- 公共模板放 `configs/`，性能数据放 `profiles/` 并登记来源；本次临时输入和原始结果进入时间目录。
- 测试脚本、输入快照、日志、结果和构建产物全部进入真实启动时刻的测试目录，不创建字面量 `YYYY-MM-DD_HH-mm-ss/`。
- 调度研究方案与方案插图由本地 `Inference/design/` 独立维护，实验报告与精选图表由本地 `Inference/result/` 独立归档；本源码仓库不存放实验产物或方案原稿。
