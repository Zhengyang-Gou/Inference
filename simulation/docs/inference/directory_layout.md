# 目录约定

开发、构建、调试和验证在远端 `/home/s223/m0nesy/Inference/simulation` 的 `simai` 环境执行。

```text
simulation/
├── pyproject.toml
├── scripts/
│   ├── build.sh
│   ├── build_flowsim.sh
│   ├── build_ns3_bridge.sh
│   └── generate_workload.py          # 分段泊松到达与真实长度抽样生成器
├── src/inference_sim/
│   ├── __init__.py
│   ├── __main__.py                   # 请求级 run 入口
│   ├── config.py
│   ├── contracts.py
│   ├── bridge/                       # C ABI 桥接、统一时钟与带宽策略（bandwidth.py）
│   ├── cluster/                      # 集群布局与网络拓扑路由
│   ├── execution/                    # 计算 profile、逐层依赖图与执行器
│   ├── communication/                # SimCCL 与 EP All-to-All 通信规划
│   ├── requests/                     # P/D 队列、组批与请求生命周期
│   ├── kv/                           # KV 目录、预算与可配置分块传输
│   ├── resources/                    # 内存域容量账本
│   ├── network/                      # 只读链路观测
│   ├── scheduling/                   # 绑定、准入、EDF / P-FFLS、在线预测
│   ├── prediction/                   # 影子仿真与时延预测对照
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
│   ├── compute/                      # 含 Qwen3 H800 PCIe BF16 实测 profile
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
│   ├── scheduling/                   # 版本化回归入口、用例和合成夹具
│   └── YYYY-MM-DD_HH-mm-ss/          # 仅在实际运行时创建
│       ├── meta.json
│       ├── summary.json
│       ├── source_manifest.json
│       ├── scripts/
│       ├── inputs/
│       ├── logs/
│       ├── results/
│       └── build/
└── astra-sim-alibabacloud/
    ├── astra-sim/network_frontend/{flowsim,ns3}/bridge/
    └── build/{simai_flowsim,simai_ns3_bridge}/
```

自有模块的四层划分与职责边界见 [架构说明](architecture.md)。`requests/` 管理 P/D 队列与请求交接，`execution/` 管理计算和逐层依赖，`kv/` 管理 KV 目录和传输块，`scheduling/` 接入绑定、准入与 KV 调度，`prediction/` 复用请求运行时进行影子仿真。计算 profile 统一放在 `profiles/compute/`（如 `qwen3-235b-h800-bf16.json`）并在 `profiles/manifest.json` 登记，通信时间由在线后端推进。

## 保留的上游目录

SimCCL 与 AstraSim/flowSim 源码随仓库维护，ns-3 由子模块锁定。自有策略集中在本项目 `src/inference_sim/` 中。`scripts/` 保留构建脚本与 `generate_workload.py` 负载生成入口。

`astra-sim-alibabacloud/build/` 下的 `simai_flowsim/` 和 `simai_ns3_bridge/` 存放 CMake 构建配置。本轮构建产物写入测试时间目录的 `build/`。

## 文件放置规则

- 自有功能与策略放 `src/inference_sim/`；C++ 导出与桥接放各后端的 `bridge/`。
- 公共模板放 `configs/`，性能数据放 `profiles/` 并登记来源；本次临时输入和原始结果进入时间目录。
- 可复用回归脚本和固定输入随 Git 维护于 `tests/scheduling/`。每轮脚本和输入快照、日志、结果和构建产物进入实际启动时刻对应的测试目录。
- 调度研究方案与方案插图由本地 `Inference/design/` 独立维护，实验报告与精选图表由本地 `Inference/experiments/` 独立归档；本源码仓库不存放实验产物或方案原稿。
