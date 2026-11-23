# 请求级推理仿真源码

`python -m inference_sim run` 加载场景，组装运行时并推进 P/D 推理仿真。Stage M 默认记录逐请求、逐 token 和聚合链路指标。`python -m inference_sim.config check` 校验场景配置与能力范围。

| 模块 | 职责 |
| --- | --- |
| `config.py`、`contracts.py` | 配置、场景能力、事件、单位和对象身份 |
| `bridge/`、`cluster/` | 统一时钟、flowSim 在线接口、物理部署及路由 |
| `execution/`、`communication/` | 计算 profile、层依赖、TP/EP 通信及 P2P 流 |
| `requests/`、`kv/`、`resources/` | P/D 组批、请求交接、KV 目录、传输和容量账本 |
| `network/`、`scheduling/` | 网络观测、KV 启动额度、SLO 排序及窗口绑定 |
| `prediction/` | 独立影子仿真和请求时延预测 |
| `metrics/` | 事件、请求、流量、预测误差和复现记录 |

模块依赖见 [架构说明](../../docs/inference/architecture.md)。运行与输出约定见 [接口文档](../../docs/inference/interfaces.md)，阶段证据见 [验收记录](../../docs/inference/acceptance_log.md)。
