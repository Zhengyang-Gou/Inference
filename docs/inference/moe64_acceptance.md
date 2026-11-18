# 64 GPU MoE 接入与验收

2026-11-18 在远程 `simai` 环境完成验收。`--stage M` 使用 SimAI 的 flowSim 后端。64 GPU 分为一个 Prefill EP32 组和一个 Decode EP32 组，两组均设 TP=PP=DP=1。每个 Leaf 下各放一台 Prefill 服务器和一台 Decode 服务器。拓扑和链路假设见 [64 GPU 拓扑](topology_64gpu.md)。

## 接入范围

- flowSim 按有向物理链路计算逐跳传播时延和带宽共享。等跳路径按端点确定下一跳，同一端点对固定使用同一路径。实时网络、网络观测和影子预测使用同一路由规则。
- 每个 MoE 层依次执行 attention、EP dispatch、专家计算和 EP combine。阶段间等待上一阶段完成。本地专家的 token 不产生网络流量。跨 GPU 的 dispatch/combine 与 KV 交接共用同一个 flowSim 引擎。
- 每个请求固定一个组内 attention rank。P/D 对应的 rank 持有该请求的单个 KV 分片。KV 通过逐层账本进行交接，门控检查路径每一跳的在途流量、启动预算和并发度。
- 使用合成模型和计算 profile。模型设 4 层、128 专家、top-4。专家分配采用可复现的轮转规则，计算按各 rank 中最多的专家 token 数估算。负载有一个 1,024 token 短请求和两个 16,384 token 长请求。三者选用同一对 attention GPU，用于主动触发端口争用。

## 结果

| 项目 | FIFO | SLO |
| --- | ---: | ---: |
| 完成请求 / 输出 token | 3 / 18 | 3 / 18 |
| EP dispatch/combine 操作 / EP 流 | 142 / 948 | 142 / 948 |
| 完成 KV 块 / 全部完成网络流 | 12 / 960 | 12 / 960 |
| EP 占用导致 KV 启动预算不足 | 4 次 | 4 次 |
| 满足本场景 SLO 的请求 | 1 / 3 | 1 / 3 |
| 模拟完成时间 | 43.035754 ms | 43.864203 ms |
| 墙钟耗时 | 0.867 s | 4.626 s |

端口观测确认短请求第 0 层的 KV 因 `p2/gpu2 → leaf2` 上的 EP 流量，在模拟时间 4.457701 ms 被暂缓，于 4.860317 ms 获准发送。四对探针流分别走四条 Spine，真实引擎和影子引擎的路径分布与完成时刻一致。两组请求均完成，KV 块与网络流全部回收。

验收共执行 4 个用例和 5,099 项检查，失败、跳过和未执行均为 0。A～L 的回归与独立核验也全部通过，实际执行了 237 个回归用例。

本轮验证覆盖固定 P/D、合成专家路由、逐层 KV 交接以及 FIFO/SLO 门控。Mooncake 回放、真实模型计算和专家偏斜、多实例联合绑定，以及本拓扑的硬件校准均待验证。

## 配置与记录

- [FIFO 场景](../../configs/scenarios/moe64-fifo.json) · [SLO 场景](../../configs/scenarios/moe64-slo.json) · [合成负载](../../configs/workloads/moe64-contention-smoke.json) · [计算 profile](../../profiles/compute/linear-synthetic.json)
- [M 验收摘要](../../tests/2026-11-18_12-17-01/summary.json) · [运行命令与环境](../../tests/2026-11-18_12-17-01/meta.json) · [A～L 回归摘要](../../tests/2026-11-18_12-17-01-980970844/summary.json) · [flowSim 构建摘要](../../tests/2026-11-18_12-00-53/summary.json)
