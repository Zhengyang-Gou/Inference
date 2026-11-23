# 64 GPU MoE 实验拓扑

2026-11-18 确定的规模为 64 GPU，P/D 各 32 卡，两侧均为 EP=32、TP=1。PP 不作为实验变量，配置时取 PP=1。以下布局和链路数值是基于本地 `Inference/design/01-研究提案/assets/04_research_topology.png`的首轮仿真假设。

## 节点与部署

采用 8 台 8 GPU 节点、4 台 Leaf 和 4 台 Spine。每个 Leaf 接一台 Prefill 节点和一台 Decode 节点，并分别连接全部 4 台 Spine。Prefill 的四台节点组成一个跨 Leaf 的 EP32 组，Decode 同样组成一个 EP32 组。表中 rank 编号在各自组内独立。

| Leaf | Prefill 节点 | Decode 节点 | 各组 EP rank |
| --- | --- | --- | --- |
| Leaf 0 | P0 | D0 | 0–7 |
| Leaf 1 | P1 | D1 | 8–15 |
| Leaf 2 | P2 | D2 | 16–23 |
| Leaf 3 | P3 | D3 | 24–31 |

## 带宽与路径

| 网络资源 | 建议的仿真带宽（每方向） | 资源归属 |
| --- | ---: | --- |
| 机内互联 | 每 GPU 端口 1.28 Tbps | 机内发送和接收各按 GPU 端口共享 |
| 机外接入 | 400 Gbps/GPU，3.2 Tbps/节点 | 每卡一个接入端口，接到本节点所属 Leaf |
| Leaf–Spine | 1.6 Tbps/条，6.4 Tbps/Leaf | 每个 Leaf 的 4 条独立上联，与 6.4 Tbps 下联形成 1:1 |

各物理链路用两个独立方向表示。机内端到端时延初值为 0.5 µs，Leaf–Spine 单跳传播时延初值为 1 µs，GPU 到 Leaf 的单跳接入时延暂取 0.5 µs。同 Leaf 机间路径的传播时延为 1 µs，跨 Leaf 经 Spine 的路径为 3 µs。四条等价 Spine 路径采用确定性的端点分流，同一对端点固定走同一条等跳路径。策略对照组共用这一规则。

EP dispatch 和 combine 按合成模型的逐 token 专家分配产生流量。跨 Leaf 的 EP 流经过两端的接入链路、Leaf 和一台 Spine。首轮 KV 交接使用同 Leaf 的 P/D 对应 rank。每一层 KV 的端点由 attention 执行位置及实际 KV 分片持有者确定，组内 EP rank 编号只表示专家组成员位置。实验通过同一方向接入链路上的重叠流，核对 KV 是否与 EP 流发生了争用。

## 对照范围与实现状态

- 64 卡各组成一个 EP32 Prefill 组和一个 EP32 Decode 组时，请求在实例层只有一个 P/D 组对可选。这套拓扑适合比较 FIFO 与 SLO 门控、检验 EP 与 KV 争用。保持每实例独占 32 卡并提供两个 P 和两个 D 候选需要 128 卡。
- `--stage M` 已把显式交换机、多跳路由及 EP dispatch/combine 接入自有推理入口。KV 和 EP 流量在同一 flowSim 引擎中按方向共享物理链路。
- 已用固定 P/D 和合成负载跑通 FIFO 与 SLO，并观察到共享端口争用。配置入口、用例和结果见 [接入与验收](moe64_acceptance.md)。

## Qwen3 的 Attention DP

Qwen3 场景的 P、D 各在一组 32 张卡上运行 Attention DP32 和 EP32。固定场景给每个请求显式指定 P/D Attention rank，窗口和轮询场景在运行时分配 rank。选定的 rank 持有各自一侧的 KV。各侧独立开批，每轮的 EP dispatch 等参与 batch 的 Attention rank 就绪后发起。H20 校准模型按 rank 的实际批次与缓存上下文计算 Attention，专家段按各 rank 的分配次数和实际触达的权重取最慢 rank 的耗时。

场景的 `run.ep_batching` 分别限制两侧每 rank 的请求数。Prefill 还限每 rank 的 token 数，超过当轮预算的 prompt 后续继续执行。首 token 在最后一个 Prefill 分块的最后一层完成时产生。Decode 只从 KV 已到齐的队列取请求，每轮每个请求推进一个 token。 [场景参数](../../configs/scenarios/qwen3-235b-64gpu-ready.json) · [计算 profile](../../profiles/compute/README.md)

MoE Prefill 的 K/V 在所在 rank 完成当前 Attention 分块时就绪。逐层模式只发送这次写入的字节范围，`kv_gate.block_bytes` 限制每条传输块大小。FIFO 和 SLO 按块放行。D 收齐某个分片的全部字节后提交该分片的预留，全部分片到齐且 Prefill 完成后才进入 Decode 队列。整份 KV 对照模式在 Prefill 完成后按分片发送。

阶段 M 的输出中，`results/network_flows.jsonl` 记录 EP dispatch、EP combine 和 KV 的每条流、端点、路径、提交、激活和完成时刻。`results/ep_kv_link_summary.json` 统计每条有向链路上两类流量同时处于激活状态的时间。逐跳字节统计会在路径的每一跳计入该流，统计口径为 flowSim 的流级模型。
