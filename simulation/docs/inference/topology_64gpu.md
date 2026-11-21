# 64 GPU MoE 实验拓扑

2026-11-18 确定的规模为 64 GPU，P/D 各 32 卡，两侧均为 EP=32、TP=1。PP 不作为实验变量，配置时取 PP=1。以下布局和链路数值是基于项目[参考拓扑图](../../../assets/04_research_topology.png)的首轮仿真假设。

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

Qwen3 场景在每侧的同一批 32 张卡上运行 Attention DP32 和 EP32。每个请求按 ID 选定一个 Attention rank，P/D 对应 rank 持有它的 KV。不同 Attention rank 可以同时计算。专家 MLP 占用收到 token 的 rank，实例内同一张卡上的计算片段互斥。每个请求的 Decode 步仍为独立的单 token batch。详见 [校准与验证](../../tests/2026-11-18_14-24-11/report.md)。
