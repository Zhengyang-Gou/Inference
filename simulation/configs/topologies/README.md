# topologies 输入模板

用途：节点、机架、GPU（显存容量）与**有向**链路的物理身份。A 阶段模板为 `single-node-4gpu.yaml`。

- 显式链路端点为节点、GPU 或交换机。每条链路单独声明方向。Stage M 的 NIC 上下行由节点的 `nics` 声明生成。
- 模板参数（450 Gbps、0.5 µs）是 synthetic 占位，用于验证映射与身份，不可用于性能结论。
- 同节点 4 GPU 全互联共 12 条有向链路；跨节点、跨机架与不可达场景由 C 阶段补充。
- 显存按字节声明（80 GiB = 85899345920）。

修改后确认 `python -m inference_sim.config check configs/scenarios/stage-a-smoke.yaml` 仍通过。

## Stage M 的 NIC 接入

Stage M 使用显式 NIC。以下四份配置使用相同的拓扑 ID，可在场景的 `includes` 中替换。Leaf–Spine 上联维持相同配置。

| 每节点 NIC | 每张 NIC 共享 GPU 数 | 每节点单方向接入 |
| --- | ---: | ---: |
| [1×400 Gbps](leaf-spine-64gpu-1nic.json) | 8 | 400 Gbps |
| [2×400 Gbps](leaf-spine-64gpu-2nic.json) | 4 | 800 Gbps |
| [4×400 Gbps](leaf-spine-64gpu-4nic.json) | 2 | 1.6 Tbps |
| [8×400 Gbps](leaf-spine-64gpu-8nic.json) | 1 | 3.2 Tbps |

每条 `nodes[].nics[]` 记录填写 `id`、本机 `gpus` 列表、`leaf`、`bandwidth_gbps` 和 `latency_us`。声明了 NIC 的节点给每张 GPU 分配恰好一张 NIC。共享带宽位于 `node/nicN:tx → Leaf` 和 `Leaf → node/nicN:rx` 两条有向链路上。GPU 到本机 NIC 的接入段采用同样的速率上限和零附加传播时延。机内 EP 通过各节点原有的交换结构转发。

### 每 GPU 独享单网卡（8 NIC/节点，单卡线速 50 / 100 / 200 / 400 Gbps）

以下四份 6P2D 配置为每张 GPU 分配 1 张独享 NIC，保持相同拓扑 ID 和 Leaf–Spine 上联配置。GPU 至机内交换结构的有向链路使用 PCIe Gen5 x16 标称单向 512 Gbps，NIC 和 Leaf–Spine 带宽独立配置。[PCI-SIG PCIe 5.0 带宽说明](https://pcisig.com/faq?field_category_value%5B%5D=pci_express_5.0&keys=)

`memory_bytes` 是扣除权重和运行时预留之后可由 KV 账本使用的容量。按 80 GiB H800、FP8 权重和 BF16 KV 的部署预算，EP8 Prefill 预留 35 GiB，KV 可用 45 GiB。EP16 Decode 预留 20 GiB，KV 可用 60 GiB。按部署实例判定角色，其中 d0、d1 承载 Decode，d2、d3 承载 Prefill。[Qwen3-235B-A22B-FP8 模型卡](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8)

可以在场景的 `includes` 中切换以下配置。

| 每节点 NIC 配置 | 每 GPU 独享线速 | 每节点单方向接入 | 配置文件 |
| --- | ---: | ---: | --- |
| 8×50 Gbps | 50 Gbps | 400 Gbps | [leaf-spine-64gpu-8x50g.json](leaf-spine-64gpu-8x50g.json) |
| 8×100 Gbps | 100 Gbps | 800 Gbps | [leaf-spine-64gpu-8x100g.json](leaf-spine-64gpu-8x100g.json) |
| 8×200 Gbps | 200 Gbps | 1.6 Tbps | [leaf-spine-64gpu-8x200g.json](leaf-spine-64gpu-8x200g.json) |
| 8×400 Gbps | 400 Gbps | 3.2 Tbps | [leaf-spine-64gpu-8x400g.json](leaf-spine-64gpu-8x400g.json) |

### NVLink 4.0 机内互联（H800 SXM 单向 1600 Gbps + 每 GPU 独享单网卡）

以下四份 6P2D 配置与上述 8 NIC 拓扑保持相同的 NIC 与 Leaf–Spine 带宽及 KV 显存预算，仅将每张 GPU 与机内交换结构（`fabric0..fabric7`）之间的双向链路升级为 **H800 SXM NVLink 4.0 标称单向 1600 Gbps（200 GB/s，双向 400 GB/s）**，适配 `--network-backend ns3 --ns3-fast-intranode`（机内 NVLink 流级 + 跨节点 RoCEv2 包级）混合仿真：

| 每节点 NIC 配置 | 机内单向链路 | 每 GPU 独享 NIC 线速 | 配置文件 |
| --- | ---: | ---: | --- |
| 8×50 Gbps | 1600 Gbps | 50 Gbps | [leaf-spine-64gpu-nvlink-8x50g.json](leaf-spine-64gpu-nvlink-8x50g.json) |
| 8×100 Gbps | 1600 Gbps | 100 Gbps | [leaf-spine-64gpu-nvlink-8x100g.json](leaf-spine-64gpu-nvlink-8x100g.json) |
| 8×200 Gbps | 1600 Gbps | 200 Gbps | [leaf-spine-64gpu-nvlink-8x200g.json](leaf-spine-64gpu-nvlink-8x200g.json) |
| 8×400 Gbps | 1600 Gbps | 400 Gbps | [leaf-spine-64gpu-nvlink-8x400g.json](leaf-spine-64gpu-nvlink-8x400g.json) |
