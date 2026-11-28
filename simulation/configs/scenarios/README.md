# scenarios 输入模板

用途：把模型、拓扑、部署、工作负载、SLO 与策略组合成一个可校验场景。现有 `stage-a-smoke.yaml`（A 阶段）与 `stage-c-smoke.yaml`（C 阶段，同一部署，用于映射）。

- 仿真入口默认使用场景声明的 `stage`。显式指定 `--stage` 时，两者必须一致。
- `includes` 为相对本文件的路径，按顺序加载；`(kind, id)` 重复即报错。
- `workload`、`policy` 选择生效文档；`bindings` 给出固定 P/D 对（A 阶段只校验，不派发）。
- `run.drain_timeout_ms` 是后续排空超时参数，A 阶段仅校验与记录。

校验：

```bash
PYTHONPATH=src python -m inference_sim.config check configs/scenarios/stage-a-smoke.yaml --stage A
PYTHONPATH=src python -m inference_sim.config check configs/scenarios/stage-c-smoke.yaml --stage C
```

阶段 M 的 [Qwen3-235B-A22B 场景](qwen3-235b-64gpu-ready.json) 使用 64 GPU、固定 P/D 各 Attention DP32 / EP32、KV 就绪即发。各侧的两个并行维度共享 32 张卡。默认加载 NVIDIA H800 PCIe BF16 真机实测的 Qwen3 计算 profile（也保留了 A800-SXM4 实测 profile 可用 `--profile` 切换对照）。运行时加 `--kv-after-prefill` 可对照 Prefill 结束后整块发送。模型来源和适用范围见 [计算性能数据](../../profiles/compute/README.md)。

`run.ep_batching` 配置 Prefill 和 Decode 各自的 EP 队列。三个 Qwen3 场景的默认值为每个 Attention rank 最多 4096 个 Prefill token、16 条 Prefill 请求和 32 条 Decode 请求。EP16 Decode 组每轮最多处理 512 条就绪请求，每条处理 1 个 token。

Prefill 在每 rank 有 token 上限且 profile 提供实测专家表时，先为有待处理请求的 rank 均分预算，再按 rank 轮询回填。单波次专家预算的上限取实测表右端点。临界请求会按剩余预算截断，后续 chunk 回到同一 Attention rank 的续块队列。每个 rank 先处理续块，再按 FIFO 处理新请求。去掉 token 上限可对照整条 Prefill。Prefill 写完当前分块在某层的 KV 后，策略按 KV 字节块大小调度发送该范围。

Stage M 的链路仲裁默认是 `class_fair`，可以用 `--bandwidth-mode per_flow` 复现逐流分配或用 `--bandwidth-mode ep_priority` 跑严格 EP 优先对照。类别权重和可选排队启动代理见 [flowSim 带宽分配](../../docs/flowsim_backend.md#在线推理的带宽分配)。

## Stage M 的 rank 绑定

[固定绑定场景](qwen3-235b-64gpu-ready.json) 为每条请求填写 `prefill_rank` 和 `decode_rank`，两边可独立指定。[轮询场景](qwen3-235b-64gpu-rank-round-robin.json) 的 `bindings` 留空，由运行入口分配 P/D rank。

`--full-telemetry` 在 `BINDING_COMMIT` 事件中记录 rank、node 和 GPU。轮询可用 `--decode-shuffle-seed` 按轮重排 Decode rank。场景可选用 [每节点 1、2、4 或 8 张 400G NIC](../topologies/README.md#stage-m-的-nic-接入)。
