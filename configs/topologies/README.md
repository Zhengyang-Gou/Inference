# topologies 输入模板

用途：节点、机架、GPU（显存容量）与**有向**链路的物理身份。A 阶段模板为 `single-node-4gpu.yaml`。

- 端点为 `node`、`node/gpuN` 或 `node/<nic-id>`；每条链路单独声明方向，双向必须写成两条记录。
- 模板参数（450 Gbps、0.5 µs）是 synthetic 占位，用于验证映射与身份，不可用于性能结论。
- 同节点 4 GPU 全互联共 12 条有向链路；跨节点、跨机架与不可达场景由 C 阶段补充。
- 显存按字节声明（80 GiB = 85899345920）。

修改后确认 `python -m inference_sim.config check configs/scenarios/stage-a-smoke.yaml` 仍通过。
