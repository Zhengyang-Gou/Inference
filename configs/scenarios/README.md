# scenarios 输入模板

用途：把模型、拓扑、部署、工作负载、SLO 与策略组合成一个可校验场景。现有 `stage-a-smoke.yaml`（A 阶段）与 `stage-c-smoke.yaml`（C 阶段，同一部署，用于映射）。

- `stage` 必须与加载时使用的实现阶段一致；不一致直接拒绝，避免用后期语义解释早期配置。
- `includes` 为相对本文件的路径，按顺序加载；`(kind, id)` 重复即报错。
- `workload`、`policy` 选择生效文档；`bindings` 给出固定 P/D 对（A 阶段只校验，不派发）。
- `run.drain_timeout_ms` 是后续排空超时参数，A 阶段仅校验与记录。

校验：

```bash
PYTHONPATH=src python -m inference_sim.config check configs/scenarios/stage-a-smoke.yaml --stage A
PYTHONPATH=src python -m inference_sim.config check configs/scenarios/stage-c-smoke.yaml --stage C
```

阶段 M 的 [Qwen3-235B-A22B 场景](qwen3-235b-64gpu-ready.json) 使用 64 GPU、固定 P/D 各 Attention DP32 / EP32、KV 就绪即发。各侧的两个并行维度共享 32 张卡。默认加载 RTX A5000 BF16 计算 profile。运行时加 `--kv-after-prefill` 可对照 Prefill 结束后整块发送。详见 [校准与验证](../../tests/2026-11-18_14-24-11/report.md)。
