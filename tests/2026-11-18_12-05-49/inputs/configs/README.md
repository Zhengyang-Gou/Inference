# 可复用输入模板

本目录存放经过说明的公共输入模板，格式与校验规则见 [接口与事件约定](../docs/inference/interfaces.md)。A 阶段（2026-11-17）已提供一套可校验模板；它们只用于验证配置、身份与记录契约，**不是性能证据**。

| 子目录 | 当前模板 | 来源类型 |
| --- | --- | --- |
| `models/` | `llama-3.1-8b.yaml` | 公开模型卡（结构与 dtype） |
| `topologies/` | `single-node-4gpu.yaml` | synthetic（450 Gbps/0.5 µs 占位） |
| `deployments/` | `pd-4gpu.yaml` | synthetic（P/D 各 TP=2） |
| `workloads/` | `synthetic-2req.yaml` | synthetic（2 个请求） |
| `slos/` | `interactive.yaml` | assumed（TTFT 300 ms / ITL 60 ms） |
| `policies/` | `fixed-ready.yaml` | assumed（固定绑定 + ready 门控） |
| `scenarios/` | `stage-a-smoke.yaml`、`stage-c-smoke.yaml` | 组合上述文档（stage 字段区分阶段） |

## 规则

- 每份文档必须声明 `kind`、`schema_version: 1`、`id`；模型/拓扑/部署/工作负载必须带 `source`（`synthetic|public_model_card|measured|derived|assumed` + `reference`）。
- 单位随字段名固定：`*_ms` 为毫秒、`*_gbps` 为十进制 Gbps、`*_bytes` 为字节、`*_us` 为微秒；时间点另由 `time_unit` 声明。仿真内部只使用整数纳秒与字节。
- 未支持的配置不会被静默接受：`pp/dp/ep>1`、`binding.mode=window`、`kv_gate.mode=fifo|slo`、`prediction.enabled=true` 在 A 阶段由能力门控拒绝，并注明所需阶段。
- 改模板后必须重新运行 `python -m inference_sim.config check`，并在对应测试时间目录保留快照。

## 校验

```bash
cd simulation
PYTHONPATH=src python -m inference_sim.config check configs/scenarios/stage-a-smoke.yaml --stage A
```

每次实验把实际使用的配置、解析后的场景快照和哈希保存到 `simulation/tests/<上海启动时间>/inputs/`；临时夹具不放在这里。
