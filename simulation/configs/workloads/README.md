# workloads 输入模板

用途：请求到达、长度与 SLO 绑定。A 阶段模板为 `synthetic-2req.yaml`。

- `time_unit` 声明 `arrival` 的单位（`ns/us/ms/s`），只在配置边界换算为整数纳秒。
- 当前只支持 `arrival_model: explicit`；每个请求必须显式给出 `arrival, prompt_tokens, max_output_tokens`。
- 请求级 `slo` 可覆盖工作负载默认值；模板中两个请求都继承 `interactive`，该默认值会记入场景快照的 `defaults_applied`。
- 到达时间、长度与随机种子共同决定可复现性；修改后必须在测试时间目录保留快照。

## Mooncake Conversation 回放

从 [Mooncake FAST’25 trace 发布目录](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md) 获取 `conversation_trace.jsonl`。在 `simulation/` 下用 `simai` 环境执行。

```bash
PYTHONPATH=src python scripts/adapt_mooncake_trace.py \
  --trace /path/to/conversation_trace.jsonl \
  --source https://github.com/kvcache-ai/Mooncake/blob/a9cd823dd0f233835e5cd8116a47c06631ed7007/FAST25-release/traces/conversation_trace.jsonl \
  --out-dir /path/to/new-replay
```

脚本生成 Qwen3 Stage M 的 `scenario.json`、`workload.json` 和 `trace_manifest.json`。到达时间相对选中窗口的第一条请求归零，输入和输出 token 数使用 trace 记录，回放采用冷前缀。用 `--start-ms` 和 `--end-ms` 选半开时间窗口，用 `--max-requests` 取窗口开头若干条，用 `--rate-scale` 同比缩放到达间隔。相同时间戳保持源文件顺序。速率系数为 2 时到达间隔减半。

生成的场景可按标准入口运行。

```bash
PYTHONPATH=src python -m inference_sim run \
  --scenario /path/to/new-replay/scenario.json \
  --stage M --build-dir /path/to/flowsim-build --run-dir /path/to/run
```

转换脚本默认使用 [Qwen3 rank 窗口场景](../scenarios/qwen3-235b-64gpu-rank-window.json)。`--template` 可以指定其他 Stage M 窗口或 rank 轮询场景。生成的场景继承模板的拓扑、SLO 和绑定策略，P/D rank 在仿真时由调度器选择。
