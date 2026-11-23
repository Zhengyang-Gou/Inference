# workloads 输入模板

用途：请求到达、长度与 SLO 绑定。A 阶段模板为 `synthetic-2req.yaml`。

- `time_unit` 声明 `arrival` 的单位（`ns/us/ms/s`），只在配置边界换算为整数纳秒。
- 当前只支持 `arrival_model: explicit`；每个请求必须显式给出 `arrival, prompt_tokens, max_output_tokens`。
- 请求级 `slo` 可覆盖工作负载默认值；模板中两个请求都继承 `interactive`，该默认值会记入场景快照的 `defaults_applied`。
- 到达时间、长度与随机种子共同决定可复现性；修改后必须在测试时间目录保留快照。

## 基于百炼 Coder 的请求生成

从 [百炼 Qwen Coder 公开数据](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912) 获取 `qwen_coder_blksz_16.jsonl`。该文件由 Git LFS 管理，下载时应取得实际 JSONL 内容。在 `simulation/` 下用 `simai` 环境执行。

```bash
PYTHONPATH=src python scripts/generate_workload.py \
  --trace /path/to/qwen_coder_blksz_16.jsonl \
  --duration-s 90 --rps 4 --seed 29 \
  --rate-burst 20 30 12 \
  --long-prompt-tokens 8192 --long-burst 45 55 0.5 \
  --out-dir /path/to/new-workload
```

- 常态按给定 RPS 开放环生成泊松到达，窗口统一用秒，采用左闭右开区间。上例在仿真 20–30 秒将到达率改为 12 请求/秒，在 45–55 秒将长输入概率改为 50%。两个选项均可重复，同类窗口不得重叠，异类窗口可独立叠加。RPS 可设为 0，表示该时段无到达。
- 输入长度至少 8,192 token 的请求进入长输入池，两种池都按源记录整条抽样，保留输入与输出长度配对。默认长输入比例取有效源样本的比例，也可用 `--long-fraction` 指定基线概率。零长度和超出模型上下文上限的记录会被排除并计数。
- 到达和长度抽样使用独立随机数流。固定种子后只改变长输入比例或窗口，所有到达时间保持一致。生成器使用源 trace 的长度分布，生成的时间戳采用实验指定的到达率。
- 输出目录须为新目录。生成内容包括 `scenario.json`、`workload.json` 和 `workload_manifest.json`。清单保存种子、窗口、源 SHA256、样本池统计和实际输出规模。可以用 `--source` 指定源链接或数据标签。
- 默认场景采用 Qwen3 Stage M 的 rank 轮询绑定。可用 `--template` 指定其他采用 rank 轮询或窗口绑定的 Stage M 场景，生成场景继承模板的部署、拓扑和计算 profile。

```bash
PYTHONPATH=src python -m inference_sim run \
  --scenario /path/to/new-workload/scenario.json \
  --stage M --build-dir /path/to/flowsim-build --run-dir /path/to/run
```
