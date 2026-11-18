# workloads 输入模板

用途：请求到达、长度与 SLO 绑定。A 阶段模板为 `synthetic-2req.yaml`。

- `time_unit` 声明 `arrival` 的单位（`ns/us/ms/s`），只在配置边界换算为整数纳秒。
- 当前只支持 `arrival_model: explicit`；每个请求必须显式给出 `arrival, prompt_tokens, max_output_tokens`。
- 请求级 `slo` 可覆盖工作负载默认值；模板中两个请求都继承 `interactive`，该默认值会记入场景快照的 `defaults_applied`。
- 到达时间、长度与随机种子共同决定可复现性；修改后必须在测试时间目录保留快照。

后续阶段会加入前缀复用与轨迹重放，但不会把未标注来源的分布当作实测负载。
