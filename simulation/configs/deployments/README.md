# deployments 输入模板

用途：P/D 实例数、实例各自 TP/EP 与 GPU/节点映射。A 阶段模板为 `pd-4gpu.yaml`。

- 每个实例声明 `role`（prefill/decode）、`model`、`topology`、`placement` 与 `parallel{tp,pp,ep,dp}`。
- `placement` 的 GPU 数必须等于 `tp*pp*ep*dp`；同一拓扑内一个 GPU 只能属于一个实例（A08 用例）。
- A 阶段能力门控只允许 `tp>=1` 且 `pp=dp=ep=1`；其他并行形状会被拒绝并注明所需阶段（C/D/E）。
- 模板让 P、D 各占 2 个 GPU，刻意同节点，不涉及跨节点路径。

改完部署后同时确认场景中的 `bindings` 仍指向正确的角色。
