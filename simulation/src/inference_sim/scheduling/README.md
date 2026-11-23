# 调度策略

- [KV 启动排序](kv/README.md)根据当前链路预算和请求的交接余量排序等待块。`network.KvStartGate` 核算整条路径的可用字节并提交启动许可。
- [窗口式 P/D 绑定](binding/README.md)从可达的候选对中选择部署位置，同一窗口内增量更新资源和已有请求预测。

`requests.FixedBindingPipeline` 执行绑定与 KV 启动决定。KV 对象、容量账本和在途流分别由 `kv/`、`resources/` 和 flowSim 管理。
