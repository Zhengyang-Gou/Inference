# KV 启动排序

`SloKvOrderer` 根据剩余的交接时间对待启动 KV 块排序。首 token 发出前，以到达时刻加 TTFT 上限作为暂定锚点。首 token 发出后，以实际时间为锚点。估算扣除首步 Decode 计算时间和剩余 KV 传输时间。余量小的请求优先，同余量按块入队序号处理。

层 KV 就绪、KV 或 EP 完成以及定时唤醒都会触发门控。`network.KvStartGate` 根据每条有向链路的预算决定哪些块可以提交，flowSim 为已经提交的流分配带宽。紧凑模式会跳过同刻队列、预算和排序输入均相同的重复检查。逐次排序可用 `--detailed-kv-telemetry` 记录。
