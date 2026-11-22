# 窗口式 P/D 绑定

WindowBinder 按 TTFT 截止时间顺序处理窗口内的请求。Stage M 的候选是可达的 P/D Attention rank 对，GPU、节点和有向物理路径来自集群配置。旧阶段的候选按实例对处理。每接纳一条请求，立即更新本窗口投影中的 P/D rank 剩余工作、KV 链路排队和容量。同窗选中的绑定在窗口末尾通过公共 KV 目录和 ledger 一次提交。

每个窗口从当前活跃请求的计算进度和在线链路观测初始化投影。计算时间读该场景的 profile，EP 通信使用按拓扑和均匀专家流量估算的近似。同窗已经接纳的其它 rank 工作也计入共享 Prefill EP 轮。逐层模式按 Prefill 每层的实际写入阶段释放 KV，传输可以与后续层计算重叠。整块模式把 KV 放在 Prefill 完成后发送。首 token 从 Prefill 发出，第二个 token 等待 KV 就绪、Decode 可用和首个 Decode 步。后续 ITL 使用单步成本近似。保护开启时，估计共享 EP 轮可能消耗的现有请求余量。

达到 TTFT、首二 token 交接和后续 ITL 目标才会绑定。有容量的候选全部预测超 SLO 时，当窗拒绝。临时容量不足或保护现有请求时可以等到后续窗口。命令行的 `--binding-budget` 是每条请求优先评估的候选数。若这些候选无可接纳方案，会继续检查其余候选。其他窗口参数为 `--binding-early-ns`、`--binding-dispatch-ns`、`--binding-no-protection` 和 `--binding-prefixes`。最后一项接受从请求 ID 到完整相同提示标识的 JSON 映射。

`binding_decisions.json` 记录初始化墙钟、窗口决策墙钟、已评估候选、预测时序和请求结果。墙钟与仿真时钟分开记录。
