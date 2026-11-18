# 窗口式 P/D 绑定

WindowBinder 在统一仿真时钟上收集到达和暂缓请求，选择同模型、同 TP 且各分片可直达的物理 P/D 对。它用一个隔离的影子运行预测每个候选方案，以及已有请求在该方案下的表现。实际绑定和逐层执行由请求管线负责，新增预留通过公共 KV 目录和 ledger 整组提交。

正式入口为 python -m inference_sim run --stage K。选择 configs/scenarios/stage-k-smoke.yaml 可以运行双 P、双 D 的示例。策略文件声明窗口、最长等待和 KV 门控。额外的开关为 --binding-early-ns、--binding-dispatch-ns、--binding-budget、--binding-no-protection 和 --binding-prefixes。最后一项接受从请求 ID 到完整相同提示标识的 JSON 映射。

binding_decisions.json 包含每个窗口的时间、搜索模式、容量版本、候选、预测与选中方案，以及绑定、暂缓和拒绝结果。执行、校准与验收范围见项目的 K、L 验收记录。
