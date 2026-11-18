# 请求性能与 SLO 预测

状态：阶段 I 已实现。预测能力以隔离影子方式运行，验收证据见 `simulation/tests/` 对应时间目录（见 `simulation/docs/inference/implementation_plan.md` 第 4 节）。

## 职责

预测 TTFT、首至第二 token 交接间隔（H）和后续最大 ITL（I），评估整体候选方案及对已有请求的影响。预测包含 P/D 本地排队、逐层就绪、KV 与计算重叠、集合通信竞争和 D 入队，不把完整 KV 时间再叠加进 TTFT。

## 实现方式

- `shadow_engine.py`：纯 Python 复刻 flowSim 语义（激活 = submit + ceil(latency)、事件点记账、渐进填充 max-min、全拓扑单完成事件、`ceil(min delay - 1e-10)`、`observe_link` 只读外推），接口与 `FlowEngine` 对齐。
- `model.py`：`LatencyPredictor` 在影子引擎上重建第二个固定绑定管线栈（真实 executor/通信管理器/门控/请求逻辑类，全部复用），重放已接受请求至决策时刻，与只读快照核对引擎状态（`PRED_SNAPSHOT_MISMATCH`），再提交候选并跑完，取逐 token 时刻得到 F/H/I、组成与保守余量。
- `snapshot.py`：决策时刻只读快照与摘要；请求视图字段白名单，杜绝未来字段（未来到达、实际输出长度、未发生完成时刻）。

## 边界

- 预测过程与真实执行状态隔离：只读布局/模型/profile/链路参数与快照，不推进真实引擎、不重置网络、不改账本。
- 影子重放要求与真实世界完全一致才继续（严格一致性检查）；聚合在途流的多流重分片近似不在验收范围内，边界见测试记录。
- 仅支持固定绑定、pp=1、TP-only、ready/fifo 门控；取消/超时不预测（预测假定完成）。SLO 排序门控属 J，窗口绑定属 K。

## 后续工作

J/K 在本模块之上做排序与联合绑定决策。自建测试脚本、输入、日志、结果和构建产物放入真实时间目录；本目录只存源码与职责说明。
