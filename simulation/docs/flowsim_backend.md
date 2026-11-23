# flowSim 网络后端接入说明

本后端在官方 SimAI `a57d765c5478f319c5f5ab6fdc53f9cc7f461743` 上适配，参考 `liecn/SimAI` 的 flowSim 实现，固定来源提交为 `446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042`。保留当前 SimCCL 子模块和 Vidur 推理源码，没有整体切换到参考分支，也未引入 m4 学习模型、CUDA 或新环境。

## 已接入的能力

- `AstraNetworkAPI::BackendType::FlowSim`，支持发送、接收、完成回调、时间查询和事件调度。
- 按实际路径共享有向链路容量，使用最大最小公平分配；流加入和完成时先结算已有进度，再重算速率。
- 执行当前 SimCCL 生成的集合通信流，同时允许注入普通 KV / 背景流。
- 提供 `FlowSim::RunUntil(time_ns)` 与 `Schedule`。请求级仿真由 C++ ABI v1 与 Python 统一时钟推进，详见 [在线桥接接口](inference/interfaces.md#7-在线桥接b-已实现)。
- 完成计数、收发回调计数、64 位字节核算、链路容量检查与显式未完成检测；程序退出码之外，还须核查 `backend_summary.json` 和逐流 CSV。

## 构建

按 `tests/README.md` 创建本次测试的上海时间目录和 `meta.json`，并在 `simai` 环境下执行。以下 `RUN` 指向该目录：

```bash
cd /home/s223/m0nesy/Inference/simulation
/home/s223/miniconda3/bin/conda run -n simai --no-capture-output \
  bash scripts/build.sh -c flowsim --build-dir "$RUN/build/flowsim" --jobs 4
```

可执行文件为 `$RUN/build/flowsim/simai_flowsim/SimAI_flowsim`。现有 `ns3 / analytical / phy` 入口保留；flowSim 不向源码目录写入二进制，也不建立 `bin/` 链接。`astra-sim-alibabacloud/build/simai_flowsim/CMakeLists.txt` 是与上游布局一致的构建配置源码，实际构建产物由 `--build-dir` 指定。

## 运行

```bash
/home/s223/miniconda3/bin/conda run -n simai --no-capture-output \
  "$RUN/build/flowsim/simai_flowsim/SimAI_flowsim" \
  -n "$RUN/topology.txt" -w "$RUN/workload.txt" \
  --flows "$RUN/flows.csv" -o "$RUN/results"
```

`-w` 接受 SimAI 工作负载；`--flows` 接受动态流清单，二者至少提供一个，也可同时使用。拓扑沿用 SimAI 格式：首行为 `node_num gpus_per_server nvswitch_num switch_num link_num gpu_type`，随后为交换节点 ID 和链路。GPU ID 必须从 0 连续编号，NVSwitch ID 紧随 GPU，交换节点表中 NVSwitch 在前。集合通信工作负载当前要求 PP=1、完整 GPU 服务器及一致的 TP/EP/world 配置。

动态流 CSV 格式如下；此处是格式示例，实际测试输入需保存到本次时间目录：

```csv
id,start_ns,src,dst,bytes,class
kv-0,0,0,4,1048576,kv
background-0,10000,1,5,2097152,background
```

`class` 仅用于记录，不自动改变优先级或带宽权重。在线调用 C++ 接口时，普通流与 SimCCL 流共用同一个引擎；同一 `(src,dst,tag)` 的通用 API 消息按 FIFO 匹配，收发完成分别回调。对上游 AllToAll 的同一流接收注册做去重，以保留它的执行约定。

## 在线推理的带宽分配

`inference_sim run` 的 Stage M 默认使用 `class_fair`。其他阶段和 C ABI 的直接调用默认使用 `per_flow`。CLI 在 `config_snapshot.json` 记录生效的 `bandwidth_policy`，窗口和影子预测使用同一配置。

| `--bandwidth-mode` | 分配规则 |
|---|---|
| `per_flow` | 每条流权重为 1，保留逐流最大最小公平作为回归对照。 |
| `class_fair` | 对瓶颈链路执行加权最大最小公平。单个共享链路上，同一 `ep_dispatch` 或 `ep_combine` 操作的 M 条活跃微流各有 `ep_weight / M` 权重。同一有向源到目的 GPU 连接的 KV 分块共享 `kv_weight`，其他流各用权重 1。 |
| `ep_priority` | 第一遍只分配 EP，第二遍将各链路余量按流分给 KV 和普通流。受阻的流保留已传进度，EP 完成后可以续传。 |

`--ep-weight` 与 `--kv-weight` 的默认值均为 1。设为 2 和 1 时，一项 EP 操作与一条 KV 连接在单瓶颈持续竞争时分别获得约 2/3 和 1/3 的带宽。分配随活跃流加入和完成更新。多跳流在一次分配中使用固定的端到端权重。EP 流若经过多条同时有活跃 KV 的链路，M 取这些链路上的最大同操作并发数。没有混合链路时，M 取该流路径上的最大同操作并发数。

`--kv-queue-delay-ns` 默认为 0。开启后，提交非空 EP 流时只要其路径上的任一有向链路已有活跃 KV，便在传播时延之外加一次启动延迟。该项是固定的 FIFO 排队代理。锁定版 ns-3 的 10 ms、400 Gbps 微窗口在 64 个 KV 数据包先行 100 ns 的条件下得到 1,180 ns，适用于这组仿真条件。

新的 C ABI 可选入口为 `fs_engine_set_bandwidth_policy` 和 `fs_flow_submit_classified_batch`。EP 的分组 ID 在同一操作的所有批次中保持一致，分类批次返回实际接受的前缀长度。现有 ABI v1 数据布局及提交入口仍可用于逐流回归。

新旧分配、固定 rank 共享 NIC 对照和 ns-3 的逐项证据见 [远端验证记录](../tests/2026-11-23_17-14-13/publication/report.md)。

## 模型与边界

- 时间单位为纳秒，大小为字节；带宽采用十进制 SI 单位，如 `8Gbps = 1 byte/ns`。支持 bps/Kbps/Mbps/Gbps/Tbps 和 ns/us/ms/s。
- 每条物理链路转换成两个独立方向，采用确定性的最短跳路由；不模拟 ECMP 哈希、动态路由或交换机排队。
- 路径传播时延作为一次启动时延，随后进入带宽竞争；`AS_SEND_LAT` 另以微秒设置发送启动开销，默认 0。未使用参考实现的固定包头膨胀和 NVLS 小流尺寸修正。
- 带宽分配的复现实验应记录仲裁模式、类别权重、块划分和队列代理。逐流模式的带宽份额会随分块数变化。
- NIC、端口和其他瓶颈必须通过共享链路在拓扑中显式表达；没有额外的全网带宽池。相同端点的本地传输不在本后端计入显存拷贝成本。
- 不模拟 PFC、ECN/DCQCN、重传、微突发或包丢失；非零链路错误率会明确报错。正式性能结论仍需 ns-3 或实测校准。
- 当前上游 PAT FlowModel 缺少接收和依赖元信息，flowSim 会明确报错。需要 Ring 基线时显式设置 `SIMAI_PAT_ENABLE=0`，不会静默改变算法。Ring 与 NVLS 的实际执行范围以验证记录为准。

## 验证记录

本次远端原始记录位于 `tests/2026-11-17_09-21-54/`，包括 `meta.json`、各次构建/验证日志、原始逐流结果和最终 `summary.json`。早期失败和修复后的复验分开保存，最终执行清单、通过/失败/跳过数量与源码身份以 `summary.json` 为准。

这些记录验证网络后端和集合通信接入，不代表已经完成 LLM 调度或证明策略性能收益。本次没有运行 ns-3 精度校准。
