# ns-3 包级在线桥接

`libns3_bridge.so` 在进程内运行锁定版本的 ns-3 Qbb/RDMA 栈。`api.h` 提供 ABI v1 的动态导出符号，包括包级配置入口 `fs_engine_set_ns3_config`、`fs_engine_set_ns3_pg_config` 、`fs_engine_set_ns3_ack_config` 和 `fs_engine_set_ns3_intranode_switches`、`fs_engine_step_until_ns_batch` 以及读取实际路径的 `fs_ns3_flow_path`、`fs_ns3_kv_path`。一个进程同时持有一个引擎，调用由同一线程串行执行。

## 构建

在 s223 的 `simulation` 目录中，用已有的 `simai` 环境和真实上海时间戳运行目录构建。

```bash
/home/s223/miniconda3/bin/conda run -n simai --no-capture-output \
  bash scripts/build_ns3_bridge.sh --build-dir "$RUN/build/ns3" --jobs 8
```

`bash scripts/build.sh -c ns3_bridge --build-dir "$RUN/build/ns3" --jobs 8` 转发同一构建入口。产物为 `$RUN/build/ns3/libns3_bridge.so` 与 `$RUN/build/ns3/libsimccl_plan.so`。构建工程在 `--build-dir` 内复制 ns-3 源码、生成头文件，并应用 [桥接构建补丁](../../../../build/simai_ns3_bridge/ns3-bridge.patch)。补丁将事件 UID 扩展为 64 位，在交换机和 NIC 出口执行 PG 仲裁，在原生 ECMP 哈希中加入 PG，并适配单个 QbbChannel 的双向时延、PFC 开关、INT 头偏移和 RDMA 完成清理。共享库内置所需的 ns-3 对象，动态导出表仅含 C ABI。

## 时钟与流

- `fs_engine_add_link` 注册有向边。启动时每对节点只安装一个双向 QbbChannel，两端可以配置各自的速率和传播时延。GPU 是 RDMA 端点，其余设备是交换机。反向 BFS 保留有向等跳最短路径，RDMA 数据和 ACK 各自需要可达。
- `fs_engine_next_event_ns` 跳过已取消的事件。`fs_engine_advance_to_ns` 和批量入口处理目标纳秒及之前的全部事件，包含同刻派生事件。非批量调用执行 C 完成回调。批量调用返回按完成顺序排列的库内数组，数组有效期至下次推进或销毁。
- `fs_engine_step_until_ns_batch` 跳过仅含内部网络事件的时刻，在首个流完成的纳秒排空同刻事件并返回。若先到有限上界，则精确停在上界。传入 `INT64_MAX` 时，事件队列排空后保留最后处理时刻。
- 流 ID 在引擎生命周期内唯一。远程流由原生 RDMA QP 发送并在最终 ACK 到达后完成。同设备流在当前时刻安排完成事件。零字节远程流在所选数据路径的传播时延后完成。大流在同一路径上使用连续的 RDMA QP 段来容纳 32 位线上序号，上层只收到一次完成回调。每个源、目的 GPU 对的源端口从 10000 递增，在 10000–59999 范围内避开仍在途的四元组。

## 机内 NVLink 快速通道

`--ns3-fast-intranode` 由 Python 识别仅直连同一服务器至少两张 GPU 的星型交换机，排除 NIC。启动前可通过 `fs_engine_set_ns3_intranode_switches` 声明这些交换机，传入空列表可清除声明。C ABI 校验设备 ID、重复声明、交换机之间的连边及重复的有向 GPU 对路径。开启 `--kv-isolated-plane` 时，两套物理平面分别建立机内域。

声明的交换机和端口由桥接层管理。命中 `GPU → fabric → GPU` 的流在两条有向边的传播延迟后进入同一交换机内的动态 max-min 求解，按流共享链路容量。激活和完成都会结算剩余字节并更新该交换机的速率。机内域与包级域共用纳秒时钟、流完成入口和路径查询接口。FIFO 门控可直接查到机内 KV 路径。机内链路快照报告实际分配速率、传输中流数及等待传播的流数，剩余字节包含传播等待中的载荷。

其余路径在 ns-3 中执行完整 RoCEv2 包级仿真，包括 NIC、Leaf 和 Spine 上的 ECMP、MMU、PG 仲裁、ACK 与拥塞控制。该选项默认关闭，`config_snapshot.json` 和 `run_summary.json` 的 `ns3_config.fast_intranode` 记录实际设置。flowSim 入口会拒绝该选项。

## 拥塞控制与优先级

默认使用 DCQCN、PFC 和 ECN，交换机共享 MMU 为 32 MiB，RDMA payload 为 1000 B。通过 `fs_engine_set_ns3_config` 可在启动前关闭 CC 或选择 HPCC、TIMELY、DCTCP。ECN 水位按端口速率缩放。

交换机数据 PG 的包按到达顺序进入原生 FIFO。NIC 在每个数据 PG 内按 QP 轮询，发送资格取决于窗口、拥塞控制的 pacing 和 PFC。PG 0 传输 ACK、NACK、CNP 与 PFC 等控制帧，于下一次端口出队时优先发送，线上正在发送的帧先发完。数据 PG 1–7 支持以下两种仲裁。

- SP 选择编号最小且可发送的 PG。
- DWRR 在可发送的 PG 间按权重分配字节额度。最小权重对应一个最大线上帧，量程受限时按共同因子缩放量子并取整为字节。每次按实际线上帧长扣减额度，未用完的额度留到下轮。空队列或不可发送的 PG 跳过并清除剩余额度。

| 分类提交编号 | 数据 PG |
| --- | --- |
| `0` 普通流 | 3 |
| `1` KV，或 `fs_kv_flow_submit` | `kv_priority_group`，默认 3 |
| `2` EP | `ep_priority_group`，由带宽模式推导 |
| `10`–`17` KV 指定队列 | 类别编号减 10 后夹紧至 1–7 |

C 调用方在启动前可用 `fs_engine_set_ns3_pg_config` 设置 `FS_NS3_PG_SCHED_SP`（0）或 `FS_NS3_PG_SCHED_DWRR`（1）。`pg_weights[0]` 为 0，`pg_weights[1..7]` 为有限正数，默认均为 1。ABI v1 核心接口和 `fs_ns3_config` 的结构布局保持兼容。分类入口沿用 ABI 的 EP 操作 ID 参数，队列仲裁只使用 PG、发送资格和线上字节数。传入非零 `kv_queue_delay_ns` 会返回 `FS_ERR_ARGUMENT`，排队时延由包级链路和队列产生。`kv_low_priority_group` 保留给调用方的低优先级策略，可通过显式类别选择对应 PG。

## 累计 ACK

启动前可用 `fs_engine_set_ns3_ack_config` 或 `--ns3-ack-coalesce-pkts N` 设置累计 ACK 的最大请求间隔。默认 `N=1`，逐包确认。可选范围为 1–64。DCQCN 和关闭拥塞控制时支持批量确认，HPCC、TIMELY 和 DCTCP 要求 `N=1`。独立的 `fs_ns3_ack_config` 由包数和一个取零的保留字段组成。

发送端以窗口的四分之一限制请求间隔，并在窗口将满及每个 RDMA 段的尾包上设置 `AckReq`。该标志通过仿真内的包元数据传递。接收端逐包推进期望序号，遇到 `AckReq` 或 ECN 标记时发送累计 ACK，在上游判定乱序时发送 NACK。ECN 反馈沿用原有 CNP 标记和降速处理。NACK 恢复时重新计算请求间隔。

`config_snapshot.json` 与 `run_summary.json` 的 `ns3_config` 均记录 `ack_coalesce_pkts`。增大该值会改变 ACK 流量和仿真时序。flowSim 入口会拒绝该选项。

## 链路观测

`bandwidth_milli_bytes_per_ns` 为端口线速，400 Gbps 对应 50000，`latency_ns` 为该方向传播时延。`share_milli_bytes_per_ns` 在端口正在发送时等于线速。GPU 端口报告在该端口发送的活跃 QP 数和 `GetBytesLeft()` 载荷字节。交换机端口报告 MMU 中的包字节数，按包的 KV 标记区分两类积压。GPU 的累计 KV 字节是提交载荷，交换机的累计 KV 字节是入队包字节。单条和批量读取均为只读快照。

`--summary-only` 在支持摘要路径统计的共享库上启用 `fs_ns3_enable_compact_path_stats`。每个通信操作完成时，`fs_ns3_collect_completed_paths` 按实际有向路径累计 EP 和 KV 载荷字节，并释放已统计的路径记录。流 ID 由请求运行时按递增顺序分配。完整遥测使用原有逐流路径接口，旧共享库继续使用 Python 汇总。网卡发送状态仍按相同的仿真时刻采样。

## Python 入口

`python -m inference_sim run --network-backend ns3 --scenario <场景> --run-dir "$RUN/results/ns3" --build-dir "$RUN/build/ns3"` 使用包级后端。

| `--bandwidth-mode` | EP PG | KV PG | 默认仲裁 |
| --- | ---: | ---: | --- |
| `per_flow`（ns-3 默认） | 3 | 3 | SP |
| `ep_priority` | 1 | 3 | SP |
| `class_fair` | 1 | 3 | DWRR，EP 与 KV PG 权重分别取 `--ep-weight` 和 `--kv-weight` |

`--ns3-ep-pg` 和 `--ns3-kv-pg` 可覆盖队列映射。`per_flow` 只指定 KV PG 时，EP 沿用该 PG；`class_fair` 只指定 `--ns3-kv-pg 1` 时，EP 默认取 PG 2；`ep_priority` 在 SP 下要求 EP PG 编号小于 KV PG。`--ns3-pg-scheduler {sp,dwrr}` 可显式设置仲裁，`class_fair` 要求 DWRR。同 PG 的 EP 与 KV 只能使用相同权重。启动时传入非零 `--kv-queue-delay-ns` 会报错。`config_snapshot.json` 和 `run_summary.json` 均在 `ns3_config` 中记录生效的 `pg_scheduler`、`ep_priority_group`、`kv_priority_group` 和按 PG 编号排列的 `pg_weights`。SP 模式按编号仲裁，记录的权重仅供配置查阅。

### 同一场景切换后端

在 s223 的 `simulation` 目录和 `simai` 环境执行。两个构建共用一个时间戳父目录。每种后端写入自己的结果目录。

```bash
RUN="$PWD/tests/$(TZ=Asia/Shanghai date +%Y-%m-%d_%H-%M-%S)"
mkdir "$RUN" || exit 1
bash scripts/build_flowsim.sh --build-dir "$RUN/build/flowsim" --jobs 8
bash scripts/build_ns3_bridge.sh --build-dir "$RUN/build/ns3" --jobs 8
for backend in flowsim ns3; do
    PYTHONPATH=src python -m inference_sim run --scenario configs/scenarios/moe64-fifo.json \
        --network-backend "$backend" --build-dir "$RUN/build" --run-dir "$RUN/results/$backend"
done
```

请求、批次、模型、计算 profile 和部署来自同一份场景。包级的 FIFO 准入在授权时预留 RDMA 源端口，按选定的 ECMP 路径和物理平面扣除预算。Stage M 的逐流和汇总文件按该路径统计载荷字节，隔离模式用 `plane` 区分两套同名链路。详细文件的 `active_ns` 是 QP 可以开始发送的时刻，`overlap_ns` 统计两类 QP 生命周期在同一有向链路上的重叠。网卡发送状态按采样时刻另行读取。

包级 `--predict` 会在独立进程中按相同配置预演整份工作负载，并在正式运行前核对场景、计算 profile 和初始快照。它需要额外一次包级运行的时间，以及同时容纳两个拓扑的内存。
