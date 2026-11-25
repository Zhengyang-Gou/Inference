# ns-3 包级在线桥接

`libns3_bridge.so` 在进程内运行锁定版本的 ns-3 Qbb/RDMA 栈。`api.h` 提供 ABI v1 的 20 个核心符号、`fs_engine_set_ns3_config`、`fs_engine_step_until_ns_batch` 以及读取实际路径的 `fs_ns3_flow_path`、`fs_ns3_kv_path`。一个进程同时持有一个引擎，调用由同一线程串行执行。

## 构建

在 s223 的 `simulation` 目录中，用已有的 `simai` 环境和真实上海时间戳运行目录构建。

```bash
/home/s223/miniconda3/bin/conda run -n simai --no-capture-output \
  bash scripts/build_ns3_bridge.sh --build-dir "$RUN/build/ns3" --jobs 8
```

`bash scripts/build.sh -c ns3_bridge --build-dir "$RUN/build/ns3" --jobs 8` 转发同一构建入口。产物为 `$RUN/build/ns3/libns3_bridge.so` 与 `$RUN/build/ns3/libsimccl_plan.so`。构建工程在 `--build-dir` 内复制 ns-3 源码、生成头文件，并应用 [桥接构建补丁](../../../../build/simai_ns3_bridge/ns3-bridge.patch)。补丁在原生交换机出队处执行严格 PG 优先级，在原生 ECMP 哈希中加入 PG，并适配单个 QbbChannel 的双向时延、PFC 开关、INT 头偏移和 RDMA 完成清理。共享库内置所需的 ns-3 对象，动态导出表仅含 C ABI。

## 时钟与流

- `fs_engine_add_link` 注册有向边。启动时每对节点只安装一个双向 QbbChannel，两端可以配置各自的速率和传播时延。GPU 是 RDMA 端点，其余设备是交换机。反向 BFS 保留有向等跳最短路径，RDMA 数据和 ACK 各自需要可达。
- `fs_engine_next_event_ns` 跳过已取消的事件。`fs_engine_advance_to_ns` 和批量入口处理目标纳秒及之前的全部事件，包含同刻派生事件。非批量调用执行 C 完成回调。批量调用返回按完成顺序排列的库内数组，数组有效期至下次推进或销毁。
- `fs_engine_step_until_ns_batch` 跳过仅含内部网络事件的时刻，在首个流完成的纳秒排空同刻事件并返回。若先到有限上界，则精确停在上界。传入 `INT64_MAX` 时，事件队列排空后保留最后处理时刻。
- 流 ID 在引擎生命周期内唯一。远程流由原生 RDMA QP 发送并在最终 ACK 到达后完成。同设备流在当前时刻安排完成事件。零字节远程流在所选数据路径的传播时延后完成。大流在同一路径上使用连续的 RDMA QP 段来容纳 32 位线上序号，上层只收到一次完成回调。每个源、目的 GPU 对的源端口从 10000 递增，在 10000–59999 范围内避开仍在途的四元组。

## 拥塞控制与优先级

默认使用 DCQCN、PFC 和 ECN，交换机共享 MMU 为 32 MiB，RDMA payload 为 1000 B。`fs_engine_set_ns3_config` 在启动前也支持关闭 CC 或配置 HPCC、TIMELY、DCTCP。ECN 水位按端口速率缩放。ACK、NACK 和拥塞控制报文使用 PG 0，交换机在每次出队时优先选择编号较小且未暂停的数据 PG。

| 分类提交编号 | 数据 PG |
| --- | --- |
| `0` 普通流 | 3 |
| `1` KV，或 `fs_kv_flow_submit` | `kv_priority_group`，默认 3 |
| `2` EP | `ep_priority_group`，默认 1 |
| `10`–`17` KV 指定队列 | 类别编号减 10 后夹紧至 1–7 |

分类入口与 flowSim 一致，KV=1、EP=2。ABI 核心符号和结构体布局一致。`fs_engine_set_bandwidth_policy` 配置 NIC 与交换机出口的数据包仲裁。相同 PG 内，`per_flow` 按流分配服务，`class_fair` 按 EP 操作和有向 KV 连接聚合，以线上包长除以各自权重累计服务量。显式配置了不同 PG 时，严格优先级先于组内权重生效。`kv_queue_delay_ns` 只在 EP 所选数据路径与在途 KV 共享有向链路时延迟 EP 启动。`kv_low_priority_group` 保留给后续策略，Step 1 可用显式类别选择低优队列。

## 链路观测

`bandwidth_milli_bytes_per_ns` 为端口线速，400 Gbps 对应 50000，`latency_ns` 为该方向传播时延。`share_milli_bytes_per_ns` 在端口正在发送时等于线速。GPU 端口报告在该端口发送的活跃 QP 数和 `GetBytesLeft()` 载荷字节。交换机端口报告 MMU 中的包字节数，按包的 KV 标记区分两类积压。GPU 的累计 KV 字节是提交载荷，交换机的累计 KV 字节是入队包字节。单条和批量读取均为只读快照。

## Python 入口

`python -m inference_sim run --network-backend ns3 --scenario <场景> --run-dir "$RUN/results/ns3" --build-dir "$RUN/build/ns3"` 使用包级后端。Stage M 的 `class_fair` 与 `per_flow` 默认使用同一 EP/KV PG，`ep_priority` 默认使用 EP PG1 与 KV PG3。显式 `--ns3-ep-pg` 与 `--ns3-kv-pg` 可覆盖默认映射。配置与结果快照记录实际后端和生效 PG。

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
