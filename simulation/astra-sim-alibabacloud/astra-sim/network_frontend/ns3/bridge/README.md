# ns-3 包级在线桥接

`libns3_bridge.so` 在进程内运行锁定版本的 ns-3 Qbb/RDMA 栈。`api.h` 提供 ABI v1 的 20 个核心符号、`fs_engine_set_ns3_config` 和 `fs_engine_step_until_ns_batch`。一个进程同时持有一个引擎，调用由同一线程串行执行。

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
- 流 ID 在引擎生命周期内唯一。远程流由原生 RDMA QP 发送并在最终 ACK 到达后完成。同设备流在当前时刻安排完成事件。每个源、目的 GPU 对的源端口从 10000 递增，在 10000–59999 范围内避开仍在途的四元组。

## 拥塞控制与优先级

默认使用 DCQCN、PFC 和 ECN，交换机共享 MMU 为 32 MiB，RDMA payload 为 1000 B。`fs_engine_set_ns3_config` 在启动前也支持关闭 CC 或配置 HPCC、TIMELY、DCTCP。ECN 水位按端口速率缩放。ACK、NACK 和拥塞控制报文使用 PG 0，交换机在每次出队时优先选择编号较小且未暂停的数据 PG。

| 分类提交编号 | 数据 PG |
| --- | --- |
| `0` 普通流 | 3 |
| `1` KV，或 `fs_kv_flow_submit` | `kv_priority_group`，默认 3 |
| `2` EP | `ep_priority_group`，默认 1 |
| `10`–`17` KV 指定队列 | 类别编号减 10 后夹紧至 1–7 |

分类入口与 flowSim 一致，KV=1、EP=2。ABI 核心符号和结构体布局一致。兼容入口 `fs_engine_set_bandwidth_policy` 校验策略参数，实际带宽由 Qbb 出队、链路和 RDMA 拥塞控制决定。`kv_low_priority_group` 保留给后续策略，Step 1 可用显式类别选择低优队列。

## 链路观测

`bandwidth_milli_bytes_per_ns` 为端口线速，400 Gbps 对应 50000，`latency_ns` 为该方向传播时延。`share_milli_bytes_per_ns` 在端口正在发送时等于线速。GPU 端口报告在该端口发送的活跃 QP 数和 `GetBytesLeft()` 载荷字节。交换机端口报告 MMU 中的包字节数，按包的 KV 标记区分两类积压。GPU 的累计 KV 字节是提交载荷，交换机的累计 KV 字节是入队包字节。单条和批量读取均为只读快照。

## Python 入口

`python -m inference_sim run --network-backend ns3 --scenario <场景> --run-dir "$RUN/results/ns3" --build-dir "$RUN/build/ns3"` 使用包级后端。Stage M 的 `class_fair` 与 `per_flow` 默认使用同一 EP/KV PG，`ep_priority` 默认使用 EP PG1 与 KV PG3。显式 `--ns3-ep-pg` 与 `--ns3-kv-pg` 可覆盖默认映射。配置与结果快照记录实际后端和生效 PG。
