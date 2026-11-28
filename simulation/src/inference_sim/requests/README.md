# 请求生命周期与固定 P/D 交接

状态：G 阶段（2026-11-17）已实现并验收。证据见 `simulation/tests/2026-11-17_20-21-42/`。

## 组成

| 文件 | 职责 |
| --- | --- |
| `state.py` | `RequestState` 状态机、`RequestRecord` 时间线（到达、首 token、每 token、finish） |
| `pipeline.py` | `FixedBindingPipeline`：执行已分配的 P/D 绑定、传输 KV、发出首 token 并推进 Decode 与资源清理 |

## 关键约定

- 首 token 由 prefill 产生（`source=prefill`），其余由 decode 产生；单 token 请求不建立 decode 预留、不产生传输。
- 逐层模式在各层 KV 写完后提交分块传输。整块模式在 Prefill 完成后传输完整 prompt KV。源端对象在相应传输完成后释放。
- D 侧必须同时满足：P 完成、全部必需 KV 到达、交接信息、D 侧预留已转换；缺一即停留在 `handoff_wait`。
- 取消仅支持 prefill 开始前；超时会回滚未写入的预留并释放已到达但不再使用的对象。

## 边界

- 固定和轮询绑定为每个请求确定 P/D 实例与 rank，`FixedBindingPipeline` 执行该绑定。
- 支持 `pp=1`，Decode 每步为队列中的每个入批请求生成一个 token。

接口与限制详见 `simulation/docs/inference/interfaces.md` 第 12 节。
