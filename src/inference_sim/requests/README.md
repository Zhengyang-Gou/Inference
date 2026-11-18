# 请求生命周期与固定 P/D 交接

状态：G 阶段（2026-11-17）已实现并验收。证据见 `simulation/tests/2026-11-17_20-21-42/`。

## 组成

| 文件 | 职责 |
| --- | --- |
| `state.py` | `RequestState` 状态机、`RequestRecord` 时间线（到达、首 token、每 token、finish） |
| `pipeline.py` | `FixedBindingPipeline`：固定 P/D 对、逐层 KV 即发、首 token、D 四条件门控、解码步与清理 |

## 关键约定

- 首 token 由 prefill 产生（`source=prefill`），其余由 decode 产生；单 token 请求不建立 decode 预留、不产生传输。
- 每层 KV 在该层完成时立即提交传输，携带 KV 块身份；源端对象在传输完成后才释放。
- D 侧必须同时满足：P 完成、全部必需 KV 到达、交接信息、D 侧预留已转换；缺一即停留在 `handoff_wait`。
- 取消仅支持 prefill 开始前；超时会回滚未写入的预留并释放已到达但不再使用的对象。

## 边界

- 单一固定 P/D 对、`pp=1`；窗口式绑定属 K。
- 解码每步一个 token，无跨请求连续批处理。

接口与限制详见 `simulation/docs/inference/interfaces.md` 第 12 节。
