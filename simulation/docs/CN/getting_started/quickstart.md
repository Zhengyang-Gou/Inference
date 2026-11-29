# 运行请求级仿真

[English](../../getting_started/quickstart.md)

[构建双后端](installation.md)后，沿用 `RUN` 和 `CONDA`，在 `simulation/` 中运行。示例使用五条合成请求，所需拓扑、模型和性能 profile 均随仓库维护。

```bash
export PYTHONPATH="$PWD/src"
scenario=tests/scheduling/fixtures/scenario.json
for backend in flowsim ns3; do
  backend_options=()
  if [[ "$backend" == ns3 ]]; then
    backend_options=(--ns3-mtu 4096 --ns3-fast-intranode --ns3-ack-coalesce-pkts 8)
  fi
  "$CONDA" run -n simai --no-capture-output \
    python -B -m inference_sim run --scenario "$scenario" \
    --network-backend "$backend" --build-dir "$RUN/build/$backend" \
    --run-dir "$RUN/results/$backend" --binding-mode window_joint \
    --kv-gate-mode p_ffls --bandwidth-mode ep_priority --full-telemetry "${backend_options[@]}"
done
```

ns-3 示例启用机内专用交换路径的快速模式，报文和 ACK 参数记录在配置快照中。

每个后端的 `run_summary.json` 应记录 5 条请求全部完成、`incomplete` 和 `violations` 为空，并包含 `slo_goodput`。绑定决策和准入状态写入该后端输出目录下的 `results/scheduling_summary.json`。[接口约定](../../inference/interfaces.md)

需要检查全部回归用例及执行日志时，使用[调度回归入口](../../../tests/README.md)。
