# Run a request-level simulation

[中文版](../CN/getting_started/quickstart.md)

After [building both backends](installation.md), keep the same `RUN` and `CONDA` variables and run these commands from `simulation/`. The scenario contains five synthetic requests with tracked topology, model and profile inputs.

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

The ns-3 example enables the accelerated path on dedicated intra-node switches. The packet and ACK options are recorded in the configuration snapshot.

Check each backend's `run_summary.json` for five finished requests, empty `incomplete` and `violations` lists, and `slo_goodput`. The decisions and admission status are in `results/scheduling_summary.json` under the same backend output directory. [Interface reference](../inference/interfaces.md)

To run the full regression with recorded assertions and logs, use the [scheduling regression entry point](../../tests/README.md).
