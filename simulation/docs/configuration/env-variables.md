# SimAI Environment Variables Reference

> Historical reference for the upstream standalone ns-3 frontend. See [build options](build-options.md) for this checkout.

> [中文版](../CN/configuration/env-variables.md)

## Simulation Environment Variables

These variables control the behavior of `SimAI_simulator` (ns3 mode).

| Variable | Default | Unit | Scope | Description |
|---|---|---|---|---|
| `AS_SEND_LAT` | Not set (use table) | **nanoseconds (ns)** | entry.h (ns3 frontend) | Override per-flow send latency. Highest priority — overrides all send_lat_table lookups. |
| `AS_NVLS_ENABLE` | `0` | - | MockNcclGroup.cc | Enable NVLS algorithm for AllReduce (H20/H100/H800) |
| `AS_NVLSTREE_ENABLE` | `0` | - | MockNcclGroup.cc | Enable NVLS Tree algorithm |
| `AS_PXN_ENABLE` | `0` | - | MockNcclGroup.cc | Enable PXN cross-node proxy |
| `AS_LOG_LEVEL` | `INFO` | - | System-wide | Log verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

### AS_SEND_LAT Details

**Unit: nanoseconds (ns)**. The send_lat_table default values range from 6000 to 22000 ns depending on algorithm, protocol, and link type.

| Example Value | Meaning |
|---|---|
| Not set | Use send_lat_table[algo][proto] (7200ns for Ring+LL+NVLINK, 22000ns for PAT+Simple+NET, etc.) |
| `AS_SEND_LAT=6` | 6 ns — effectively disables send latency (for fast testing) |
| `AS_SEND_LAT=7200` | 7200 ns = 7.2 us — matches Ring+LL+NVLINK table value |
| `AS_SEND_LAT=22000` | 22000 ns = 22 us — matches PAT+Simple+NET table value |

> **Warning**: Some older documentation (Tutorial.md) describes AS_SEND_LAT as "unit is us, default 6". This is inaccurate. The actual unit is **nanoseconds** as confirmed by code analysis and experiment.

The legacy standalone ns-3 frontend reads `AS_SEND_LAT` in nanoseconds. The current standalone flowSim executable reads it in microseconds. For the request-level backends, use the [CLI configuration](../inference/interfaces.md).

## SimCCL Integration Variables

SimCCL (the collective communication modeling layer) has its own environment variables. See:
- [SimCCL Environment Variables](../../SimCCL/docs/configuration/env-variables.md) — Standalone variables
- [SimCCL Integration Guide](../../SimCCL/docs/integration/integration-with-simai.md) — Cross-module variables

## Relationship with send_lat_table

The `send_lat_table` in `entry.h` provides per-(algorithm, protocol, link_type) send latency values. When `AS_SEND_LAT` is not set, each flow uses the table value matching its algorithm and protocol. When set, ALL flows use the override value.

For detailed analysis of the table mechanism, see [send-lat-analysis.md](send-lat-analysis.md).

---

> Last edited: 2026-06-25
