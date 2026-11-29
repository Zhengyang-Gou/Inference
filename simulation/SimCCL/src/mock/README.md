# SimCCL Mock — Versioned Translation Layer

The `mock/` directory contains the MockNccl translation layer that converts
NCCL collective decisions (algorithm/protocol/channel/chunk) into FlowModels
consumed by the ns3 network simulator.

## Directory Layout

```
mock/
├── v2.20/    NCCL v2.20.5 semantics (legacy baseline)
├── v2.30/    NCCL v2.30.7 semantics (PAT algorithm, protocol-aware, default)
└── README.md (this file)
```

## Build selection

The standalone planner accepts `v2.20` or `v2.30` as the argument to `bash build.sh` in `SimCCL/src/`. The online planner in both Inference backends uses `v2.30`. See the [backend build guide](../../../docs/getting_started/installation.md).

## Version Differences

| Feature | v2.20 | v2.30 |
|---|---|---|
| Algorithms | Ring/Tree/NVLS/NVLS_TREE | + PAT (Parallel Aggregated Trees) |
| Protocol awareness | Default OFF (UNDEF) | Default ON (LL/LL128/Simple) |
| PAT FlowModel branch | N/A | AllGather/ReduceScatter multi-node |
