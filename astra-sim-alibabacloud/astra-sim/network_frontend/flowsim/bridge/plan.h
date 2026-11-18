// SimCCL collective planner: narrow C ABI used by inference_sim.communication.
//
// The planner is deliberately separate from the flowSim bridge: SimCCL decides
// *which point-to-point flows* a collective turns into (channel/chunk schedule),
// while the bridge owns the network state and timing. One planner context
// describes one communication group's internal topology.
//
// Dependencies: SimCCL emits two relation sets per flow.
//   * parent_flow_id: chunk ordering inside a channel (chunk N waits for N-1);
//   * prev: ring data predecessors.
// flowSim has no data-readiness model, and a ring's prev relation is cyclic by
// construction (every rank waits for its upstream), so only parent_flow_id is
// exported as a scheduling edge. prev is exported as informational data
// precedence and must not be used to gate submission, otherwise a ring
// deadlocks. This is recorded in the interface document and tested.
#ifndef SIMAI_SIMCCL_PLAN_H
#define SIMAI_SIMCCL_PLAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define SC_API __declspec(dllexport)
#elif defined(__GNUC__)
#define SC_API __attribute__((visibility("default")))
#else
#define SC_API
#endif

#define SC_PLAN_ABI_VERSION 1u

typedef enum sc_status {
  SC_OK = 0,
  SC_ERR_ARGUMENT = 1,
  SC_ERR_STATE = 2,
  SC_ERR_UNSUPPORTED = 3,
  SC_ERR_EMPTY = 4,
  SC_ERR_INTERNAL = 5
} sc_status;

typedef struct sc_plan sc_plan;

// ``group_type``: 0 = TP (intra-node ring), 1 = DP (multi-node, PAT eligible).
// ``gpu_type``: 0 = H20, 1 = H100, 2 = H800, 3 = A100, 4 = A800.
typedef struct sc_plan_config {
  uint32_t ranks;
  uint32_t gpus_per_node;
  uint32_t nodes;
  uint32_t tp;
  uint32_t dp;
  uint32_t pp;
  uint32_t ep;
  uint32_t dp_ep;
  uint32_t gpu_type;
  uint32_t group_type;
  uint32_t reserved[2];
} sc_plan_config;

typedef struct sc_flow {
  int32_t flow_id; // SimCCL flow id, unique inside one plan result
  int32_t src;     // local rank
  int32_t dst;     // local rank
  uint64_t bytes;
  int32_t channel_id;
  int32_t chunk_id;
  int32_t chunk_count;
} sc_flow;

typedef struct sc_edge {
  int32_t from; // predecessor flow id
  int32_t to;   // dependent flow id
} sc_edge;

typedef struct sc_plan_result {
  sc_flow* flows;
  uint32_t flow_count;
  sc_edge* edges;
  uint32_t edge_count;
  int32_t algorithm; // NCCL algo id: 1 = Ring, 6 = PAT, ...
  int32_t protocol;
  int32_t group_type;
  uint32_t reserved;
} sc_plan_result;

SC_API uint32_t sc_plan_abi_version(void);
SC_API const char* sc_plan_last_error(void);

SC_API sc_status sc_plan_create(const sc_plan_config* config, sc_plan** out);
SC_API sc_status sc_plan_collective(sc_plan* plan, uint32_t op, uint64_t bytes,
                                    sc_plan_result* out);
SC_API void sc_plan_result_free(sc_plan_result* result);
SC_API sc_status sc_plan_destroy(sc_plan* plan);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // SIMAI_SIMCCL_PLAN_H
