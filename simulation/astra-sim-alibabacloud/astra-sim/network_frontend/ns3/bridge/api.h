// SimAI online packet-level bridge. One live engine per process.
// Use a single caller thread. The API reports errors via fs_status.
#ifndef SIMAI_NS3_BRIDGE_API_H
#define SIMAI_NS3_BRIDGE_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FS_BRIDGE_ABI_VERSION 1u

// The shared library is built with hidden visibility; only this ABI is exported.
#if defined(_WIN32)
#define FS_API __declspec(dllexport)
#elif defined(__GNUC__)
#define FS_API __attribute__((visibility("default")))
#else
#define FS_API
#endif

typedef enum fs_status {
  FS_OK = 0,
  FS_ERR_ARGUMENT = 1,
  FS_ERR_STATE = 2,
  FS_ERR_ROUTE = 3,
  FS_ERR_DUPLICATE_FLOW = 4,
  FS_ERR_OVERFLOW = 5,
  FS_ERR_NETWORK = 6,
  FS_ERR_INTERNAL = 7
} fs_status;

typedef struct fs_engine fs_engine;

// Fired when a submitted flow completes at simulated time ``finish_ns``.
// Implementations MUST NOT re-enter the engine (no advance/submit/destroy).
typedef void (*fs_completion_fn)(void* user, uint64_t flow_id, uint64_t finish_ns);

typedef struct fs_engine_config {
  uint32_t device_count; // total devices (NPUs + switches); indices in [0, device_count)
  uint32_t npu_count;    // first ``npu_count`` devices are NPUs
  uint32_t reserved;     // must be 0
} fs_engine_config;

typedef struct fs_link_spec {
  uint32_t src;
  uint32_t dst;
  double bandwidth_gbps; // decimal Gbps; 8 Gbps == 1 byte/ns
  double latency_us;     // microseconds; converted to ns as latency_us * 1000
  uint8_t bidirectional; // non-zero adds both (src, dst) and (dst, src)
  uint8_t reserved[7];   // must be 0
} fs_link_spec;

typedef struct fs_flow_spec {
  uint64_t flow_id;      // caller-assigned, non-zero, unique over the engine lifetime
  uint32_t src;
  uint32_t dst;
  uint64_t bytes;        // exact 64-bit byte count (must be <= 2^53 ABI v1 limit)
  int32_t tag;           // opaque caller tag; retained by the caller
  uint32_t reserved;     // must be 0
} fs_flow_spec;

typedef enum fs_bandwidth_mode {
  FS_BANDWIDTH_PER_FLOW = 0,
  FS_BANDWIDTH_CLASS_FAIR = 1,
  FS_BANDWIDTH_EP_PRIORITY = 2
} fs_bandwidth_mode;

typedef enum fs_traffic_class {
  FS_TRAFFIC_DEFAULT = 0,
  FS_TRAFFIC_KV = 1,
  FS_TRAFFIC_EP = 2
} fs_traffic_class;

typedef struct fs_bandwidth_policy {
  uint32_t mode;
  uint32_t reserved;
  double ep_weight;
  double kv_weight;
  uint64_t kv_queue_delay_ns;
} fs_bandwidth_policy;

typedef struct fs_flow_completion {
  uint64_t flow_id;
  uint64_t finish_ns;
} fs_flow_completion;

// Read-only link snapshot (stage H). Rates are integer milli-bytes per ns
// (56.25 B/ns == 56250) so Python budgeting stays exact without floating point.
typedef struct fs_link_observation {
  int32_t src;
  int32_t dst;
  int32_t active_flows;                 // active endpoint QPs using this port
  uint32_t reserved;
  uint64_t bandwidth_milli_bytes_per_ns;
  uint64_t share_milli_bytes_per_ns;    // port line rate while serializing a packet
  uint64_t in_flight_bytes;             // remaining QP bytes or switch MMU backlog
  uint64_t latency_ns;
  uint64_t pending_bytes;               // no synthetic startup queue on this backend
  int32_t pending_flows;
  uint32_t reserved2;
} fs_link_observation;

typedef struct fs_kv_link_observation {
  uint64_t bandwidth_milli_bytes_per_ns;
  uint64_t non_kv_milli_bytes_per_ns;
  uint64_t pending_non_kv_bytes;
  uint64_t remaining_kv_bytes;
  uint64_t kv_submitted_bytes;
  uint64_t latency_ns;
} fs_kv_link_observation;

typedef struct fs_engine_stats {
  uint64_t submitted;
  uint64_t completed;
  uint64_t bytes_submitted;
  uint64_t outstanding;
  uint64_t callbacks;
  uint64_t aborted;                 // flows still outstanding when destroyed
  uint64_t failed_submits;
  uint64_t duplicate_flow_attempts;
  uint64_t current_time_ns;
  uint64_t last_advance_target_ns;
  uint64_t advances;
} fs_engine_stats;

FS_API uint32_t fs_bridge_abi_version(void);

// Message of the most recent failure on this thread; empty string if none.
FS_API const char* fs_bridge_last_error(void);

FS_API fs_status fs_engine_create(const fs_engine_config* config,
                                  fs_completion_fn on_complete,
                                  void* user,
                                  fs_engine** out);

// Add a directed link (or both directions). Only valid before fs_engine_start.
FS_API fs_status fs_engine_add_link(fs_engine* engine, const fs_link_spec* link);

// Map the ABI v1 bandwidth modes to hardware PGs before start.
FS_API fs_status fs_engine_set_bandwidth_policy(fs_engine* engine, const fs_bandwidth_policy* policy);

// Build the topology and initialise the RDMA stack. Exactly once per engine.
FS_API fs_status fs_engine_start(fs_engine* engine);

FS_API fs_status fs_engine_now_ns(fs_engine* engine, uint64_t* out);

// ``has_event`` is 1 when a network event is scheduled; ``out`` is its time.
FS_API fs_status fs_engine_next_event_ns(fs_engine* engine, uint64_t* out, uint8_t* has_event);

// Process every network event with time <= time_ns, then set the clock to time_ns.
FS_API fs_status fs_engine_advance_to_ns(fs_engine* engine, uint64_t time_ns);

FS_API fs_status fs_flow_submit(fs_engine* engine, const fs_flow_spec* flow);
FS_API fs_status fs_kv_flow_submit(fs_engine* engine, const fs_flow_spec* flow);

// Same advance semantics, collecting completions in callback order.
FS_API fs_status fs_engine_advance_to_ns_batch(
    fs_engine* engine, uint64_t time_ns, const fs_flow_completion** completions,
    size_t* completed, uint64_t* next_event_ns, uint8_t* has_next_event);

// Stop at the first completion tick at or before limit_ns, draining that tick.
// With INT64_MAX as the limit and an empty queue, leave the clock at the last
// processed event. A finite limit with no completion advances to that limit.
FS_API fs_status fs_engine_step_until_ns_batch(
    fs_engine* engine, uint64_t limit_ns, uint64_t* reached_ns,
    const fs_flow_completion** completions, size_t* completed,
    uint64_t* next_event_ns, uint8_t* has_next_event);

// Submit in array order, stopping at the first error.
FS_API fs_status fs_flow_submit_batch(fs_engine* engine, const fs_flow_spec* flows,
                                      size_t count, uint8_t kv, size_t* accepted);

FS_API fs_status fs_flow_submit_classified_batch(fs_engine* engine, const fs_flow_spec* flows,
                                                 size_t count, uint32_t traffic_class,
                                                 uint64_t operation_id, size_t* accepted);

// Pure observation: never advances, settles or rescales the engine.
FS_API fs_status fs_engine_observe_link(fs_engine* engine, int32_t src, int32_t dst,
                                        fs_link_observation* out);

FS_API fs_status fs_engine_observe_kv_link(fs_engine* engine, int32_t src, int32_t dst,
                                           fs_kv_link_observation* out);

// Batch pure observation over ``count`` directed pairs [src0, dst0, src1, dst1, ...].
FS_API fs_status fs_engine_observe_links_batch(fs_engine* engine, const int32_t* pairs,
                                               size_t count, fs_link_observation* out);

FS_API fs_status fs_engine_observe_kv_links_batch(fs_engine* engine, const int32_t* pairs,
                                                  size_t count, fs_kv_link_observation* out);

FS_API fs_status fs_engine_stats_get(fs_engine* engine, fs_engine_stats* out);

FS_API fs_status fs_engine_destroy(fs_engine* engine, fs_engine_stats* out);

// Set before start. Fields are interpreted in host byte order as in the core ABI.
typedef struct fs_ns3_config {
  uint32_t cc_mode;               // 0=off, 1=DCQCN, 3=HPCC, 7=TIMELY, 8=DCTCP
  uint32_t enable_pfc;            // default 1
  uint32_t enable_ecn;            // default 1
  uint32_t packet_payload_bytes;  // default 1000; maximum 4096
  uint32_t switch_buffer_mib;     // default 32, in MiB
  uint32_t ecmp_seed;             // default 0x13572468
  uint32_t ep_priority_group;     // default 3 (per_flow) or 1 (class_fair / ep_priority), range 1..7
  uint32_t kv_priority_group;     // default 3, range 1..7
  uint32_t kv_low_priority_group; // default 4, range 1..7; explicit class selects the PG
  uint32_t reserved;              // must be 0
} fs_ns3_config;

// Path arrays are engine-owned and valid until destroy. KV reserve claims the next source port.
FS_API fs_status fs_ns3_flow_path(fs_engine* engine, uint64_t id, const uint32_t** nodes,
                           size_t* count, uint64_t* start_ns);
FS_API fs_status fs_ns3_kv_path(fs_engine* engine, uint32_t src, uint32_t dst, uint8_t reserve,
                         const uint32_t** nodes, size_t* count);

typedef struct fs_ns3_path_totals {
  uint32_t src;
  uint32_t dst;
  uint64_t ep_flows;
  uint64_t ep_bytes;
  uint64_t kv_flows;
  uint64_t kv_bytes;
} fs_ns3_path_totals;

// Optional summary telemetry. Enable on a running engine before any submission.
// This mode requires strictly increasing flow IDs and replaces flow_path().
FS_API fs_status fs_ns3_enable_compact_path_stats(fs_engine* engine);

// Consume completed paths in order. Earlier entries are credited on error.
// FS_TRAFFIC_DEFAULT discards the paths without contributing to the counters.
FS_API fs_status fs_ns3_collect_completed_paths(
    fs_engine* engine, const uint64_t* ids, size_t count, uint32_t traffic_class);

// Output is valid until the next read or until destroy.
FS_API fs_status fs_ns3_compact_path_totals(
    fs_engine* engine, const fs_ns3_path_totals** totals, size_t* count);

FS_API fs_status fs_engine_set_ns3_config(fs_engine* engine, const fs_ns3_config* config);

typedef enum fs_ns3_pg_scheduler {
  FS_NS3_PG_SCHED_SP = 0,
  FS_NS3_PG_SCHED_DWRR = 1
} fs_ns3_pg_scheduler;

typedef struct fs_ns3_pg_config {
  uint32_t pg_scheduler;
  uint32_t reserved;    // must be 0
  double pg_weights[8]; // PG 0 must be 0; PG 1..7 default to 1 and must be finite and positive
} fs_ns3_pg_config;

// Set before start. With class_fair, DWRR is required and the bandwidth policy
// supplies the weights of the EP and KV PGs. This extension preserves ABI v1.
FS_API fs_status fs_engine_set_ns3_pg_config(fs_engine* engine, const fs_ns3_pg_config* config);

typedef struct fs_ns3_ack_config {
  uint32_t ack_coalesce_pkts;  // default 1; range 1..64; >1 requires cc_mode 0 or 1
  uint32_t reserved;           // must be 0
} fs_ns3_ack_config;

// Set before start. Coalesces cumulative ACKs on in-order data frames while
// keeping immediate ACKs on tail frames, window bounds, ECN marks, and NACKs.
FS_API fs_status fs_engine_set_ns3_ack_config(fs_engine* engine, const fs_ns3_ack_config* config);

// Set before start. Declares edge-disjoint intra-node fabric switches whose
// 2-hop GPU->switch->GPU flows are settled by an exact dynamic max-min flow
// domain sharing the simulator clock, while all other flows traverse ns-3.
FS_API fs_status fs_engine_set_ns3_intranode_switches(
    fs_engine* engine, const uint32_t* switch_ids, size_t count);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // SIMAI_NS3_BRIDGE_API_H
