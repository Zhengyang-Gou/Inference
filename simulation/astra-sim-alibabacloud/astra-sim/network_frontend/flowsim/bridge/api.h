// SimAI flowSim online bridge: narrow C ABI used by the Python adapter.
//
// Scope (stage B): one persistent engine per process, dynamic flow submission
// during a run, explicit clock advancement, exactly-once completion callbacks.
//
// The C++ engine keeps static state (FlowSim / Topology / EventQueue), therefore
// exactly one live engine is allowed at a time. Creating a second engine while
// one is alive fails with FS_ERR_STATE; this is an explicit limitation, not
// multi-engine isolation.
//
// All functions are single-threaded. No C++ exception crosses this ABI: every
// entry point catches, stores a message readable through fs_bridge_last_error()
// and returns a status code.
#ifndef SIMAI_FLOWSIM_BRIDGE_API_H
#define SIMAI_FLOWSIM_BRIDGE_API_H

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
  FS_ERR_ARGUMENT = 1,       // invalid argument or invalid state transition
  FS_ERR_STATE = 2,          // engine not started / already started / not alive
  FS_ERR_ROUTE = 3,          // no route between the requested endpoints
  FS_ERR_DUPLICATE_FLOW = 4, // flow_id already accepted during this run
  FS_ERR_OVERFLOW = 5,       // bytes/time outside the representable range
  FS_ERR_NETWORK = 6,        // flowSim rejected the network operation
  FS_ERR_INTERNAL = 7        // unexpected internal failure
} fs_status;

typedef struct fs_engine fs_engine;

// Invoked exactly once per accepted flow when its transfer completes.
// ``finish_ns`` is the engine clock at the completion event.
typedef void (*fs_completion_fn)(void* user, uint64_t flow_id, uint64_t finish_ns);

typedef struct fs_engine_config {
  uint32_t device_count; // total devices (NPUs plus switches)
  uint32_t npu_count;    // ids [0, npu_count) are NPUs; the rest are switches
  uint32_t reserved;     // must be 0
} fs_engine_config;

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
  uint32_t mode;       // fs_bandwidth_mode
  uint32_t reserved;   // must be 0
  double ep_weight;    // total weight per EP operation on a shared link
  double kv_weight;    // total weight per directed KV endpoint pair
  uint64_t kv_queue_delay_ns;  // optional extra startup when EP meets active KV
} fs_bandwidth_policy;

typedef struct fs_link_spec {
  uint32_t src;
  uint32_t dst;
  double bandwidth_gbps; // directed decimal Gbps, converted to bytes/ns
  double latency_us;     // microseconds, converted to ns
  uint8_t bidirectional;
  uint8_t reserved[7];   // must be 0
} fs_link_spec;

typedef struct fs_flow_spec {
  uint64_t flow_id;      // unique for the entire engine lifetime; non-zero
  uint32_t src;
  uint32_t dst;
  uint64_t bytes;        // 0 is allowed (zero-byte transfer)
  int32_t tag;           // opaque tracing tag
  uint32_t reserved;     // must be 0
} fs_flow_spec;

typedef struct fs_flow_completion {
  uint64_t flow_id;
  uint64_t finish_ns;
} fs_flow_completion;

// Read-only link observation.  Values are integers so the ABI carries no
// floating point: rates are milli-bytes per nanosecond (56.25 B/ns -> 56250),
// while byte counters are whole bytes so a budget can subtract them directly.
typedef struct fs_link_observation {
  int32_t src;
  int32_t dst;
  int32_t active_flows;
  uint32_t reserved;
  uint64_t bandwidth_milli_bytes_per_ns;
  uint64_t share_milli_bytes_per_ns;
  uint64_t in_flight_bytes;   // activated + pending, i.e. everything committed
  uint64_t latency_ns;
  uint64_t pending_bytes;     // submitted but not yet activated
  int32_t pending_flows;
  uint32_t reserved2;
} fs_link_observation;

// Per-link counters for KV admission; remaining KV includes native pending flows.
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
  uint64_t aborted;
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

// Select bandwidth arbitration and the optional startup delay before engine start.
// The legacy API defaults to per-flow sharing and no proxy delay.
FS_API fs_status fs_engine_set_bandwidth_policy(fs_engine* engine, const fs_bandwidth_policy* policy);

// Build the topology and initialise flowSim. Exactly once per engine.
FS_API fs_status fs_engine_start(fs_engine* engine);

FS_API // The clock and the next-event query are readable as soon as the engine exists
// (time 0, no events); advance and submit require fs_engine_start.
fs_status fs_engine_now_ns(fs_engine* engine, uint64_t* out);

// ``has_event`` is 1 when a network event is scheduled; ``out`` is its time.
FS_API fs_status fs_engine_next_event_ns(fs_engine* engine, uint64_t* out, uint8_t* has_event);

// Process every network event with time <= time_ns, then set the clock to
// time_ns. Time never moves backwards. Events generated at the target time by
// completions are processed in the same call (same-tick fixpoint).
FS_API fs_status fs_engine_advance_to_ns(fs_engine* engine, uint64_t time_ns);

FS_API fs_status fs_flow_submit(fs_engine* engine, const fs_flow_spec* flow);
FS_API fs_status fs_kv_flow_submit(fs_engine* engine, const fs_flow_spec* flow);

// Same advance semantics, collecting completions in callback order. These
// completions are returned via the borrowed span instead of the callback.
// The span is valid until the next batch advance or engine destruction. A
// failed advance can still return the completed prefix. Copy before re-entering.
FS_API fs_status fs_engine_advance_to_ns_batch(
    fs_engine* engine, uint64_t time_ns, const fs_flow_completion** completions,
    size_t* completed, uint64_t* next_event_ns, uint8_t* has_next_event);

// Submit in array order, stopping at the first error. The accepted prefix is
// left queued and identified by *accepted. Every flow has the same KV flag.
FS_API fs_status fs_flow_submit_batch(fs_engine* engine, const fs_flow_spec* flows,
                                     size_t count, uint8_t kv, size_t* accepted);

// Like fs_flow_submit_batch, including prefix acceptance on a failed flow.
// All entries belong to the given traffic class. EP requires a nonzero
// operation ID shared by all its flows, including flows sent in later batches.
// The other classes require zero. KV is grouped by directed endpoint pair.
FS_API fs_status fs_flow_submit_classified_batch(fs_engine* engine, const fs_flow_spec* flows,
                                                size_t count, uint32_t traffic_class,
                                                uint64_t operation_id, size_t* accepted);


// Pure observation: never advances, settles or rescales the engine.
FS_API fs_status fs_engine_observe_link(fs_engine* engine, int32_t src, int32_t dst,
                                        fs_link_observation* out);

FS_API fs_status fs_engine_observe_kv_link(fs_engine* engine, int32_t src, int32_t dst,
                                           fs_kv_link_observation* out);

FS_API fs_status fs_engine_stats_get(fs_engine* engine, fs_engine_stats* out);

// Stops the engine, drops unfinished flows and releases the single active
// context. Unfinished flows are reported through stats before destroy; calling
// destroy twice is an argument error, not a crash.
// ``out`` may be NULL. When provided it receives the final counters, including
// the number of flows aborted by this call and outstanding == 0.
FS_API fs_status fs_engine_destroy(fs_engine* engine, fs_engine_stats* out);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // SIMAI_FLOWSIM_BRIDGE_API_H
