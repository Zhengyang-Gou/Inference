// SimAI flowSim online bridge implementation (stage B).
#include "api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "EventQueue.h"
#include "FlowSim.h"
#include "Topology.h"

static_assert(sizeof(fs_engine_config) == 12, "fs_engine_config ABI changed");
static_assert(sizeof(fs_link_spec) == 32, "fs_link_spec ABI changed");
static_assert(sizeof(fs_flow_spec) == 32, "fs_flow_spec ABI changed");
static_assert(sizeof(fs_bandwidth_policy) == 32, "fs_bandwidth_policy ABI changed");
static_assert(sizeof(fs_flow_completion) == 16, "fs_flow_completion ABI changed");
static_assert(sizeof(fs_engine_stats) == 88, "fs_engine_stats ABI changed");
static_assert(sizeof(fs_link_observation) == 64, "fs_link_observation ABI changed");
static_assert(sizeof(fs_kv_link_observation) == 48, "fs_kv_link_observation ABI changed");
static_assert(FS_BRIDGE_ABI_VERSION == 1u, "bump the Python adapter with the ABI");
static_assert(sizeof(void*) >= sizeof(uint64_t), "bridge encodes 64-bit flow IDs in CallbackArg");

namespace {

thread_local std::string g_last_error;

inline void clear_error() noexcept { g_last_error.clear(); }

fs_status fail(fs_status status, const std::string& message) {
  g_last_error = message;
  return status;
}

constexpr uint64_t kMaxExactBytes = (1ull << 53);

void on_flow_complete(void* arg);

// Single active context, released by fs_engine_destroy.
fs_engine* g_active = nullptr;

inline bool is_live(const fs_engine* engine) noexcept {
  return engine != nullptr && engine == g_active;
}

bool reserved_is_zero(const uint8_t* bytes, size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) {
    if (bytes[i] != 0) return false;
  }
  return true;
}

inline uint64_t scale_rate(double value) noexcept {
  if (!std::isfinite(value) || value < 0.0) return 0;
  const double scaled = std::round(value * 1000.0);
  if (scaled > static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  return static_cast<uint64_t>(scaled);
}

inline uint64_t scale_bytes(double value) noexcept {
  if (!std::isfinite(value) || value <= 0.0) return 0;
  const double rounded = std::round(value);
  if (rounded > static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  return static_cast<uint64_t>(rounded);
}

inline void fill_link_observation(int32_t src, int32_t dst, const LinkObservation& snapshot,
                                  fs_link_observation* out) noexcept {
  out->src = src;
  out->dst = dst;
  out->active_flows = snapshot.active + snapshot.pending_flows;
  out->reserved = 0;
  out->bandwidth_milli_bytes_per_ns = scale_rate(snapshot.bandwidth);
  out->share_milli_bytes_per_ns = scale_rate(snapshot.share);
  out->in_flight_bytes = scale_bytes(snapshot.remaining + snapshot.pending);
  out->latency_ns = static_cast<uint64_t>(std::llround(snapshot.latency_ns));
  out->pending_bytes = scale_bytes(snapshot.pending);
  out->pending_flows = snapshot.pending_flows;
  out->reserved2 = 0;
}

inline void fill_kv_link_observation(const LinkObservation& snapshot,
                                     fs_kv_link_observation* out) noexcept {
  out->bandwidth_milli_bytes_per_ns = scale_rate(snapshot.bandwidth);
  out->non_kv_milli_bytes_per_ns = scale_rate(snapshot.non_kv_share);
  out->pending_non_kv_bytes = scale_bytes(snapshot.pending_non_kv);
  out->remaining_kv_bytes = scale_bytes(snapshot.remaining_kv);
  out->kv_submitted_bytes = snapshot.kv_submitted_bytes;
  out->latency_ns = static_cast<uint64_t>(std::llround(snapshot.latency_ns));
}

}  // namespace

struct fs_engine {
  fs_engine_config config{};
  fs_completion_fn on_complete = nullptr;
  void* user = nullptr;
  std::shared_ptr<EventQueue> queue;
  std::shared_ptr<Topology> topology;
  bool started = false;
  bool destroying = false;
  uint64_t outstanding = 0;
  uint64_t last_advance_target_ns = 0;
  uint64_t advances = 0;
  uint64_t submitted = 0;
  uint64_t completed = 0;
  uint64_t bytes_submitted = 0;
  uint64_t callbacks = 0;
  uint64_t aborted = 0;
  uint64_t failed_submits = 0;
  uint64_t duplicate_flow_attempts = 0;
  // Inclusive, disjoint ranges of IDs accepted during this engine lifetime.
  std::map<uint64_t, uint64_t> accepted_id_ranges;
  std::vector<fs_flow_completion> completion_batch;
  bool collecting_completions = false;
};

extern "C" FS_API uint32_t fs_bridge_abi_version(void) { return FS_BRIDGE_ABI_VERSION; }

extern "C" FS_API const char* fs_bridge_last_error(void) { return g_last_error.c_str(); }

extern "C" FS_API fs_status fs_engine_create(const fs_engine_config* config,
                                             fs_completion_fn on_complete, void* user,
                                             fs_engine** out) {
  clear_error();
  if (config == nullptr || on_complete == nullptr || out == nullptr) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_create: config, callback and out are required");
  }
  if (config->reserved != 0) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_create: reserved must be 0");
  }
  if (config->device_count == 0 || config->npu_count == 0 ||
      config->npu_count > config->device_count || config->device_count > 2147483647u) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_create: require 1 <= npu_count <= device_count");
  }
  if (g_active != nullptr) {
    return fail(FS_ERR_STATE,
                "fs_engine_create: another engine is alive; flowSim keeps "
                "process-wide static state and supports one active context");
  }
  try {
    auto engine = std::make_unique<fs_engine>();
    engine->config = *config;
    engine->on_complete = on_complete;
    engine->user = user;
    engine->queue = std::make_shared<EventQueue>();
    engine->topology = std::make_shared<Topology>(static_cast<int>(config->device_count),
                                                  static_cast<int>(config->npu_count));
    fs_engine* raw = engine.release();
    g_active = raw;
    *out = raw;
    return FS_OK;
  } catch (const std::exception& error) {
    return fail(FS_ERR_INTERNAL, std::string("fs_engine_create: ") + error.what());
  } catch (...) {
    return fail(FS_ERR_INTERNAL, "fs_engine_create: unknown failure");
  }
}

extern "C" FS_API fs_status fs_engine_add_link(fs_engine* engine, const fs_link_spec* link) {
  clear_error();
  if (!is_live(engine) || link == nullptr) {
    return fail(FS_ERR_STATE, "fs_engine_add_link: engine is not alive");
  }
  if (engine->started) {
    return fail(FS_ERR_STATE, "fs_engine_add_link: links must be added before start");
  }
  if (!reserved_is_zero(link->reserved, sizeof(link->reserved))) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_add_link: reserved must be 0");
  }
  if (link->src >= engine->config.device_count || link->dst >= engine->config.device_count) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_add_link: endpoint outside the device range");
  }
  if (link->src == link->dst) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_add_link: self link is invalid");
  }
  if (!std::isfinite(link->bandwidth_gbps) || link->bandwidth_gbps <= 0.0) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_add_link: bandwidth must be finite and positive");
  }
  if (!std::isfinite(link->latency_us) || link->latency_us < 0.0) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_add_link: latency must be finite and non-negative");
  }
  const double bandwidth_bytes_per_ns = link->bandwidth_gbps / 8.0;
  const double latency_ns = link->latency_us * 1000.0;
  if (!std::isfinite(bandwidth_bytes_per_ns) || bandwidth_bytes_per_ns <= 0.0 ||
      !std::isfinite(latency_ns) ||
      latency_ns > static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return fail(FS_ERR_OVERFLOW, "fs_engine_add_link: converted unit exceeds the supported range");
  }
  try {
    engine->topology->connect(static_cast<int>(link->src), static_cast<int>(link->dst),
                              bandwidth_bytes_per_ns, latency_ns, link->bidirectional != 0);
    return FS_OK;
  } catch (const std::invalid_argument& error) {
    return fail(FS_ERR_ARGUMENT, std::string("fs_engine_add_link: ") + error.what());
  } catch (const std::exception& error) {
    return fail(FS_ERR_NETWORK, std::string("fs_engine_add_link: ") + error.what());
  }
}

extern "C" FS_API fs_status fs_engine_set_bandwidth_policy(fs_engine* engine,
                                                           const fs_bandwidth_policy* policy) {
  clear_error();
  if (!is_live(engine) || engine->started) {
    return fail(FS_ERR_STATE,
                "fs_engine_set_bandwidth_policy: requires a live engine before start");
  }
  if (!policy || policy->reserved != 0 || policy->mode > FS_BANDWIDTH_EP_PRIORITY) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_set_bandwidth_policy: invalid policy or mode");
  }
  try {
    engine->topology->set_bandwidth_policy({
        static_cast<BandwidthMode>(policy->mode),
        policy->ep_weight,
        policy->kv_weight,
        policy->kv_queue_delay_ns,
    });
    return FS_OK;
  } catch (const std::invalid_argument& error) {
    return fail(FS_ERR_ARGUMENT, std::string("fs_engine_set_bandwidth_policy: ") + error.what());
  } catch (const std::exception& error) {
    return fail(FS_ERR_INTERNAL, std::string("fs_engine_set_bandwidth_policy: ") + error.what());
  }
}

extern "C" FS_API fs_status fs_engine_start(fs_engine* engine) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_start: engine is not alive");
  }
  if (engine->started) {
    return fail(FS_ERR_STATE, "fs_engine_start: engine already started");
  }
  try {
    FlowSim::Init(engine->queue, engine->topology);
    engine->started = true;
    return FS_OK;
  } catch (const std::exception& error) {
    return fail(FS_ERR_INTERNAL, std::string("fs_engine_start: ") + error.what());
  }
}

extern "C" FS_API fs_status fs_engine_now_ns(fs_engine* engine, uint64_t* out) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_now_ns: engine is not alive");
  }
  if (!engine->queue || out == nullptr) {
    return fail(FS_ERR_STATE, "fs_engine_now_ns: out is required");
  }
  *out = engine->queue->get_current_time();
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_next_event_ns(fs_engine* engine, uint64_t* out,
                                                    uint8_t* has_event) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_next_event_ns: engine is not alive");
  }
  if (!engine->queue || out == nullptr || has_event == nullptr) {
    return fail(FS_ERR_STATE, "fs_engine_next_event_ns: outputs are required");
  }
  if (engine->queue->finished()) {
    *has_event = 0;
    *out = engine->queue->get_current_time();
    return FS_OK;
  }
  *has_event = 1;
  *out = engine->queue->next_event_time();
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_advance_to_ns(fs_engine* engine, uint64_t time_ns) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_advance_to_ns: engine is not alive");
  }
  if (!engine->started || !engine->queue) {
    return fail(FS_ERR_STATE, "fs_engine_advance_to_ns: engine not started");
  }
  const uint64_t now = engine->queue->get_current_time();
  if (time_ns < now) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_advance_to_ns: simulated time cannot move backwards");
  }
  try {
    FlowSim::RunUntil(time_ns);
  } catch (const std::invalid_argument& error) {
    return fail(FS_ERR_ARGUMENT, std::string("fs_engine_advance_to_ns: ") + error.what());
  } catch (const std::runtime_error& error) {
    return fail(FS_ERR_NETWORK, std::string("fs_engine_advance_to_ns: ") + error.what());
  } catch (const std::exception& error) {
    return fail(FS_ERR_INTERNAL, std::string("fs_engine_advance_to_ns: ") + error.what());
  }
  if (engine->queue->get_current_time() != time_ns) {
    return fail(FS_ERR_INTERNAL,
                "fs_engine_advance_to_ns: engine clock disagrees with the target");
  }
  engine->last_advance_target_ns = time_ns;
  ++engine->advances;
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_advance_to_ns_batch(
    fs_engine* engine, uint64_t time_ns, const fs_flow_completion** completions, size_t* completed,
    uint64_t* next_event_ns, uint8_t* has_next_event) {
  if (!completions || !completed || !next_event_ns || !has_next_event) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_advance_to_ns_batch: outputs are required");
  }
  *completions = nullptr;
  *completed = 0;
  *next_event_ns = 0;
  *has_next_event = 0;
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_advance_to_ns_batch: engine is not alive");
  }
  if (engine->collecting_completions) {
    return fail(FS_ERR_STATE, "fs_engine_advance_to_ns_batch: advance already in progress");
  }
  engine->completion_batch.clear();
  try {
    if (engine->completion_batch.capacity() < engine->outstanding) {
      engine->completion_batch.reserve(engine->outstanding);
    }
  } catch (const std::exception& error) {
    return fail(FS_ERR_INTERNAL, std::string("fs_engine_advance_to_ns_batch: ") + error.what());
  }
  engine->collecting_completions = true;
  const auto status = fs_engine_advance_to_ns(engine, time_ns);
  engine->collecting_completions = false;
  *completions = engine->completion_batch.data();
  *completed = engine->completion_batch.size();
  if (status == FS_OK && !engine->queue->finished()) {
    *next_event_ns = engine->queue->next_event_time();
    *has_next_event = 1;
  }
  return status;
}

static fs_status submit_flow_live(fs_engine* engine, const fs_flow_spec* flow,
                                  TrafficClass traffic_class, uint64_t operation_id) {
  if (flow == nullptr) {
    return fail(FS_ERR_ARGUMENT, "fs_flow_submit: flow is required");
  }
  if (flow->reserved != 0) {
    return fail(FS_ERR_ARGUMENT, "fs_flow_submit: reserved must be 0");
  }
  if (flow->flow_id == 0) {
    return fail(FS_ERR_ARGUMENT, "fs_flow_submit: flow_id must be non-zero");
  }
  if (flow->src >= engine->config.device_count || flow->dst >= engine->config.device_count) {
    ++engine->failed_submits;
    return fail(FS_ERR_ARGUMENT, "fs_flow_submit: endpoint outside the device range");
  }
  if (flow->bytes > kMaxExactBytes) {
    ++engine->failed_submits;
    return fail(FS_ERR_OVERFLOW,
                "fs_flow_submit: bytes exceed the exact 2^53 range used by flowSim");
  }
  const auto id = flow->flow_id;
  auto& ranges = engine->accepted_id_ranges;
  // Fast-path: monotonic sequential IDs extend the tail range in O(1).
  if (!ranges.empty()) {
    auto last = std::prev(ranges.end());
    if (id == last->second + 1) {
      try {
        FlowSim::Send(static_cast<int>(flow->src), static_cast<int>(flow->dst), flow->bytes,
                      flow->tag, on_flow_complete,
                      reinterpret_cast<void*>(static_cast<uintptr_t>(id)), traffic_class,
                      operation_id);
      } catch (const std::invalid_argument& error) {
        ++engine->failed_submits;
        return fail(FS_ERR_ARGUMENT, std::string("fs_flow_submit: ") + error.what());
      } catch (const std::runtime_error& error) {
        ++engine->failed_submits;
        const std::string message = error.what();
        if (message.find("No route") != std::string::npos) {
          return fail(FS_ERR_ROUTE, "fs_flow_submit: " + message);
        }
        return fail(FS_ERR_NETWORK, std::string("fs_flow_submit: ") + message);
      } catch (const std::exception& error) {
        ++engine->failed_submits;
        return fail(FS_ERR_INTERNAL, std::string("fs_flow_submit: ") + error.what());
      }
      last->second = id;
      ++engine->submitted;
      ++engine->outstanding;
      engine->bytes_submitted += flow->bytes;
      return FS_OK;
    }
  }

  const auto next = ranges.upper_bound(id);
  const auto previous = next == ranges.begin() ? ranges.end() : std::prev(next);
  if (previous != ranges.end() && previous->second >= id) {
    ++engine->failed_submits;
    ++engine->duplicate_flow_attempts;
    return fail(FS_ERR_DUPLICATE_FLOW, "fs_flow_submit: flow_id was already accepted in this run");
  }

  const bool extend_left = previous != ranges.end() && previous->second == id - 1;
  try {
    const auto range = extend_left ? previous : ranges.emplace_hint(next, id, id);
    try {
      FlowSim::Send(static_cast<int>(flow->src), static_cast<int>(flow->dst), flow->bytes,
                    flow->tag, on_flow_complete,
                    reinterpret_cast<void*>(static_cast<uintptr_t>(id)), traffic_class,
                    operation_id);
    } catch (...) {
      if (!extend_left) ranges.erase(range);
      throw;
    }
    range->second = id;
    if (next != ranges.end() && next->first - 1 == id) {
      range->second = next->second;
      ranges.erase(next);
    }
  } catch (const std::invalid_argument& error) {
    ++engine->failed_submits;
    return fail(FS_ERR_ARGUMENT, std::string("fs_flow_submit: ") + error.what());
  } catch (const std::runtime_error& error) {
    ++engine->failed_submits;
    const std::string message = error.what();
    if (message.find("No route") != std::string::npos) {
      return fail(FS_ERR_ROUTE, "fs_flow_submit: " + message);
    }
    return fail(FS_ERR_NETWORK, std::string("fs_flow_submit: ") + message);
  } catch (const std::exception& error) {
    ++engine->failed_submits;
    return fail(FS_ERR_INTERNAL, std::string("fs_flow_submit: ") + error.what());
  }
  ++engine->submitted;
  ++engine->outstanding;
  engine->bytes_submitted += flow->bytes;
  return FS_OK;
}

static fs_status submit_flow(fs_engine* engine, const fs_flow_spec* flow,
                             TrafficClass traffic_class, uint64_t operation_id = 0) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_flow_submit: engine is not alive");
  }
  if (!engine->started) {
    return fail(FS_ERR_STATE, "fs_flow_submit: engine not started");
  }
  return submit_flow_live(engine, flow, traffic_class, operation_id);
}

extern "C" FS_API fs_status fs_flow_submit(fs_engine* engine, const fs_flow_spec* flow) {
  return submit_flow(engine, flow, TrafficClass::Default);
}

extern "C" FS_API fs_status fs_kv_flow_submit(fs_engine* engine, const fs_flow_spec* flow) {
  return submit_flow(engine, flow, TrafficClass::Kv);
}

extern "C" FS_API fs_status fs_flow_submit_classified_batch(fs_engine* engine,
                                                            const fs_flow_spec* flows, size_t count,
                                                            uint32_t traffic_class,
                                                            uint64_t operation_id,
                                                            size_t* accepted) {
  clear_error();
  if (!accepted) return fail(FS_ERR_ARGUMENT, "fs_flow_submit_batch: accepted output is required");
  *accepted = 0;
  if (!is_live(engine) || !engine->started) {
    return fail(FS_ERR_STATE, "fs_flow_submit_batch: engine is not started");
  }
  if ((count && !flows) || traffic_class > FS_TRAFFIC_EP ||
      ((traffic_class == FS_TRAFFIC_EP) != (operation_id != 0))) {
    return fail(FS_ERR_ARGUMENT,
                "fs_flow_submit_batch: invalid flows, traffic class or operation ID");
  }
  const auto tc = static_cast<TrafficClass>(traffic_class);
  for (; *accepted < count; ++*accepted) {
    const auto status = submit_flow_live(engine, &flows[*accepted], tc, operation_id);
    if (status != FS_OK) return status;
  }
  return FS_OK;
}

extern "C" FS_API fs_status fs_flow_submit_batch(fs_engine* engine, const fs_flow_spec* flows,
                                                 size_t count, uint8_t kv, size_t* accepted) {
  return fs_flow_submit_classified_batch(engine, flows, count, kv, 0, accepted);
}

namespace {

void fill_stats(const fs_engine& engine, fs_engine_stats* out, bool aborted_now) noexcept {
  out->submitted = engine.submitted;
  out->completed = engine.completed;
  out->bytes_submitted = engine.bytes_submitted;
  out->outstanding = aborted_now ? 0 : engine.outstanding;
  out->callbacks = engine.callbacks;
  out->aborted = engine.aborted;
  out->failed_submits = engine.failed_submits;
  out->duplicate_flow_attempts = engine.duplicate_flow_attempts;
  out->current_time_ns = engine.queue ? engine.queue->get_current_time() : 0;
  out->last_advance_target_ns = engine.last_advance_target_ns;
  out->advances = engine.advances;
}

}  // namespace

static fs_status observe_link(fs_engine* engine, int32_t src, int32_t dst, LinkObservation* out) {
  clear_error();
  if (!is_live(engine) || out == nullptr) {
    return fail(FS_ERR_STATE, "fs_engine_observe_link: engine must be alive and out is required");
  }
  if (src < 0 || dst < 0 || static_cast<uint32_t>(src) >= engine->config.device_count ||
      static_cast<uint32_t>(dst) >= engine->config.device_count) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_observe_link: endpoint outside the device range");
  }
  try {
    if (!engine->topology->observe_link(src, dst, out)) {
      return fail(FS_ERR_ARGUMENT, "fs_engine_observe_link: no such directed link");
    }
  } catch (const std::exception& error) {
    return fail(FS_ERR_INTERNAL, std::string("fs_engine_observe_link: ") + error.what());
  }
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_observe_link(fs_engine* engine, int32_t src, int32_t dst,
                                                   fs_link_observation* out) {
  LinkObservation snapshot{};
  const auto status = observe_link(engine, src, dst, out ? &snapshot : nullptr);
  if (status != FS_OK) return status;
  fill_link_observation(src, dst, snapshot, out);
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_observe_kv_link(fs_engine* engine, int32_t src, int32_t dst,
                                                      fs_kv_link_observation* out) {
  LinkObservation snapshot{};
  const auto status = observe_link(engine, src, dst, out ? &snapshot : nullptr);
  if (status != FS_OK) return status;
  fill_kv_link_observation(snapshot, out);
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_observe_links_batch(fs_engine* engine, const int32_t* pairs,
                                                          size_t count, fs_link_observation* out) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_observe_links_batch: engine is not alive");
  }
  if (count == 0) return FS_OK;
  if (pairs == nullptr || out == nullptr) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_observe_links_batch: pairs and out are required");
  }
  const uint32_t limit = engine->config.device_count;
  const Topology& topology = *engine->topology;
  LinkObservation snapshot{};
  for (size_t i = 0; i < count; ++i) {
    const int32_t src = pairs[2 * i];
    const int32_t dst = pairs[2 * i + 1];
    if (src < 0 || dst < 0 || static_cast<uint32_t>(src) >= limit ||
        static_cast<uint32_t>(dst) >= limit) {
      return fail(FS_ERR_ARGUMENT,
                  "fs_engine_observe_links_batch: endpoint outside the device range");
    }
    if (!topology.observe_link(src, dst, &snapshot)) {
      return fail(FS_ERR_ARGUMENT, "fs_engine_observe_links_batch: no such directed link");
    }
    fill_link_observation(src, dst, snapshot, &out[i]);
  }
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_observe_kv_links_batch(fs_engine* engine,
                                                             const int32_t* pairs, size_t count,
                                                             fs_kv_link_observation* out) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_observe_kv_links_batch: engine is not alive");
  }
  if (count == 0) return FS_OK;
  if (pairs == nullptr || out == nullptr) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_observe_kv_links_batch: pairs and out are required");
  }
  const uint32_t limit = engine->config.device_count;
  const Topology& topology = *engine->topology;
  LinkObservation snapshot{};
  for (size_t i = 0; i < count; ++i) {
    const int32_t src = pairs[2 * i];
    const int32_t dst = pairs[2 * i + 1];
    if (src < 0 || dst < 0 || static_cast<uint32_t>(src) >= limit ||
        static_cast<uint32_t>(dst) >= limit) {
      return fail(FS_ERR_ARGUMENT,
                  "fs_engine_observe_kv_links_batch: endpoint outside the device range");
    }
    if (!topology.observe_link(src, dst, &snapshot)) {
      return fail(FS_ERR_ARGUMENT, "fs_engine_observe_kv_links_batch: no such directed link");
    }
    fill_kv_link_observation(snapshot, &out[i]);
  }
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_stats_get(fs_engine* engine, fs_engine_stats* out) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_stats_get: engine is not alive");
  }
  if (out == nullptr) {
    return fail(FS_ERR_ARGUMENT, "fs_engine_stats_get: out is required");
  }
  fill_stats(*engine, out, false);
  return FS_OK;
}

extern "C" FS_API fs_status fs_engine_destroy(fs_engine* engine, fs_engine_stats* out) {
  clear_error();
  if (!is_live(engine)) {
    return fail(FS_ERR_STATE, "fs_engine_destroy: engine is not alive");
  }
  engine->destroying = true;
  g_active = nullptr;
  try {
    if (engine->started) {
      FlowSim::Stop();
      FlowSim::Destroy();
    }
  } catch (...) {
  }
  engine->aborted += engine->outstanding;
  engine->outstanding = 0;
  engine->started = false;
  if (out != nullptr) {
    fill_stats(*engine, out, true);
  }
  delete engine;
  return FS_OK;
}

namespace {

void on_flow_complete(void* arg) {
  fs_engine* engine = g_active;
  if (engine == nullptr || engine->destroying) return;
  const uint64_t flow_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arg));
  const uint64_t finish_ns = engine->queue ? engine->queue->get_current_time() : 0;
  if (engine->outstanding > 0) --engine->outstanding;
  ++engine->completed;
  ++engine->callbacks;
  if (engine->collecting_completions) {
    engine->completion_batch.push_back({flow_id, finish_ns});
  } else if (engine->on_complete != nullptr) {
    engine->on_complete(engine->user, flow_id, finish_ns);
  }
}

}  // namespace
