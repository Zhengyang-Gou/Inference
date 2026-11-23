/*
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*/
// Derived from the flowSim max-min topology implementation in liecn/SimAI.
// Modified: account progress before arrivals; charge latency once; release before callbacks;
// incremental progressive filling, O(1) link/chunk bookkeeping, and cached backward-BFS routing.
#ifndef SIMAI_FLOWSIM_TOPOLOGY_H
#define SIMAI_FLOWSIM_TOPOLOGY_H
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include "Chunk.h"
#include "EventQueue.h"
#include "Link.h"

// Read-only snapshot of one directed link. Observation must never mutate the
// engine: no progress accounting, no recalculation, no event scheduling.
struct LinkObservation {
  double bandwidth;   // bytes per ns
  double share;       // sum of the rates currently granted to active chunks
  double remaining;   // sum of the bytes those chunks still have to move
  int active;         // number of active chunks on this link
  double pending;     // bytes of submitted-but-unactivated chunks on this link
  int pending_flows;
  double latency_ns;
  double non_kv_share;
  double pending_non_kv;
  double remaining_kv;
  uint64_t kv_submitted_bytes;
};

enum class BandwidthMode { PerFlow = 0, ClassFair = 1, EpPriority = 2 };

struct BandwidthPolicy {
  BandwidthMode mode = BandwidthMode::PerFlow;
  double ep_weight = 1.0;
  double kv_weight = 1.0;
  EventTime kv_queue_delay_ns = 0;
};

class Topology {
 public:
  static void set_event_queue(std::shared_ptr<EventQueue> queue);
  Topology(int devices, int npus);
  void set_bandwidth_policy(const BandwidthPolicy& policy);
  void send_endpoints(DeviceId src, DeviceId dst, std::unique_ptr<Chunk> chunk);
  void connect(DeviceId src, DeviceId dst, Bandwidth bandwidth, Latency latency, bool bidirectional = true);
  std::vector<DeviceId> route_nodes(DeviceId src, DeviceId dst) const;
  size_t outstanding() const noexcept { return owned_.size(); }
  uint64_t completed_count() const noexcept { return completed_count_; }
  double max_capacity_excess() const noexcept { return max_capacity_excess_; }
  // Returns false when the directed link does not exist. Pure read.
  bool observe_link(int src, int dst, LinkObservation* out) const;

 private:
  static constexpr int kMatrixThreshold = 4096;

  struct CachedRoute {
    std::vector<Link*> links;
    EventTime rounded_latency_ns = 0;
    bool valid = false;
  };

  int devices_count_, npus_count_;
  mutable bool topology_finalized_ = false;
  mutable std::vector<std::unique_ptr<Link>> links_storage_;
  mutable std::vector<Link*> link_matrix_;
  mutable std::unordered_map<uint64_t, Link*> link_map_;
  mutable std::vector<std::vector<DeviceId>> outgoing_;
  mutable std::vector<std::vector<DeviceId>> incoming_;
  mutable std::vector<std::vector<int>> dist_by_dst_;
  mutable std::vector<CachedRoute> route_cache_;
  mutable std::unordered_map<uint64_t, CachedRoute> route_cache_map_;

  std::vector<std::unique_ptr<Chunk>> owned_;
  std::vector<Chunk*> active_;
  std::vector<Link*> active_links_;

  // Reusable scratch buffers for assign_class_weights() and recalculate().
  std::vector<Link*> unfixed_links_;
  std::vector<Chunk*> newly_fixed_;
  std::vector<Chunk*> active_ep_chunks_;
  std::unordered_map<uint64_t, size_t> kv_connections_;
  std::unordered_map<uint64_t, size_t> link_ops_;

  uint64_t next_id_ = 1;
  uint64_t completed_count_ = 0;
  uint32_t fixed_epoch_ = 0;
  uint32_t fanout_epoch_ = 0;
  EventId completion_event_ = 0;
  EventTime completion_at_ = 0;
  EventTime accounted_at_ = 0;
  double max_bandwidth_ = 0.0;
  double max_capacity_excess_ = 0.0;
  BandwidthPolicy bandwidth_policy_;
  static std::shared_ptr<EventQueue> event_queue;

  static uint64_t pair_key(int src, int dst) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(src)) << 32) |
           static_cast<uint32_t>(dst);
  }
  void finalize_topology() const;
  Link* find_link(int src, int dst) const noexcept;
  const std::vector<int>& distances_to(DeviceId dst) const;
  const CachedRoute& ensure_route(DeviceId src, DeviceId dst) const;
  std::unique_ptr<Chunk> remove_owned(Chunk* chunk) noexcept;
  double account_progress();
  void remove_pending(Chunk* chunk);
  void register_active(Chunk* chunk);
  void activate(Chunk* chunk);
  void complete_immediate(Chunk* chunk);
  void assign_class_weights();
  void recalculate();
  void complete();
  static void activate_callback(void* arg);
  static void immediate_callback(void* arg);
  static void completion_callback(void* arg);
};
#endif
