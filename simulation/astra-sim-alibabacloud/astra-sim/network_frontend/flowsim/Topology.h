/*
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*/
// Derived from the flowSim max-min topology implementation in liecn/SimAI.
// Modified: account progress before arrivals; charge latency once; release before callbacks.
#ifndef SIMAI_FLOWSIM_TOPOLOGY_H
#define SIMAI_FLOWSIM_TOPOLOGY_H
#include <map>
#include <vector>
#include <memory>
#include "EventQueue.h"
#include "Chunk.h"
#include "Link.h"
// Read-only snapshot of one directed link.  Observation must never mutate the
// engine: no progress accounting, no recalculation, no event scheduling.
struct LinkObservation {
  double bandwidth;   // bytes per ns
  double share;       // sum of the rates currently granted to active chunks
  double remaining;   // sum of the bytes those chunks still have to move
  int active;         // number of active chunks on this link
  // Chunks that were submitted and will use this link but have not been
  // activated yet (still absorbing the link latency).  The authoritative
  // discriminator is the active_ map, not ids_: ids_ exists from submit time.
  // Without these an admission controller would read a busy link as idle at
  // the instant it is handed the first flow.
  double pending;     // bytes those chunks still have to move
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
  Topology(int devices,int npus);
  void set_bandwidth_policy(const BandwidthPolicy& policy);
  void send(std::unique_ptr<Chunk> chunk, const std::vector<DeviceId>& route);
  void connect(DeviceId src,DeviceId dst,Bandwidth bandwidth,Latency latency,bool bidirectional=true);
  std::vector<DeviceId> route_nodes(DeviceId src, DeviceId dst) const;
  size_t outstanding() const noexcept { return owned_.size(); }
  double max_capacity_excess() const noexcept { return max_capacity_excess_; }
  // Returns false when the directed link does not exist.  Pure read.
  bool observe_link(int src, int dst, LinkObservation* out) const;
 private:
  using LinkKey=std::pair<int,int>;
  int devices_count_,npus_count_;
  std::map<LinkKey,std::shared_ptr<Link>> links_;
  // Keep the same directed-link order as links_ for max-min tie breaking.
  std::map<LinkKey,Link*> active_links_;
  mutable std::map<LinkKey,std::vector<int>> routes_;
  std::map<Chunk*,std::unique_ptr<Chunk>> owned_;
  std::map<uint64_t,Chunk*> active_;
  std::map<Chunk*,uint64_t> ids_;
  uint64_t next_id_=1;
  EventId completion_event_=0;
  EventTime completion_at_=0;
  EventTime accounted_at_=0;
  double max_bandwidth_=0;
  double max_capacity_excess_=0;
  BandwidthPolicy bandwidth_policy_;
  static std::shared_ptr<EventQueue> event_queue;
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
