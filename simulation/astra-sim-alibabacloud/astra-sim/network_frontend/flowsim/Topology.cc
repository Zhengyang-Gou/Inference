#include "Topology.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>

namespace {
constexpr double kCompletionRoundoffNs = 1e-10;
constexpr double kCompletedBytes = 1e-7;
// Ignore floating-point residue on saturated links in the lower-priority pass.
constexpr double kResidualRoundoff = 1e-12;
}
std::shared_ptr<EventQueue> Topology::event_queue;
void Topology::set_event_queue(std::shared_ptr<EventQueue> queue) { if(!queue) throw std::invalid_argument("Missing event queue"); event_queue=std::move(queue); }
Topology::Topology(int devices,int npus):devices_count_(devices),npus_count_(npus) {
  if(devices<=0 || npus<=0 || npus>devices) throw std::invalid_argument("Invalid topology dimensions");
}
void Topology::set_bandwidth_policy(const BandwidthPolicy& policy) {
  if (!owned_.empty()) throw std::invalid_argument("Cannot change bandwidth policy with outstanding flows");
  if (!(policy.ep_weight > 0) || !std::isfinite(policy.ep_weight) ||
      !(policy.kv_weight > 0) || !std::isfinite(policy.kv_weight)) {
    throw std::invalid_argument("Bandwidth weights must be finite and positive");
  }
  bandwidth_policy_ = policy;
}
void Topology::connect(int src,int dst,double bandwidth,double latency,bool both) {
  if(src<0 || dst<0 || src>=devices_count_ || dst>=devices_count_ || src==dst || !std::isfinite(bandwidth) || bandwidth<=0 || !std::isfinite(latency) || latency<0) throw std::invalid_argument("Invalid flowSim link");
  if(links_.count({src,dst})) throw std::invalid_argument("Duplicate flowSim link");
  routes_.clear();
  links_[{src,dst}]=std::make_shared<Link>(bandwidth,latency);
  max_bandwidth_ = std::max(max_bandwidth_, bandwidth);
  if(both) { if(links_.count({dst,src})) throw std::invalid_argument("Duplicate reverse link"); links_[{dst,src}]=std::make_shared<Link>(bandwidth,latency); }
}
std::vector<DeviceId> Topology::route_nodes(DeviceId src, DeviceId dst) const {
  if (src < 0 || dst < 0 || src >= devices_count_ || dst >= devices_count_) {
    throw std::invalid_argument("Flow endpoint outside topology");
  }
  if (src == dst) return {src};
  const LinkKey key{src, dst};
  if (links_.count(key)) return {src, dst};
  const auto cached = routes_.find(key);
  if (cached != routes_.end()) return cached->second;

  // Compute the shortest distances backwards. GPUs are endpoints only.
  std::vector<int> distance(devices_count_, -1);
  std::queue<int> pending;
  pending.push(dst);
  distance[dst] = 0;
  while (!pending.empty() && distance[src] < 0) {
    const int node = pending.front();
    pending.pop();
    for (const auto& entry : links_) {
      const auto [previous, target] = entry.first;
      if (target != node || distance[previous] >= 0 ||
          (previous < npus_count_ && previous != src)) continue;
      distance[previous] = distance[node] + 1;
      pending.push(previous);
    }
  }
  if (distance[src] < 0) throw std::runtime_error("No route between flow endpoints");

  // Use the same stable endpoint rule as the Python layout and prediction engine.
  const uint64_t selector = uint64_t(src) + 2 * uint64_t(dst);
  std::vector<int> route{src};
  while (route.back() != dst) {
    const int node = route.back();
    std::vector<int> next_hops;
    for (auto edge = links_.lower_bound({node, 0});
         edge != links_.end() && edge->first.first == node; ++edge) {
      const int target = edge->first.second;
      if (distance[target] == distance[node] - 1) next_hops.push_back(target);
    }
    route.push_back(next_hops.at(selector % next_hops.size()));
  }
  routes_.emplace(key, route);
  return route;
}
double Topology::account_progress() {
  const auto now = event_queue->get_current_time();
  const double elapsed = static_cast<double>(now - accounted_at_);
  double smallest_remaining = std::numeric_limits<double>::infinity();
  for (const auto& [id, chunk] : active_) {
    chunk->update_remaining_size(elapsed * chunk->get_rate());
    smallest_remaining = std::min(smallest_remaining, chunk->get_remaining_size());
  }
  accounted_at_ = now;
  return smallest_remaining;
}
bool Topology::observe_link(int src, int dst, LinkObservation* out) const {
  if (out == nullptr) return false;
  auto it = links_.find({src, dst});
  if (it == links_.end()) return false;
  const Link& link = *it->second;
  // A snapshot must reflect the current clock without moving it: extrapolate
  // active chunk progress from the last settlement point, but never write it
  // back.  account_progress() remains reserved for real engine events.
  const auto now = event_queue->get_current_time();
  const double elapsed = now >= accounted_at_
                             ? static_cast<double>(now - accounted_at_)
                             : 0.0;
  double share = 0.0;
  double remaining = 0.0;
  double non_kv_share = 0.0;
  double remaining_kv = 0.0;
  for (const Chunk* chunk : link.active_chunks) {
    const double rate = chunk->get_rate();
    const double bytes = std::max(0.0, chunk->get_remaining_size() - elapsed * rate);
    share += rate;
    remaining += bytes;
    if (chunk->is_kv()) {
      remaining_kv += bytes;
    } else {
      non_kv_share += rate;
    }
  }
  double pending = 0.0;
  double pending_non_kv = 0.0;
  for (const Chunk* chunk : link.pending_chunks) {
    const double bytes = chunk->get_remaining_size();
    pending += bytes;
    if (chunk->is_kv()) {
      remaining_kv += bytes;
    } else {
      pending_non_kv += bytes;
    }
  }
  out->bandwidth = link.get_bandwidth();
  out->share = share;
  out->remaining = remaining;
  out->active = link.active_chunks.size();
  out->pending = pending;
  out->pending_flows = link.pending_chunks.size();
  out->latency_ns = link.get_latency();
  out->non_kv_share = non_kv_share;
  out->pending_non_kv = pending_non_kv;
  out->remaining_kv = remaining_kv;
  out->kv_submitted_bytes = link.kv_submitted_bytes;
  return true;
}

void Topology::send(std::unique_ptr<Chunk> chunk, const std::vector<DeviceId>& route) {
  if (!event_queue || !chunk || route.empty()) {
    throw std::invalid_argument("Invalid flowSim transfer");
  }
  double latency = 0;
  const bool sample_kv_queue = bandwidth_policy_.kv_queue_delay_ns && chunk->is_ep() && chunk->get_size();
  bool shares_active_kv = false;
  for (size_t i = 1; i < route.size(); ++i) {
    const LinkKey hop{route[i - 1], route[i]};
    const auto link = links_.find(hop);
    if (link == links_.end()) throw std::invalid_argument("Transfer route uses absent link");
    chunk->add_active_link_key(hop);
    latency += link->second->get_latency();
    if (sample_kv_queue && !shares_active_kv) {
      const auto& active = link->second->active_chunks;
      shares_active_kv = std::any_of(active.begin(), active.end(),
                                     [](const Chunk* other) { return other->is_kv(); });
    }
  }
  // Propagation is a one-time startup delay. Check the conversion and the
  // addition before attaching the chunk to the topology.
  const auto now = event_queue->get_current_time();
  const double rounded_latency = std::ceil(latency);
  if (rounded_latency >= std::ldexp(1.0, std::numeric_limits<EventTime>::digits) ||
      static_cast<EventTime>(rounded_latency) > std::numeric_limits<EventTime>::max() - now) {
    throw std::invalid_argument("flowSim activation time is out of range");
  }
  auto activation = now + static_cast<EventTime>(rounded_latency);
  if (shares_active_kv) {
    if (bandwidth_policy_.kv_queue_delay_ns > std::numeric_limits<EventTime>::max() - activation) {
      throw std::invalid_argument("flowSim activation time including KV queue delay is out of range");
    }
    activation += bandwidth_policy_.kv_queue_delay_ns;
  }
  auto* ptr = chunk.get();
  ptr->set_topology(this);
  owned_.emplace(ptr, std::move(chunk));
  try {
    ids_.emplace(ptr, next_id_);
    for (auto key : ptr->get_active_link_keys()) links_.at(key)->pending_chunks.push_back(ptr);
    const auto callback = ptr->get_active_link_keys().empty() || ptr->get_size() == 0
                              ? immediate_callback : activate_callback;
    event_queue->schedule_event(activation, callback, ptr);
  } catch (...) {
    for (auto key : ptr->get_active_link_keys()) links_.at(key)->pending_chunks.remove(ptr);
    ids_.erase(ptr);
    owned_.erase(ptr);
    throw;
  }
  ++next_id_;
  if (ptr->is_kv()) {
    for (auto key : ptr->get_active_link_keys()) links_.at(key)->kv_submitted_bytes += ptr->get_size();
  }
}
void Topology::activate_callback(void* arg) {
  auto* chunk = static_cast<Chunk*>(arg);
  chunk->get_topology()->activate(chunk);
}
void Topology::immediate_callback(void* arg) {
  auto* chunk = static_cast<Chunk*>(arg);
  chunk->get_topology()->complete_immediate(chunk);
}
void Topology::remove_pending(Chunk* chunk) {
  for (auto key : chunk->get_active_link_keys()) {
    auto& pending = links_.at(key)->pending_chunks;
    const auto entry = std::find(pending.begin(), pending.end(), chunk);
    if (entry == pending.end()) throw std::logic_error("flowSim activation is missing from a link");
    pending.erase(entry);
  }
}
void Topology::register_active(Chunk* chunk) {
  remove_pending(chunk);
  active_[ids_.at(chunk)] = chunk;
  for (auto key : chunk->get_active_link_keys()) {
    auto& link = *links_.at(key);
    if (link.active_chunks.empty()) active_links_.emplace(key, &link);
    link.active_chunks.push_back(chunk);
  }
}
void Topology::complete_immediate(Chunk* chunk) {
  account_progress();
  remove_pending(chunk);
  auto owner = std::move(owned_.at(chunk));
  owned_.erase(chunk);
  ids_.erase(chunk);
  owner->invoke_callback();
}
void Topology::activate(Chunk* chunk) {
  const double smallest_remaining = account_progress();
  register_active(chunk);

  // With no elapsed time, ordinary activations can share a rate solve. A due
  // completion may be rescheduled by the first activation. Guard against that
  // and any new zero-tick completion before consuming subsequent events.
  const auto now = event_queue->get_current_time();
  const double bytes_in_roundoff = max_bandwidth_ * (2 * kCompletionRoundoffNs);
  if ((!completion_event_ || completion_at_ > now) &&
      bytes_in_roundoff < 1.0 && smallest_remaining > bytes_in_roundoff) {
    CallbackArg next;
    while (event_queue->take_current(activate_callback, next)) {
      register_active(static_cast<Chunk*>(next));
    }
  }
  recalculate();
}
void Topology::assign_class_weights() {
  std::unordered_map<uint64_t, size_t> kv_connections;
  for (const auto& entry : active_) {
    const auto* chunk = entry.second;
    if (chunk->is_kv()) ++kv_connections[chunk->traffic_group()];
  }

  struct EpFanout {
    size_t shared_with_kv = 0;
    size_t other = 1;
  };
  std::unordered_map<Chunk*, EpFanout> fanout;
  std::unordered_map<uint64_t, size_t> operations;
  for (const auto& edge : active_links_) {
    operations.clear();
    bool has_kv = false;
    for (auto* chunk : edge.second->active_chunks) {
      if (chunk->is_ep()) ++operations[chunk->traffic_group()];
      has_kv |= chunk->is_kv();
    }
    if (operations.empty()) continue;
    for (auto* chunk : edge.second->active_chunks) {
      if (!chunk->is_ep()) continue;
      auto& counts = fanout[chunk];
      auto& count = has_kv ? counts.shared_with_kv : counts.other;
      count = std::max(count, operations.at(chunk->traffic_group()));
    }
  }

  // Progressive filling uses one fixed end-to-end weight per flow in each solve.
  // When multiple mixed links are on its path, use the largest local fanout.
  // Sibling flows on a disjoint link never dilute this flow's weight.
  for (const auto& entry : fanout) {
    const auto& counts = entry.second;
    const auto denominator = counts.shared_with_kv ? counts.shared_with_kv : counts.other;
    entry.first->set_weight(bandwidth_policy_.ep_weight / denominator);
  }
  for (const auto& entry : active_) {
    auto* chunk = entry.second;
    if (chunk->is_kv()) {
      chunk->set_weight(bandwidth_policy_.kv_weight / kv_connections.at(chunk->traffic_group()));
    }
  }
}

void Topology::recalculate() {
  if (completion_event_) {
    event_queue->cancel_event(completion_event_);
    completion_event_ = 0;
  }
  if (active_.empty()) return;

  const bool ep_priority = bandwidth_policy_.mode == BandwidthMode::EpPriority;
  const bool class_fair = bandwidth_policy_.mode == BandwidthMode::ClassFair;
  if (class_fair) assign_class_weights();

  std::unordered_set<Chunk*> fixed;
  const auto fill = [&](size_t target, bool ep_only) {
    const bool residual = ep_priority && !ep_only;
    while (fixed.size() < target) {
      double minimum = std::numeric_limits<double>::infinity();
      Link* bottleneck = nullptr;
      for (const auto& edge : active_links_) {
        auto* link = edge.second;
        double available = link->get_bandwidth();
        double unfixed_weight = 0.0;
        double correction = 0.0;
        for (auto* chunk : link->active_chunks) {
          if (fixed.count(chunk)) {
            available -= chunk->get_rate();
          } else if (!ep_only || chunk->is_ep()) {
            if (class_fair) {
              // Many 1/M contributions should sum to one operation weight.
              const double increment = chunk->weight() - correction;
              const double sum = unfixed_weight + increment;
              correction = (sum - unfixed_weight) - increment;
              unfixed_weight = sum;
            } else {
              unfixed_weight += 1.0;
            }
          }
        }
        if (unfixed_weight == 0.0) continue;
        if (residual && available <= kResidualRoundoff * link->get_bandwidth()) available = 0.0;
        const double share = std::max(0.0, available) / unfixed_weight;
        if (share < minimum) {
          minimum = share;
          bottleneck = link;
        }
      }
      if (!bottleneck || !std::isfinite(minimum) || (!residual && minimum <= 0.0)) {
        throw std::runtime_error("Invalid max-min bandwidth allocation");
      }
      for (auto* chunk : bottleneck->active_chunks) {
        if ((!ep_only || chunk->is_ep()) && fixed.insert(chunk).second) {
          chunk->set_rate(minimum * chunk->weight());
        }
      }
    }
  };
  if (ep_priority) {
    const auto ep_count = std::count_if(active_.begin(), active_.end(),
                                        [](const auto& entry) { return entry.second->is_ep(); });
    fill(ep_count, true);
  }
  fill(active_.size(), false);

  for (const auto& edge : active_links_) {
    double total = 0;
    for (auto* chunk : edge.second->active_chunks) total += chunk->get_rate();
    const double excess = total - edge.second->get_bandwidth();
    max_capacity_excess_ = std::max(max_capacity_excess_, excess);
    if (excess > 1e-9 * std::max(1.0, edge.second->get_bandwidth())) {
      throw std::runtime_error("flowSim link capacity exceeded");
    }
  }

  double delay = std::numeric_limits<double>::infinity();
  for (const auto& entry : active_) {
    const auto* chunk = entry.second;
    if (chunk->get_rate() > 0.0) {
      delay = std::min(delay, chunk->get_remaining_size() / chunk->get_rate());
    } else if (chunk->get_remaining_size() <= kCompletedBytes) {
      // An arrival may preempt a KV flow at the instant it already finished.
      delay = 0.0;
    }
  }
  const double ticks = std::ceil(std::max(0.0, delay - kCompletionRoundoffNs));
  const auto now = event_queue->get_current_time();
  if (!std::isfinite(ticks) || ticks >= std::ldexp(1.0, std::numeric_limits<EventTime>::digits) ||
      static_cast<EventTime>(ticks) > std::numeric_limits<EventTime>::max() - now) {
    throw std::runtime_error("flowSim transfer completion time is out of range");
  }
  completion_at_ = now + static_cast<EventTime>(ticks);
  completion_event_ = event_queue->schedule_event(completion_at_, completion_callback, this);
}
void Topology::completion_callback(void* arg) { static_cast<Topology*>(arg)->complete(); }
void Topology::complete() {
  completion_event_=0; account_progress(); std::vector<std::unique_ptr<Chunk>> done;
  for(auto it=active_.begin();it!=active_.end();) {
    auto* chunk=it->second;
    if(chunk->get_remaining_size() <= kCompletedBytes) {
      for (auto key : chunk->get_active_link_keys()) {
        auto& link = *active_links_.at(key);
        link.active_chunks.remove(chunk);
        if (link.active_chunks.empty()) active_links_.erase(key);
      }
      done.push_back(std::move(owned_.at(chunk))); owned_.erase(chunk); ids_.erase(chunk); it=active_.erase(it);
    } else ++it;
  }
  if(done.empty()) throw std::runtime_error("flowSim completion made no progress");
  // Release capacity before callbacks, including callbacks that submit new flows.
  recalculate(); for(auto& chunk:done) chunk->invoke_callback();
}
