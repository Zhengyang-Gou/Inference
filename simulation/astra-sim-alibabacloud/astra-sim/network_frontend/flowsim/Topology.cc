#include "Topology.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace {
constexpr double kCompletionRoundoffNs = 1e-10;
constexpr double kCompletedBytes = 1e-7;
// Ignore floating-point residue on saturated links in the lower-priority pass.
constexpr double kResidualRoundoff = 1e-12;

inline void remove_from_link_vec(std::vector<LinkChunkRef>& vec, size_t pos) noexcept {
  const LinkChunkRef last = vec.back();
  vec.pop_back();
  if (pos < vec.size()) {
    vec[pos] = last;
    last.chunk->hop(last.hop_idx).pos = pos;
  }
}
}  // namespace

std::shared_ptr<EventQueue> Topology::event_queue;

void Topology::set_event_queue(std::shared_ptr<EventQueue> queue) {
  if (!queue) throw std::invalid_argument("Missing event queue");
  event_queue = std::move(queue);
}

Topology::Topology(int devices, int npus) : devices_count_(devices), npus_count_(npus) {
  if (devices <= 0 || npus <= 0 || npus > devices) {
    throw std::invalid_argument("Invalid topology dimensions");
  }
  if (devices_count_ <= kMatrixThreshold) {
    link_matrix_.assign(static_cast<size_t>(devices_count_) * static_cast<size_t>(devices_count_), nullptr);
  }
}

void Topology::set_bandwidth_policy(const BandwidthPolicy& policy) {
  if (!owned_.empty()) throw std::invalid_argument("Cannot change bandwidth policy with outstanding flows");
  if (!(policy.ep_weight > 0) || !std::isfinite(policy.ep_weight) ||
      !(policy.kv_weight > 0) || !std::isfinite(policy.kv_weight)) {
    throw std::invalid_argument("Bandwidth weights must be finite and positive");
  }
  bandwidth_policy_ = policy;
}

Link* Topology::find_link(int src, int dst) const noexcept {
  if (src < 0 || dst < 0 || src >= devices_count_ || dst >= devices_count_) return nullptr;
  if (!link_matrix_.empty()) {
    return link_matrix_[static_cast<size_t>(src) * static_cast<size_t>(devices_count_) + static_cast<size_t>(dst)];
  }
  const auto it = link_map_.find(pair_key(src, dst));
  return it == link_map_.end() ? nullptr : it->second;
}

void Topology::connect(int src, int dst, double bandwidth, double latency, bool both) {
  if (src < 0 || dst < 0 || src >= devices_count_ || dst >= devices_count_ || src == dst ||
      !std::isfinite(bandwidth) || bandwidth <= 0 || !std::isfinite(latency) || latency < 0) {
    throw std::invalid_argument("Invalid flowSim link");
  }
  if (find_link(src, dst) != nullptr) throw std::invalid_argument("Duplicate flowSim link");
  if (both && find_link(dst, src) != nullptr) throw std::invalid_argument("Duplicate reverse link");

  auto add_one = [&](int s, int d) {
    auto link = std::make_unique<Link>(s, d, bandwidth, latency);
    Link* raw = link.get();
    links_storage_.push_back(std::move(link));
    if (!link_matrix_.empty()) {
      link_matrix_[static_cast<size_t>(s) * static_cast<size_t>(devices_count_) + static_cast<size_t>(d)] = raw;
    } else {
      link_map_.emplace(pair_key(s, d), raw);
    }
  };
  add_one(src, dst);
  if (both) add_one(dst, src);
  max_bandwidth_ = std::max(max_bandwidth_, bandwidth);

  topology_finalized_ = false;
  dist_by_dst_.clear();
  route_cache_.clear();
  route_cache_map_.clear();
}

void Topology::finalize_topology() const {
  if (topology_finalized_) return;
  std::sort(links_storage_.begin(), links_storage_.end(),
            [](const std::unique_ptr<Link>& a, const std::unique_ptr<Link>& b) {
              return a->src() < b->src() || (a->src() == b->src() && a->dst() < b->dst());
            });
  outgoing_.assign(devices_count_, {});
  incoming_.assign(devices_count_, {});
  for (uint32_t idx = 0; idx < links_storage_.size(); ++idx) {
    Link* link = links_storage_[idx].get();
    link->id = idx;
    outgoing_[link->src()].push_back(link->dst());
    incoming_[link->dst()].push_back(link->src());
  }
  for (auto& adj : outgoing_) std::sort(adj.begin(), adj.end());
  for (auto& adj : incoming_) std::sort(adj.begin(), adj.end());
  dist_by_dst_.assign(devices_count_, {});
  if (devices_count_ <= kMatrixThreshold) {
    route_cache_.assign(static_cast<size_t>(devices_count_) * static_cast<size_t>(devices_count_), CachedRoute{});
  }
  topology_finalized_ = true;
}

const std::vector<int>& Topology::distances_to(DeviceId dst) const {
  finalize_topology();
  auto& distance = dist_by_dst_[dst];
  if (!distance.empty()) return distance;
  distance.assign(devices_count_, -1);
  std::queue<int> pending;
  pending.push(dst);
  distance[dst] = 0;
  while (!pending.empty()) {
    const int node = pending.front();
    pending.pop();
    const int next_dist = distance[node] + 1;
    for (const int previous : incoming_[node]) {
      if (distance[previous] >= 0) continue;
      distance[previous] = next_dist;
      // GPUs (< npus_count_) are endpoints only and never forward traffic.
      if (previous >= npus_count_) {
        pending.push(previous);
      }
    }
  }
  return distance;
}

std::vector<DeviceId> Topology::route_nodes(DeviceId src, DeviceId dst) const {
  if (src < 0 || dst < 0 || src >= devices_count_ || dst >= devices_count_) {
    throw std::invalid_argument("Flow endpoint outside topology");
  }
  if (src == dst) return {src};
  const auto& cached = ensure_route(src, dst);
  std::vector<DeviceId> nodes;
  nodes.reserve(cached.links.size() + 1);
  nodes.push_back(src);
  for (const Link* link : cached.links) nodes.push_back(link->dst());
  return nodes;
}

const Topology::CachedRoute& Topology::ensure_route(DeviceId src, DeviceId dst) const {
  if (src < 0 || dst < 0 || src >= devices_count_ || dst >= devices_count_) {
    throw std::invalid_argument("Flow endpoint outside topology");
  }
  finalize_topology();

  CachedRoute* slot = nullptr;
  if (!route_cache_.empty()) {
    slot = &route_cache_[static_cast<size_t>(src) * static_cast<size_t>(devices_count_) + static_cast<size_t>(dst)];
    if (slot->valid) return *slot;
  } else {
    auto it = route_cache_map_.find(pair_key(src, dst));
    if (it != route_cache_map_.end()) return it->second;
  }

  CachedRoute built;
  double latency = 0.0;
  if (src != dst) {
    if (Link* direct = find_link(src, dst)) {
      built.links.push_back(direct);
      latency = direct->get_latency();
    } else {
      const auto& distance = distances_to(dst);
      if (distance[src] < 0) throw std::runtime_error("No route between flow endpoints");
      const uint64_t selector = uint64_t(src) + 2 * uint64_t(dst);
      int node = src;
      std::vector<int> next_hops;
      while (node != dst) {
        next_hops.clear();
        const int target_dist = distance[node] - 1;
        for (const int target : outgoing_[node]) {
          if (distance[target] == target_dist) next_hops.push_back(target);
        }
        const int chosen = next_hops.at(selector % next_hops.size());
        Link* hop = find_link(node, chosen);
        if (!hop) throw std::invalid_argument("Transfer route uses absent link");
        built.links.push_back(hop);
        latency += hop->get_latency();
        node = chosen;
      }
    }
  }
  const double rounded_latency = std::ceil(latency);
  if (rounded_latency >= std::ldexp(1.0, std::numeric_limits<EventTime>::digits)) {
    throw std::invalid_argument("flowSim activation time is out of range");
  }
  built.rounded_latency_ns = static_cast<EventTime>(rounded_latency);
  built.valid = true;

  if (slot != nullptr) {
    *slot = std::move(built);
    return *slot;
  }
  return route_cache_map_.emplace(pair_key(src, dst), std::move(built)).first->second;
}

double Topology::account_progress() {
  const auto now = event_queue->get_current_time();
  const double elapsed = static_cast<double>(now - accounted_at_);
  double smallest_remaining = std::numeric_limits<double>::infinity();
  if (elapsed > 0.0) {
    for (Chunk* chunk : active_) {
      chunk->update_remaining_size(elapsed * chunk->get_rate());
      smallest_remaining = std::min(smallest_remaining, chunk->get_remaining_size());
    }
  } else {
    for (const Chunk* chunk : active_) {
      smallest_remaining = std::min(smallest_remaining, chunk->get_remaining_size());
    }
  }
  accounted_at_ = now;
  return smallest_remaining;
}

bool Topology::observe_link(int src, int dst, LinkObservation* out) const {
  if (out == nullptr) return false;
  const Link* link = find_link(src, dst);
  if (link == nullptr) return false;
  const auto now = event_queue->get_current_time();
  const double elapsed = now >= accounted_at_ ? static_cast<double>(now - accounted_at_) : 0.0;
  double share = 0.0;
  double remaining = 0.0;
  double non_kv_share = 0.0;
  double remaining_kv = 0.0;
  for (const auto& ref : link->active_chunks) {
    const Chunk* chunk = ref.chunk;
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
  for (const auto& ref : link->pending_chunks) {
    const Chunk* chunk = ref.chunk;
    const double bytes = chunk->get_remaining_size();
    pending += bytes;
    if (chunk->is_kv()) {
      remaining_kv += bytes;
    } else {
      pending_non_kv += bytes;
    }
  }
  out->bandwidth = link->get_bandwidth();
  out->share = share;
  out->remaining = remaining;
  out->active = static_cast<int>(link->active_chunks.size());
  out->pending = pending;
  out->pending_flows = static_cast<int>(link->pending_chunks.size());
  out->latency_ns = link->get_latency();
  out->non_kv_share = non_kv_share;
  out->pending_non_kv = pending_non_kv;
  out->remaining_kv = remaining_kv;
  out->kv_submitted_bytes = link->kv_submitted_bytes;
  return true;
}

std::unique_ptr<Chunk> Topology::remove_owned(Chunk* chunk) noexcept {
  const size_t pos = chunk->owned_pos;
  std::unique_ptr<Chunk> owner = std::move(owned_[pos]);
  if (pos + 1 < owned_.size()) {
    owned_[pos] = std::move(owned_.back());
    owned_[pos]->owned_pos = pos;
  }
  owned_.pop_back();
  owner->owned_pos = Chunk::kNotPresent;
  return owner;
}

void Topology::send_endpoints(DeviceId src, DeviceId dst, std::unique_ptr<Chunk> chunk) {
  if (!event_queue || !chunk) {
    throw std::invalid_argument("Invalid flowSim transfer");
  }
  const auto& route = ensure_route(src, dst);
  const bool sample_kv_queue =
      bandwidth_policy_.kv_queue_delay_ns != 0 && chunk->is_ep() && chunk->get_size() != 0;
  bool shares_active_kv = false;
  chunk->reserve_hops(route.links.size());
  for (Link* link : route.links) {
    chunk->add_hop(link);
    if (sample_kv_queue && !shares_active_kv && link->active_kv_count > 0) {
      shares_active_kv = true;
    }
  }

  const auto now = event_queue->get_current_time();
  if (route.rounded_latency_ns > std::numeric_limits<EventTime>::max() - now) {
    throw std::invalid_argument("flowSim activation time is out of range");
  }
  EventTime activation = now + route.rounded_latency_ns;
  if (shares_active_kv) {
    if (bandwidth_policy_.kv_queue_delay_ns > std::numeric_limits<EventTime>::max() - activation) {
      throw std::invalid_argument("flowSim activation time including KV queue delay is out of range");
    }
    activation += bandwidth_policy_.kv_queue_delay_ns;
  }

  Chunk* ptr = chunk.get();
  ptr->set_topology(this);
  ptr->set_id(next_id_);
  ptr->owned_pos = owned_.size();
  owned_.push_back(std::move(chunk));

  const uint32_t hops = ptr->hop_count();
  uint32_t attached = 0;
  try {
    for (; attached < hops; ++attached) {
      ChunkHop& slot = ptr->hop(attached);
      auto& vec = slot.link->pending_chunks;
      slot.pos = vec.size();
      vec.push_back(LinkChunkRef{ptr, attached});
    }
    const auto callback = (hops == 0 || ptr->get_size() == 0) ? immediate_callback : activate_callback;
    event_queue->schedule_event(activation, callback, ptr);
  } catch (...) {
    for (uint32_t i = 0; i < attached; ++i) {
      ChunkHop& slot = ptr->hop(i);
      remove_from_link_vec(slot.link->pending_chunks, slot.pos);
    }
    remove_owned(ptr);
    throw;
  }
  ++next_id_;
  if (ptr->is_kv()) {
    const uint64_t sz = ptr->get_size();
    for (uint32_t i = 0; i < hops; ++i) {
      ptr->hop(i).link->kv_submitted_bytes += sz;
    }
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
  const uint32_t hops = chunk->hop_count();
  for (uint32_t i = 0; i < hops; ++i) {
    ChunkHop& slot = chunk->hop(i);
    remove_from_link_vec(slot.link->pending_chunks, slot.pos);
    slot.pos = Chunk::kNotPresent;
  }
}

void Topology::register_active(Chunk* chunk) {
  remove_pending(chunk);
  chunk->active_pos = active_.size();
  active_.push_back(chunk);
  const bool kv = chunk->is_kv();
  const uint32_t hops = chunk->hop_count();
  for (uint32_t i = 0; i < hops; ++i) {
    ChunkHop& slot = chunk->hop(i);
    Link* link = slot.link;
    if (link->active_chunks.empty()) {
      link->active_link_pos = active_links_.size();
      active_links_.push_back(link);
    }
    slot.pos = link->active_chunks.size();
    link->active_chunks.push_back(LinkChunkRef{chunk, i});
    if (kv) ++link->active_kv_count;
  }
}

void Topology::complete_immediate(Chunk* chunk) {
  account_progress();
  remove_pending(chunk);
  auto owner = remove_owned(chunk);
  ++completed_count_;
  owner->invoke_callback();
}

void Topology::activate(Chunk* chunk) {
  const double smallest_remaining = account_progress();
  register_active(chunk);

  // With no elapsed time, ordinary activations can share a rate solve.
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
  kv_connections_.clear();
  for (const Chunk* chunk : active_) {
    if (chunk->is_kv()) ++kv_connections_[chunk->traffic_group()];
  }

  ++fanout_epoch_;
  if (fanout_epoch_ == 0) {
    for (Chunk* chunk : active_) chunk->fanout_epoch = 0;
    fanout_epoch_ = 1;
  }
  active_ep_chunks_.clear();

  for (Link* link : active_links_) {
    link_ops_.clear();
    const bool has_kv = link->active_kv_count > 0;
    for (const auto& ref : link->active_chunks) {
      const Chunk* chunk = ref.chunk;
      if (chunk->is_ep()) ++link_ops_[chunk->traffic_group()];
    }
    if (link_ops_.empty()) continue;
    for (const auto& ref : link->active_chunks) {
      Chunk* chunk = ref.chunk;
      if (!chunk->is_ep()) continue;
      if (chunk->fanout_epoch != fanout_epoch_) {
        chunk->fanout_epoch = fanout_epoch_;
        chunk->ep_shared_fanout = 0;
        chunk->ep_other_fanout = 1;
        active_ep_chunks_.push_back(chunk);
      }
      const size_t op_count = link_ops_.at(chunk->traffic_group());
      if (has_kv) {
        if (op_count > chunk->ep_shared_fanout) chunk->ep_shared_fanout = op_count;
      } else {
        if (op_count > chunk->ep_other_fanout) chunk->ep_other_fanout = op_count;
      }
    }
  }

  for (Chunk* chunk : active_ep_chunks_) {
    const size_t denominator = chunk->ep_shared_fanout ? chunk->ep_shared_fanout : chunk->ep_other_fanout;
    chunk->set_weight(bandwidth_policy_.ep_weight / static_cast<double>(denominator));
  }
  if (!kv_connections_.empty()) {
    for (Chunk* chunk : active_) {
      if (chunk->is_kv()) {
        chunk->set_weight(bandwidth_policy_.kv_weight /
                          static_cast<double>(kv_connections_.at(chunk->traffic_group())));
      }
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

  ++fixed_epoch_;
  if (fixed_epoch_ == 0) {
    for (Chunk* chunk : active_) chunk->fixed_epoch = 0;
    fixed_epoch_ = 1;
  }
  const uint32_t epoch = fixed_epoch_;

  for (Link* link : active_links_) {
    link->solve_available = link->get_bandwidth();
    link->solve_pos = Link::kNotPresent;
  }

  size_t fixed_count = 0;

  const auto recompute_unfixed_weight = [&](Link* link, bool ep_only) -> double {
    double weight = 0.0;
    double correction = 0.0;
    for (const auto& ref : link->active_chunks) {
      const Chunk* chunk = ref.chunk;
      if (chunk->fixed_epoch == epoch) continue;
      if (ep_only && !chunk->is_ep()) continue;
      if (class_fair) {
        const double increment = chunk->weight() - correction;
        const double sum = weight + increment;
        correction = (sum - weight) - increment;
        weight = sum;
      } else {
        weight += 1.0;
      }
    }
    return weight;
  };

  const auto fill = [&](size_t target, bool ep_only) {
    if (fixed_count >= target) return;
    const bool residual = ep_priority && !ep_only;

    unfixed_links_.clear();
    for (Link* link : active_links_) {
      size_t count = 0;
      double weight = 0.0;
      double correction = 0.0;
      for (const auto& ref : link->active_chunks) {
        const Chunk* chunk = ref.chunk;
        if (chunk->fixed_epoch == epoch) continue;
        if (ep_only && !chunk->is_ep()) continue;
        ++count;
        if (class_fair) {
          const double increment = chunk->weight() - correction;
          const double sum = weight + increment;
          correction = (sum - weight) - increment;
          weight = sum;
        } else {
          weight += 1.0;
        }
      }
      if (count > 0) {
        link->solve_unfixed_count = count;
        link->solve_unfixed_weight = weight;
        link->solve_pos = unfixed_links_.size();
        unfixed_links_.push_back(link);
      } else {
        link->solve_unfixed_count = 0;
        link->solve_unfixed_weight = 0.0;
        link->solve_pos = Link::kNotPresent;
      }
    }

    while (fixed_count < target) {
      double minimum = std::numeric_limits<double>::infinity();
      Link* bottleneck = nullptr;
      for (Link* link : unfixed_links_) {
        double available = link->solve_available;
        if (residual && available <= kResidualRoundoff * link->get_bandwidth()) {
          available = 0.0;
        }
        double weight = link->solve_unfixed_weight;
        if (class_fair && weight <= 0.0) {
          weight = recompute_unfixed_weight(link, ep_only);
          link->solve_unfixed_weight = weight;
        }
        const double share = std::max(0.0, available) / weight;
        if (share < minimum || (share == minimum && (bottleneck == nullptr || link->id < bottleneck->id))) {
          minimum = share;
          bottleneck = link;
        }
      }
      if (!bottleneck || !std::isfinite(minimum) || (!residual && minimum <= 0.0)) {
        throw std::runtime_error("Invalid max-min bandwidth allocation");
      }

      newly_fixed_.clear();
      for (const auto& ref : bottleneck->active_chunks) {
        Chunk* chunk = ref.chunk;
        if (chunk->fixed_epoch != epoch && (!ep_only || chunk->is_ep())) {
          chunk->fixed_epoch = epoch;
          chunk->set_rate(minimum * chunk->weight());
          newly_fixed_.push_back(chunk);
          ++fixed_count;
        }
      }

      for (Chunk* chunk : newly_fixed_) {
        const double rate = chunk->get_rate();
        const double weight_dec = class_fair ? chunk->weight() : 1.0;
        const uint32_t hops = chunk->hop_count();
        for (uint32_t i = 0; i < hops; ++i) {
          Link* link = chunk->hop(i).link;
          link->solve_available -= rate;
          if (link->solve_pos != Link::kNotPresent) {
            --link->solve_unfixed_count;
            if (link->solve_unfixed_count == 0) {
              const size_t pos = link->solve_pos;
              Link* back = unfixed_links_.back();
              unfixed_links_.pop_back();
              if (pos < unfixed_links_.size()) {
                unfixed_links_[pos] = back;
                back->solve_pos = pos;
              }
              link->solve_pos = Link::kNotPresent;
              link->solve_unfixed_weight = 0.0;
            } else {
              link->solve_unfixed_weight -= weight_dec;
            }
          }
        }
      }
    }

    for (Link* link : unfixed_links_) link->solve_pos = Link::kNotPresent;
  };

  if (ep_priority) {
    size_t ep_count = 0;
    for (const Chunk* chunk : active_) {
      if (chunk->is_ep()) ++ep_count;
    }
    fill(ep_count, true);
  }
  fill(active_.size(), false);

  for (const Link* link : active_links_) {
    double total = 0.0;
    for (const auto& ref : link->active_chunks) total += ref.chunk->get_rate();
    const double excess = total - link->get_bandwidth();
    max_capacity_excess_ = std::max(max_capacity_excess_, excess);
    if (excess > 1e-9 * std::max(1.0, link->get_bandwidth())) {
      throw std::runtime_error("flowSim link capacity exceeded");
    }
  }

  double delay = std::numeric_limits<double>::infinity();
  for (const Chunk* chunk : active_) {
    const double rate = chunk->get_rate();
    if (rate > 0.0) {
      delay = std::min(delay, chunk->get_remaining_size() / rate);
    } else if (chunk->get_remaining_size() <= kCompletedBytes) {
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
  completion_event_ = 0;
  account_progress();
  std::vector<std::unique_ptr<Chunk>> done;
  for (size_t i = active_.size(); i-- > 0;) {
    Chunk* chunk = active_[i];
    if (chunk->get_remaining_size() <= kCompletedBytes) {
      const bool kv = chunk->is_kv();
      const uint32_t hops = chunk->hop_count();
      for (uint32_t h = 0; h < hops; ++h) {
        ChunkHop& slot = chunk->hop(h);
        Link* link = slot.link;
        remove_from_link_vec(link->active_chunks, slot.pos);
        slot.pos = Chunk::kNotPresent;
        if (kv) --link->active_kv_count;
        if (link->active_chunks.empty()) {
          const size_t lpos = link->active_link_pos;
          Link* last_link = active_links_.back();
          active_links_.pop_back();
          if (lpos < active_links_.size()) {
            active_links_[lpos] = last_link;
            last_link->active_link_pos = lpos;
          }
          link->active_link_pos = Link::kNotPresent;
        }
      }
      Chunk* back = active_.back();
      active_.pop_back();
      if (i < active_.size()) {
        active_[i] = back;
        back->active_pos = i;
      }
      chunk->active_pos = Chunk::kNotPresent;
      done.push_back(remove_owned(chunk));
    }
  }
  if (done.empty()) throw std::runtime_error("flowSim completion made no progress");
  if (done.size() > 1) {
    std::sort(done.begin(), done.end(),
              [](const std::unique_ptr<Chunk>& a, const std::unique_ptr<Chunk>& b) {
                return a->id() < b->id();
              });
  }
  completed_count_ += done.size();
  // Release capacity before callbacks, including callbacks that submit new flows.
  recalculate();
  for (auto& chunk : done) chunk->invoke_callback();
}
