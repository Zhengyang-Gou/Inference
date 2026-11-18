#include "Topology.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
std::shared_ptr<EventQueue> Topology::event_queue;
void Topology::set_event_queue(std::shared_ptr<EventQueue> queue) { if(!queue) throw std::invalid_argument("Missing event queue"); event_queue=std::move(queue); }
Topology::Topology(int devices,int npus):devices_count_(devices),npus_count_(npus) {
  if(devices<=0 || npus<=0 || npus>devices) throw std::invalid_argument("Invalid topology dimensions");
  for(int i=0;i<devices;++i) devices_.push_back(std::make_shared<Device>(i));
}
void Topology::connect(int src,int dst,double bandwidth,double latency,bool both) {
  if(src<0 || dst<0 || src>=devices_count_ || dst>=devices_count_ || src==dst || !std::isfinite(bandwidth) || bandwidth<=0 || !std::isfinite(latency) || latency<0) throw std::invalid_argument("Invalid flowSim link");
  if(links_.count({src,dst})) throw std::invalid_argument("Duplicate flowSim link");
  routes_.clear();
  links_[{src,dst}]=std::make_shared<Link>(bandwidth,latency);
  if(both) { if(links_.count({dst,src})) throw std::invalid_argument("Duplicate reverse link"); links_[{dst,src}]=std::make_shared<Link>(bandwidth,latency); }
}
std::vector<int> Topology::route_nodes(int src, int dst) const {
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
void Topology::account_progress() {
  const auto now=event_queue->get_current_time();
  const double elapsed=static_cast<double>(now-accounted_at_);
  for(const auto& item:active_) item.second->update_remaining_size(elapsed*item.second->get_rate());
  accounted_at_=now;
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
  int active = 0;
  std::set<Chunk*> active_ptrs;
  for (const Chunk* chunk : link.active_chunks) {
    active_ptrs.insert(const_cast<Chunk*>(chunk));
    share += chunk->get_rate();
    remaining += std::max(
        0.0, chunk->get_remaining_size() - elapsed * chunk->get_rate());
    ++active;
  }
  // Submitted but not yet activated: present in owned_, absent from active_.
  // ids_ is assigned at submit time and therefore cannot be used to tell an
  // activated chunk from one still waiting for link latency.
  double pending = 0.0;
  int pending_flows = 0;
  for (const auto& owned : owned_) {
    const Chunk& chunk = *owned.second;
    if (active_ptrs.count(owned.first) != 0) continue;  // already counted as active
    const Route& route = chunk.get_route();
    bool uses_link = false;
    if (route.size() >= 2) {
      auto previous = route.begin();
      auto current = std::next(previous);
      for (; current != route.end(); ++previous, ++current) {
        if ((*previous)->get_id() == src && (*current)->get_id() == dst) {
          uses_link = true;
          break;
        }
      }
    }
    if (!uses_link) continue;
    pending += chunk.get_remaining_size();
    ++pending_flows;
  }
  out->bandwidth = link.get_bandwidth();
  out->share = share;
  out->remaining = remaining;
  out->active = active;
  out->pending = pending;
  out->pending_flows = pending_flows;
  out->latency_ns = link.get_latency();
  return true;
}

void Topology::send(std::unique_ptr<Chunk> chunk) {
  if(!event_queue || !chunk || chunk->get_route().empty()) throw std::invalid_argument("Invalid flowSim transfer");
  double latency=0; const auto& route=chunk->get_route();
  auto it=route.begin(); int last=(*it)->get_id();
  for(++it;it!=route.end();++it) { int next=(*it)->get_id(); auto link=links_.find({last,next}); if(link==links_.end()) throw std::invalid_argument("Transfer route uses absent link"); chunk->add_active_link_key({last,next}); latency+=link->second->get_latency(); last=next; }
  auto* ptr=chunk.get(); ptr->set_topology(this); ids_[ptr]=next_id_++; owned_[ptr]=std::move(chunk);
  // Propagation is a one-time startup delay, never repeated during rate changes.
  event_queue->schedule_event(event_queue->get_current_time()+static_cast<EventTime>(std::ceil(latency)),activate_callback,ptr);
}
void Topology::activate_callback(void* arg) { auto* chunk=static_cast<Chunk*>(arg); chunk->get_topology()->activate(chunk); }
void Topology::activate(Chunk* chunk) {
  account_progress();
  if(chunk->get_active_link_keys().empty() || chunk->get_size()==0) {
    auto owner=std::move(owned_.at(chunk)); owned_.erase(chunk); ids_.erase(chunk); owner->invoke_callback(); return;
  }
  active_[ids_.at(chunk)]=chunk;
  for(auto key:chunk->get_active_link_keys()) links_.at(key)->active_chunks.push_back(chunk);
  recalculate();
}
void Topology::recalculate() {
  if(completion_event_) { event_queue->cancel_event(completion_event_); completion_event_=0; }
  if(active_.empty()) return;
  // Progressive filling retained from upstream flowSim: fix bottleneck flows,
  // then redistribute residual capacity among the remaining unfixed flows.
  std::set<Chunk*> fixed;
  while(fixed.size()<active_.size()) {
    double minimum=std::numeric_limits<double>::infinity(); std::shared_ptr<Link> bottleneck;
    for(const auto& edge:links_) {
      double available=edge.second->get_bandwidth(); size_t unfixed=0;
      for(auto* chunk:edge.second->active_chunks) { if(fixed.count(chunk)) available-=chunk->get_rate(); else ++unfixed; }
      if(unfixed) { double share=std::max(0.0,available)/unfixed; if(share<minimum) { minimum=share; bottleneck=edge.second; } }
    }
    if(!bottleneck || !std::isfinite(minimum) || minimum<=0) throw std::runtime_error("Invalid max-min bandwidth allocation");
    for(auto* chunk:bottleneck->active_chunks) if(!fixed.count(chunk)) { chunk->set_rate(minimum); fixed.insert(chunk); }
  }
  for(const auto& edge:links_) {
    double total=0; for(auto* chunk:edge.second->active_chunks) total+=chunk->get_rate();
    double excess=total-edge.second->get_bandwidth(); max_capacity_excess_=std::max(max_capacity_excess_,excess);
    if(excess>1e-9*std::max(1.0,edge.second->get_bandwidth())) throw std::runtime_error("flowSim link capacity exceeded");
  }
  double delay=std::numeric_limits<double>::infinity();
  for(const auto& item:active_) delay=std::min(delay,item.second->get_remaining_size()/item.second->get_rate());
  const auto ticks=static_cast<EventTime>(std::ceil(std::max(0.0,delay-1e-10)));
  completion_event_=event_queue->schedule_event(event_queue->get_current_time()+ticks,completion_callback,this);
}
void Topology::completion_callback(void* arg) { static_cast<Topology*>(arg)->complete(); }
void Topology::complete() {
  completion_event_=0; account_progress(); std::vector<std::unique_ptr<Chunk>> done;
  for(auto it=active_.begin();it!=active_.end();) {
    auto* chunk=it->second;
    if(chunk->get_remaining_size()<=1e-7) {
      for(auto key:chunk->get_active_link_keys()) links_.at(key)->active_chunks.remove(chunk);
      done.push_back(std::move(owned_.at(chunk))); owned_.erase(chunk); ids_.erase(chunk); it=active_.erase(it);
    } else ++it;
  }
  if(done.empty()) throw std::runtime_error("flowSim completion made no progress");
  // Release capacity before callbacks, including callbacks that submit new flows.
  recalculate(); for(auto& chunk:done) chunk->invoke_callback();
}
