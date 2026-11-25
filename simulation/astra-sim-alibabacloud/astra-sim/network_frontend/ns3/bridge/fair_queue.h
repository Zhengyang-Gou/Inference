// Byte-weighted packet service inside a single (PFC-controlled) data PG.
#pragma once

#include "ns3/packet.h"
#include <algorithm>
#include <map>
#include <utility>

namespace packet_bridge {

using Group = std::pair<uint32_t, uint64_t>;  // flow, EP operation, or directed KV connection

class FairQueue {
 public:
  void Push(ns3::Ptr<ns3::Packet> packet, Group group, double weight) {
    auto& state = groups_[group];
    ++state.queued;
    state.tail = std::max(time_, state.tail) + static_cast<long double>(packet->GetSize()) / weight;
    packets_.emplace(state.tail, Entry{group, packet});
  }

  ns3::Ptr<ns3::Packet> Pop() {
    const auto first = packets_.begin();
    time_ = first->first;
    const auto [group, packet] = first->second;
    packets_.erase(first);
    // Test membership by packet count, including when finite-precision tags tie.
    auto it = groups_.find(group);
    if (--it->second.queued == 0) groups_.erase(it);
    if (packets_.empty()) time_ = 0;
    return packet;
  }

 private:
  struct Entry { Group group; ns3::Ptr<ns3::Packet> packet; };
  long double time_ = 0;
  struct GroupState { long double tail = 0; size_t queued = 0; };
  std::map<Group, GroupState> groups_;
  std::multimap<long double, Entry> packets_;
};

}  // namespace packet_bridge
