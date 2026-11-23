#ifndef SIMAI_FLOWSIM_CHUNK_H
#define SIMAI_FLOWSIM_CHUNK_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "Type.h"

class Link;
class Topology;

enum class TrafficClass { Default = 0, Kv = 1, Ep = 2 };

struct ChunkHop {
  Link* link;
  size_t pos;
};

// One transfer competing for capacity on its directed path.
class Chunk {
 public:
  static constexpr size_t kInlineHops = 8;
  static constexpr size_t kNotPresent = std::numeric_limits<size_t>::max();

  Chunk(ChunkSize size, Callback callback, CallbackArg arg,
        TrafficClass traffic_class = TrafficClass::Default, uint64_t traffic_group = 0) noexcept
      : chunk_size_(size),
        remaining_size_(static_cast<double>(size)),
        callback_(callback),
        callback_arg_(arg),
        traffic_class_(traffic_class),
        traffic_group_(traffic_group) {}

  [[nodiscard]] ChunkSize get_size() const noexcept { return chunk_size_; }
  [[nodiscard]] double get_remaining_size() const noexcept { return remaining_size_; }
  void update_remaining_size(double transmitted_size) noexcept {
    if (transmitted_size >= remaining_size_) {
      remaining_size_ = 0.0;
    } else {
      remaining_size_ -= transmitted_size;
    }
  }
  [[nodiscard]] double get_rate() const noexcept { return rate_; }
  void set_rate(double value) noexcept { rate_ = value; }
  [[nodiscard]] bool is_kv() const noexcept { return traffic_class_ == TrafficClass::Kv; }
  [[nodiscard]] bool is_ep() const noexcept { return traffic_class_ == TrafficClass::Ep; }
  [[nodiscard]] uint64_t traffic_group() const noexcept { return traffic_group_; }
  [[nodiscard]] double weight() const noexcept { return weight_; }
  void set_weight(double value) noexcept { weight_ = value; }
  void invoke_callback() { callback_(callback_arg_); }

  void set_topology(Topology* value) noexcept { topology_ = value; }
  [[nodiscard]] Topology* get_topology() const noexcept { return topology_; }

  void set_id(uint64_t value) noexcept { id_ = value; }
  [[nodiscard]] uint64_t id() const noexcept { return id_; }

  void reserve_hops(size_t count) {
    if (count > kInlineHops) extra_hops_.reserve(count - kInlineHops);
  }
  void add_hop(Link* link) {
    if (hop_count_ < kInlineHops) {
      inline_hops_[hop_count_] = ChunkHop{link, kNotPresent};
    } else {
      extra_hops_.push_back(ChunkHop{link, kNotPresent});
    }
    ++hop_count_;
  }
  [[nodiscard]] uint32_t hop_count() const noexcept { return hop_count_; }
  [[nodiscard]] ChunkHop& hop(uint32_t index) noexcept {
    return index < kInlineHops ? inline_hops_[index] : extra_hops_[index - kInlineHops];
  }
  [[nodiscard]] const ChunkHop& hop(uint32_t index) const noexcept {
    return index < kInlineHops ? inline_hops_[index] : extra_hops_[index - kInlineHops];
  }

  size_t owned_pos = kNotPresent;
  size_t active_pos = kNotPresent;
  uint32_t fixed_epoch = 0;
  uint32_t fanout_epoch = 0;
  size_t ep_shared_fanout = 0;
  size_t ep_other_fanout = 1;

 private:
  ChunkSize chunk_size_;
  double remaining_size_;
  double rate_ = 0.0;
  Callback callback_;
  CallbackArg callback_arg_;
  Topology* topology_ = nullptr;
  TrafficClass traffic_class_;
  uint64_t traffic_group_;
  double weight_ = 1.0;
  uint64_t id_ = 0;
  uint32_t hop_count_ = 0;
  ChunkHop inline_hops_[kInlineHops]{};
  std::vector<ChunkHop> extra_hops_;
};

#endif
