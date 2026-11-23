#ifndef SIMAI_FLOWSIM_CHUNK_H
#define SIMAI_FLOWSIM_CHUNK_H

#include <utility>
#include <vector>

#include "Type.h"

class Topology;

enum class TrafficClass { Default = 0, Kv = 1, Ep = 2 };

// One transfer competing for capacity on its directed path.
class Chunk {
 public:
  Chunk(ChunkSize size, Callback callback, CallbackArg arg,
        TrafficClass traffic_class = TrafficClass::Default, uint64_t traffic_group = 0) noexcept;

  [[nodiscard]] ChunkSize get_size() const noexcept;
  [[nodiscard]] double get_remaining_size() const noexcept;
  void update_remaining_size(double transmitted_size) noexcept;
  [[nodiscard]] double get_rate() const noexcept;
  void set_rate(double rate) noexcept;
  [[nodiscard]] bool is_kv() const noexcept { return traffic_class_ == TrafficClass::Kv; }
  [[nodiscard]] bool is_ep() const noexcept { return traffic_class_ == TrafficClass::Ep; }
  [[nodiscard]] uint64_t traffic_group() const noexcept { return traffic_group_; }
  [[nodiscard]] double weight() const noexcept { return weight_; }
  void set_weight(double weight) noexcept { weight_ = weight; }
  void invoke_callback();

  void set_topology(Topology* topology) noexcept;
  [[nodiscard]] Topology* get_topology() const noexcept;
  void add_active_link_key(const std::pair<DeviceId, DeviceId>& link_key);
  [[nodiscard]] const std::vector<std::pair<DeviceId, DeviceId>>& get_active_link_keys() const noexcept;

 private:
  ChunkSize chunk_size;
  double remaining_size;
  double rate = 0;
  Callback callback;
  CallbackArg callback_arg;
  Topology* topology = nullptr;
  TrafficClass traffic_class_;
  uint64_t traffic_group_;
  double weight_ = 1.0;
  std::vector<std::pair<DeviceId, DeviceId>> active_link_keys;
};

#endif
