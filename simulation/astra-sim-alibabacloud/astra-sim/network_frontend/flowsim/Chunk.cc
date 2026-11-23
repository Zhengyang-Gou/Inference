#include "Chunk.h"

Chunk::Chunk(ChunkSize size, Callback callback, CallbackArg arg,
             TrafficClass traffic_class, uint64_t traffic_group) noexcept
    : chunk_size(size), remaining_size(size), callback(callback), callback_arg(arg),
      traffic_class_(traffic_class), traffic_group_(traffic_group) {}

ChunkSize Chunk::get_size() const noexcept {
  return chunk_size;
}

double Chunk::get_remaining_size() const noexcept {
  return remaining_size;
}

void Chunk::update_remaining_size(double transmitted_size) noexcept {
  if (transmitted_size >= remaining_size) {
    remaining_size = 0;
  } else {
    remaining_size -= transmitted_size;
  }
}

double Chunk::get_rate() const noexcept {
  return rate;
}

void Chunk::set_rate(double value) noexcept {
  rate = value;
}

void Chunk::invoke_callback() {
  callback(callback_arg);
}

Topology* Chunk::get_topology() const noexcept {
  return topology;
}

void Chunk::set_topology(Topology* value) noexcept {
  topology = value;
}

void Chunk::add_active_link_key(const std::pair<DeviceId, DeviceId>& link_key) {
  active_link_keys.push_back(link_key);
}

const std::vector<std::pair<DeviceId, DeviceId>>& Chunk::get_active_link_keys() const noexcept {
  return active_link_keys;
}
