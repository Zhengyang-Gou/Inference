#ifndef SIMAI_FLOWSIM_LINK_H
#define SIMAI_FLOWSIM_LINK_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "Type.h"

class Chunk;

struct LinkChunkRef {
  Chunk* chunk;
  uint32_t hop_idx;
};

/**
 * Link models physical links between two devices.
 */
class Link {
 public:
  static constexpr size_t kNotPresent = std::numeric_limits<size_t>::max();

  Link(DeviceId src, DeviceId dst, Bandwidth bandwidth, Latency latency) noexcept
      : src_(src), dst_(dst), bandwidth_(bandwidth), latency_(latency) {}

  [[nodiscard]] Bandwidth get_bandwidth() const noexcept { return bandwidth_; }
  [[nodiscard]] Latency get_latency() const noexcept { return latency_; }
  [[nodiscard]] DeviceId src() const noexcept { return src_; }
  [[nodiscard]] DeviceId dst() const noexcept { return dst_; }

  uint32_t id = 0;
  std::vector<LinkChunkRef> active_chunks;
  std::vector<LinkChunkRef> pending_chunks;
  uint64_t kv_submitted_bytes = 0;
  uint32_t active_kv_count = 0;
  size_t active_link_pos = kNotPresent;

  // Scratch fields owned by Topology::recalculate().
  double solve_available = 0.0;
  double solve_unfixed_weight = 0.0;
  size_t solve_unfixed_count = 0;
  size_t solve_pos = kNotPresent;

 private:
  DeviceId src_;
  DeviceId dst_;
  Bandwidth bandwidth_;
  Latency latency_;
};

#endif
