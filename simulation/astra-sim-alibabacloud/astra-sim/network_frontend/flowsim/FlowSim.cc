#include "FlowSim.h"
#include <stdexcept>

std::shared_ptr<EventQueue> FlowSim::queue_;
std::shared_ptr<Topology> FlowSim::topology_;
uint64_t FlowSim::submitted_ = 0;
uint64_t FlowSim::bytes_ = 0;

void FlowSim::Init(std::shared_ptr<EventQueue> queue, std::shared_ptr<Topology> topology) {
  if (!queue || !topology) throw std::invalid_argument("Missing flowSim engine");
  queue_ = std::move(queue);
  topology_ = std::move(topology);
  Topology::set_event_queue(queue_);
  submitted_ = bytes_ = 0;
}

void FlowSim::Run() {
  while (!queue_->finished()) queue_->proceed();
  if (topology_->outstanding()) throw std::runtime_error("flowSim stopped with unfinished transfers");
}

void FlowSim::RunUntil(uint64_t time) {
  while (!queue_->finished() && queue_->next_event_time() <= time) queue_->proceed();
  queue_->advance_clock(time);
}

void FlowSim::Schedule(uint64_t delay, Callback callback, CallbackArg arg) {
  if (!queue_ || delay > UINT64_MAX - queue_->get_current_time()) {
    throw std::invalid_argument("Invalid flowSim schedule");
  }
  queue_->schedule_event(queue_->get_current_time() + delay, callback, arg);
}

double FlowSim::Now() { return queue_ ? static_cast<double>(queue_->get_current_time()) : 0.0; }

void FlowSim::Send(int src, int dst, uint64_t bytes, int tag, Callback callback, CallbackArg arg,
                   TrafficClass traffic_class, uint64_t operation_id) {
  (void)tag;
  if (!callback || !topology_) throw std::invalid_argument("Invalid flowSim send");
  // All KV pieces on the same directed endpoint pair share a connection.
  const uint64_t group =
      traffic_class == TrafficClass::Kv ? (uint64_t(src) << 32) | uint32_t(dst) : operation_id;
  auto chunk = std::make_unique<Chunk>(bytes, callback, arg, traffic_class, group);
  topology_->send_endpoints(src, dst, std::move(chunk));
  ++submitted_;
  bytes_ += bytes;
}

void FlowSim::Stop() {
  if (queue_) queue_->clear_all_events();
}

void FlowSim::Destroy() {
  topology_.reset();
  queue_.reset();
}

uint64_t FlowSim::Submitted() { return submitted_; }
uint64_t FlowSim::Completed() { return topology_ ? topology_->completed_count() : 0; }
uint64_t FlowSim::Bytes() { return bytes_; }
size_t FlowSim::Outstanding() { return topology_ ? topology_->outstanding() : 0; }
double FlowSim::CapacityExcess() { return topology_ ? topology_->max_capacity_excess() : 0.0; }
