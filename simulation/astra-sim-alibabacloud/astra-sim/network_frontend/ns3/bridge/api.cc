#include "api.h"

#include "ns3/boolean.h"
#include "ns3/callback.h"
#include "ns3/custom-header.h"
#include "ns3/data-rate.h"
#include "ns3/double.h"
#include "ns3/event-id.h"
#include "ns3/int-header.h"
#include "ns3/internet-stack-helper.h"
#include "ns3/ipv4.h"
#include "ns3/packet.h"
#include "ns3/ppp-header.h"
#include "ns3/qbb-channel.h"
#include "ns3/qbb-header.h"
#include "ns3/qbb-helper.h"
#include "ns3/qbb-net-device.h"
#include "ns3/rdma-driver.h"
#include "ns3/scheduler.h"
#include "ns3/simulator-impl.h"
#include "ns3/simulator.h"
#include "ns3/switch-node.h"
#include "ns3/tag.h"
#include "ns3/uinteger.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace ns3;

constexpr uint64_t kMaxTimeNs = std::numeric_limits<int64_t>::max();
constexpr uint64_t kMaxFlowBytes = uint64_t{1} << 53;
constexpr uint64_t kBitsPerByteTimesGiga = 8'000'000'000;
constexpr uint32_t kMiB = 1024 * 1024;
constexpr uint16_t kFirstSourcePort = 10000;
constexpr uint32_t kSourcePortCount = 50000;
constexpr uint16_t kDestinationPort = 100;
constexpr uint32_t kIpv4HeaderBytes = 20;
constexpr fs_ns3_config kDefaultConfig{1, 1, 1, 1000, 32, 0x13572468, 3, 3, 4, 0};
constexpr fs_ns3_pg_config kDefaultPgConfig{FS_NS3_PG_SCHED_SP, 0, {0, 1, 1, 1, 1, 1, 1, 1}};

struct BridgeError {
  fs_status status;
  const char* message;
};

void Require(bool condition, fs_status status, const char* message) {
  if (!condition) {
    throw BridgeError{status, message};
  }
}

uint64_t AddTime(uint64_t left, uint64_t right) {
  Require(right <= kMaxTimeNs - left, FS_ERR_OVERFLOW, "ns-3 nanosecond clock overflow");
  return left + right;
}

// The scheduler ownership and EventId expiration rules follow DefaultSimulatorImpl
// from ns-3 (Copyright 2005, 2006 INRIA, GPL-2.0).
class SteppingSimulatorImpl final : public SimulatorImpl {
 public:
  static TypeId GetTypeId() {
    static TypeId type = TypeId("ns3::SimAiSteppingSimulatorImpl").SetParent<SimulatorImpl>();
    return type;
  }

  bool PeekNextNs(uint64_t& ns) {
    ProcessEventsWithContext();
    while (!events_->IsEmpty() && events_->PeekNext().impl->IsCancelled()) {
      auto removed = events_->RemoveNext();
      removed.impl->Unref();
    }
    ns = events_->IsEmpty() ? 0 : events_->PeekNext().key.m_ts;
    return !events_->IsEmpty();
  }

  void AdvanceToNs(uint64_t target) {
    Require(target >= current_ts_, FS_ERR_ARGUMENT, "time cannot move backwards");
    while (!stopped_) {
      uint64_t next;
      if (!PeekNextNs(next) || next > target) {
        break;
      }
      ProcessOneEvent();
    }
    if (target > current_ts_) {
      current_uid_ = EventId::UID::INVALID;
      current_ts_ = target;
    }
    current_context_ = Simulator::NO_CONTEXT;
  }

  uint64_t StepUntilCompletionOrNs(uint64_t limit_ns,
                                    const std::vector<fs_flow_completion>& completions) {
    Require(limit_ns >= current_ts_, FS_ERR_ARGUMENT, "time cannot move backwards");
    uint64_t next;
    while (!stopped_ && PeekNextNs(next) && next <= limit_ns) {
      const auto tick = next;
      do {
        ProcessOneEvent();
      } while (!stopped_ && PeekNextNs(next) && next == tick);
      if (!completions.empty()) {
        current_context_ = Simulator::NO_CONTEXT;
        return current_ts_;
      }
    }
    if (limit_ns < kMaxTimeNs && limit_ns > current_ts_) {
      current_uid_ = EventId::UID::INVALID;
      current_ts_ = limit_ns;
    }
    current_context_ = Simulator::NO_CONTEXT;
    return current_ts_;
  }

  void Destroy() override {
    while (!destroy_events_.empty()) {
      auto event = destroy_events_.front();
      destroy_events_.pop_front();
      if (!event.PeekEventImpl()->IsCancelled()) {
        event.PeekEventImpl()->Invoke();
      }
    }
  }

  bool IsFinished() const override {
    return stopped_ || (events_->IsEmpty() && !has_context_events_);
  }

  void Stop() override { stopped_ = true; }
  void Stop(const Time& delay) override { Simulator::Schedule(delay, &Simulator::Stop); }

  EventId Schedule(const Time& delay, EventImpl* impl) override {
    return Insert(current_context_, delay.GetTimeStep(), impl);
  }

  void ScheduleWithContext(uint32_t context, const Time& delay, EventImpl* impl) override {
    if (owner_ == std::this_thread::get_id()) {
      Insert(context, delay.GetTimeStep(), impl);
      return;
    }
    Ptr<EventImpl> event(impl, false);
    std::lock_guard<std::mutex> lock(context_mutex_);
    context_events_.push_back({context, delay, event});
    has_context_events_ = true;
  }

  EventId ScheduleNow(EventImpl* impl) override { return Schedule(TimeStep(0), impl); }

  EventId ScheduleDestroy(EventImpl* impl) override {
    EventId event(Ptr<EventImpl>(impl, false), current_ts_, Simulator::NO_CONTEXT,
                  EventId::UID::DESTROY);
    destroy_events_.push_back(event);
    return event;
  }

  void Remove(const EventId& event) override {
    if (event.GetUid() == EventId::UID::DESTROY) {
      const auto found = std::find(destroy_events_.begin(), destroy_events_.end(), event);
      if (found != destroy_events_.end()) {
        destroy_events_.erase(found);
      }
    } else if (!IsExpired(event)) {
      events_->Remove({event.PeekEventImpl(), {event.GetTs(), event.GetUid(), event.GetContext()}});
      event.PeekEventImpl()->Cancel();
      event.PeekEventImpl()->Unref();
    }
  }

  void Cancel(const EventId& event) override {
    if (!IsExpired(event)) {
      event.PeekEventImpl()->Cancel();
    }
  }

  bool IsExpired(const EventId& event) const override {
    if (!event.PeekEventImpl() || event.PeekEventImpl()->IsCancelled()) {
      return true;
    }
    if (event.GetUid() == EventId::UID::DESTROY) {
      return std::find(destroy_events_.begin(), destroy_events_.end(), event) == destroy_events_.end();
    }
    return event.GetTs() < current_ts_ ||
           (event.GetTs() == current_ts_ && event.GetUid() <= current_uid_);
  }

  void Run() override {
    stopped_ = false;
    uint64_t next;
    while (!stopped_ && PeekNextNs(next)) {
      ProcessOneEvent();
    }
  }

  Time Now() const override { return TimeStep(current_ts_); }
  Time GetDelayLeft(const EventId& event) const override {
    return TimeStep(IsExpired(event) ? 0 : event.GetTs() - current_ts_);
  }
  Time GetMaximumSimulationTime() const override { return TimeStep(kMaxTimeNs); }
  uint32_t GetSystemId() const override { return 0; }
  uint32_t GetContext() const override { return current_context_; }
  uint64_t GetEventCount() const override { return event_count_; }

  void SetScheduler(ObjectFactory factory) override {
    auto replacement = factory.Create<Scheduler>();
    if (events_) {
      while (!events_->IsEmpty()) {
        replacement->Insert(events_->RemoveNext());
      }
    }
    events_ = replacement;
  }

 private:
  struct ContextEvent {
    uint32_t context;
    Time delay;
    Ptr<EventImpl> impl;
  };

  void DoDispose() override {
    if (events_) {
      while (!events_->IsEmpty()) {
        events_->RemoveNext().impl->Unref();
      }
      events_ = nullptr;
    }
    context_events_.clear();
    destroy_events_.clear();
    SimulatorImpl::DoDispose();
  }

  EventId Insert(uint32_t context, int64_t delay_ns, EventImpl* impl) {
    Ptr<EventImpl> event(impl, false);
    Require(delay_ns >= 0, FS_ERR_ARGUMENT, "ns-3 scheduled a negative delay");
    Require(next_uid_ < std::numeric_limits<uint32_t>::max(), FS_ERR_OVERFLOW,
            "ns-3 scheduler exhausted event IDs");
    const auto ts = AddTime(current_ts_, delay_ns);
    const auto uid = next_uid_++;
    events_->Insert({impl, {ts, uid, context}});
    impl->Ref();  // the scheduler owns one reference until removal
    return EventId(event, ts, context, uid);
  }

  void ProcessEventsWithContext() {
    if (!has_context_events_) {
      return;
    }
    std::vector<ContextEvent> pending;
    {
      std::lock_guard<std::mutex> lock(context_mutex_);
      pending.swap(context_events_);
      has_context_events_ = false;
    }
    for (const auto& event : pending) {
      Insert(event.context, event.delay.GetTimeStep(), GetPointer(event.impl));
    }
  }

  void ProcessOneEvent() {
    const auto next = events_->RemoveNext();
    Ptr<EventImpl> event(next.impl, false);
    current_ts_ = next.key.m_ts;
    current_uid_ = next.key.m_uid;
    current_context_ = next.key.m_context;
    ++event_count_;
    PreEventHook(EventId(event, current_ts_, current_context_, current_uid_));
    event->Invoke();
  }

  const std::thread::id owner_ = std::this_thread::get_id();
  Ptr<Scheduler> events_;
  std::deque<EventId> destroy_events_;
  std::mutex context_mutex_;
  std::vector<ContextEvent> context_events_;
  std::atomic<bool> has_context_events_{false};
  uint64_t current_ts_ = 0;
  uint64_t event_count_ = 0;
  uint32_t next_uid_ = EventId::UID::VALID;
  uint32_t current_uid_ = EventId::UID::INVALID;
  uint32_t current_context_ = Simulator::NO_CONTEXT;
  bool stopped_ = false;
};

class KvPacketTag final : public Tag {
 public:
  static TypeId GetTypeId() {
    static TypeId type = TypeId("ns3::SimAiKvPacketTag").SetParent<Tag>();
    return type;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 1; }
  void Serialize(TagBuffer buffer) const override { buffer.WriteU8(1); }
  void Deserialize(TagBuffer buffer) override { buffer.ReadU8(); }
  void Print(std::ostream& stream) const override { stream << "KV"; }
};

bool IsKvPacket(Ptr<const Packet> packet) {
  KvPacketTag tag;
  return packet->PeekPacketTag(tag);
}

using LinkKey = std::pair<uint32_t, uint32_t>;

struct LinkSpec {
  uint64_t rate_bps;
  uint64_t delay_ns;
};

struct Port {
  Ptr<QbbNetDevice> device;
  uint64_t line_rate;
  uint64_t delay_ns;
  uint64_t kv_queued = 0;
  uint64_t kv_submitted = 0;
  bool transmitting = false;
  bool transmitting_kv = false;
};

void TxBegin(Port* port, Ptr<const Packet> packet) {
  port->transmitting = true;
  port->transmitting_kv = IsKvPacket(packet);
}

void TxEnd(Port* port, Ptr<const Packet>) {
  port->transmitting = false;
  port->transmitting_kv = false;
}

void SwitchEnqueue(Port* port, Ptr<const Packet> packet, uint32_t) {
  if (IsKvPacket(packet)) {
    port->kv_queued += packet->GetSize();
    port->kv_submitted += packet->GetSize();
  }
}

void SwitchDequeue(Port* port, Ptr<const Packet> packet, uint32_t) {
  if (IsKvPacket(packet)) {
    port->kv_queued -= packet->GetSize();
  }
}

struct RouteMetrics {
  uint64_t propagation = 0;
  uint64_t data_serialization = 0;
  uint64_t ack_serialization = 0;
  uint64_t bottleneck_bps = std::numeric_limits<uint64_t>::max();
};

struct ActiveFlow {
  uint32_t src;
  uint32_t dst;
  bool is_kv;
  uint16_t sport = 0;
  uint32_t interface = 0;
  Ptr<RdmaQueuePair> qp;
  uint16_t pg;
  Port* first = nullptr;
  uint64_t unscheduled = 0;  // bytes beyond the current 32-bit RDMA sequence space
  uint64_t rtt = 0;
  uint32_t window = 0;
};

struct SourcePorts {
  uint32_t next = 0;
  std::unordered_set<uint16_t> used;

  uint16_t Peek() const {
    uint32_t cursor = next;
    if (used.size() == kSourcePortCount) {
      throw BridgeError{FS_ERR_OVERFLOW, "all RDMA source ports are in use for this GPU pair"};
    }
    for (;;) {
      const auto sport = static_cast<uint16_t>(kFirstSourcePort + cursor);
      cursor = (cursor + 1) % kSourcePortCount;
      if (!used.count(sport)) {
        return sport;
      }
    }
  }
};

struct RouteRecord {
  const std::vector<uint32_t>* nodes;
  uint64_t start_ns;
};

struct Snapshot {
  fs_link_observation link{};
  fs_kv_link_observation kv{};
};

}  // namespace

struct fs_engine {
  fs_engine(const fs_engine_config& counts, fs_completion_fn completion, void* callback_user)
      : config(counts), callback(completion), user(callback_user) {}

  uint64_t Now() const { return simulator->Now().GetTimeStep(); }

  void Configure(const fs_ns3_config& value) {
    const auto valid_pg = [](uint32_t pg) { return pg >= 1 && pg <= 7; };
    Require(value.cc_mode == 0 || value.cc_mode == 1 || value.cc_mode == 3 ||
                value.cc_mode == 7 || value.cc_mode == 8,
            FS_ERR_ARGUMENT, "unsupported RDMA congestion control mode");
    Require(value.enable_pfc <= 1 && value.enable_ecn <= 1 && value.reserved == 0,
            FS_ERR_ARGUMENT, "invalid ns-3 flag or reserved field");
    Require(value.packet_payload_bytes > 0 && value.packet_payload_bytes <= 4096 &&
                value.switch_buffer_mib > 0 &&
                value.switch_buffer_mib <= std::numeric_limits<uint32_t>::max() / kMiB,
            FS_ERR_ARGUMENT, "invalid packet payload or switch buffer size");
    Require(valid_pg(value.ep_priority_group) && valid_pg(value.kv_priority_group) &&
                valid_pg(value.kv_low_priority_group),
            FS_ERR_ARGUMENT, "RDMA data priority groups must be in 1..7");
    settings = value;
    explicit_groups_ = true;
  }

  void AddLink(const fs_link_spec& link);
  void Start();
  void Advance(uint64_t target, bool batch, bool stop_at_completion = false);
  void Submit(const fs_flow_spec& flow, uint32_t traffic_class);
  void SetPolicy(const fs_bandwidth_policy& value) { policy = value; }
  void ConfigurePg(const fs_ns3_pg_config& value) {
    Require(value.pg_scheduler <= FS_NS3_PG_SCHED_DWRR && value.reserved == 0,
            FS_ERR_ARGUMENT, "invalid ns-3 PG scheduler or reserved field");
    Require(value.pg_weights[0] == 0 &&
                std::all_of(value.pg_weights + 1, value.pg_weights + PgArbiter::kCount,
                            [](double weight) { return std::isfinite(weight) && weight > 0; }),
            FS_ERR_ARGUMENT, "PG 0 weight must be zero and data PG weights must be finite and positive");
    pg_override_ = value;
  }
  const RouteRecord& Record(uint64_t id) const {
    auto it = submitted_.find(id);
    Require(it != submitted_.end(), FS_ERR_ARGUMENT, "unknown flow ID");
    return it->second;
  }
  const std::vector<uint32_t>& KvPath(uint32_t src, uint32_t dst, bool reserve);
  Snapshot Observe(int32_t src, int32_t dst) const;
  fs_engine_stats Stats() const;
  void Shutdown();

  fs_engine_config config;
  fs_completion_fn callback;
  void* user;
  Ptr<SteppingSimulatorImpl> simulator;
  bool started = false;
  bool failed = false;
  bool advancing = false;
  std::vector<fs_flow_completion> completions;

 private:
  void InstallLink(QbbHelper& qbb, uint32_t src, uint32_t dst,
                   const LinkSpec& forward, const LinkSpec& reverse);
  void RegisterPort(uint32_t src, uint32_t dst, Ptr<QbbNetDevice> dev, const LinkSpec& spec);
  void ResolvePgScheduler();
  void ConfigureSwitch(uint32_t id);
  void ConfigureHost(uint32_t id);
  void CalculateRoutes();
  uint16_t PriorityGroup(uint32_t traffic_class) const;
  void TagKvPacket(Ptr<const Packet> packet, Ptr<RdmaQueuePair> qp);
  void OnQpComplete(Ptr<RdmaQueuePair> qp);
  void OnFlowFinished(uint64_t flow_id);
  void SubmitOne(const fs_flow_spec& flow, uint32_t traffic_class);
  std::vector<uint32_t> DataPath(uint32_t src, uint32_t dst, uint16_t pg, uint16_t sport);
  void StartSegment(uint64_t flow_id);
  void OnSegmentFinished(uint64_t flow_id);

  fs_bandwidth_policy policy{FS_BANDWIDTH_PER_FLOW, 0, 1, 1, 0};
  fs_ns3_config settings = kDefaultConfig;
  bool explicit_groups_ = false;
  std::optional<fs_ns3_pg_config> pg_override_;
  PgArbiter::Quanta pg_quanta_{};
  bool pg_dwrr_ = false;
  uint32_t data_header_bytes_ = 0;
  std::map<LinkKey, LinkSpec> pending_directed_links_;
  std::map<LinkKey, Port> ports_;
  std::vector<Ptr<Node>> nodes_;
  std::vector<Ptr<RdmaDriver>> hosts_;
  std::vector<Ipv4Address> addresses_;
  std::vector<std::unordered_map<uint32_t, RouteMetrics>> routes_;
  std::map<LinkKey, SourcePorts> source_ports_;
  std::map<LinkKey, std::deque<uint16_t>> reserved_kv_ports_;
  std::map<LinkKey, uint32_t> neighbor_;  // (node, output interface) -> peer
  std::set<std::vector<uint32_t>> paths_;
  std::unordered_map<uint64_t, RouteRecord> submitted_;
  std::unordered_map<uint64_t, ActiveFlow> active_;
  fs_engine_stats stats_{};
  bool batch_ = false;
};

namespace {

using WideUInt = unsigned __int128;

uint64_t LinkUnits(double value, uint64_t scale, uint64_t max, bool allow_zero) {
  const long double rounded = std::round(static_cast<long double>(value) * scale);
  Require(std::isfinite(value) && value >= 0 && rounded >= (allow_zero ? 0 : 1) &&
              rounded <= static_cast<long double>(max),
          FS_ERR_ARGUMENT, "link rate or latency is out of range");
  return static_cast<uint64_t>(rounded);
}

uint32_t HeadroomBytes(const LinkSpec& tx, const LinkSpec& rx, uint32_t payload_bytes) {
  const uint32_t frame_bytes = payload_bytes + 128;
  const auto flight_bytes = static_cast<WideUInt>(rx.rate_bps) * std::max(tx.delay_ns, rx.delay_ns) /
                            kBitsPerByteTimesGiga;
  // The threshold-crossing packet and one packet already on the wire can
  // arrive while an outgoing data frame and a PAUSE frame serialize.
  const auto pause_wire_bits_at_rx_rate = static_cast<WideUInt>(frame_bytes + 64) * rx.rate_bps;
  const auto pause_bytes = (pause_wire_bits_at_rx_rate + tx.rate_bps - 1) / tx.rate_bps;
  const auto headroom = 3 * flight_bytes + 2 * frame_bytes + pause_bytes;
  return static_cast<uint32_t>(std::min<WideUInt>(UINT32_MAX, headroom));
}

uint32_t EcnThreshold(uint32_t scale, uint64_t rate_bps) {
  const auto scaled = static_cast<WideUInt>(scale) * rate_bps / 100'000'000'000;
  return static_cast<uint32_t>(std::clamp<WideUInt>(scaled, scale / 4, UINT32_MAX / 1000));
}

Ipv4Address GpuAddress(uint32_t id) { return Ipv4Address(0x0b000000u + id); }

}  // namespace

void fs_engine::AddLink(const fs_link_spec& link) {
  Require(link.src < config.device_count && link.dst < config.device_count && link.src != link.dst &&
              std::all_of(link.reserved, link.reserved + 7, [](uint8_t byte) { return byte == 0; }),
          FS_ERR_ARGUMENT, "invalid link endpoints or reserved field");
  LinkSpec spec{LinkUnits(link.bandwidth_gbps, 1'000'000'000, UINT64_MAX, false),
                LinkUnits(link.latency_us, 1'000, kMaxTimeNs, true)};
  const LinkKey forward{link.src, link.dst};
  const LinkKey reverse{link.dst, link.src};
  Require(pending_directed_links_.count(forward) == 0 &&
              (!link.bidirectional || pending_directed_links_.count(reverse) == 0),
          FS_ERR_ARGUMENT, "duplicate directed link");
  pending_directed_links_.emplace(forward, spec);
  if (link.bidirectional) {
    try {
      pending_directed_links_.emplace(reverse, spec);
    } catch (...) {
      pending_directed_links_.erase(forward);
      throw;
    }
  }
}

void fs_engine::RegisterPort(uint32_t src, uint32_t dst, Ptr<QbbNetDevice> dev,
                             const LinkSpec& spec) {
  auto& port = ports_.emplace(LinkKey{src, dst},
                              Port{dev, spec.rate_bps / 8'000'000, spec.delay_ns}).first->second;
  neighbor_[{src, dev->GetIfIndex()}] = dst;
  dev->TraceConnectWithoutContext("PhyTxBegin", MakeBoundCallback(&TxBegin, &port));
  dev->TraceConnectWithoutContext("PhyTxEnd", MakeBoundCallback(&TxEnd, &port));
  if (src >= config.npu_count) {
    auto queue = dev->GetQueue();
    // The switch MMU applies the configured buffer and PFC limits.
    queue->SetAttribute("MaxBytes", DoubleValue(UINT32_MAX));
    queue->ConfigurePgScheduler(pg_dwrr_, pg_quanta_);
    queue->TraceConnectWithoutContext("BeqEnqueue", MakeBoundCallback(&SwitchEnqueue, &port));
    queue->TraceConnectWithoutContext("BeqDequeue", MakeBoundCallback(&SwitchDequeue, &port));
  } else {
    dev->GetRdmaQueue()->ConfigurePgScheduler(pg_dwrr_, pg_quanta_, settings.packet_payload_bytes,
                                              data_header_bytes_);
    dev->TraceConnectWithoutContext("RdmaQpDequeue", MakeCallback(&fs_engine::TagKvPacket, this));
  }
}

void fs_engine::InstallLink(QbbHelper& qbb, uint32_t src, uint32_t dst,
                            const LinkSpec& forward, const LinkSpec& reverse) {
  auto devices = qbb.Install(nodes_[src], nodes_[dst]);
  auto source = DynamicCast<QbbNetDevice>(devices.Get(0));
  auto destination = DynamicCast<QbbNetDevice>(devices.Get(1));
  source->SetDataRate(DataRate(forward.rate_bps));
  destination->SetDataRate(DataRate(reverse.rate_bps));
  auto channel = DynamicCast<QbbChannel>(source->GetChannel());
  channel->SetDirectionalDelays(TimeStep(forward.delay_ns), TimeStep(reverse.delay_ns));

  for (auto [id, dev] : {std::make_pair(src, source), std::make_pair(dst, destination)}) {
    auto ipv4 = nodes_[id]->GetObject<Ipv4>();
    const auto interface = ipv4->AddInterface(dev);
    const auto ip = id < config.npu_count ? addresses_[id] : Ipv4Address(0x0a000000u + (id & 0xffffffu));
    ipv4->AddAddress(interface, Ipv4InterfaceAddress(ip, Ipv4Mask("255.255.255.255")));
    ipv4->SetUp(interface);
  }

  if (pending_directed_links_.count({src, dst})) {
    RegisterPort(src, dst, source, forward);
  }
  if (pending_directed_links_.count({dst, src})) {
    RegisterPort(dst, src, destination, reverse);
  }

  const auto reserve_headroom = [this](uint32_t id, Ptr<QbbNetDevice> dev,
                                       const LinkSpec& tx, const LinkSpec& rx) {
    if (id >= config.npu_count) {
      auto mmu = StaticCast<SwitchNode>(nodes_[id])->m_mmu;
      const uint32_t port = dev->GetIfIndex();
      Require(port < SwitchMmu::pCnt, FS_ERR_ARGUMENT, "switch exceeds the Qbb MMU port limit");
      mmu->ConfigEcn(port, EcnThreshold(400, tx.rate_bps), EcnThreshold(1600, tx.rate_bps), 0.2);
      mmu->ConfigHdrm(port, HeadroomBytes(tx, rx, settings.packet_payload_bytes));
      mmu->pfc_a_shift[port] = 3;
    }
  };
  reserve_headroom(src, source, forward, reverse);
  reserve_headroom(dst, destination, reverse, forward);
}

void fs_engine::ConfigureSwitch(uint32_t id) {
  auto sw = StaticCast<SwitchNode>(nodes_[id]);
  auto mmu = sw->m_mmu;
  const uint32_t size = settings.switch_buffer_mib * kMiB;
  const uint32_t ports = sw->GetNDevices() - 1;
  uint64_t reserved = static_cast<uint64_t>(ports) * mmu->reserve;
  for (uint32_t port = 1; port <= ports; ++port) {
    reserved += mmu->headroom[port];
  }
  Require(reserved < size, FS_ERR_ARGUMENT, "switch buffer is smaller than its reserved headroom");
  mmu->ConfigNPort(ports);
  mmu->ConfigBufferSize(size);
  mmu->node_id = sw->GetId();
}

void fs_engine::ConfigureHost(uint32_t id) {
  auto hw = CreateObject<RdmaHw>();
  hw->SetAttribute("Mtu", UintegerValue(settings.packet_payload_bytes));
  // The pinned receiver resets its ACK milestone on every Rx. An interval of
  // one byte ACKs the last segment even if it is shorter than the MTU.
  hw->SetAttribute("L2AckInterval", UintegerValue(1));
  hw->SetAttribute("L2ChunkSize", UintegerValue(settings.packet_payload_bytes));
  hw->SetAttribute("CcMode", UintegerValue(settings.cc_mode));
  hw->SetAttribute("GPUsPerServer", UintegerValue(1));
  hw->SetAttribute("VarWin", BooleanValue(settings.cc_mode == 3));

  auto driver = CreateObject<RdmaDriver>();
  hosts_[id] = driver;
  driver->SetNode(nodes_[id]);
  driver->SetRdmaHw(hw);
  nodes_[id]->AggregateObject(driver);
  driver->Init();
  driver->TraceConnectWithoutContext("QpComplete", MakeCallback(&fs_engine::OnQpComplete, this));
}

void fs_engine::ResolvePgScheduler() {
  const auto kv = settings.kv_priority_group;
  const bool class_fair = policy.mode == FS_BANDWIDTH_CLASS_FAIR;
  const auto ep = explicit_groups_
                      ? settings.ep_priority_group
                      : (policy.mode == FS_BANDWIDTH_PER_FLOW
                             ? kv
                             : (class_fair && kv == 1u ? 2u : 1u));
  auto pg = pg_override_.value_or(kDefaultPgConfig);
  if (class_fair) {
    if (!pg_override_) pg.pg_scheduler = FS_NS3_PG_SCHED_DWRR;
    Require(pg.pg_scheduler == FS_NS3_PG_SCHED_DWRR, FS_ERR_ARGUMENT,
            "ns-3 class_fair requires DWRR");
    Require(ep != kv || policy.ep_weight == policy.kv_weight, FS_ERR_ARGUMENT,
            "ns-3 class_fair requires distinct EP and KV priority groups for unequal weights");
    pg.pg_weights[ep] = policy.ep_weight;
    pg.pg_weights[kv] = policy.kv_weight;
  }
  if (policy.mode == FS_BANDWIDTH_EP_PRIORITY && pg.pg_scheduler == FS_NS3_PG_SCHED_SP) {
    Require(ep < kv, FS_ERR_ARGUMENT,
            "ns-3 ep_priority with SP requires ep_priority_group < kv_priority_group");
  }
  settings.ep_priority_group = ep;
  pg_dwrr_ = pg.pg_scheduler == FS_NS3_PG_SCHED_DWRR;
  if (!pg_dwrr_) return;

  // Give the smallest weight one wire MTU when possible. Scale the port's
  // quanta together to fit, then round to bytes. Deficits debit exact wire bytes.
  const auto [smallest, largest] = std::minmax_element(pg.pg_weights + 1,
                                                       pg.pg_weights + PgArbiter::kCount);
  const long double max_quantum = std::min<long double>(
      UINT32_MAX, (static_cast<long double>(*largest) / *smallest) *
                      (settings.packet_payload_bytes + data_header_bytes_));
  for (uint32_t i = 1; i < PgArbiter::kCount; ++i) {
    const auto share = static_cast<long double>(pg.pg_weights[i]) / *largest;
    pg_quanta_[i] = static_cast<uint64_t>(std::max(1.0L, std::round(share * max_quantum)));
  }
}

void fs_engine::Start() {
  switch (settings.cc_mode) {
    case 3: IntHeader::mode = IntHeader::NORMAL; break;
    case 7: IntHeader::mode = IntHeader::TS; break;
    default: IntHeader::mode = IntHeader::NONE; break;
  }
  data_header_bytes_ = CustomHeader::GetStaticWholeHeaderSize();
  ResolvePgScheduler();
  failed = true;

  nodes_.reserve(config.device_count);
  hosts_.resize(config.npu_count);
  addresses_.reserve(config.npu_count);
  InternetStackHelper internet;
  internet.SetIpv6StackInstall(false);
  for (uint32_t id = 0; id < config.device_count; ++id) {
    if (id < config.npu_count) {
      nodes_.push_back(CreateObject<Node>());
      addresses_.push_back(GpuAddress(id));
    } else {
      auto sw = CreateObject<SwitchNode>();
      sw->SetAttribute("EcnEnabled", BooleanValue(settings.enable_ecn));
      sw->SetAttribute("CcMode", UintegerValue(settings.cc_mode));
      sw->SetAttribute("AckHighPrio", UintegerValue(1));
      sw->SetEcmpSeed(settings.ecmp_seed + id);
      nodes_.push_back(sw);
    }
    internet.Install(nodes_.back());
  }

  QbbHelper qbb;
  qbb.SetDeviceAttribute("QbbEnabled", BooleanValue(settings.enable_pfc));
  for (const auto& [key, spec] : pending_directed_links_) {
    const auto [src, dst] = key;
    const auto reverse = pending_directed_links_.find({dst, src});
    if (src < dst || reverse == pending_directed_links_.end()) {
      InstallLink(qbb, src, dst, spec,
                  reverse == pending_directed_links_.end() ? spec : reverse->second);
    }
  }
  for (uint32_t id = 0; id < config.device_count; ++id) {
    if (id < config.npu_count) {
      ConfigureHost(id);
    } else {
      ConfigureSwitch(id);
    }
  }

  CalculateRoutes();
  started = true;
  failed = false;
}

void fs_engine::CalculateRoutes() {
  std::vector<std::vector<uint32_t>> predecessors(config.device_count);
  for (const auto& [pair, spec] : pending_directed_links_) {
    predecessors[pair.second].push_back(pair.first);
  }
  routes_.resize(config.npu_count);

  const uint32_t data_wire_bytes = data_header_bytes_ + settings.packet_payload_bytes;
  const uint32_t ack_wire_bytes = PppHeader::GetStaticSize() + kIpv4HeaderBytes +
                                  std::max(26u, qbbHeader::GetBaseSize() + IntHeader::GetStaticSize());
  constexpr uint32_t unreachable = UINT32_MAX;
  for (uint32_t dst = 0; dst < config.npu_count; ++dst) {
    std::vector<uint32_t> distance(config.device_count, unreachable);
    std::vector<RouteMetrics> metrics(config.device_count);
    std::deque<uint32_t> queue{dst};
    distance[dst] = 0;
    while (!queue.empty()) {
      const uint32_t next = queue.front();
      queue.pop_front();
      const uint32_t hops = distance[next] + 1;
      for (uint32_t src : predecessors[next]) {
        if (distance[src] < hops) {
          continue;
        }
        const auto& wire = pending_directed_links_.at({src, next});
        const auto rate = DataRate(wire.rate_bps);
        const RouteMetrics& suffix = metrics[next];
        const RouteMetrics path{
            AddTime(suffix.propagation, wire.delay_ns),
            AddTime(suffix.data_serialization, rate.CalculateBytesTxTime(data_wire_bytes).GetTimeStep()),
            AddTime(suffix.ack_serialization, rate.CalculateBytesTxTime(ack_wire_bytes).GetTimeStep()),
            std::min(suffix.bottleneck_bps, wire.rate_bps)};
        if (distance[src] == unreachable) {
          distance[src] = hops;
          metrics[src] = path;
          if (src >= config.npu_count) {
            queue.push_back(src);
          }
        } else {
          // Use the largest propagation/serialization and smallest bandwidth
          // over the shortest paths for a conservative QP window estimate.
          auto& established = metrics[src];
          established.propagation = std::max(established.propagation, path.propagation);
          established.data_serialization = std::max(established.data_serialization, path.data_serialization);
          established.ack_serialization = std::max(established.ack_serialization, path.ack_serialization);
          established.bottleneck_bps = std::min(established.bottleneck_bps, path.bottleneck_bps);
        }
        const auto port = ports_.at({src, next}).device->GetIfIndex();
        if (src < config.npu_count) {
          hosts_[src]->m_rdma->AddTableEntry(addresses_[dst], port, false);
        } else {
          StaticCast<SwitchNode>(nodes_[src])->AddTableEntry(addresses_[dst], port);
        }
      }
    }
    for (uint32_t src = 0; src < config.npu_count; ++src) {
      if (src != dst && distance[src] != unreachable) {
        routes_[src].emplace(dst, metrics[src]);
      }
    }
  }
}

uint16_t fs_engine::PriorityGroup(uint32_t traffic_class) const {
  if (traffic_class == FS_TRAFFIC_EP) {
    return settings.ep_priority_group;
  }
  if (traffic_class == FS_TRAFFIC_KV) {
    return settings.kv_priority_group;
  }
  if (traffic_class >= 10 && traffic_class <= 17) {
    return std::max(1u, traffic_class - 10);
  }
  Require(traffic_class == FS_TRAFFIC_DEFAULT, FS_ERR_ARGUMENT, "unknown packet traffic class");
  return 3;
}

// Ask the installed RDMA and switch tables for the very same tuple the wire uses.
std::vector<uint32_t> fs_engine::DataPath(uint32_t src, uint32_t dst, uint16_t pg, uint16_t sport) {
  std::vector<uint32_t> nodes{src};
  if (src == dst) return nodes;
  auto probe = CreateObject<RdmaQueuePair>(pg, addresses_[src], addresses_[dst], sport, kDestinationPort);
  probe->SetSrc(src);
  probe->SetDest(dst);
  auto port = hosts_[src]->m_rdma->GetNicIdxOfQp(probe);
  CustomHeader header;
  header.l3Prot = 0x11;
  header.sip = addresses_[src].Get();
  header.dip = addresses_[dst].Get();
  header.udp.sport = sport;
  header.udp.dport = kDestinationPort;
  header.udp.pg = pg;
  for (;;) {
    uint32_t next = neighbor_.at({nodes.back(), port});
    nodes.push_back(next);
    if (next == dst) return nodes;
    port = StaticCast<SwitchNode>(nodes_[next])->LookupDataPort(header);
  }
}

const std::vector<uint32_t>& fs_engine::KvPath(uint32_t src, uint32_t dst, bool reserve) {
  Require(src < config.npu_count && dst < config.npu_count &&
              (src == dst || (routes_[src].count(dst) && routes_[dst].count(src))),
          FS_ERR_ROUTE, "no RDMA path for KV admission");
  auto& ports = source_ports_[{src, dst}];
  const auto sport = ports.Peek();
  const auto& path = *paths_.insert(DataPath(src, dst, settings.kv_priority_group, sport)).first;
  if (reserve && src != dst) {
    reserved_kv_ports_[{src, dst}].push_back(sport);
    ports.used.insert(sport);
    ports.next = (sport - kFirstSourcePort + 1) % kSourcePortCount;
  }
  return path;
}

void fs_engine::Submit(const fs_flow_spec& flow, uint32_t traffic_class) {
  try {
    SubmitOne(flow, traffic_class);
  } catch (...) {
    ++stats_.failed_submits;
    throw;
  }
}

void fs_engine::SubmitOne(const fs_flow_spec& flow, uint32_t traffic_class) {
  const auto [flow_id, src, dst, bytes, tag, reserved] = flow;
  Require(flow_id != 0 && src < config.npu_count && dst < config.npu_count &&
              reserved == 0,
          FS_ERR_ARGUMENT, "invalid flow ID, endpoints, byte count, or reserved field");
  Require(bytes <= kMaxFlowBytes, FS_ERR_OVERFLOW, "flow exceeds the ABI v1 byte limit");
  if (submitted_.count(flow_id)) {
    ++stats_.duplicate_flow_attempts;
    throw BridgeError{FS_ERR_DUPLICATE_FLOW, "flow ID has already been submitted"};
  }
  Require(bytes <= UINT64_MAX - stats_.bytes_submitted, FS_ERR_OVERFLOW, "byte counter overflow");
  const uint16_t pg = PriorityGroup(traffic_class);
  const bool is_kv = traffic_class == FS_TRAFFIC_KV || traffic_class >= 10;

  SourcePorts* source_ports = nullptr;
  uint16_t sport = 0;
  uint64_t rtt = 0;
  uint32_t window = 0;
  if (src != dst) {
    const auto forward = routes_[src].find(dst);
    const auto reverse = routes_[dst].find(src);
    Require(forward != routes_[src].end() && reverse != routes_[dst].end(),
            FS_ERR_ROUTE, "RDMA needs a directed data path and a directed ACK path");
    rtt = AddTime(AddTime(forward->second.propagation, forward->second.data_serialization),
                  AddTime(reverse->second.propagation, reverse->second.ack_serialization));
    const auto bdp = static_cast<WideUInt>(rtt) * forward->second.bottleneck_bps / kBitsPerByteTimesGiga;
    window = static_cast<uint32_t>(std::clamp<WideUInt>(bdp, settings.packet_payload_bytes, UINT32_MAX));
    source_ports = &source_ports_[{src, dst}];
    auto reserved_port = reserved_kv_ports_.find({src, dst});
    if (traffic_class == FS_TRAFFIC_KV && reserved_port != reserved_kv_ports_.end()) {
      sport = reserved_port->second.front();
      reserved_port->second.pop_front();
      if (reserved_port->second.empty()) reserved_kv_ports_.erase(reserved_port);
    } else {
      sport = source_ports->Peek();
      source_ports->used.insert(sport);
      source_ports->next = (sport - kFirstSourcePort + 1) % kSourcePortCount;
    }
  }

  bool touched_native = false;
  try {
    const auto& path = *paths_.insert(DataPath(src, dst, pg, sport)).first;
    submitted_.emplace(flow_id, RouteRecord{&path, Now()});
    auto& info = active_.emplace(flow_id, ActiveFlow{src, dst, is_kv, sport, 0, nullptr, pg}).first->second;
    if (src == dst || !bytes) {
      uint64_t latency = 0;
      for (size_t i = 1; i < path.size(); ++i) {
        latency = AddTime(latency, ports_.at({path[i - 1], path[i]}).delay_ns);
      }
      AddTime(Now(), latency);
      Simulator::Schedule(TimeStep(latency), &fs_engine::OnFlowFinished, this, flow_id);
    } else {
      touched_native = true;
      auto& first = ports_.at({src, path[1]});
      info.first = &first;
      info.interface = first.device->GetIfIndex();
      info.unscheduled = bytes;
      info.rtt = rtt;
      info.window = window;
      if (is_kv) first.kv_submitted += bytes;
      StartSegment(flow_id);
    }
  } catch (...) {
    if (source_ports) {
      source_ports->used.erase(sport);
    }
    active_.erase(flow_id);
    submitted_.erase(flow_id);
    failed = touched_native;
    throw;
  }
  ++stats_.submitted;
  stats_.bytes_submitted += bytes;
}

// Keep 32-bit wire sequence/ACK numbers within one QP. The application sees
// one submission, one route and one completion even for a multi-GiB transfer.
void fs_engine::StartSegment(uint64_t flow_id) {
  auto& f = active_.at(flow_id);
  const auto bytes = std::min<uint64_t>(f.unscheduled, uint64_t{1} << 30);
  f.unscheduled -= bytes;
  auto hw = hosts_[f.src]->m_rdma;
  auto done = MakeBoundCallback(+[](fs_engine* e, uint64_t id) { e->OnSegmentFinished(id); }, this, flow_id);
  hw->AddQueuePair(f.src, f.dst, flow_id, bytes, f.pg, addresses_[f.src], addresses_[f.dst],
                   f.sport, kDestinationPort, f.window, f.rtt, done, MakeNullCallback<void>());
  f.qp = hw->GetQp(addresses_[f.dst].Get(), f.sport, f.pg);
  Require(f.qp != nullptr, FS_ERR_INTERNAL, "RDMA did not register the queue pair");
}

void fs_engine::OnSegmentFinished(uint64_t flow_id) {
  auto& flow = active_.at(flow_id);
  if (flow.unscheduled) {
    // The old sender QP is removed after this callback returns.
    flow.qp = nullptr;
    Simulator::ScheduleNow(&fs_engine::StartSegment, this, flow_id);
  } else {
    OnFlowFinished(flow_id);
  }
}

void fs_engine::TagKvPacket(Ptr<const Packet> packet, Ptr<RdmaQueuePair> qp) {
  if (active_.at(qp->GetTag()).is_kv) {
    packet->AddPacketTag(KvPacketTag());
  }
}

void fs_engine::OnQpComplete(Ptr<RdmaQueuePair> qp) {
  // The pinned Rx QP key uses the data sender's IP and source port.
  hosts_[qp->m_dest]->m_rdma->DeleteRxQp(qp->sip.Get(), qp->m_pg, qp->sport);
}

void fs_engine::OnFlowFinished(uint64_t flow_id) {
  auto flow = active_.find(flow_id);
  Require(flow != active_.end(), FS_ERR_INTERNAL, "unexpected RDMA completion");
  if (flow->second.src != flow->second.dst) {
    source_ports_.at({flow->second.src, flow->second.dst}).used.erase(flow->second.sport);
  }
  active_.erase(flow);
  ++stats_.completed;
  if (batch_) {
    completions.push_back({flow_id, Now()});
    ++stats_.callbacks;
  } else if (callback) {
    ++stats_.callbacks;
    callback(user, flow_id, Now());
  }
}

void fs_engine::Advance(uint64_t target, bool batch, bool stop_at_completion) {
  completions.clear();
  Require(target >= Now(), FS_ERR_ARGUMENT, "time cannot move backwards");
  Require(target <= kMaxTimeNs, FS_ERR_OVERFLOW, "target exceeds the ns-3 nanosecond clock");
  if (batch) {
    completions.reserve(active_.size());
  }
  stats_.last_advance_target_ns = target;
  ++stats_.advances;
  advancing = true;
  batch_ = batch;
  try {
    if (stop_at_completion) {
      simulator->StepUntilCompletionOrNs(target, completions);
    } else {
      simulator->AdvanceToNs(target);
    }
  } catch (...) {
    advancing = false;
    batch_ = false;
    failed = true;
    throw;
  }
  advancing = false;
  batch_ = false;
}

Snapshot fs_engine::Observe(int32_t src, int32_t dst) const {
  Require(src >= 0 && dst >= 0, FS_ERR_ARGUMENT, "invalid link endpoints");
  const auto found = ports_.find({static_cast<uint32_t>(src), static_cast<uint32_t>(dst)});
  Require(found != ports_.end(), FS_ERR_ARGUMENT, "no such directed link");
  const auto& port = found->second;
  Snapshot result;
  auto& link = result.link;
  auto& kv = result.kv;
  link.src = src;
  link.dst = dst;
  link.bandwidth_milli_bytes_per_ns = kv.bandwidth_milli_bytes_per_ns = port.line_rate;
  link.latency_ns = kv.latency_ns = port.delay_ns;
  link.share_milli_bytes_per_ns = port.transmitting ? port.line_rate : 0;
  kv.non_kv_milli_bytes_per_ns = port.transmitting_kv ? 0 : link.share_milli_bytes_per_ns;
  kv.kv_submitted_bytes = port.kv_submitted;

  const auto interface = port.device->GetIfIndex();
  if (static_cast<uint32_t>(src) >= config.npu_count) {
    const auto mmu = StaticCast<SwitchNode>(nodes_[src])->m_mmu;
    for (uint32_t pg = 0; pg < SwitchMmu::qCnt; ++pg) {
      link.in_flight_bytes += mmu->egress_bytes[interface][pg];
    }
    kv.remaining_kv_bytes = port.kv_queued;
    kv.pending_non_kv_bytes = link.in_flight_bytes - port.kv_queued;
  } else {
    for (const auto& [id, flow] : active_) {
      if (flow.src == static_cast<uint32_t>(src) && flow.first && flow.interface == interface) {
        const uint64_t remaining = flow.unscheduled + (flow.qp ? flow.qp->GetBytesLeft() : 0);
        ++link.active_flows;
        link.in_flight_bytes += remaining;
        (flow.is_kv ? kv.remaining_kv_bytes : kv.pending_non_kv_bytes) += remaining;
      }
    }
  }
  return result;
}

fs_engine_stats fs_engine::Stats() const {
  auto result = stats_;
  result.current_time_ns = Now();
  result.outstanding = active_.size();
  return result;
}

void fs_engine::Shutdown() {
  for (const auto& driver : hosts_) {
    if (driver) {
      driver->SetNode(nullptr);
      if (driver->m_rdma) {
        driver->m_rdma->SetNode(nullptr);
      }
    }
  }
  Simulator::Destroy();
  simulator->Dispose();
}

namespace {

fs_engine* live_engine = nullptr;
thread_local char last_error[512] = {};

template <typename Operation>
fs_status Api(Operation operation) noexcept {
  last_error[0] = '\0';
  try {
    operation();
    return FS_OK;
  } catch (const BridgeError& error) {
    std::snprintf(last_error, sizeof(last_error), "%s", error.message);
    return error.status;
  } catch (const std::exception& error) {
    std::snprintf(last_error, sizeof(last_error), "%s", error.what());
    return FS_ERR_INTERNAL;
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error), "unknown bridge error");
    return FS_ERR_INTERNAL;
  }
}

enum class EngineState { Live, Setup, Running };

fs_engine& Engine(fs_engine* engine, EngineState state) {
  Require(engine && engine == live_engine, FS_ERR_STATE, "engine is not alive");
  Require(!engine->advancing, FS_ERR_STATE, "completion callbacks cannot re-enter the engine");
  if (state != EngineState::Live) {
    Require(!engine->failed, FS_ERR_STATE, "engine failed and must be destroyed");
    if (state == EngineState::Setup) {
      Require(!engine->started, FS_ERR_STATE, "engine has already started");
    } else {
      Require(engine->started, FS_ERR_STATE, "engine has not started");
    }
  }
  return *engine;
}

fs_status SubmitBatch(fs_engine* engine, const fs_flow_spec* flows, size_t count,
                      uint32_t traffic_class, size_t* accepted, uint64_t operation = 0) {
  return Api([&] {
    Require(accepted, FS_ERR_ARGUMENT, "accepted count is required");
    *accepted = 0;
    Require(count == 0 || flows, FS_ERR_ARGUMENT, "flow array is required");
    auto& target = Engine(engine, EngineState::Running);
    Require(traffic_class <= FS_TRAFFIC_EP || (traffic_class >= 10 && traffic_class <= 17),
            FS_ERR_ARGUMENT, "unknown packet traffic class");
    Require((traffic_class == FS_TRAFFIC_EP) == (operation != 0),
            FS_ERR_ARGUMENT, "invalid EP operation ID");
    while (*accepted < count) {
      target.Submit(flows[*accepted], traffic_class);
      ++*accepted;
    }
  });
}

template <typename Observation>
fs_status ObserveBatch(fs_engine* engine, const int32_t* pairs, size_t count,
                       Observation* out, Observation Snapshot::* field) {
  return Api([&] {
    auto& target = Engine(engine, EngineState::Running);
    Require(count == 0 || (pairs && out), FS_ERR_ARGUMENT, "observation arrays are required");
    for (size_t i = 0; i < count; ++i) {
      out[i] = target.Observe(pairs[2 * i], pairs[2 * i + 1]).*field;
    }
  });
}

fs_status AdvanceBatch(fs_engine* engine, uint64_t limit_ns, bool stop_at_completion,
                       uint64_t* reached_ns, const fs_flow_completion** completions,
                       size_t* completed, uint64_t* next_event_ns, uint8_t* has_next_event) {
  return Api([&] {
    Require(completions && completed && next_event_ns && has_next_event &&
                (!stop_at_completion || reached_ns),
            FS_ERR_ARGUMENT, "advance batch outputs are required");
    *completions = nullptr;
    *completed = 0;
    *next_event_ns = 0;
    *has_next_event = 0;
    if (reached_ns) {
      *reached_ns = 0;
    }
    auto& target = Engine(engine, EngineState::Running);
    const auto publish_completions = [&] {
      if (reached_ns) {
        *reached_ns = target.Now();
      }
      if (!target.completions.empty()) {
        *completions = target.completions.data();
        *completed = target.completions.size();
      }
    };
    try {
      target.Advance(limit_ns, true, stop_at_completion);
    } catch (...) {
      publish_completions();
      throw;
    }
    publish_completions();
    *has_next_event = target.simulator->PeekNextNs(*next_event_ns);
  });
}

}  // namespace

extern "C" {

uint32_t fs_bridge_abi_version(void) { return FS_BRIDGE_ABI_VERSION; }

const char* fs_bridge_last_error(void) { return last_error; }

fs_status fs_engine_create(const fs_engine_config* config, fs_completion_fn on_complete,
                           void* user, fs_engine** out) {
  return Api([&] {
    Require(out, FS_ERR_ARGUMENT, "engine output is required");
    *out = nullptr;
    Require(!live_engine, FS_ERR_STATE, "only one live ns-3 engine is supported");
    Require(config && config->npu_count > 0 && config->npu_count <= 65536 &&
                config->device_count >= config->npu_count && config->device_count <= INT32_MAX &&
                config->reserved == 0,
            FS_ERR_ARGUMENT, "invalid device counts or reserved field");
    Require(Time::GetResolution() == Time::NS, FS_ERR_STATE, "ns-3 must use nanosecond resolution");
    auto engine = std::make_unique<fs_engine>(*config, on_complete, user);
    engine->simulator = CreateObject<SteppingSimulatorImpl>();
    Simulator::SetImplementation(engine->simulator);
    // Seal ns-3's time resolution before topology creation. The new scheduler is empty.
    Simulator::Run();
    *out = live_engine = engine.release();
  });
}

fs_status fs_engine_add_link(fs_engine* engine, const fs_link_spec* link) {
  return Api([&] {
    Require(link, FS_ERR_ARGUMENT, "link specification is required");
    Engine(engine, EngineState::Setup).AddLink(*link);
  });
}

fs_status fs_engine_set_bandwidth_policy(fs_engine* engine, const fs_bandwidth_policy* policy) {
  return Api([&] {
    auto& target = Engine(engine, EngineState::Setup);
    Require(policy && policy->mode <= FS_BANDWIDTH_EP_PRIORITY && policy->reserved == 0 &&
                std::isfinite(policy->ep_weight) && policy->ep_weight > 0 &&
                std::isfinite(policy->kv_weight) && policy->kv_weight > 0,
            FS_ERR_ARGUMENT, "invalid bandwidth policy");
    Require(policy->kv_queue_delay_ns == 0, FS_ERR_ARGUMENT,
            "kv_queue_delay_ns is flowSim-only because the ns-3 packet backend models queueing delay natively");
    target.SetPolicy(*policy);
  });
}

fs_status fs_ns3_flow_path(fs_engine* engine, uint64_t id, const uint32_t** nodes,
                           size_t* count, uint64_t* start_ns) {
  return Api([&] {
    Require(nodes && count && start_ns, FS_ERR_ARGUMENT, "path outputs are required");
    const auto& route = Engine(engine, EngineState::Running).Record(id);
    *nodes = route.nodes->data();
    *count = route.nodes->size();
    *start_ns = route.start_ns;
  });
}

fs_status fs_ns3_kv_path(fs_engine* engine, uint32_t src, uint32_t dst, uint8_t reserve,
                         const uint32_t** nodes, size_t* count) {
  return Api([&] {
    Require(nodes && count && reserve <= 1, FS_ERR_ARGUMENT, "invalid KV path request");
    const auto& route = Engine(engine, EngineState::Running).KvPath(src, dst, reserve);
    *nodes = route.data();
    *count = route.size();
  });
}

fs_status fs_engine_set_ns3_config(fs_engine* engine, const fs_ns3_config* config) {
  return Api([&] {
    Require(config, FS_ERR_ARGUMENT, "ns-3 configuration is required");
    Engine(engine, EngineState::Setup).Configure(*config);
  });
}

fs_status fs_engine_set_ns3_pg_config(fs_engine* engine, const fs_ns3_pg_config* config) {
  return Api([&] {
    Require(config, FS_ERR_ARGUMENT, "ns-3 PG configuration is required");
    Engine(engine, EngineState::Setup).ConfigurePg(*config);
  });
}

fs_status fs_engine_start(fs_engine* engine) {
  return Api([&] { Engine(engine, EngineState::Setup).Start(); });
}

fs_status fs_engine_now_ns(fs_engine* engine, uint64_t* out) {
  return Api([&] {
    Require(out, FS_ERR_ARGUMENT, "time output is required");
    *out = Engine(engine, EngineState::Live).Now();
  });
}

fs_status fs_engine_next_event_ns(fs_engine* engine, uint64_t* out, uint8_t* has_event) {
  return Api([&] {
    Require(out && has_event, FS_ERR_ARGUMENT, "next event outputs are required");
    *has_event = Engine(engine, EngineState::Running).simulator->PeekNextNs(*out);
  });
}

fs_status fs_engine_advance_to_ns(fs_engine* engine, uint64_t time_ns) {
  return Api([&] { Engine(engine, EngineState::Running).Advance(time_ns, false); });
}

fs_status fs_engine_advance_to_ns_batch(fs_engine* engine, uint64_t time_ns,
                                        const fs_flow_completion** completions, size_t* completed,
                                        uint64_t* next_event_ns, uint8_t* has_next_event) {
  return AdvanceBatch(engine, time_ns, false, nullptr, completions, completed,
                      next_event_ns, has_next_event);
}

fs_status fs_engine_step_until_ns_batch(fs_engine* engine, uint64_t limit_ns, uint64_t* reached_ns,
                                        const fs_flow_completion** completions, size_t* completed,
                                        uint64_t* next_event_ns, uint8_t* has_next_event) {
  return AdvanceBatch(engine, limit_ns, true, reached_ns, completions, completed,
                      next_event_ns, has_next_event);
}

fs_status fs_flow_submit(fs_engine* engine, const fs_flow_spec* flow) {
  return Api([&] {
    Require(flow, FS_ERR_ARGUMENT, "flow specification is required");
    Engine(engine, EngineState::Running).Submit(*flow, FS_TRAFFIC_DEFAULT);
  });
}

fs_status fs_kv_flow_submit(fs_engine* engine, const fs_flow_spec* flow) {
  return Api([&] {
    Require(flow, FS_ERR_ARGUMENT, "flow specification is required");
    Engine(engine, EngineState::Running).Submit(*flow, FS_TRAFFIC_KV);
  });
}

fs_status fs_flow_submit_batch(fs_engine* engine, const fs_flow_spec* flows,
                                size_t count, uint8_t kv, size_t* accepted) {
  return SubmitBatch(engine, flows, count, kv ? FS_TRAFFIC_KV : FS_TRAFFIC_DEFAULT, accepted);
}

fs_status fs_flow_submit_classified_batch(fs_engine* engine, const fs_flow_spec* flows,
                                           size_t count, uint32_t traffic_class,
                                           uint64_t operation, size_t* accepted) {
  return SubmitBatch(engine, flows, count, traffic_class, accepted, operation);
}

fs_status fs_engine_observe_link(fs_engine* engine, int32_t src, int32_t dst,
                                  fs_link_observation* out) {
  return Api([&] {
    Require(out, FS_ERR_ARGUMENT, "observation output is required");
    *out = Engine(engine, EngineState::Running).Observe(src, dst).link;
  });
}

fs_status fs_engine_observe_kv_link(fs_engine* engine, int32_t src, int32_t dst,
                                     fs_kv_link_observation* out) {
  return Api([&] {
    Require(out, FS_ERR_ARGUMENT, "observation output is required");
    *out = Engine(engine, EngineState::Running).Observe(src, dst).kv;
  });
}

fs_status fs_engine_observe_links_batch(fs_engine* engine, const int32_t* pairs,
                                        size_t count, fs_link_observation* out) {
  return ObserveBatch(engine, pairs, count, out, &Snapshot::link);
}

fs_status fs_engine_observe_kv_links_batch(fs_engine* engine, const int32_t* pairs,
                                           size_t count, fs_kv_link_observation* out) {
  return ObserveBatch(engine, pairs, count, out, &Snapshot::kv);
}

fs_status fs_engine_stats_get(fs_engine* engine, fs_engine_stats* out) {
  return Api([&] {
    Require(out, FS_ERR_ARGUMENT, "statistics output is required");
    *out = Engine(engine, EngineState::Live).Stats();
  });
}

fs_status fs_engine_destroy(fs_engine* engine, fs_engine_stats* out) {
  return Api([&] {
    auto& target = Engine(engine, EngineState::Live);
    if (out) {
      *out = target.Stats();
      out->aborted = out->outstanding;
      out->outstanding = 0;
    }
    std::unique_ptr<fs_engine> owned(engine);
    live_engine = nullptr;
    target.Shutdown();
  });
}

}  // extern "C"
