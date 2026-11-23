// Adapted from liecn/SimAI flowSim; online API uses nanoseconds and bytes.
#ifndef SIMAI_FLOW_SIM_H
#define SIMAI_FLOW_SIM_H
#include "Topology.h"
class FlowSim {
 public:
  static void Init(std::shared_ptr<EventQueue> queue,std::shared_ptr<Topology> topology);
  static void Run();
  static void RunUntil(uint64_t time_ns);
  static void Schedule(uint64_t delay_ns,Callback callback,CallbackArg arg);
  static double Now();
  static void Send(int src, int dst, uint64_t bytes, int tag, Callback callback, CallbackArg arg,
                   TrafficClass traffic_class = TrafficClass::Default, uint64_t operation_id = 0);
  static void Stop();
  static void Destroy();
  static uint64_t Submitted();
  static uint64_t Completed();
  static uint64_t Bytes();
  static size_t Outstanding();
  static double CapacityExcess();
 private:
  static std::shared_ptr<EventQueue> queue_;
  static std::shared_ptr<Topology> topology_;
  static uint64_t submitted_,completed_,bytes_;
  struct Completion;
  static void on_complete(void* arg);
};
#endif
