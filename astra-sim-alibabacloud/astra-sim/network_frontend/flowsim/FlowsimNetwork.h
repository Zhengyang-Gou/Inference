/* Copyright (c) 2024, Alibaba Group; Apache-2.0.
 * Derived from liecn/SimAI flowSim; modified for current SimCCL and FIFO matching.
 */
#ifndef SIMAI_FLOWSIM_NETWORK_H
#define SIMAI_FLOWSIM_NETWORK_H
#include "astra-sim/system/AstraNetworkAPI.hh"
#include <string>
class FlowSimNetWork: public AstraSim::AstraNetworkAPI {
 public:
  struct Counters { uint64_t submitted=0,completed=0,send_callbacks=0,receive_callbacks=0,sent_bytes=0,received_bytes=0; };
  explicit FlowSimNetWork(int rank,const std::string& result_dir="");
  BackendType get_backend_type() override { return BackendType::FlowSim; }
  int sim_comm_size(AstraSim::sim_comm,int* size) override;
  int sim_finish() override { return 0; }
  double sim_time_resolution() override { return 1e-9; }
  int sim_init(AstraSim::AstraMemoryAPI*) override { return 0; }
  AstraSim::timespec_t sim_get_time() override;
  void sim_schedule(AstraSim::timespec_t,void(*)(void*),void*) override;
  int sim_send(void*,uint64_t,int,int,int,AstraSim::sim_request*,void(*)(void*),void*) override;
  int sim_recv(void*,uint64_t,int,int,int,AstraSim::sim_request*,void(*)(void*),void*) override;
  static Counters counters();
  static bool idle();
  static void reset();
 private:
  std::string result_dir_;
};
#endif
