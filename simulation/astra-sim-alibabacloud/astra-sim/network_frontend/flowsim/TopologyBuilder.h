// Modified flowSim topology loader: standard SimAI topology format, strict units.
#ifndef SIMAI_FLOWSIM_TOPOLOGY_BUILDER_H
#define SIMAI_FLOWSIM_TOPOLOGY_BUILDER_H
#include "Topology.h"
#include <string>
struct FlowSimTopologyDescription {
  int nodes=0,gpus_per_server=0,nvswitches=0,switches=0,links_count=0;
  std::string gpu_type;
  std::vector<int> switch_ids;
  std::shared_ptr<Topology> topology;
  int gpus() const { return nodes-nvswitches-switches; }
};
FlowSimTopologyDescription load_flowsim_topology(const std::string& file);
#endif
