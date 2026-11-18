// SimCCL collective planner implementation (stage D).
#include "plan.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "MockNccl.h"
#include "MockNcclChannel.h"
#include "MockNcclGroup.h"
#include "astra-sim/system/Common.hh"

static_assert(sizeof(sc_plan_config) == 48, "sc_plan_config ABI changed");
static_assert(sizeof(sc_flow) == 40, "sc_flow ABI changed");
static_assert(sizeof(sc_edge) == 8, "sc_edge ABI changed");
static_assert(sizeof(sc_plan_result) == 48, "sc_plan_result ABI changed");

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& message) { g_last_error = message; }

sc_status fail(sc_status status, const std::string& message) {
  set_error(message);
  return status;
}

struct PlanFlow {
  int32_t flow_id = 0;
  int32_t src = 0;
  int32_t dst = 0;
  uint64_t bytes = 0;
  int32_t channel_id = 0;
  int32_t chunk_id = 0;
  int32_t chunk_count = 0;
};

} // namespace

struct sc_plan {
  sc_plan_config config{};
  std::unique_ptr<MockNccl::MockNcclGroup> group;
  std::set<std::string> known_info_keys;
};

extern "C" SC_API uint32_t sc_plan_abi_version(void) { return SC_PLAN_ABI_VERSION; }

extern "C" SC_API const char* sc_plan_last_error(void) { return g_last_error.c_str(); }

extern "C" SC_API sc_status sc_plan_create(const sc_plan_config* config, sc_plan** out) {
  set_error("");
  if (config == nullptr || out == nullptr) {
    return fail(SC_ERR_ARGUMENT, "sc_plan_create: config and out are required");
  }
  if (config->ranks == 0 || config->gpus_per_node == 0 || config->nodes == 0) {
    return fail(SC_ERR_ARGUMENT, "sc_plan_create: ranks, gpus_per_node and nodes must be positive");
  }
  if (config->ranks != config->nodes * config->gpus_per_node) {
    return fail(SC_ERR_ARGUMENT,
                "sc_plan_create: ranks must equal nodes * gpus_per_node");
  }
  if (config->tp * config->dp != config->ranks) {
    return fail(SC_ERR_ARGUMENT, "sc_plan_create: tp * dp must equal ranks");
  }
  if (config->group_type > 1) {
    return fail(SC_ERR_UNSUPPORTED, "sc_plan_create: group_type must be 0 (TP) or 1 (DP)");
  }
  if (config->pp != 1 || config->ep < 1 || config->dp_ep < 1) {
    return fail(SC_ERR_UNSUPPORTED,
                "sc_plan_create: only pp=1 and ep/dp_ep >= 1 are supported");
  }
  try {
    auto plan = std::make_unique<sc_plan>();
    plan->config = *config;
    std::vector<int> nvswitch;
    // SimCCL simulates an NVSwitch per node when a node has more than four GPUs.
    if (config->gpus_per_node > 4) {
      for (uint32_t node = 0; node < config->nodes; ++node) {
        nvswitch.push_back(static_cast<int>(config->ranks + node));
      }
    }
    ::GPUType gpu = ::GPUType::H20;
    switch (config->gpu_type) {
      case 1: gpu = ::GPUType::H100; break;
      case 2: gpu = ::GPUType::H800; break;
      case 3: gpu = ::GPUType::A100; break;
      case 4: gpu = ::GPUType::A800; break;
      default: break;
    }
    plan->group = std::make_unique<MockNccl::MockNcclGroup>(
        static_cast<int>(config->ranks), static_cast<int>(config->gpus_per_node),
        static_cast<int>(config->tp), static_cast<int>(config->dp),
        static_cast<int>(config->pp), static_cast<int>(config->ep),
        static_cast<int>(config->dp_ep), nvswitch, gpu);
    for (const auto& entry : plan->group->GroupIndex) {
      const int group_index = entry.second;
      if (plan->group->Allringchannels.find(group_index) ==
          plan->group->Allringchannels.end()) {
        plan->group->genringchannels(entry.first.first, entry.first.second);
      }
    }
    *out = plan.release();
    return SC_OK;
  } catch (const std::exception& error) {
    return fail(SC_ERR_INTERNAL, std::string("sc_plan_create: ") + error.what());
  } catch (...) {
    return fail(SC_ERR_INTERNAL, "sc_plan_create: unknown failure");
  }
}

namespace {

bool same_flow(const PlanFlow& left, const PlanFlow& right) {
  return left.src == right.src && left.dst == right.dst && left.bytes == right.bytes &&
         left.channel_id == right.channel_id && left.chunk_id == right.chunk_id &&
         left.chunk_count == right.chunk_count;
}

} // namespace

extern "C" SC_API sc_status sc_plan_collective(sc_plan* plan, uint32_t op,
                                               uint64_t bytes,
                                               sc_plan_result* out) {
  set_error("");
  if (plan == nullptr || plan->group == nullptr || out == nullptr) {
    return fail(SC_ERR_STATE, "sc_plan_collective: plan is not alive");
  }
  if (bytes == 0) {
    return fail(SC_ERR_ARGUMENT, "sc_plan_collective: bytes must be positive");
  }
  AstraSim::ComType com_type;
  switch (op) {
    case 0: com_type = AstraSim::ComType::All_Reduce; break;
    case 1: com_type = AstraSim::ComType::All_Gather; break;
    case 2: com_type = AstraSim::ComType::Reduce_Scatter; break;
    case 3: com_type = AstraSim::ComType::All_to_All; break;
    default:
      return fail(SC_ERR_UNSUPPORTED,
                  "sc_plan_collective: op must be 0 AllReduce, 1 AllGather, "
                  "2 ReduceScatter or 3 AllToAll");
  }
  const auto group_type = plan->config.group_type == 0 ? MockNccl::GroupType::TP
                                                       : MockNccl::GroupType::DP;
  try {
    std::map<int32_t, PlanFlow> union_flows;
    std::map<int32_t, std::vector<int32_t>> parents;
    for (uint32_t rank = 0; rank < plan->config.ranks; ++rank) {
      auto raw = plan->group->getFlowModels(group_type, static_cast<int>(rank), com_type,
                                           bytes, 0, MockNccl::State::Forward_Pass);
      if (!raw) {
        continue;
      }
      auto models = std::static_pointer_cast<MockNccl::FlowModels>(raw);
      for (const auto& entry : *models) {
        const auto& flow = entry.second;
        PlanFlow converted{flow.flow_id, flow.src, flow.dest, flow.flow_size,
                           flow.channel_id, flow.chunk_id, flow.chunk_count};
        auto found = union_flows.find(converted.flow_id);
        if (found == union_flows.end()) {
          union_flows.emplace(converted.flow_id, converted);
        } else if (!same_flow(found->second, converted)) {
          return fail(SC_ERR_INTERNAL,
                      "sc_plan_collective: rank models disagree about flow " +
                          std::to_string(converted.flow_id));
        }
        auto& edges = parents[converted.flow_id];
        for (int parent : flow.parent_flow_id) {
          if (parent != converted.flow_id) edges.push_back(parent);
        }
      }
    }
    if (union_flows.empty()) {
      return fail(SC_ERR_EMPTY,
                  "sc_plan_collective: SimCCL produced no flows for this op/size");
    }
    // Algorithm of the most recently generated model.
    int32_t algorithm = -1;
    int32_t protocol = -1;
    for (const auto& info : plan->group->nccl_infos) {
      if (plan->known_info_keys.count(info.first) == 0) {
        algorithm = info.second->algorithm;
        protocol = info.second->protocol;
      }
    }
    for (const auto& info : plan->group->nccl_infos) {
      plan->known_info_keys.insert(info.first);
    }

    const size_t flow_count = union_flows.size();
    std::vector<PlanFlow> flows;
    flows.reserve(flow_count);
    for (const auto& entry : union_flows) flows.push_back(entry.second);
    std::sort(flows.begin(), flows.end(),
              [](const PlanFlow& left, const PlanFlow& right) {
                return left.flow_id < right.flow_id;
              });

    std::set<int32_t> known;
    for (const auto& flow : flows) known.insert(flow.flow_id);
    std::vector<sc_edge> edges;
    for (const auto& flow : flows) {
      auto found = parents.find(flow.flow_id);
      if (found == parents.end()) continue;
      for (int32_t parent : found->second) {
        if (known.count(parent) == 0) {
          return fail(SC_ERR_INTERNAL,
                      "sc_plan_collective: dependency on unknown flow " +
                          std::to_string(parent));
        }
        edges.push_back(sc_edge{parent, flow.flow_id});
      }
    }

    out->flows = static_cast<sc_flow*>(std::calloc(flow_count, sizeof(sc_flow)));
    out->edges = edges.empty() ? nullptr : static_cast<sc_edge*>(std::calloc(edges.size(), sizeof(sc_edge)));
    if (out->flows == nullptr || (!edges.empty() && out->edges == nullptr)) {
      std::free(out->flows);
      std::free(out->edges);
      out->flows = nullptr;
      out->edges = nullptr;
      return fail(SC_ERR_INTERNAL, "sc_plan_collective: allocation failed");
    }
    for (size_t index = 0; index < flow_count; ++index) {
      const auto& source = flows[index];
      out->flows[index] = sc_flow{source.flow_id, source.src, source.dst, source.bytes,
                                  source.channel_id, source.chunk_id, source.chunk_count};
    }
    for (size_t index = 0; index < edges.size(); ++index) out->edges[index] = edges[index];
    out->flow_count = static_cast<uint32_t>(flow_count);
    out->edge_count = static_cast<uint32_t>(edges.size());
    out->algorithm = algorithm;
    out->protocol = protocol;
    out->group_type = static_cast<int32_t>(plan->config.group_type);
    out->reserved = 0;
    return SC_OK;
  } catch (const std::exception& error) {
    return fail(SC_ERR_INTERNAL, std::string("sc_plan_collective: ") + error.what());
  } catch (...) {
    return fail(SC_ERR_INTERNAL, "sc_plan_collective: unknown failure");
  }
}

extern "C" SC_API void sc_plan_result_free(sc_plan_result* result) {
  if (result == nullptr) return;
  std::free(result->flows);
  std::free(result->edges);
  result->flows = nullptr;
  result->edges = nullptr;
  result->flow_count = 0;
  result->edge_count = 0;
}

extern "C" SC_API sc_status sc_plan_destroy(sc_plan* plan) {
  set_error("");
  if (plan == nullptr) {
    return fail(SC_ERR_ARGUMENT, "sc_plan_destroy: plan is null");
  }
  delete plan;
  return SC_OK;
}
