/* Copyright (c) 2024, Alibaba Group; Apache-2.0.
 * Modified flowSim entry point for official SimAI a57d765 and runtime flow injection.
 */
#include "FlowSim.h"
#include "FlowsimNetwork.h"
#include "TopologyBuilder.h"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/system/AstraParamParse.hh"
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <algorithm>
struct TraceFlow { std::string id,traffic; uint64_t at,bytes,done=0; int src,dst; bool completed=false; };
static std::ofstream flow_output;
static uint64_t injected_started=0,injected_completed=0;
static void injection_done(void* arg) { auto* f=static_cast<TraceFlow*>(arg); f->completed=true; f->done=FlowSim::Now(); ++injected_completed; flow_output<<f->id<<','<<f->traffic<<','<<f->src<<','<<f->dst<<','<<f->bytes<<','<<f->at<<','<<f->done<<','<<f->done-f->at<<'\n'; }
static void injection_start(void* arg) { auto* f=static_cast<TraceFlow*>(arg); ++injected_started; FlowSim::Send(f->src,f->dst,f->bytes,0,injection_done,f); }
static uint64_t integer(const std::string& s) { if(s.empty() || !std::all_of(s.begin(),s.end(),[](unsigned char c){return c>='0'&&c<='9';})) throw std::invalid_argument("Expected non-negative integer: "+s); size_t pos=0; auto n=std::stoull(s,&pos); if(pos!=s.size()) throw std::invalid_argument("Invalid integer"); return n; }
static std::vector<TraceFlow> read_flows(const std::string& path,int nodes) {
  std::ifstream file(path); if(!file) throw std::runtime_error("Cannot open flow trace: "+path);
  std::vector<TraceFlow> flows; std::string line;
  if(!std::getline(file,line) || line!="id,start_ns,src,dst,bytes,class") throw std::invalid_argument("Flow CSV header must be id,start_ns,src,dst,bytes,class");
  std::set<std::string> ids;
  while(std::getline(file,line)) { if(line.empty()) continue; std::vector<std::string> fields; std::istringstream row(line); std::string field; while(std::getline(row,field,',')) fields.push_back(field);
    if(fields.size()!=6 || fields[0].empty() || fields[5].empty() || !ids.insert(fields[0]).second) throw std::invalid_argument("Invalid or duplicate flow trace row");
    const auto src=integer(fields[2]),dst=integer(fields[3]); if(src>=static_cast<uint64_t>(nodes)||dst>=static_cast<uint64_t>(nodes)) throw std::invalid_argument("Flow endpoint outside topology");
    flows.push_back({fields[0],fields[5],integer(fields[1]),integer(fields[4]),0,static_cast<int>(src),static_cast<int>(dst),false});
  }
  return flows;
}
static GPUType gpu_type(const std::string& name) { if(name=="A100") return GPUType::A100; if(name=="A800")return GPUType::A800; if(name=="H100")return GPUType::H100; if(name=="H800")return GPUType::H800; if(name=="H20")return GPUType::H20; throw std::invalid_argument("Unsupported GPU type: "+name); }
int main(int argc,char** argv) {
  const auto wall_start=std::chrono::steady_clock::now();
  try {
    std::string topo,workload,trace,output;
    for(int i=1;i<argc;++i) { const std::string arg=argv[i]; if(arg=="-h"||arg=="--help") { std::cout<<"SimAI_flowsim -n TOPOLOGY -o OUTPUT [-w SIMAI_WORKLOAD] [--flows FLOW_CSV]\nTimes: ns; sizes: bytes; links: decimal SI rates. At least one workload is required.\n"; return 0; }
      if((arg=="-n"||arg=="-w"||arg=="-o"||arg=="--flows")&&i+1<argc) { auto value=std::string(argv[++i]); if(arg=="-n")topo=value; else if(arg=="-w")workload=value; else if(arg=="-o")output=value; else trace=value; }
      else throw std::invalid_argument("Unknown or incomplete option: "+arg);
    }
    if(topo.empty()||output.empty()||(workload.empty()&&trace.empty())) throw std::invalid_argument("Require -n, -o and either -w or --flows");
    if(!workload.empty() && !std::filesystem::is_regular_file(workload)) throw std::invalid_argument("Workload file does not exist");
    std::filesystem::create_directories(output);
    auto description=load_flowsim_topology(topo);
    auto queue=std::make_shared<EventQueue>(); FlowSim::Init(queue,description.topology); FlowSimNetWork::reset();
    auto flows=trace.empty()?std::vector<TraceFlow>{}:read_flows(trace,description.nodes);
    flow_output.open(output+"/injected_flows.csv"); flow_output<<"id,class,src,dst,bytes,start_ns,finish_ns,fct_ns\n";
    std::ofstream(output+"/collective_flows.csv")<<"src,dst,tag,bytes,start_ns,finish_ns,algorithm,protocol\n";
    for(auto& flow:flows) FlowSim::Schedule(flow.at,injection_start,&flow);
    if(!workload.empty()) {
      // Reject inconsistent communicator sizes before upstream group construction.
      std::ifstream input(workload); std::string line,key; std::getline(input,line); std::istringstream header(line);
      int tp=0,ep=0,pp=0,world=0;
      while(header>>key) {
        if(key=="model_parallel_NPU_group:") header>>tp;
        else if(key=="ep:") header>>ep;
        else if(key=="pp:") header>>pp;
        else if(key=="all_gpus:") header>>world;
      }
      if(tp<=0 || ep<=0 || pp!=1 || world!=description.gpus() || world%tp || (world/tp)%ep || world%description.gpus_per_server)
        throw std::invalid_argument("flowSim workload requires consistent TP/EP/world sizes, complete GPU servers and PP=1");
    }
    std::vector<std::unique_ptr<FlowSimNetWork>> networks;
    if(!workload.empty()) {
      auto* param=UserParam::getInstance(); param->mode=ModeType::MOCKNCCL; param->gpus={description.gpus()}; param->workload=workload; param->res="flowsim"; param->res_folder=output;
      param->net_work_param={}; param->net_work_param.node_num=description.nodes; param->net_work_param.gpus_per_server=description.gpus_per_server; param->net_work_param.nvswitch_num=description.nvswitches; param->net_work_param.switch_num=description.switches; param->net_work_param.link_num=description.links_count; param->net_work_param.gpu_type=gpu_type(description.gpu_type); param->net_work_param.nics_per_server=description.gpus_per_server;
      std::vector<int> nv(description.switch_ids.begin(),description.switch_ids.begin()+description.nvswitches); param->net_work_param.NVswitchs=nv;
      const int ranks=description.gpus()+description.nvswitches;
      std::vector<AstraSim::Sys*> systems;
      for(int rank=0;rank<ranks;++rank) {
        networks.emplace_back(std::make_unique<FlowSimNetWork>(rank,output));
        auto* system=new AstraSim::Sys(networks.back().get(),nullptr,rank,0,1,{ranks},{1},"",workload,1,1,1,1,0,output+"/","flowsim",true,false,param->net_work_param.gpu_type,{description.gpus()},nv,description.gpus_per_server);
        system->nvswitch_id=rank<description.gpus()&&!nv.empty()?nv.at(std::min(static_cast<size_t>(rank/description.gpus_per_server),nv.size()-1)):-1;
        system->num_gpus=description.gpus(); systems.push_back(system);
      }
      for(auto* system:systems) system->workload->fire();
    }
    FlowSim::Run(); flow_output.close();
    bool workloads_finished=true;
    if(!workload.empty()) for(int i=0;i<description.gpus();++i) if(AstraSim::Sys::all_generators.at(i)!=nullptr) workloads_finished=false;
    const auto counts=FlowSimNetWork::counters(); const bool complete=FlowSim::Submitted()==FlowSim::Completed() && !FlowSim::Outstanding() && FlowSimNetWork::idle() && injected_started==flows.size() && injected_completed==flows.size() && workloads_finished;
    std::ofstream summary(output+"/backend_summary.json");
    summary<<std::setprecision(17)<<"{\n  \"backend\":\"flowsim\",\n  \"complete\":"<<(complete?"true":"false")<<",\n  \"simulation_time_ns\":"<<FlowSim::Now()<<",\n  \"wall_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-wall_start).count()<<",\n  \"submitted_flows\":"<<FlowSim::Submitted()<<",\n  \"completed_flows\":"<<FlowSim::Completed()<<",\n  \"payload_bytes\":"<<FlowSim::Bytes()<<",\n  \"injected_expected\":"<<flows.size()<<",\n  \"injected_started\":"<<injected_started<<",\n  \"injected_completed\":"<<injected_completed<<",\n  \"collective_submitted\":"<<counts.submitted<<",\n  \"collective_completed\":"<<counts.completed<<",\n  \"send_callbacks\":"<<counts.send_callbacks<<",\n  \"receive_callbacks\":"<<counts.receive_callbacks<<",\n  \"sent_bytes\":"<<counts.sent_bytes<<",\n  \"received_bytes\":"<<counts.received_bytes<<",\n  \"max_link_capacity_excess_bytes_per_ns\":"<<FlowSim::CapacityExcess()<<"\n}\n";
    std::cout<<"flowSim submitted="<<FlowSim::Submitted()<<" completed="<<FlowSim::Completed()<<" simulation_time_ns="<<FlowSim::Now()<<" complete="<<complete<<'\n';
    if(!complete) throw std::runtime_error("Incomplete workload, unmatched messages or missing callbacks");
    FlowSim::Destroy(); return 0;
  } catch(const std::exception& e) { std::cerr<<"flowSim error: "<<e.what()<<'\n'; return 2; }
}
