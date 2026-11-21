#include "TopologyBuilder.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <regex>
#include <set>
#include <cmath>
namespace {
double quantity(const std::string& value,bool bandwidth) {
  std::smatch match; static const std::regex expression(R"(^([0-9]+(?:\.[0-9]+)?)([A-Za-z]+)$)");
  if(!std::regex_match(value,match,expression)) throw std::invalid_argument("Invalid topology quantity: "+value);
  const double number=std::stod(match[1]); const std::string unit=match[2]; double factor=0;
  if(bandwidth) { if(unit=="Gbps") factor=1.0/8; else if(unit=="Mbps") factor=1e-3/8; else if(unit=="Kbps") factor=1e-6/8; else if(unit=="Tbps") factor=1e3/8; else if(unit=="bps") factor=1e-9/8; }
  else { if(unit=="ns") factor=1; else if(unit=="us") factor=1e3; else if(unit=="ms") factor=1e6; else if(unit=="s") factor=1e9; }
  if(!factor || !std::isfinite(number*factor)) throw std::invalid_argument("Unsupported topology unit: "+value);
  return number*factor;
}
}
FlowSimTopologyDescription load_flowsim_topology(const std::string& path) {
  std::ifstream file(path); if(!file) throw std::runtime_error("Cannot open topology: "+path);
  FlowSimTopologyDescription d; std::string line;
  auto next_line=[&]() { while(std::getline(file,line)) { auto mark=line.find('#'); if(mark!=std::string::npos) line.resize(mark); if(line.find_first_not_of(" \t\r")!=std::string::npos) return true; } return false; };
  if(!next_line()) throw std::invalid_argument("Empty topology");
  std::istringstream header(line); std::string extra;
  if(!(header>>d.nodes>>d.gpus_per_server>>d.nvswitches>>d.switches>>d.links_count>>d.gpu_type) || (header>>extra) || d.nodes<=0 || d.gpus_per_server<=0 || d.nvswitches<0 || d.switches<0 || d.gpus()<=0 || d.links_count<0) throw std::invalid_argument("Invalid topology header");
  const int count=d.nvswitches+d.switches;
  if(count) {
    if(!next_line()) throw std::invalid_argument("Missing switch list"); std::istringstream ids(line); int id; std::set<int> seen;
    while(ids>>id) { if(id<d.gpus() || id>=d.nodes || !seen.insert(id).second) throw std::invalid_argument("Invalid switch ID"); d.switch_ids.push_back(id); }
    if(static_cast<int>(d.switch_ids.size())!=count) throw std::invalid_argument("Switch count mismatch");
    for(int i=0;i<d.nvswitches;++i) if(d.switch_ids[i]!=d.gpus()+i) throw std::invalid_argument("NVSwitch IDs must immediately follow GPU IDs");
  }
  d.topology=std::make_shared<Topology>(d.nodes,d.gpus()); int parsed=0;
  while(next_line()) {
    int src,dst; std::string bandwidth,latency; double error;
    std::istringstream link(line);
    if(!(link>>src>>dst>>bandwidth>>latency>>error) || (link>>extra) || !std::isfinite(error) || error!=0) throw std::invalid_argument("Invalid link or unsupported nonzero packet error rate");
    d.topology->connect(src,dst,quantity(bandwidth,true),quantity(latency,false)); ++parsed;
  }
  if(parsed!=d.links_count) throw std::invalid_argument("Link count mismatch");
  return d;
}
