/* Copyright (c) 2024, Alibaba Group; Apache-2.0.
 * Modified: per-transfer ownership, 64-bit matching, generic callbacks, strict drain.
 */
#include "FlowsimNetwork.h"
#include "FlowSim.h"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/system/SendPacketEventHandlerData.hh"
#include "astra-sim/system/RecvPacketEventHadndlerData.hh"
#include <deque>
#include <fstream>
#include <memory>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
namespace {
using Key=std::tuple<int,int,int>;
struct Message { uint64_t bytes; AstraSim::ncclFlowTag metadata; };
struct Receive { uint64_t remaining; void(*callback)(void*); void* arg; bool astra; };
struct Transfer { int src,dst,tag; uint64_t bytes,start; AstraSim::ncclFlowTag metadata; void(*callback)(void*); void* arg; bool astra; std::string output; };
struct CallbackData { void(*callback)(void*); void* arg; bool send; };
std::map<Key,std::deque<Message>> pending_messages;
std::map<Key,std::deque<Receive>> receives;
FlowSimNetWork::Counters stats;
void invoke(void* arg) { std::unique_ptr<CallbackData> data(static_cast<CallbackData*>(arg)); if(data->send) ++stats.send_callbacks; else ++stats.receive_callbacks; data->callback(data->arg); }
void notify(void(*callback)(void*),void* arg,bool send) { if(callback) FlowSim::Schedule(0,invoke,new CallbackData{callback,arg,send}); }
void deliver(const Key& key) {
  auto msg_it=pending_messages.find(key); auto recv_it=receives.find(key);
  if(msg_it==pending_messages.end() || recv_it==receives.end()) return;
  auto& queue=msg_it->second; auto& waiting=recv_it->second;
  while(!queue.empty() && !waiting.empty()) {
    auto& message=queue.front(); auto& receive=waiting.front(); auto metadata=message.metadata;
    const auto take=std::min(message.bytes,receive.remaining); message.bytes-=take; receive.remaining-=take; stats.received_bytes+=take;
    if(message.bytes==0) queue.pop_front();
    if(receive.remaining==0) {
      const auto completed=receive; waiting.pop_front();
      if(completed.astra) static_cast<AstraSim::RecvPacketEventHadndlerData*>(completed.arg)->flowTag=metadata;
      notify(completed.callback,completed.arg,false);
    }
  }
  if(queue.empty()) pending_messages.erase(msg_it);
  if(waiting.empty()) receives.erase(recv_it);
}
void completed(void* arg) {
  std::unique_ptr<Transfer> transfer(static_cast<Transfer*>(arg)); ++stats.completed; stats.sent_bytes+=transfer->bytes;
  if(!transfer->output.empty()) { std::ofstream out(transfer->output+"/collective_flows.csv",std::ios::app); out<<transfer->src<<','<<transfer->dst<<','<<transfer->tag<<','<<transfer->bytes<<','<<transfer->start<<','<<static_cast<uint64_t>(FlowSim::Now())<<','<<transfer->metadata.algorithm<<','<<transfer->metadata.protocol<<'\n'; }
  if(transfer->astra) static_cast<AstraSim::SendPacketEventHandlerData*>(transfer->arg)->flowTag=transfer->metadata;
  notify(transfer->callback,transfer->arg,true);
  const Key key{transfer->src,transfer->dst,transfer->tag}; pending_messages[key].push_back({transfer->bytes,transfer->metadata}); deliver(key);
}
void start(void* arg) { std::unique_ptr<Transfer> transfer(static_cast<Transfer*>(arg)); FlowSim::Send(transfer->src,transfer->dst,transfer->bytes,transfer->tag,completed,transfer.get()); transfer.release(); }
uint64_t ns(AstraSim::timespec_t time) {
  double factor=1; switch(time.time_res) { case AstraSim::SE:factor=1e9;break; case AstraSim::MS:factor=1e6;break; case AstraSim::US:factor=1e3;break; case AstraSim::NS:break; case AstraSim::FS:factor=1e-6;break; }
  if(!std::isfinite(time.time_val) || time.time_val<0 || time.time_val*factor>static_cast<double>(UINT64_MAX)) throw std::invalid_argument("Invalid flowSim delay");
  return static_cast<uint64_t>(std::ceil(time.time_val*factor));
}
}
FlowSimNetWork::FlowSimNetWork(int rank,const std::string& dir):AstraNetworkAPI(rank),result_dir_(dir) {}
int FlowSimNetWork::sim_comm_size(AstraSim::sim_comm,int* size) { if(size) *size=static_cast<int>(AstraSim::Sys::all_generators.size()); return 0; }
AstraSim::timespec_t FlowSimNetWork::sim_get_time() { return {AstraSim::NS,FlowSim::Now()}; }
void FlowSimNetWork::sim_schedule(AstraSim::timespec_t delay,void(*callback)(void*),void* arg) { FlowSim::Schedule(ns(delay),callback,arg); }
int FlowSimNetWork::sim_send(void*,uint64_t count,int,int dst,int tag,AstraSim::sim_request* request,void(*callback)(void*),void* arg) {
  if(!callback) throw std::invalid_argument("Missing flowSim sender callback");
  const bool astra=callback==&AstraSim::Sys::handleEvent;
  AstraSim::ncclFlowTag metadata; if(request) metadata=request->flowTag;
  if(astra) tag=metadata.tag_id;
  uint64_t delay=0; if(const char* value=std::getenv("AS_SEND_LAT")) { const double us=std::stod(value); if(!std::isfinite(us)||us<0 || us>1e12) throw std::invalid_argument("Invalid AS_SEND_LAT"); delay=static_cast<uint64_t>(std::ceil(us*1000)); }
  // Validate endpoints/routes before allocating transfer state.
  auto transfer=std::make_unique<Transfer>(Transfer{rank,dst,tag,count,static_cast<uint64_t>(FlowSim::Now()),metadata,callback,arg,astra,result_dir_});
  FlowSim::Schedule(delay,start,transfer.get()); transfer.release(); ++stats.submitted; return 0;
}
int FlowSimNetWork::sim_recv(void*,uint64_t count,int,int src,int tag,AstraSim::sim_request*,void(*callback)(void*),void* arg) {
  if(!callback) throw std::invalid_argument("Missing flowSim receiver callback");
  const bool astra=callback==&AstraSim::Sys::handleEvent;
  if(astra) tag=static_cast<AstraSim::RecvPacketEventHadndlerData*>(arg)->flowTag.tag_id;
  const Key key{src,rank,tag};
  // NcclFlowModel posts the same source/tag receive while preparing several
  // peer sends in AllToAll. Preserve its single-receive contract, while generic
  // AstraNetworkAPI users retain FIFO matching for repeated tags.
  if(astra) {
    auto found=receives.find(key);
    if(found!=receives.end()) for(const auto& pending:found->second) {
      if(pending.astra && pending.remaining==count && static_cast<AstraSim::RecvPacketEventHadndlerData*>(pending.arg)->owner==static_cast<AstraSim::RecvPacketEventHadndlerData*>(arg)->owner) {
        delete static_cast<AstraSim::RecvPacketEventHadndlerData*>(arg); return 0;
      }
    }
  }
  receives[key].push_back({count,callback,arg,astra}); deliver(key); return 0;
}
FlowSimNetWork::Counters FlowSimNetWork::counters() { return stats; }
bool FlowSimNetWork::idle() { return stats.submitted==stats.completed && pending_messages.empty() && receives.empty(); }
void FlowSimNetWork::reset() { if(!idle()) throw std::logic_error("Undrained flowSim API state"); stats={}; }
