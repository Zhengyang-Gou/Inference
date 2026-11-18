#include "FlowSim.h"
#include "FlowsimNetwork.h"
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
static void check(bool x,const char* text) { if(!x) throw std::runtime_error(text); }
struct Context { int sent=0,received=0; std::vector<uint64_t> sent_at,received_at; FlowSimNetWork* source=nullptr; FlowSimNetWork* dest=nullptr; bool spawn=false; };
static void received(void* arg) { auto* c=static_cast<Context*>(arg); ++c->received; c->received_at.push_back(FlowSim::Now()); }
static void sent(void* arg) { auto* c=static_cast<Context*>(arg); ++c->sent; c->sent_at.push_back(FlowSim::Now()); if(c->spawn && c->sent==1) { c->dest->sim_recv(nullptr,1000,0,0,7,nullptr,received,c); c->source->sim_send(nullptr,1000,0,1,7,nullptr,sent,c); } }
static void engine_done(void* arg) { auto* c=static_cast<Context*>(arg); ++c->sent; c->sent_at.push_back(FlowSim::Now()); }
int main(int argc,char** argv) {
 try {
  check(argc==2,"Require case name"); const std::string name=argv[1];
  auto queue=std::make_shared<EventQueue>(); auto topology=std::make_shared<Topology>(3,2);
  topology->connect(0,2,1,0);topology->connect(1,2,1,0);FlowSim::Init(queue,topology); FlowSimNetWork::reset();
  FlowSimNetWork source(0),dest(1); Context c;c.source=&source;c.dest=&dest;
  if(name=="receive-first-fifo") {
   for(int i=0;i<2;++i) dest.sim_recv(nullptr,1000,0,0,7,nullptr,received,&c);
   for(int i=0;i<2;++i) source.sim_send(nullptr,1000,0,1,7,nullptr,sent,&c);
   FlowSim::Run();check(c.sent==2&&c.received==2,"duplicate-key callback loss");check(c.sent_at==std::vector<uint64_t>{2000,2000},"FIFO flow completion");check(FlowSimNetWork::idle(),"unmatched FIFO messages");
  } else if(name=="late-receive") {
   source.sim_send(nullptr,1000,0,1,7,nullptr,sent,&c);FlowSim::Run();check(c.sent==1&&c.received==0&&!FlowSimNetWork::idle(),"unexpected late-receive state");
   dest.sim_recv(nullptr,1000,0,0,7,nullptr,received,&c);FlowSim::Run();check(c.received==1&&c.received_at[0]==1000&&FlowSimNetWork::idle(),"late receive callback");
  } else if(name=="partial-match") {
   dest.sim_recv(nullptr,2000,0,0,7,nullptr,received,&c);for(int i=0;i<2;++i)source.sim_send(nullptr,1000,0,1,7,nullptr,sent,&c);
   FlowSim::Run();check(c.sent==2&&c.received==1&&FlowSimNetWork::idle(),"partial receive matching");check(FlowSimNetWork::counters().received_bytes==2000,"byte accounting");
  } else if(name=="64bit-api") {
   dest.sim_recv(nullptr,5000000000ULL,0,0,7,nullptr,received,&c);source.sim_send(nullptr,5000000000ULL,0,1,7,nullptr,sent,&c);FlowSim::Run();
   check(c.sent==1&&c.received==1&&FlowSimNetWork::idle(),"64-bit callbacks");check(FlowSim::Now()==5000000000ULL&&FlowSimNetWork::counters().received_bytes==5000000000ULL,"64-bit payload truncated");
  } else if(name=="unmatched-receive") {
   dest.sim_recv(nullptr,1000,0,0,7,nullptr,received,&c);FlowSim::Run();check(!FlowSimNetWork::idle()&&c.received==0,"unmatched receive hidden");
  } else if(name=="online-run-until") {
   FlowSim::Send(0,1,1000,0,engine_done,&c);FlowSim::RunUntil(500);check(c.sent==0&&FlowSim::Now()==500,"online advance");
   FlowSim::Send(0,1,1000,0,engine_done,&c);FlowSim::RunUntil(1499);check(c.sent==0,"premature completion");FlowSim::Run();check(c.sent_at==std::vector<uint64_t>{1500,2000},"online injection progress");
  } else if(name=="callback-reentrancy") {
   c.spawn=true;dest.sim_recv(nullptr,1000,0,0,7,nullptr,received,&c);source.sim_send(nullptr,1000,0,1,7,nullptr,sent,&c);FlowSim::Run();
   check(c.sent==2&&c.received==2&&FlowSimNetWork::idle(),"reentrant callbacks");check(c.sent_at==std::vector<uint64_t>{1000,2000},"reentrant flow timing");
  } else if(name=="event-cancel") {
   auto old=queue->schedule_event(10,engine_done,&c);queue->cancel_event(old);queue->schedule_event(20,engine_done,&c);queue->proceed();queue->cancel_event(old);
   check(c.sent==1&&c.sent_at[0]==20&&queue->finished(),"cancelled event executed");bool rejected=false;try{queue->schedule_event(19,engine_done,&c);}catch(const std::invalid_argument&){rejected=true;}check(rejected,"past event accepted");
  } else if(name=="zero-api") {
   dest.sim_recv(nullptr,0,0,0,7,nullptr,received,&c);source.sim_send(nullptr,0,0,1,7,nullptr,sent,&c);FlowSim::Run();check(c.sent==1&&c.received==1&&FlowSimNetWork::idle(),"zero-byte callback loss");
  } else if(name=="time-units") {
   source.sim_schedule({AstraSim::US,1.5},engine_done,&c);FlowSim::Run();check(c.sent==1&&c.sent_at[0]==1500,"time unit conversion");
  } else throw std::invalid_argument("Unknown case");
  check(FlowSim::Submitted()==FlowSim::Completed()&&FlowSim::Outstanding()==0,"unfinished engine flows");
  std::cout<<"{\"name\":\""<<name<<"\",\"passed\":true,\"submitted\":"<<FlowSim::Submitted()<<",\"completed\":"<<FlowSim::Completed()<<",\"sender_callbacks\":"<<c.sent<<",\"receiver_callbacks\":"<<c.received<<"}\n";
  FlowSim::Destroy();return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
