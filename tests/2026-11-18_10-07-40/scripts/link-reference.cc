#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include <iostream>

using namespace ns3;

static bool Receive(Ptr<NetDevice> device, Ptr<const Packet> packet, uint16_t protocol,
                    const Address&)
{
    std::cout << "rx," << Simulator::Now().GetNanoSeconds() << ","
              << device->GetNode()->GetId() << "," << protocol << ","
              << packet->GetSize() << "\n";
    return true;
}

static void SendStream(Ptr<NetDevice> source, Ptr<NetDevice> destination, uint16_t protocol)
{
    for (int packet = 0; packet < 16; ++packet)
    {
        if (!source->Send(Create<Packet>(1024), destination->GetAddress(), protocol))
        {
            NS_FATAL_ERROR("point-to-point queue rejected a calibration packet");
        }
    }
}

int main(int argc, char* argv[])
{
    std::string mode = "single";
    CommandLine options;
    options.AddValue("mode", "single, shared, or duplex", mode);
    options.Parse(argc, argv);
    NodeContainer nodes;
    nodes.Create(2);
    PointToPointHelper link;
    link.SetDeviceAttribute("DataRate", StringValue("8Gbps"));
    link.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));
    NetDeviceContainer devices = link.Install(nodes);
    for (unsigned i = 0; i < devices.GetN(); ++i)
    {
        devices.Get(i)->SetReceiveCallback(MakeCallback(&Receive));
    }
    Simulator::ScheduleNow(&SendStream, devices.Get(0), devices.Get(1), uint16_t(0x0800));
    if (mode == "shared")
    {
        Simulator::ScheduleNow(&SendStream, devices.Get(0), devices.Get(1), uint16_t(0x86dd));
    }
    else if (mode == "duplex")
    {
        Simulator::ScheduleNow(&SendStream, devices.Get(1), devices.Get(0), uint16_t(0x86dd));
    }
    else if (mode != "single")
    {
        NS_FATAL_ERROR("invalid mode");
    }
    Simulator::Run();
    Simulator::Destroy();
    return 0;
}
