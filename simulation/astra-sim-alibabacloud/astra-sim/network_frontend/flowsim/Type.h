#ifndef SIMAI_FLOWSIM_TYPE_H
#define SIMAI_FLOWSIM_TYPE_H

#include <cstdint>

using Callback = void (*)(void*);
using CallbackArg = void*;
using DeviceId = int;
using ChunkSize = uint64_t;
using Bandwidth = double;  // bytes per ns
using Latency = double;  // ns
using EventTime = uint64_t;  // ns
using EventId = uint64_t;

#endif
