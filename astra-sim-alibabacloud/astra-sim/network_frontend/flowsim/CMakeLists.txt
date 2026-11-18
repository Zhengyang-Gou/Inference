# flowSim engine, AstraNetworkAPI adapter, SimAI workload frontend and the
# online bridge used by the Python request-level simulator.
set(ENGINE_SOURCES Chunk.cc Device.cc EventQueue.cc FlowSim.cc Topology.cc TopologyBuilder.cc)
add_library(FlowSimEngine STATIC ${ENGINE_SOURCES})
target_include_directories(FlowSimEngine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(FlowSimEngine PUBLIC cxx_std_17)
# The engine is linked into the shared bridge library below.
set_target_properties(FlowSimEngine PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(FlowSimNetwork STATIC FlowsimNetwork.cc)
target_link_libraries(FlowSimNetwork PUBLIC FlowSimEngine AstraSim)
target_include_directories(FlowSimNetwork PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(SimAI_flowsim FlowsimAstra.cc)
target_link_libraries(SimAI_flowsim PRIVATE FlowSimNetwork)

# Narrow C ABI (bridge/api.h) loaded by inference_sim.bridge through ctypes.
# One active context only: flowSim keeps process-wide static state.
add_library(FlowSimBridge SHARED bridge/api.cc)
target_link_libraries(FlowSimBridge PRIVATE FlowSimEngine)
target_include_directories(FlowSimBridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(FlowSimBridge PRIVATE cxx_std_17)
set_target_properties(FlowSimBridge PROPERTIES
  OUTPUT_NAME flowsim_bridge
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)

# SimCCL planner: collective -> point-to-point flows. Separate from the network
# bridge because it owns no network state; SimCCL keeps process-wide tables.
set(SIMAI_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
set(SIMCCL_MOCK_DIR ${SIMAI_ROOT}/SimCCL/src/mock/v2.30)
file(GLOB SIMCCL_MOCK_SOURCES ${SIMCCL_MOCK_DIR}/*.cc)
add_library(SimCCLPlan SHARED bridge/plan.cc ${SIMCCL_MOCK_SOURCES})
target_include_directories(SimCCLPlan PRIVATE
  ${SIMCCL_MOCK_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../..
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../astra-sim/system)
target_compile_features(SimCCLPlan PRIVATE cxx_std_17)
set_target_properties(SimCCLPlan PROPERTIES
  OUTPUT_NAME simccl_plan
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
