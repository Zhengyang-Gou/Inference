cmake_minimum_required(VERSION 3.16)
project(SimAiNs3Bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Bridge build type" FORCE)

# The upstream build writes headers and a lock file beside its source tree.
# Stage it here so that the submodule can also be used independently.
set(vendor "${CMAKE_BINARY_DIR}/ns3-source")
get_filename_component(simulation_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(upstream "${simulation_root}/ns-3-alibabacloud/simulation")
file(COPY "${upstream}/" DESTINATION "${vendor}"
     PATTERN "build" EXCLUDE PATTERN ".lock-ns3*" EXCLUDE PATTERN ".ns3rc" EXCLUDE
     PATTERN "__pycache__" EXCLUDE)

foreach(source IN ITEMS CMakeLists.txt src/network/CMakeLists.txt
        src/network/utils/broadcom-egress-queue.cc
        src/point-to-point/model/qbb-channel.cc src/point-to-point/model/qbb-channel.h
        src/point-to-point/model/qbb-net-device.cc src/point-to-point/model/switch-node.cc
        src/point-to-point/model/rdma-hw.cc src/network/utils/broadcom-egress-queue.h
        src/point-to-point/model/qbb-net-device.h src/point-to-point/model/switch-node.h)
  configure_file("${upstream}/${source}" "${vendor}/${source}" COPYONLY)
endforeach()
configure_file(pg-arbiter.h "${vendor}/src/network/utils/pg-arbiter.h" COPYONLY)
find_program(PATCH_COMMAND patch REQUIRED)
set(patch_file "${CMAKE_CURRENT_SOURCE_DIR}/ns3-bridge.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch_file}")
execute_process(COMMAND "${PATCH_COMMAND}" --batch --forward --silent --fuzz=0 -p1 -i "${patch_file}"
                WORKING_DIRECTORY "${vendor}" RESULT_VARIABLE patch_status)
if(NOT patch_status EQUAL 0)
  message(FATAL_ERROR "Cannot apply ns3-bridge.patch to the pinned ns-3 sources")
endif()

set(NS3_OUTPUT_DIRECTORY "${vendor}/build" CACHE PATH "Isolated ns-3 outputs" FORCE)
set(NS3_ENABLED_MODULES "core;network;internet;point-to-point;applications" CACHE STRING "Bridge modules" FORCE)
foreach(option IN ITEMS NS3_ASSERT NS3_LOG NS3_TESTS NS3_EXAMPLES NS3_WARNINGS_AS_ERRORS
        NS3_MPI NS3_MTP NS3_REALTIME NS3_PRECOMPILE_HEADERS NS3_PYTHON_BINDINGS
        NS3_GSL NS3_GTK3 NS3_SQLITE NS3_EMU NS3_TAP NS3_ENABLE_BUILD_VERSION)
  set(${option} OFF CACHE BOOL "Use the bridge build settings" FORCE)
endforeach()
set(CMAKE_DISABLE_FIND_PACKAGE_LibXml2 TRUE)
set(LIBXML2_FOUND FALSE)
add_subdirectory("${vendor}" ns3-cmake EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
add_library(ns3_bridge SHARED
            "${simulation_root}/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/bridge/api.cc")
target_include_directories(ns3_bridge SYSTEM PRIVATE "${NS3_OUTPUT_DIRECTORY}/include")
foreach(module IN LISTS ns3-all-enabled-modules)
  if(TARGET lib${module}-obj)
    target_sources(ns3_bridge PRIVATE $<TARGET_OBJECTS:lib${module}-obj>)
  endif()
endforeach()
target_link_libraries(ns3_bridge PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(ns3_bridge PROPERTIES CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN YES)
set(exports "${CMAKE_CURRENT_BINARY_DIR}/ns3_bridge.exports")
file(WRITE "${exports}" "{ global: fs_*; local: *; };\n")
set_property(TARGET ns3_bridge APPEND PROPERTY LINK_DEPENDS "${exports}")
target_link_options(ns3_bridge PRIVATE "LINKER:--version-script=${exports}" "LINKER:--no-undefined")

# The planner shares the collective-planning source with the flowSim build.
# It is a separate library with no dependency on either network engine.
set(astra_root "${simulation_root}/astra-sim-alibabacloud")
set(mock "${simulation_root}/SimCCL/src/mock/v2.30")
file(GLOB mock_sources CONFIGURE_DEPENDS "${mock}/*.cc")
add_library(SimCCLPlan SHARED
            "${astra_root}/astra-sim/network_frontend/flowsim/bridge/plan.cc"
            ${mock_sources})
target_include_directories(SimCCLPlan PRIVATE "${mock}" "${astra_root}"
                          "${astra_root}/astra-sim/system")
set_target_properties(SimCCLPlan PROPERTIES OUTPUT_NAME simccl_plan
                      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
