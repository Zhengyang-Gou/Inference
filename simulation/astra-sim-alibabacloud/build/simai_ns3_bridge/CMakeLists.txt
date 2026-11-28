cmake_minimum_required(VERSION 3.16)
project(SimAiNs3Bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Bridge build type" FORCE)
option(SIMAI_NS3_NATIVE_ARCH "Tune the Release packet bridge for the build host" ON)

# The upstream build writes headers and a lock file beside its source tree.
# Stage it here so that the submodule can also be used independently.
set(vendor "${CMAKE_BINARY_DIR}/ns3-source")
get_filename_component(simulation_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(upstream "${simulation_root}/ns-3-alibabacloud/simulation")
set(patched_sources CMakeLists.txt src/network/CMakeLists.txt
        src/core/model/calendar-scheduler.cc src/core/model/default-simulator-impl.h
        src/core/model/event-id.cc src/core/model/event-id.h
        src/core/model/heap-scheduler.cc src/core/model/scheduler.h
        src/network/utils/broadcom-egress-queue.cc
        src/point-to-point/model/qbb-channel.cc src/point-to-point/model/qbb-channel.h
        src/point-to-point/model/qbb-net-device.cc src/point-to-point/model/switch-node.cc
        src/network/model/packet.cc src/network/model/packet.h
        src/network/utils/broadcom-egress-queue.h
        src/point-to-point/model/qbb-net-device.h src/point-to-point/model/switch-node.h
        src/point-to-point/model/switch-mmu.cc src/point-to-point/model/switch-mmu.h
        src/point-to-point/model/nvswitch-node.cc
        src/point-to-point/model/rdma-hw.cc src/point-to-point/model/rdma-hw.h
        src/point-to-point/model/rdma-queue-pair.cc src/point-to-point/model/rdma-queue-pair.h)

# Restore pristine inputs for every patch application. Publish the patched bytes
# only when they change so an unchanged header does not invalidate the build.
list(JOIN patched_sources "|" patched_paths)
string(REPLACE "." "[.]" patched_paths "${patched_paths}")
string(REGEX REPLACE "[][+.*()^$?|]" "\\\\\\0" upstream_regex "${upstream}")
file(COPY "${upstream}/" DESTINATION "${vendor}"
     PATTERN "build" EXCLUDE PATTERN ".lock-ns3*" EXCLUDE PATTERN ".ns3rc" EXCLUDE
     PATTERN "__pycache__" EXCLUDE REGEX "^${upstream_regex}/(${patched_paths})$" EXCLUDE)

set(patch_stage "${CMAKE_BINARY_DIR}/ns3-patch")
foreach(source IN LISTS patched_sources)
  configure_file("${upstream}/${source}" "${patch_stage}/${source}" COPYONLY)
endforeach()
find_program(PATCH_COMMAND patch REQUIRED)
set(patch_file "${CMAKE_CURRENT_SOURCE_DIR}/ns3-bridge.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch_file}")
execute_process(COMMAND "${PATCH_COMMAND}" --batch --forward --silent --fuzz=0 -p1 -i "${patch_file}"
                WORKING_DIRECTORY "${patch_stage}" RESULT_VARIABLE patch_status)
if(NOT patch_status EQUAL 0)
  message(FATAL_ERROR "Cannot apply ns3-bridge.patch to the pinned ns-3 sources")
endif()
foreach(source IN LISTS patched_sources)
  configure_file("${patch_stage}/${source}" "${vendor}/${source}" COPYONLY)
endforeach()
configure_file(pg-arbiter.h "${vendor}/src/network/utils/pg-arbiter.h" COPYONLY)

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
set(bridge_targets ns3_bridge)
foreach(module IN LISTS ns3-all-enabled-modules)
  if(TARGET lib${module}-obj)
    target_sources(ns3_bridge PRIVATE $<TARGET_OBJECTS:lib${module}-obj>)
    list(APPEND bridge_targets lib${module}-obj)
  endif()
endforeach()
include(CheckIPOSupported)
check_ipo_supported(RESULT bridge_ipo_supported OUTPUT bridge_ipo_error LANGUAGES CXX)
if(bridge_ipo_supported)
  set_property(TARGET ${bridge_targets} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
else()
  message(STATUS "ns-3 bridge LTO unavailable: ${bridge_ipo_error}")
endif()

if(SIMAI_NS3_NATIVE_ARCH)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" SIMAI_NS3_HAS_MARCH_NATIVE)
  if(SIMAI_NS3_HAS_MARCH_NATIVE)
    # Preserve the generic build's non-fused congestion-control arithmetic.
    set(bridge_native_flags "$<$<CONFIG:Release>:-march=native;-ffp-contract=off>")
    foreach(target IN LISTS bridge_targets)
      target_compile_options(${target} PRIVATE "${bridge_native_flags}")
    endforeach()
    target_link_options(ns3_bridge PRIVATE "${bridge_native_flags}")
  endif()
endif()

target_link_libraries(ns3_bridge PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(ns3_bridge PROPERTIES CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN YES)
set(exports "${CMAKE_CURRENT_BINARY_DIR}/ns3_bridge.exports")
file(GENERATE OUTPUT "${exports}" CONTENT "{ global: fs_*; local: *; };\n")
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
