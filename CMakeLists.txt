cmake_minimum_required(VERSION 3.25...4.0)

project(CableSim
    DESCRIPTION "Cable routing with Discrete Elastic Rods - PBS project, Group N"
    LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CABLE_BUILD_TESTS "Build the test executables" ON)

include(Dependencies)

# ---------------------------------------------------------------------------
# cable_core: the simulator (everything in src/ except main.cpp).
# Tests link against it too, so keep viewer code out of it.
# ---------------------------------------------------------------------------
file(GLOB CABLE_CORE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(REMOVE_ITEM CABLE_CORE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")

if(CABLE_CORE_SOURCES)
    add_library(cable_core STATIC ${CABLE_CORE_SOURCES})
    set(CABLE_SCOPE PUBLIC)
else()
    # Headers only so far.
    add_library(cable_core INTERFACE)
    set(CABLE_SCOPE INTERFACE)
endif()

target_include_directories(cable_core ${CABLE_SCOPE} "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(cable_core ${CABLE_SCOPE} cxx_std_20)
target_link_libraries(cable_core ${CABLE_SCOPE} Eigen3::Eigen TinyAD)
target_compile_options(cable_core ${CABLE_SCOPE}
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /bigobj>)

# ---------------------------------------------------------------------------
# cable_sim: the interactive viewer
# ---------------------------------------------------------------------------
add_executable(cable_sim src/main.cpp)
target_link_libraries(cable_sim PRIVATE cable_core polyscope)

# ---------------------------------------------------------------------------
# export_scene: headless simulation exporter for offline Blender rendering
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/export_scene.cpp")
    add_executable(export_scene tools/export_scene.cpp)
    target_link_libraries(export_scene PRIVATE cable_core)
endif()

# ---------------------------------------------------------------------------
# Tests: plain executables that return non-zero on failure. Run with ctest.
# ---------------------------------------------------------------------------
if(CABLE_BUILD_TESTS)
    enable_testing()
    file(GLOB CABLE_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
    foreach(test_src IN LISTS CABLE_TEST_SOURCES)
        get_filename_component(test_name "${test_src}" NAME_WE)
        add_executable(${test_name} "${test_src}")
        target_link_libraries(${test_name} PRIVATE cable_core)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()
