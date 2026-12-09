cmake_minimum_required(VERSION 3.16)
project(smkov VERSION 0.2.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  get_property(smkov_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(NOT smkov_is_multi_config AND "${CMAKE_BUILD_TYPE}" STREQUAL "")
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING
        "Build type (Release, Debug, RelWithDebInfo, MinSizeRel, None)" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        "Release" "Debug" "RelWithDebInfo" "MinSizeRel" "None")
  endif()
  include(CTest)
  set(smkov_build_tests ${BUILD_TESTING})
  set(smkov_build_examples_default ON)
else()
  set(smkov_build_tests OFF)
  set(smkov_build_examples_default OFF)
endif()

option(SMKOV_BUILD_EXAMPLES "Build the standalone C and C++ examples" ${smkov_build_examples_default})
option(SMKOV_BUILD_C_API "Build the optional versioned C ABI shared library" OFF)
option(SMKOV_BUILD_GPU_EXAMPLES "Build the OpenCL verification program" OFF)

add_subdirectory(smkov)

if(SMKOV_BUILD_C_API)
  if(smkov_build_tests OR SMKOV_BUILD_EXAMPLES)
    enable_language(C)
  endif()
  add_subdirectory(frontends/c)
endif()

if(smkov_build_tests)
  add_subdirectory(tests)
endif()
if(SMKOV_BUILD_EXAMPLES)
  add_subdirectory(frontends/cpp/examples)
endif()
