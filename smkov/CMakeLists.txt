# Consumers compile the header-only C++17 engine into their own translation units.
add_library(smkov INTERFACE)
target_include_directories(smkov INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:include>)
target_compile_features(smkov INTERFACE cxx_std_17)

find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(smkov INTERFACE OpenMP::OpenMP_CXX)
else()
  set(THREADS_PREFER_PTHREAD_FLAG TRUE)
  find_package(Threads REQUIRED)
  target_link_libraries(smkov INTERFACE Threads::Threads)
endif()

if(CMAKE_DL_LIBS)
  target_link_libraries(smkov INTERFACE ${CMAKE_DL_LIBS})
endif()

if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # Unoptimized builds of the solver templates exceed the default COFF limits.
  target_compile_options(smkov INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wa,-mbig-obj>)
endif()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/"
  DESTINATION include/smkov
  FILES_MATCHING PATTERN "*.h")
