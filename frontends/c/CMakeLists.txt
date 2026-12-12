add_library(smkov_c SHARED c_api.cpp glm.cpp)
target_link_libraries(smkov_c PRIVATE smkov)
target_include_directories(smkov_c PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:include>)
target_compile_definitions(smkov_c PRIVATE SMKOV_C_API_BUILD)
set_target_properties(smkov_c PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

install(FILES smkov/c_api.h DESTINATION include/smkov)

if(SMKOV_BUILD_EXAMPLES)
  add_executable(smkov_portfolio_c examples/portfolio.c)
  add_executable(smkov_project_rate_c EXCLUDE_FROM_ALL examples/fitted-rate/project.c)
  add_executable(smkov_fit_rate_c EXCLUDE_FROM_ALL examples/fitted-rate/fit.c)
  target_compile_features(smkov_portfolio_c PRIVATE c_std_99)
  target_compile_features(smkov_project_rate_c PRIVATE c_std_99)
  target_compile_features(smkov_fit_rate_c PRIVATE c_std_99)
  target_link_libraries(smkov_portfolio_c PRIVATE smkov_c)
  target_link_libraries(smkov_project_rate_c PRIVATE smkov_c)
  target_link_libraries(smkov_fit_rate_c PRIVATE smkov_c)
  target_include_directories(smkov_project_rate_c PRIVATE
    "${PROJECT_SOURCE_DIR}/frontends/cpp/examples/fitted-rate")
  target_include_directories(smkov_fit_rate_c PRIVATE
    "${PROJECT_SOURCE_DIR}/frontends/cpp/examples/fitted-rate")
  set_target_properties(smkov_portfolio_c smkov_project_rate_c smkov_fit_rate_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
  if(UNIX)
    target_link_libraries(smkov_portfolio_c PRIVATE m)
    target_link_libraries(smkov_project_rate_c PRIVATE m)
    target_link_libraries(smkov_fit_rate_c PRIVATE m)
  endif()
  if(smkov_build_tests)
    add_test(NAME portfolio_c COMMAND smkov_portfolio_c)
    add_test(NAME portfolio_prepared_c COMMAND smkov_portfolio_c --prepared)
  endif()
endif()
