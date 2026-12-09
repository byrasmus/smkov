add_executable(smkov_survival survival.cpp)
target_link_libraries(smkov_survival PRIVATE smkov)
add_executable(smkov_portfolio portfolio.cpp)
target_link_libraries(smkov_portfolio PRIVATE smkov)
add_executable(smkov_project_rate EXCLUDE_FROM_ALL fitted-rate/project.cpp)
target_link_libraries(smkov_project_rate PRIVATE smkov)
set_target_properties(smkov_project_rate PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

if(smkov_build_tests)
  add_test(NAME survival COMMAND smkov_survival)
  add_test(NAME portfolio COMMAND smkov_portfolio)
endif()
