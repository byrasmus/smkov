function(smkov_add_test name source library)
  add_executable(smkov_${name} "${source}")
  target_link_libraries(smkov_${name} PRIVATE ${library})
  add_test(NAME ${name} COMMAND smkov_${name})
endfunction()

smkov_add_test(fused_groups core/fused_groups.cpp smkov::numerics)
smkov_add_test(glm core/glm.cpp smkov::numerics)
smkov_add_test(memory core/memory.cpp smkov::numerics)
smkov_add_test(portfolio_plan core/portfolio_plan.cpp smkov::numerics)
smkov_add_test(simd core/simd.cpp smkov::numerics)
smkov_add_test(table core/table.cpp smkov::numerics)
smkov_add_test(xgboost_numbers core/xgboost_numbers.cpp smkov::numerics)
smkov_add_test(cohort_topology compiler/cohort_topology.cpp smkov::compiler)
smkov_add_test(ir compiler/ir.cpp smkov::compiler)
smkov_add_test(random_programs compiler/random_programs.cpp smkov::compiler)
smkov_add_test(ir_functions runtime/ir_functions.cpp smkov::runtime)
smkov_add_test(model runtime/model.cpp smkov::runtime)
smkov_add_test(random_portfolios runtime/random_portfolios.cpp smkov::runtime)
smkov_add_test(planning integration/planning.cpp smkov::runtime)

if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
  # These two compare the machine code, which Windows builds leave out unless
  # the assembler emits unaligned 256-bit moves.
  foreach(test ir random_programs)
    target_compile_options(smkov_${test} PRIVATE
      -DSMKOV_WIN_AVX2 -Wa,-muse-unaligned-vector-move)
  endforeach()
endif()

if(TARGET smkov_c)
  smkov_add_test(c_api abi/c_api.c smkov_c)
  if(UNIX)
    target_link_libraries(smkov_c_api PRIVATE m)
  endif()
  set_target_properties(smkov_c_api PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()

if(SMKOV_BUILD_GPU_EXAMPLES)
  smkov_add_test(gpu_solve runtime/gpu_solve.cpp smkov::gpu)
  smkov_add_test(gpu_model runtime/gpu_model.cpp smkov::gpu)
endif()
