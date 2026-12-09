// Pre-compiled built-in fused kernels for common survival and illness-death
// model structures. A binding instantiates SMKOV_DEFINE_BUILTIN_KERNELS() in
// one translation unit so common 2-state and 3-state models run at full
// fused-kernel speed with zero runtime C++ compilation (and without a toolchain).

#ifndef SMKOV_RUNTIME_BUILTIN_KERNELS_H
#define SMKOV_RUNTIME_BUILTIN_KERNELS_H

#include <smkov/cpu/fused.h>
#include <smkov/cpu/solver.h>

#include <cstring>
#include <string_view>

namespace smkov {
namespace runtime {

struct BuiltinKernelEntry : KernelEntry {
  const char* key;

  constexpr BuiltinKernelEntry(const char* structure, sm_kernel_solve_fn solve_fn,
                               sm_kernel_work_fn work_fn, sm_kernel_lanes_fn lanes_fn,
                               sm_kernel_check_fn check_fn)
      : KernelEntry{solve_fn, work_fn, check_fn, nullptr, lanes_fn, true}, key(structure) {}
};

}  // namespace runtime
}  // namespace smkov

#define SMKOV_BUILTIN_KERNEL_DEF(TAG, KEY, ...)                                                  \
  namespace sm_bk_##TAG {                                                                        \
    using namespace smkov::fused;                                                                \
    struct sm_model : smkov::fused::model<__VA_ARGS__> {};                                       \
    using sm_k = smkov::fused::kernel<sm_model>;                                                 \
    SM_FUSED_AVX2_COPY                                                                           \
  }                                                                                              \
  extern "C" int sm_bk_##TAG##_solve(const sm_kernel_io* io, const int* members, int count, int, \
                                     void* work) {                                               \
    try {                                                                                        \
      using namespace sm_bk_##TAG;                                                               \
      SM_FUSED_SOLVE(io, members, count, static_cast<double*>(work));                            \
    } catch (...) {                                                                              \
      return 1;                                                                                  \
    }                                                                                            \
    return 0;                                                                                    \
  }                                                                                              \
  extern "C" std::size_t sm_bk_##TAG##_work(const sm_kernel_io* io) {                            \
    return sizeof(double) * sm_bk_##TAG::sm_k::workspace(io);                                    \
  }                                                                                              \
  extern "C" int sm_bk_##TAG##_lanes(void) {                                                     \
    return sm_bk_##TAG::sm_k::kLanes;                                                            \
  }                                                                                              \
  extern "C" int sm_bk_##TAG##_check(const sm_kernel_io* io) {                                   \
    if (io->abi != SM_KERNEL_ABI || io->structure == nullptr)                                    \
      return 1;                                                                                  \
    return std::strcmp(io->structure, KEY) == 0 ? 0 : 1;                                         \
  }

// Each record supplies its exact structure key and fused model type.
#define SMKOV_BUILTIN_KERNEL_TABLE(APPLY)                                                          \
  APPLY(                                                                                           \
      surv_1f,                                                                                     \
      "0,1,0,0,0,list<state<0,1,0,0,list<exit_<0,1,expr<>,expr<term<tab<0,0>>>>>>,state<1,0,1,1,"  \
      "list<>>>,list<>,list<>,list<>",                                                             \
      0, 1, 0, 0, 0,                                                                               \
      list<state<0, 1, 0, 0, list<exit_<0, 1, expr<>, expr<term<tab<0, 0>>>>>>,                    \
           state<1, 0, 1, 1, list<>>>,                                                             \
      list<>, list<>, list<>)                                                                      \
  APPLY(                                                                                           \
      surv_2f,                                                                                     \
      "0,1,0,0,0,list<state<0,1,0,0,list<exit_<0,1,expr<>,expr<term<tab<0,0>,tab<1,0>>>>>>,state<" \
      "1,0,1,1,list<>>>,list<>,list<>,list<>",                                                     \
      0, 1, 0, 0, 0,                                                                               \
      list<state<0, 1, 0, 0, list<exit_<0, 1, expr<>, expr<term<tab<0, 0>, tab<1, 0>>>>>>,         \
           state<1, 0, 1, 1, list<>>>,                                                             \
      list<>, list<>, list<>)                                                                      \
  APPLY(                                                                                           \
      id_acyc_prod,                                                                                \
      "0,1,0,0,0,list<state<0,1,0,0,list<exit_<0,1,expr<>,expr<term<tab<0,0>,tab<1,0>>>>,exit_<1," \
      "2,expr<>,expr<term<tab<2,0>,tab<3,0>>>>>>,state<1,0,1,0,list<exit_<2,2,expr<term<tab<4,0>," \
      "tab<5,0>,tab<6,1>>>,expr<>>>>,state<2,0,1,1,list<>>>,list<>,list<>,list<>",                 \
      0, 1, 0, 0, 0,                                                                               \
      list<state<0, 1, 0, 0,                                                                       \
                 list<exit_<0, 1, expr<>, expr<term<tab<0, 0>, tab<1, 0>>>>,                       \
                      exit_<1, 2, expr<>, expr<term<tab<2, 0>, tab<3, 0>>>>>>,                     \
           state<1, 0, 1, 0,                                                                       \
                 list<exit_<2, 2, expr<term<tab<4, 0>, tab<5, 0>, tab<6, 1>>>, expr<>>>>,          \
           state<2, 0, 1, 1, list<>>>,                                                             \
      list<>, list<>, list<>)                                                                      \
  APPLY(                                                                                           \
      id_acyc_nat,                                                                                 \
      "0,1,0,0,1,list<state<0,1,0,0,list<exit_<0,1,expr<>,expr<term<tab<0,0>,tab<1,0>>>>,exit_<1," \
      "2,expr<>,expr<term<tab<2,0>,tab<3,0>>>>>>,state<1,0,1,0,list<exit_<2,2,expr<term<tab<4,0>," \
      "nat<5,0,1,1>>>,expr<>>>>,state<2,0,1,1,list<>>>,list<>,list<>,list<>",                      \
      0, 1, 0, 0, 1,                                                                               \
      list<state<0, 1, 0, 0,                                                                       \
                 list<exit_<0, 1, expr<>, expr<term<tab<0, 0>, tab<1, 0>>>>,                       \
                      exit_<1, 2, expr<>, expr<term<tab<2, 0>, tab<3, 0>>>>>>,                     \
           state<1, 0, 1, 0, list<exit_<2, 2, expr<term<tab<4, 0>, nat<5, 0, 1, 1>>>, expr<>>>>,   \
           state<2, 0, 1, 1, list<>>>,                                                             \
      list<>, list<>, list<>)                                                                      \
  APPLY(                                                                                           \
      id_rec_prod,                                                                                 \
      "0,1,0,0,0,list<state<0,1,1,1,list<exit_<0,1,expr<term<tab<0,0>,tab<1,0>>>,expr<term<tab<2," \
      "0>,tab<3,0>>>>,exit_<1,2,expr<term<tab<4,0>,tab<5,0>>>,expr<term<tab<6,0>,tab<7,0>>>>>>,st" \
      "ate<1,0,1,0,list<exit_<2,0,expr<term<tab<8,1>>>,expr<>>,exit_<3,2,expr<term<tab<9,0>,tab<"  \
      "10,0>,tab<11,1>>>,expr<>>>>,state<2,0,1,1,list<>>>,list<>,list<>,list<>",                   \
      0, 1, 0, 0, 0,                                                                               \
      list<state<0, 1, 1, 1,                                                                       \
                 list<exit_<0, 1, expr<term<tab<0, 0>, tab<1, 0>>>,                                \
                            expr<term<tab<2, 0>, tab<3, 0>>>>,                                     \
                      exit_<1, 2, expr<term<tab<4, 0>, tab<5, 0>>>,                                \
                            expr<term<tab<6, 0>, tab<7, 0>>>>>>,                                   \
           state<1, 0, 1, 0,                                                                       \
                 list<exit_<2, 0, expr<term<tab<8, 1>>>, expr<>>,                                  \
                      exit_<3, 2, expr<term<tab<9, 0>, tab<10, 0>, tab<11, 1>>>, expr<>>>>,        \
           state<2, 0, 1, 1, list<>>>,                                                             \
      list<>, list<>, list<>)                                                                      \
  APPLY(                                                                                           \
      id_rec_nat,                                                                                  \
      "0,1,0,0,1,list<state<0,1,1,1,list<exit_<0,1,expr<term<tab<0,0>,tab<1,0>>>,expr<term<tab<2," \
      "0>,tab<3,0>>>>,exit_<1,2,expr<term<tab<4,0>,tab<5,0>>>,expr<term<tab<6,0>,tab<7,0>>>>>>,st" \
      "ate<1,0,1,0,list<exit_<2,0,expr<term<tab<8,1>>>,expr<>>,exit_<3,2,expr<term<tab<9,0>,nat<"  \
      "10,0,1,1>>>,expr<>>>>,state<2,0,1,1,list<>>>,list<>,list<>,list<>",                         \
      0, 1, 0, 0, 1,                                                                               \
      list<state<0, 1, 1, 1,                                                                       \
                 list<exit_<0, 1, expr<term<tab<0, 0>, tab<1, 0>>>,                                \
                            expr<term<tab<2, 0>, tab<3, 0>>>>,                                     \
                      exit_<1, 2, expr<term<tab<4, 0>, tab<5, 0>>>,                                \
                            expr<term<tab<6, 0>, tab<7, 0>>>>>>,                                   \
           state<1, 0, 1, 0,                                                                       \
                 list<exit_<2, 0, expr<term<tab<8, 1>>>, expr<>>,                                  \
                      exit_<3, 2, expr<term<tab<9, 0>, nat<10, 0, 1, 1>>>, expr<>>>>,              \
           state<2, 0, 1, 1, list<>>>,                                                             \
      list<>, list<>, list<>)

#define SMKOV_BUILTIN_KERNEL_ENTRY(TAG, KEY, ...)                                          \
  BuiltinKernelEntry(KEY, &sm_bk_##TAG##_solve, &sm_bk_##TAG##_work, &sm_bk_##TAG##_lanes, \
                     &sm_bk_##TAG##_check),

// Instantiate the built-in fused kernel set and its provider in one translation unit.
#define SMKOV_DEFINE_BUILTIN_KERNELS()                                               \
  SMKOV_BUILTIN_KERNEL_TABLE(SMKOV_BUILTIN_KERNEL_DEF)                               \
  namespace smkov {                                                                  \
  namespace runtime {                                                                \
  inline const BuiltinKernelEntry* find_builtin_kernel(std::string_view structure) { \
    static constexpr BuiltinKernelEntry kBuiltinKernels[] = {                        \
        SMKOV_BUILTIN_KERNEL_TABLE(SMKOV_BUILTIN_KERNEL_ENTRY)};                     \
    for (const auto& entry : kBuiltinKernels) {                                      \
      if (structure == entry.key) {                                                  \
        return &entry;                                                               \
      }                                                                              \
    }                                                                                \
    return nullptr;                                                                  \
  }                                                                                  \
  inline const KernelEntry* builtin_kernel_provider(const char* structure) {         \
    return structure == nullptr ? nullptr : find_builtin_kernel(structure);          \
  }                                                                                  \
  }                                                                                  \
  }

#endif  // SMKOV_RUNTIME_BUILTIN_KERNELS_H
