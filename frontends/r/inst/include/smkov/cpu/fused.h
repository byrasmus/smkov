// Fused kernel for one model structure.
//
// The host describes a model's structure as a C++ type built from the
// templates below. The source of a generated module contains
//
//   #include <smkov/fused.h>
//   SM_FUSED_KERNEL("<the text>", <the text>)
//
// and the compiler unfolds this header for the model: every loop over
// states, exits, tasks, attachments, views, terms and factors is resolved at
// compile time (`if constexpr` and fold expressions), every flag of the
// model is a constant, and a table factor that does not vary over duration
// is a scalar read. What remains at run time is the arithmetic of the scheme
// on rows of duration cells.
//
// The arithmetic is the generic solver's (`Solver::step`),
// in the same order, with the same elementary functions
// (smkov/kernel.h), so both kernels agree to the last bits up to fused
// multiply-add. Nothing here is specific to a model: it is one kernel for any
// state space, any intensities and any cashflows that the generic kernel
// solves in whole-horizon mode.

#ifndef SMKOV_FUSED_H
#define SMKOV_FUSED_H

#include <smkov/cpu/fused_kernel.h>

// A kernel built with R's default flags, in a package's src/ (sm_precompile()
// defines SMKOV_FUSED_DISPATCH), also gets an AVX2 + FMA copy chosen at
// run time. The compiler flattens the kernel into the AVX2 function, as for
// the generic solver's solve_one_avx2(). Runtime modules can target the host
// CPU directly.
// On Windows the copy needs unaligned 256-bit moves from the assembler
// (SMKOV_WIN_AVX2, see sm_package_flags()).
#if defined(SMKOV_FUSED_DISPATCH) && SM_HAVE_SIMD && defined(__GNUC__) && defined(__x86_64__) && \
    !defined(__AVX2__) && (!defined(_WIN32) || defined(SMKOV_WIN_AVX2)) &&                       \
    !defined(SMKOV_NO_DISPATCH)
#define SM_FUSED_AVX2_COPY                                                    \
  __attribute__((target("avx2,fma"), flatten)) void sm_solve_avx2(            \
      const sm_kernel_io* io, const int* members, int count, double* work) {  \
    sm_k::solve(io, members, count, work);                                    \
  }                                                                           \
  bool sm_use_avx2() {                                                        \
    static const bool yes = [] {                                              \
      __builtin_cpu_init();                                                   \
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); \
    }();                                                                      \
    return yes;                                                               \
  }
#define SM_FUSED_SOLVE(io, members, count, work) \
  (sm_use_avx2() ? sm_solve_avx2(io, members, count, work) : sm_k::solve(io, members, count, work))
#else
#define SM_FUSED_AVX2_COPY
#define SM_FUSED_SOLVE(io, members, count, work) sm_k::solve(io, members, count, work)
#endif

#ifdef SMKOV_COUNTERS
#define SM_FUSED_COUNTER_EXPORT(NAME)                                    \
  extern "C" std::size_t NAME##_counter_offset(const sm_kernel_io* io) { \
    return sm_k::counter_offset(io);                                     \
  }
#else
#define SM_FUSED_COUNTER_EXPORT(NAME)
#endif

// Export the kernel interface for model type MODEL, whose text is KEY, as the
// C functions NAME_solve, NAME_work, NAME_lanes and NAME_check (one translation unit per
// kernel: the model's names live in an anonymous namespace).
#define SM_FUSED_KERNEL_AS(NAME, KEY, ...)                                                \
  namespace {                                                                             \
  using namespace smkov::fused;                                                           \
  /* A named class, not an alias: the name of every function instantiated  */             \
  /* for the kernel then holds `sm_model` instead of the whole structure,  */             \
  /* which keeps compile time and memory linear in the number of states.   */             \
  struct sm_model : smkov::fused::model<__VA_ARGS__> {};                                  \
  using sm_k = smkov::fused::kernel<sm_model>;                                            \
  SM_FUSED_AVX2_COPY                                                                      \
  }                                                                                       \
  extern "C" int NAME##_solve(const sm_kernel_io* io, const int* members, int count, int, \
                              void* work) {                                               \
    try {                                                                                 \
      SM_FUSED_SOLVE(io, members, count, static_cast<double*>(work));                     \
    } catch (...) {                                                                       \
      return 1;                                                                           \
    }                                                                                     \
    return 0;                                                                             \
  }                                                                                       \
  extern "C" std::size_t NAME##_work(const sm_kernel_io* io) {                            \
    return sizeof(double) * sm_k::workspace(io);                                          \
  }                                                                                       \
  SM_FUSED_COUNTER_EXPORT(NAME)                                                           \
  extern "C" int NAME##_lanes(void) {                                                     \
    return sm_k::kLanes;                                                                  \
  }                                                                                       \
  extern "C" int NAME##_check(const sm_kernel_io* io) {                                   \
    if (io->abi != SM_KERNEL_ABI || io->structure == nullptr)                             \
      return 1;                                                                           \
    return std::strcmp(io->structure, KEY) == 0 ? 0 : 1;                                  \
  }

// The kernel of a module compiled at run time: sm_fused_solve, _work, _lanes, _check.
#define SM_FUSED_KERNEL(KEY, ...) SM_FUSED_KERNEL_AS(sm_fused, KEY, __VA_ARGS__)

#endif
