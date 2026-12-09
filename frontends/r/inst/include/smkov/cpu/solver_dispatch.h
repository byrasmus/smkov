// Generic per-individual execution and runtime ISA dispatch.

#ifndef SMKOV_DETAIL_SOLVER_DISPATCH_H
#define SMKOV_DETAIL_SOLVER_DISPATCH_H

#include <smkov/cpu/solver_engine.h>

namespace smkov {
namespace engine {

// The per-individual solve is compiled for the baseline instruction set and,
// on x86-64, a second time for AVX2 + FMA; the faster one the CPU supports is
// picked at run time. Results can differ in the last bits between the two
// (fused multiply-add rounds once instead of twice).
SM_FLATTEN inline void solve_one_base(Solver& s, int b, int slot) {
  s.solve_one(b, slot);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void solve_one_avx2(Solver& s, int b,
                                                                        int slot) {
  s.solve_one(b, slot);
}
#endif

// The generic kernel behind the kernel interface: it interprets the model
// parsed into io->model and needs no workspace of its own (its scratch lives
// in the Solver, one slot per thread). It solves the members one by one.
template <void (*solve)(Solver&, int, int)>
inline int generic_kernel(const sm_kernel_io* io, const int* members, int count, int slot, void*) {
  try {
    for (int i = 0; i < count; ++i)
      solve(*static_cast<Solver*>(io->model), members[i], slot);
  } catch (...) {
    return 1;
  }
  return 0;
}

inline sm_kernel_solve_fn generic_kernel_fn() {
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma())
    return &generic_kernel<&solve_one_avx2>;
#endif
  return &generic_kernel<&solve_one_base>;
}

// The caller has already established that the states are shared.
inline bool group_shares_outputs(const sm_kernel_io& io, const int* members, int count) {
  if (io.weights_b_free == 0)
    return false;
  for (int task = 0; task < io.n_tasks; ++task) {
    if (io.task_b_free[task] == 0)
      return false;
    for (const int* values : {io.ev_idx[task], io.dur_cell[task], io.dur_trig[task]}) {
      if (values == nullptr)
        continue;
      const int first = values[members[0]];
      for (int member = 1; member < count; ++member) {
        if (values[members[member]] != first)
          return false;
      }
    }
  }
  return true;
}

inline void copy_group_outputs(const sm_kernel_io& io, const int* members, int count) {
  const auto copy_columns = [&](double* values, std::size_t rows) {
    const double* first = values + rows * static_cast<std::size_t>(members[0]);
    for (int member = 1; member < count; ++member) {
      std::memcpy(values + rows * static_cast<std::size_t>(members[member]), first,
                  rows * sizeof(double));
    }
  };
  const auto times = static_cast<std::size_t>(io.R) + 1;
  const auto state_stride = times * static_cast<std::size_t>(io.B);
  for (int type = 0; type < 5; ++type) {
    if ((io.rec_mask & (1 << type)) == 0)
      continue;
    const std::size_t slices =
        static_cast<std::size_t>(io.S) * static_cast<std::size_t>(type == 4 ? io.Kr : 1);
    for (std::size_t slice = 0; slice < slices; ++slice)
      copy_columns(io.rec[type] + slice * state_stride, times);
  }
  if (io.n_stream > 0)
    copy_columns(io.stream, static_cast<std::size_t>(io.R) * io.n_stream);
  if (io.n_terminal > 0)
    copy_columns(io.terminal, static_cast<std::size_t>(io.n_terminal));
}

inline bool Solver::run_whole(int b_from, int b_to, int threads, sm_kernel_solve_fn kernel,
                              size_t work_bytes, bool group, int lanes, bool generic) {
  if (threads < 1)
    threads = 1;
  if (threads > n_slots)
    threads = n_slots;
  // The generic kernel's state per thread; a compiled kernel has its own
  // workspace and never touches it.
  if (generic)
    ensure_generic(threads);
  // whole cache lines, so threads never share one
  const size_t doubles = (work_bytes + 63) / 64 * 8;
  if (static_cast<int>(work.size()) < threads)
    work.resize(threads);
  if (static_cast<int>(members.size()) != B) {
    members.resize(B);
    for (int b = 0; b < B; ++b)
      members[b] = b;
  }
  int failed = 0;
  // Individuals who share everything that drives the states are solved as
  // groups: one contiguous group per thread, so each
  // thread solves the states once and the cashflows per member. Otherwise
  // each call gets `lanes` individuals (one, or as many as a kernel solves in
  // SIMD lanes); small chunks keep all threads busy to the end of the block.
  const int n = b_to - b_from;
  if (lanes < 1)
    lanes = 1;
  const int groups = group ? std::min(threads, n) : (n + lanes - 1) / lanes;
  // Preserve the kernel arithmetic for a single member and broadcast its outputs
  // when a group would run more than one identical SIMD pack.
  const bool copy_shared = group && lanes > 1 && n > static_cast<long long>(groups) * lanes &&
                           group_shares_outputs(io, members.data() + b_from, n);
  const auto solve_group = [&](int first, int last, int slot, double* workspace) {
    const int count = last - first;
    const int* group_members = members.data() + first;
    const bool copy = copy_shared && count > lanes;
    if (kernel(&io, group_members, copy ? 1 : count, slot, workspace) != 0)
      return false;
    if (copy)
      copy_group_outputs(io, group_members, count);
    return true;
  };
  // no more threads than groups: a thread without work still costs a wake-up
  const int team = std::max(1, std::min(threads, groups));
  if (team <= 1) {
    dvec& mine = work[0];
    if (mine.size() != doubles)
      mine.assign(doubles, 0.0);
    double* w = mine.data();
    for (int g = 0; g < groups; ++g) {
      const int first = b_from + static_cast<int>(static_cast<long long>(n) * g / groups);
      const int last = b_from + static_cast<int>(static_cast<long long>(n) * (g + 1) / groups);
      if (last > first && !solve_group(first, last, 0, w)) {
        failed = 1;
        break;
      }
    }
    return failed == 0;
  }
  const int chunk = group ? 1 : std::max(1, std::min(16, groups / (team * 4)));
  std::atomic<int> failed_atomic{0};
  smkov::threading::for_dynamic(team, groups, chunk, [&](int slot, int g) {
    const int first = b_from + static_cast<int>(static_cast<long long>(n) * g / groups);
    const int last = b_from + static_cast<int>(static_cast<long long>(n) * (g + 1) / groups);
    dvec& mine = work[slot];  // only this thread touches its own workspace
    if (mine.size() != doubles)
      mine.assign(doubles, 0.0);
    double* w = mine.data();
    if (last > first && !solve_group(first, last, slot, w)) {
      failed_atomic.store(1, std::memory_order_relaxed);
    }
  });
  return failed_atomic.load(std::memory_order_relaxed) == 0;
}

// Wall time in seconds. steady_clock rather than omp_get_wtime(), which ticks in
// whole milliseconds on Windows: too coarse to compare thread counts on calls
// of a few milliseconds.
}  // namespace engine
}  // namespace smkov

#endif  // SMKOV_DETAIL_SOLVER_DISPATCH_H
