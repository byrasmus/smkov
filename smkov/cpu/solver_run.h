// Execution of stepwise and whole-horizon solves.

#ifndef SMKOV_DETAIL_SOLVER_RUN_H
#define SMKOV_DETAIL_SOLVER_RUN_H

#include <smkov/cpu/markov.h>
#include <smkov/cpu/solver_clock.h>
#include <smkov/cpu/solver_dispatch.h>
#include <smkov/cpu/time_scan_markov.h>

namespace smkov {

using engine::Solver;

// The entry points of a kernel generated for one model structure
// (smkov/fused.h). `counter_offset` and `lanes` are optional; `group` lets
// the host hand individuals who share everything that drives the states to
// the kernel as groups.
struct KernelEntry {
  sm_kernel_solve_fn solve = nullptr;
  sm_kernel_work_fn work = nullptr;
  sm_kernel_check_fn check = nullptr;
  sm_kernel_work_fn counter_offset = nullptr;
  sm_kernel_lanes_fn lanes = nullptr;
  bool group = false;
};

// Step-major mode: advance every individual over steps [n_from, n_to). With
// per-step buffers (n_dyn of them, each at least B * (active cells + tail)
// values) the call advances one step. `interrupt()` is called on the calling
// thread between chunks of steps; it may throw to stop the solve.
template <class Interrupt>
void run_steps(Solver& s, int n_from, int n_to, const double* const* dyn,
               const std::size_t* dyn_len, int n_dyn, int threads, Interrupt&& interrupt) {
  if (n_from < 0 || n_to < n_from || n_to > s.N)
    fail("internal: step range out of bounds");
  if (n_dyn != static_cast<int>(s.dyn.size()))
    fail("internal: wrong number of per-step buffers");
  if (n_dyn > 0) {
    if (n_to != n_from + 1)
      fail("internal: per-step buffers need single steps");
    const std::size_t need =
        static_cast<std::size_t>(s.B) * (std::min(n_from + 1, s.Kr) + (s.has_tail ? 1 : 0));
    for (int i = 0; i < n_dyn; ++i) {
      if (dyn[i] == nullptr || dyn_len[i] < need)
        fail("internal: per-step buffer too short");
      s.dyn[i] = dyn[i];
    }
    s.dyn_cols = std::min(n_from + 1, s.Kr) + (s.has_tail ? 1 : 0);
  }
  if (s.whole)
    fail("internal: solver is in whole-horizon mode");
  if (threads < 1)
    threads = 1;
  // Advance in chunks so long solves stay interruptible.
  const int chunk = 16;
  for (int n = n_from; n < n_to; n += chunk) {
    if (!s.run(n, std::min(n_to, n + chunk), threads)) {
      fail("A compiled intensity or payment function threw a C++ exception.");
    }
    interrupt();
  }
}

// Whole-horizon mode: solve every individual of the batch over all steps,
// with the generic kernel (kernel == nullptr) or a kernel generated for this
// model's structure. Individuals are processed in blocks so long solves stay
// interruptible: `interrupt()` runs on the calling thread after each block,
// whose size adapts so that a block takes roughly a fifth of a second.
// Returns the wall time of the solve in seconds (a binding can use it to
// choose the thread count).
template <class Interrupt>
double solve_whole(Solver& s, int threads, const KernelEntry* kernel, Interrupt&& interrupt) {
  using namespace smkov::scheme;
  if (!s.whole)
    fail("internal: solver is not in whole-horizon mode");
  if (threads < 1)
    threads = 1;
  sm_kernel_solve_fn solve = engine::generic_kernel_fn();
  size_t work_bytes = 0;
  size_t counter_offset = 0;
  size_t counter_size = 0;
  bool group = false;  // solve individuals who share the states as groups
  int lanes = 1;       // individuals who share nothing per kernel call
  if (kernel != nullptr) {
    if (kernel->solve == nullptr)
      fail("internal: kernel entry point `%s` is not valid", "solve");
    if (kernel->work == nullptr)
      fail("internal: kernel entry point `%s` is not valid", "work");
    if (kernel->check == nullptr)
      fail("internal: kernel entry point `%s` is not valid", "check");
    solve = kernel->solve;
    if (kernel->check(&s.io) != 0)
      fail("internal: the kernel was generated for another model structure");
    work_bytes = kernel->work(&s.io);
    if (work_bytes > (static_cast<size_t>(1) << 30))
      fail("internal: kernel workspace too large");
    if (kernel->counter_offset != nullptr) {
      counter_offset = kernel->counter_offset(&s.io);
      counter_size =
          kStateCounterCount * static_cast<size_t>(s.S) + 2 * static_cast<size_t>(s.io.n_factors);
      const size_t capacity = work_bytes / sizeof(double);
      if (counter_offset > capacity || counter_size > capacity - counter_offset) {
        fail("internal: kernel counters exceed the workspace");
      }
    }
    group = kernel->group && s.shared_states;
    // a kernel that solves individuals who share nothing in SIMD lanes
    if (kernel->lanes != nullptr)
      lanes = std::max(1, std::min(64, kernel->lanes()));
    if (s.has_stop_step || (s.N % s.rec_every) != 0) {
      group = false;
    }
  }
  s.kernel_counts.assign(counter_size, 0.0);
  if (counter_size != 0) {
    for (auto& slot : s.work) {
      if (slot.size() >= counter_offset + counter_size) {
        std::fill_n(slot.data() + counter_offset, counter_size, 0.0);
      }
    }
  }
  const bool regular_grid = !s.has_stop_step && (s.N % s.rec_every) == 0;
  // Parallel-in-time SIMD prefix scan for pure point-mass / competing-risk
  // models when individuals alone do not saturate the available threads.
  if (regular_grid && counter_size == 0 && smkov::time_scan::eligible(s, threads)) {
    const double t0 = smkov::detail::wall_time();
    smkov::time_scan::solve_point_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // General Markov parallel-in-time associative SxS block-matrix prefix scan
  // for cyclic / multi-stage Markov models with small B < threads and long N.
  if (regular_grid && counter_size == 0 &&
      smkov::time_scan::markov_eligible(s, threads, kernel != nullptr)) {
    const double t0 = smkov::detail::wall_time();
    smkov::time_scan::solve_markov_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // Exact O(N log^2 N) divide-and-conquer FFT Volterra solver for
  // time-homogeneous semi-Markov models (cyclic or acyclic).
  if (regular_grid && counter_size == 0 && smkov::fft_volterra::eligible(s, kernel != nullptr)) {
    const double t0 = smkov::detail::wall_time();
    smkov::fft_volterra::solve_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // Data-driven SoA SIMD Markov solver for arbitrary state count S (covers
  // toolchain-free Markov models and large state spaces S > 16 where compiled
  // fused kernels drop out of SIMD row lanes).
  if (regular_grid && counter_size == 0 && smkov::markov_soa::eligible(s, kernel != nullptr)) {
    const double t0 = smkov::detail::wall_time();
    smkov::markov_soa::solve_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // Register-resident SIMD characteristic sweep for acyclic duration-density
  // models when running the generic solver (eliminates density array traffic).
  if (regular_grid && kernel == nullptr && counter_size == 0) {
    const auto ctopo = smkov::cohort_cpu::detect(s);
    if (ctopo.eligible) {
      const double t0 = smkov::detail::wall_time();
      smkov::cohort_cpu::solve_cohort_parallel(s, ctopo, threads, interrupt);
      return smkov::detail::wall_time() - t0;
    }
  }
  // The first block is one kernel call per thread (one individual, or one set
  // of lanes); its time gives the block size for about a fifth of a second
  // between interrupt checks. A small call is one block: individuals x steps
  // x (duration cells + 1) of at most 2e7 is a few tens of milliseconds even
  // for an expensive model, and a second parallel region cost more than the
  // solve of a call that small (measured: 1.17x in the kernel of
  // single_life_annuity with 12 threads). Not for groups, whose first block
  // is measured for the thread count and which lost 4 % with it.
  const long long unit = static_cast<long long>(threads) * lanes;
  long long block = unit;
  // (a kernel with lanes has no density rows: its states are point masses)
  const double cells = lanes > 1 ? 0.0 : static_cast<double>(s.io.Kr);
  if (!group && static_cast<double>(s.B) * s.N * (cells + 1.0) <= 2e7)
    block = s.B;
  const double start = smkov::detail::wall_time();
  for (int b = 0; b < s.B;) {
    const int end = static_cast<int>(std::min<long long>(s.B, static_cast<long long>(b) + block));
    const double t0 = smkov::detail::wall_time();
    if (!s.run_whole(b, end, threads, solve, work_bytes, group, lanes, kernel == nullptr)) {
      fail("A compiled intensity or payment function threw a C++ exception.");
    }
    const double dt = smkov::detail::wall_time() - t0;
    const double per = dt / (end - b);
    b = end;
    double want = per > 0 ? 0.2 / per : 1e9;
    // Grow gradually: the first individuals need not be typical. Not for
    // groups: every block solves the states once more per thread, and the
    // time per member of the first block (the states and one member's
    // cashflows) is an upper bound for a member of a larger group.
    if (!group && want > 4.0 * block)
      want = 4.0 * block + 64.0 * unit;
    block = static_cast<long long>(std::max<double>(unit, std::min(want, 1e9)));
    interrupt();
  }
  if (counter_size != 0) {
    for (const auto& slot : s.work) {
      if (slot.size() < counter_offset + counter_size)
        continue;
      const double* values = slot.data() + counter_offset;
      const size_t states = static_cast<size_t>(s.S);
      for (size_t i = 0; i < kDensityFirstReadStep * states; ++i)
        s.kernel_counts[i] += values[i];
      for (size_t i = kStateCounterCount * states; i < counter_size; ++i)
        s.kernel_counts[i] += values[i];
      for (size_t state = 0; state < states; ++state) {
        const auto merge_position = [&](KernelStateCounter step, KernelStateCounter cell) {
          const size_t at_step = step * states + state;
          const size_t at_cell = cell * states + state;
          first_density_repeat(s.kernel_counts[at_step], s.kernel_counts[at_cell], values[at_step],
                               values[at_cell]);
        };
        merge_position(kDensityFirstReadStep, kDensityFirstReadCell);
        merge_position(kDensityFirstWriteStep, kDensityFirstWriteCell);
      }
    }
  }
  return smkov::detail::wall_time() - start;
}

}  // namespace smkov

#endif  // SMKOV_DETAIL_SOLVER_RUN_H
