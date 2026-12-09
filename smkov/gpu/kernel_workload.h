// Inspect a solver model for GPU layout planning.

#ifndef SMKOV_GPU_DETAIL_KERNEL_WORKLOAD_H
#define SMKOV_GPU_DETAIL_KERNEL_WORKLOAD_H

#include <smkov/cpu/volterra_fft.h>

#include <smkov/gpu/kernel_expr.h>

namespace smkov {
namespace gpu {
namespace detail {

inline WorkloadShape inspect_workload(const smkov::Solver& s, const IrRegistry* reg,
                                      KernelFactorData& tables) {
  WorkloadShape w;
  w.B = s.B;
  w.S = s.S;
  w.Kr = s.Kr;
  w.Wt = s.Wt;
  w.N = s.N;
  w.rec_every = s.rec_every;
  w.rec_mask = s.rec_mask;
  w.n_exits = static_cast<int>(s.exits.size());
  w.n_tasks = static_cast<int>(s.tasks.size());
  w.n_stream = s.n_stream;
  w.n_terminal = s.n_terminal;
  w.has_tail = s.has_tail;
  w.shared_states = s.shared_states && s.B > 1;
  w.cpu_fft_volterra = smkov::fft_volterra::eligible(s, true);

  if (!s.whole) {
    w.gpu_eligible = false;
    w.ineligible_reason = "only whole-horizon solves execute on GPU";
    return w;
  }

  for (int i = 0; i < s.S; ++i) {
    if (!s.st[i].empty && !s.st[i].scalar)
      ++w.n_dens_states;
  }
  std::vector<int> non_dur_tasks(static_cast<std::size_t>(std::max(0, s.S)), 0);
  for (const auto& tk : s.tasks) {
    if (tk.kind == smkov::engine::DURATION) {
      w.has_dur_tasks = true;
    } else if (tk.state >= 0 && tk.state < s.S) {
      ++non_dur_tasks[static_cast<std::size_t>(tk.state)];
    }
  }
  int max_red_ch = 1;
  for (int i = 0; i < s.S; ++i) {
    if (s.st[i].empty || s.st[i].scalar)
      continue;
    const int ch =
        static_cast<int>(s.st[i].exits.size()) + non_dur_tasks[static_cast<std::size_t>(i)];
    if (ch > max_red_ch)
      max_red_ch = ch;
  }
  w.max_red_channels_2d = std::min(8, max_red_ch);
  const CohortTopology topo = detect_cohort_topology(s);
  w.cohort_eligible = topo.eligible;
  w.n_cohort_states = topo.n_cohort;
  w.n_down_states = topo.n_down;

  w.gpu_eligible = collect_kernel_factors(s, reg, tables, w.ineligible_reason);
  if (!w.gpu_eligible)
    return w;

  // Estimate unique table bytes, inline IR complexity, and per-individual output bytes.
  w.table_bytes = tables.double_count() * sizeof(double);
  w.ir_ops = tables.ir_ops;

  const std::size_t T = static_cast<std::size_t>(s.R) + 1u;
  std::size_t out_doubles = 0;
  for (int type = 0; type < 5; ++type) {
    if (!(s.rec_mask & (1 << type)))
      continue;
    out_doubles +=
        T * static_cast<std::size_t>(s.S) * (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
  }
  out_doubles += static_cast<std::size_t>(s.R) * static_cast<std::size_t>(s.n_stream);
  out_doubles += static_cast<std::size_t>(s.n_terminal);
  w.per_ind_output_bytes = out_doubles * sizeof(double);

  auto bucket_u64 = [](std::uint64_t v) -> std::uint64_t {
    if (v == 0)
      return 0;
    std::uint64_t b = 16;
    while (b < v && b < (1ULL << 40))
      b <<= 1;
    return b;
  };
  std::ostringstream sig;
  sig << s.S << ":" << s.Wt << ":" << s.Kr << ":" << s.has_tail << ":" << w.shared_states << ":"
      << s.rec_mask << ":" << s.exits.size() << ":" << s.tasks.size() << ":" << s.n_stream << ":"
      << s.n_terminal << ":ir" << bucket_u64(static_cast<std::uint64_t>(std::max(0, w.ir_ops)))
      << ":tb" << bucket_u64(static_cast<std::uint64_t>(w.table_bytes / 1024u)) << ":x"
      << tables.uses_xgb << ":u" << tables.uses_table << ":f" << w.cpu_fft_volterra << ":c"
      << w.cohort_eligible;
  for (int i = 0; i < s.S; ++i) {
    sig << "," << s.st[i].empty << s.st[i].scalar << s.st[i].has_point << s.st[i].incoming
        << s.st[i].exits.size();
  }
  for (const auto& vw : s.views) {
    sig << ";v" << vw.has_coeffs;
  }
  w.structure_hash = fnv1a_64(sig.str());
  return w;
}

}  // namespace detail

// Inspect a Solver and produce its WorkloadShape for the automatic planner.
inline WorkloadShape inspect_workload(const smkov::Solver& s,
                                      const IrRegistry* reg = &global_ir_registry()) {
  detail::KernelFactorData tables;
  return detail::inspect_workload(s, reg, tables);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_KERNEL_WORKLOAD_H
