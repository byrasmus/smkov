// smkov GPU hardware-adaptive execution planner.
//
// Automatically chooses between CPU, GPU 1D (coalesced SoA, one work-item per
// individual) and GPU 2D Cooperative (one work-group per individual, lanes
// cooperating across duration cells in __local memory), plus VRAM-safe batch
// chunking and hardware-aligned work-group geometry.
//
// Adapts to any host CPU (thread count and SIMD width) and any OpenCL FP64 GPU
// (NVIDIA, AMD, Intel, Apple, datacenter or consumer), with a thread-safe
// calibration cache that records observed CPU vs GPU timings per hardware and
// workload bucket.

#ifndef SMKOV_GPU_PLANNER_H
#define SMKOV_GPU_PLANNER_H

#include <smkov/gpu/planner_types.h>

namespace smkov {
namespace gpu {

namespace detail {

inline std::size_t round_up_multiple(std::size_t v, std::size_t mult) {
  if (mult <= 1)
    return v;
  return ((v + mult - 1) / mult) * mult;
}

inline std::size_t choose_local_size_1d(const DeviceInfo& dev, int B) {
  const std::size_t sg = std::max<std::size_t>(1, dev.subgroup_width);
  // Target 128 work-items per group for balanced register headroom across vendors.
  std::size_t target = 128;
  if (static_cast<std::size_t>(B) < target) {
    target = std::max(sg, round_up_multiple(static_cast<std::size_t>(B), sg));
  }
  target = std::min(target, dev.max_work_group_size);
  if (target >= sg)
    target = (target / sg) * sg;
  return std::max<std::size_t>(1, target);
}

inline std::size_t choose_local_size_2d(const DeviceInfo& dev, int Kr) {
  const std::size_t sg = std::max<std::size_t>(1, dev.subgroup_width);
  // Power-of-two work-group size for clean tree reduction in __local memory.
  std::size_t target = sg;
  while (target * 2 <= static_cast<std::size_t>(Kr) && target * 2 <= 256 &&
         target * 2 <= dev.max_work_group_size) {
    target *= 2;
  }
  // Ensure local memory fits reduction scratch (up to 4 doubles per lane).
  while (target > sg && target * 4 * sizeof(double) > dev.local_mem_bytes) {
    target /= 2;
  }
  return std::max<std::size_t>(1, std::min(target, dev.max_work_group_size));
}

inline std::size_t cohort_scratch_reals_per_ind(const WorkloadShape& w) {
  const std::size_t N = static_cast<std::size_t>(std::max(1, w.N));
  const std::size_t rec = static_cast<std::size_t>(std::max(1, w.rec_every));
  const std::size_t R = std::max<std::size_t>(1, (N + rec - 1u) / rec);
  const std::size_t nc = static_cast<std::size_t>(std::max(1, w.n_cohort_states));
  const std::size_t nd = static_cast<std::size_t>(std::max(0, w.n_down_states));
  std::size_t reals = 2u * nc * N;  // next0, next1
  if (w.rec_mask & (1 | 2 | 8 | 16))
    reals += nc * R * N;  // cohort_mass
  if ((w.rec_mask & (1 | 2 | 16)) && nd > 0)
    reals += nd * R * N;  // cohort_down
  if (w.n_stream > 0)
    reals += static_cast<std::size_t>(w.n_stream) * R * N;
  if (w.n_terminal > 0)
    reals += static_cast<std::size_t>(w.n_terminal) * N;
  return reals;
}

inline int compute_vram_safe_chunk(const DeviceInfo& dev, const WorkloadShape& w, LaunchMode mode,
                                   int max_chunk_override = 0,
                                   Precision prec = Precision::Float64) {
  const std::size_t elem_sz = (prec == Precision::Float32) ? sizeof(float) : sizeof(double);
  const std::size_t out_bytes =
      (prec == Precision::Float32) ? (w.per_ind_output_bytes / 2u) : w.per_ind_output_bytes;
  const std::size_t tab_bytes = (prec == Precision::Float32) ? (w.table_bytes / 2u) : w.table_bytes;

  std::size_t scratch_per_ind = 0;
  std::size_t largest_scratch_buf = 64;
  if (mode == LaunchMode::GpuCohort) {
    const std::size_t N = static_cast<std::size_t>(std::max(1, w.N));
    const std::size_t rec = static_cast<std::size_t>(std::max(1, w.rec_every));
    const std::size_t R = std::max<std::size_t>(1, (N + rec - 1u) / rec);
    const std::size_t nc = static_cast<std::size_t>(std::max(1, w.n_cohort_states));
    const std::size_t nd = static_cast<std::size_t>(std::max(0, w.n_down_states));
    scratch_per_ind = cohort_scratch_reals_per_ind(w) * elem_sz;
    const std::size_t b_next = nc * N * elem_sz;
    const std::size_t b_mass = (w.rec_mask & (1 | 2 | 8 | 16)) ? (nc * R * N * elem_sz) : 0;
    const std::size_t b_down = ((w.rec_mask & (1 | 2 | 16)) && nd > 0) ? (nd * R * N * elem_sz) : 0;
    const std::size_t b_strm =
        (w.n_stream > 0) ? (static_cast<std::size_t>(w.n_stream) * R * N * elem_sz) : 0;
    const std::size_t b_term =
        (w.n_terminal > 0) ? (static_cast<std::size_t>(w.n_terminal) * N * elem_sz) : 0;
    largest_scratch_buf = std::max({b_next, b_mass, b_down, b_strm, b_term, std::size_t(64)});
  } else {
    const std::size_t dens_mult =
        (mode == LaunchMode::Gpu2DCoop) ? 2u : 1u;  // 2D uses ping-pong buffers
    scratch_per_ind = static_cast<std::size_t>(w.n_dens_states) * static_cast<std::size_t>(w.Wt) *
                      elem_sz * dens_mult;
    largest_scratch_buf = std::max(scratch_per_ind, std::size_t(64));
  }
  const std::size_t init_per_ind = static_cast<std::size_t>(w.S) * elem_sz;
  const std::size_t per_ind = std::max<std::size_t>(64, scratch_per_ind + init_per_ind + out_bytes);

  // Keep total GPU footprint <= 70% of VRAM and each single allocation <= 80% of max_mem_alloc_bytes.
  const std::uint64_t budget_total =
      static_cast<std::uint64_t>(static_cast<double>(dev.global_mem_bytes) * 0.70);
  const std::uint64_t usable =
      (budget_total > tab_bytes + (16ULL << 20)) ? (budget_total - tab_bytes) : (budget_total / 2);
  std::size_t by_total = static_cast<std::size_t>(usable / per_ind);

  const std::size_t largest_per_ind = std::max({largest_scratch_buf, out_bytes, std::size_t(64)});
  const std::uint64_t max_alloc =
      static_cast<std::uint64_t>(static_cast<double>(dev.max_mem_alloc_bytes) * 0.80);
  std::size_t by_alloc = static_cast<std::size_t>(max_alloc / largest_per_ind);

  int chunk = static_cast<int>(
      std::min<std::size_t>(static_cast<std::size_t>(w.B), std::min(by_total, by_alloc)));
  // Multi-chunk solves double-buffer device output slots to overlap D2H transfers
  // with the next chunk's kernel; keep both slots within the 70% VRAM budget.
  if (chunk < w.B && out_bytes > 0) {
    const std::size_t per_ind_db =
        std::max<std::size_t>(64, scratch_per_ind + init_per_ind + 2u * out_bytes);
    const std::size_t by_total_db = static_cast<std::size_t>(usable / per_ind_db);
    chunk = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(w.B), std::min(by_total_db, by_alloc)));
  }
  // Scale cohort chunk cap with GPU size (8192 on consumer GPUs, up to 65536 on datacenter GPUs).
  const int cohort_cap =
      std::min<int>(65536, std::max<int>(8192, static_cast<int>(dev.compute_units) * 256));
  if (mode == LaunchMode::GpuCohort && chunk > cohort_cap)
    chunk = cohort_cap;
  if (chunk < 1)
    chunk = 1;
  if (max_chunk_override > 0 && max_chunk_override < chunk)
    chunk = max_chunk_override;
  return chunk;
}

}  // namespace detail

// Select the optimal execution plan (CPU vs GPU 1D vs GPU 2D Cooperative vs
// GPU Cohort-Parallel, work-group geometry, precision, and VRAM chunking).
inline ExecutionPlan choose_plan(const HostInfo& host, const DeviceInfo* gpu,
                                 const WorkloadShape& w,
                                 DevicePreference pref = DevicePreference::Auto,
                                 bool force_1d = false, bool force_2d = false,
                                 int max_chunk_override = 0,
                                 const PlanCache* cache = &global_plan_cache(),
                                 Precision prec = Precision::Float64, bool force_cohort = false) {
  ExecutionPlan plan;
  plan.precision = prec;
  plan.chunk_B = std::max(1, w.B);

  // Estimate floating-point work per individual, split between state PDE
  // evolution and cashflow task folding. When all individuals share identical
  // exit hazards and initial masses, CPU solves the state PDE once while GPU
  // still evaluates one work-item per individual.
  const double avg_cells =
      (w.n_dens_states > 0)
          ? (0.5 * static_cast<double>(std::min(w.N, w.Kr)) + (w.has_tail ? 1.0 : 0.0))
          : 1.0;
  const double state_ops_per_cell = 24.0 + 18.0 * static_cast<double>(std::max(1, w.n_exits)) +
                                    2.0 * static_cast<double>(w.ir_ops);
  const double task_ops_per_cell = 10.0 * static_cast<double>(w.n_tasks);
  const double active_cells = static_cast<double>(std::max(1, w.n_dens_states)) * avg_cells;
  const double state_ops_per_ind =
      static_cast<double>(w.N) *
      (active_cells * state_ops_per_cell + 40.0 * static_cast<double>(std::max(1, w.S)));
  const double task_ops_per_ind = static_cast<double>(w.N) * (active_cells * task_ops_per_cell);
  const double ops_per_ind = state_ops_per_ind + task_ops_per_ind;
  const double total_gflops = (static_cast<double>(w.B) * ops_per_ind) * 1e-9;
  const double cpu_state_individuals = w.shared_states ? 1.0 : static_cast<double>(w.B);
  // When CPU uses exact O(N log^2 N) FFT Volterra, scale CPU state ops down from O(N * Kr).
  double fft_factor = 1.0;
  if (w.cpu_fft_volterra && avg_cells > 16.0) {
    const double lg = std::log2(static_cast<double>(std::max(2, w.N)));
    fft_factor = std::min(1.0, (2.0 * lg * lg) / avg_cells);
  }
  const double cpu_total_gflops = (cpu_state_individuals * state_ops_per_ind * fft_factor +
                                   static_cast<double>(w.B) * task_ops_per_ind * fft_factor) *
                                  1e-9;

  // CPU predicted time (ms): compute + L2/RAM sweep + thread overhead.
  // Small-state models execute in fused SIMD row/point lanes on wide-vector CPUs.
  const double cpu_lane_boost = (host.simd_doubles >= 4 && w.S <= 8) ? 1.35 : 1.0;
  const double cpu_compute_ms =
      (cpu_total_gflops / std::max(1.0, host.est_cpu_fp64_gflops * cpu_lane_boost)) * 1e3;
  const double cpu_mem_gb =
      (static_cast<double>(w.B) * static_cast<double>(w.per_ind_output_bytes)) * 1e-9;
  plan.predicted_cpu_ms = 0.05 + cpu_compute_ms + (cpu_mem_gb / 25.0) * 1e3;

  if (pref == DevicePreference::Cpu) {
    plan.mode = LaunchMode::Cpu;
    plan.reason = "cpu: explicitly requested";
    return plan;
  }
  if (!w.gpu_eligible) {
    plan.mode = LaunchMode::Cpu;
    plan.reason = "cpu: " + (w.ineligible_reason.empty() ? "model requires host callbacks"
                                                         : w.ineligible_reason);
    return plan;
  }
  if (gpu == nullptr || !gpu->supports(prec)) {
    plan.mode = LaunchMode::Cpu;
    if (gpu == nullptr) {
      plan.reason = (prec == Precision::Float32) ? "cpu: no OpenCL GPU available"
                                                 : "cpu: no FP64 GPU available";
    } else {
      const std::string& why =
          (prec == Precision::Float32) ? gpu->fp32_unavailable_reason : gpu->unavailable_reason;
      plan.reason = "cpu: GPU unavailable (" +
                    (why.empty() ? std::string("unsupported precision") : why) + ")";
    }
    return plan;
  }

  // Packed read-only tables must fit within a single GPU allocation and total VRAM budget.
  const std::size_t tab_bytes = (prec == Precision::Float32) ? (w.table_bytes / 2u) : w.table_bytes;
  if (gpu->max_mem_alloc_bytes > 0) {
    const std::uint64_t max_alloc =
        static_cast<std::uint64_t>(static_cast<double>(gpu->max_mem_alloc_bytes) * 0.80);
    if (tab_bytes > max_alloc) {
      plan.mode = LaunchMode::Cpu;
      plan.reason = "cpu: packed tables exceed GPU max allocation";
      return plan;
    }
  }
  if (gpu->global_mem_bytes > 0) {
    const std::uint64_t budget_total =
        static_cast<std::uint64_t>(static_cast<double>(gpu->global_mem_bytes) * 0.70);
    if (tab_bytes > budget_total) {
      plan.mode = LaunchMode::Cpu;
      plan.reason = "cpu: packed tables exceed GPU memory budget";
      return plan;
    }
  }

  // Decide between GPU Cohort-Parallel, GPU 1D (coalesced SoA), and GPU 2D Cooperative.
  const std::size_t cus = std::max<std::size_t>(1, gpu->compute_units);
  const std::size_t sg = std::max<std::size_t>(1, gpu->subgroup_width);
  const std::size_t elem_sz = (prec == Precision::Float32) ? sizeof(float) : sizeof(double);
  const std::size_t static_lmem =
      static_local_mem_2d_bytes(w.S, w.n_tasks, w.has_dur_tasks, elem_sz);
  const std::size_t red_ch = static_cast<std::size_t>(std::max(1, w.max_red_channels_2d));
  const bool can_2d =
      (w.n_dens_states > 0 && static_lmem + sg * red_ch * elem_sz <= gpu->local_mem_bytes);
  const bool can_cohort = w.cohort_eligible;
  const bool underfills_1d = (static_cast<std::size_t>(w.B) < 2u * cus * sg) && (w.B <= 4096);
  // Cohort-parallel breaks the N*Kr serial chain into N independent cohorts per
  // individual with zero warp divergence and register-resident mass, provided
  // Kr is not much smaller than N (which would inflate total cell work).
  const bool cohort_good = can_cohort && w.N >= 32 && (w.Kr * 2 >= w.N) && w.n_cohort_states <= 4;

  LaunchMode gpu_mode = LaunchMode::Gpu1D;
  if (force_cohort && can_cohort) {
    gpu_mode = LaunchMode::GpuCohort;
  } else if (force_2d && can_2d) {
    gpu_mode = LaunchMode::Gpu2DCoop;
  } else if (!force_1d && !force_2d && cohort_good) {
    gpu_mode = LaunchMode::GpuCohort;
  } else if (!force_1d && can_2d && underfills_1d && w.Kr >= 64) {
    gpu_mode = LaunchMode::Gpu2DCoop;
  }

  const std::size_t local_sz = (gpu_mode == LaunchMode::Gpu2DCoop)
                                   ? detail::choose_local_size_2d(*gpu, w.Kr)
                                   : detail::choose_local_size_1d(*gpu, w.B);
  const int chunk_B = detail::compute_vram_safe_chunk(*gpu, w, gpu_mode, max_chunk_override, prec);

  // GPU predicted time (ms): transfer over PCIe (~12 GB/s) + launch overhead +
  // occupancy-adjusted compute in the selected precision.
  const double prec_scale = (prec == Precision::Float32) ? 0.5 : 1.0;
  const double xfer_gb = prec_scale *
                         (static_cast<double>(w.table_bytes) +
                          static_cast<double>(w.B) *
                              static_cast<double>(w.per_ind_output_bytes + w.S * sizeof(double))) *
                         1e-9;
  const double xfer_ms = (xfer_gb / 12.0) * 1e3;
  const double active_groups =
      (gpu_mode == LaunchMode::GpuCohort)
          ? std::ceil((static_cast<double>(chunk_B) * static_cast<double>(w.N)) /
                      static_cast<double>(local_sz))
      : (gpu_mode == LaunchMode::Gpu2DCoop)
          ? static_cast<double>(chunk_B)
          : std::ceil(static_cast<double>(chunk_B) / static_cast<double>(local_sz));
  const double occupancy = std::min(1.0, active_groups / (4.0 * static_cast<double>(cus)));
  const double peak_gflops = gpu->est_gflops(prec);
  // Cohort mode eliminates global density traffic and serial chain stalls (~4x
  // higher effective utilization). Consumer GPUs with 1:32/1:64 FP64 incur
  // higher transcendental and issue-slot stalls in double precision.
  const bool consumer_fp64 = (prec == Precision::Float64 && gpu->fp64_tier != Fp64Tier::Datacenter);
  const double mode_eff = (gpu_mode == LaunchMode::GpuCohort) ? (consumer_fp64 ? 0.30 : 0.65)
                                                              : (consumer_fp64 ? 0.15 : 0.25);
  double gpu_compute_ms = 0.0;
  if (prec == Precision::Mixed && w.ir_ops > 0) {
    // Mixed precision runs IR/NN/polynomial ops in full-rate FP32 and state/PV ops in FP64.
    const double ir_per_ind =
        static_cast<double>(w.N) * active_cells * 2.0 * static_cast<double>(w.ir_ops);
    const double ir_gflops = (static_cast<double>(w.B) * ir_per_ind) * 1e-9;
    const double fp64_gflops = std::max(0.0, total_gflops - ir_gflops);
    const double eff_f32 =
        std::max(1.0, gpu->est_gflops(Precision::Float32) * mode_eff * std::max(0.15, occupancy));
    const double eff_f64 =
        std::max(1.0, gpu->est_gflops(Precision::Float64) * mode_eff * std::max(0.15, occupancy));
    gpu_compute_ms = (ir_gflops / eff_f32 + fp64_gflops / eff_f64) * 1e3;
  } else {
    const double eff_gpu_gflops = std::max(1.0, peak_gflops * mode_eff * std::max(0.15, occupancy));
    gpu_compute_ms = (total_gflops / eff_gpu_gflops) * 1e3;
  }
  const int n_chunks = (w.B + chunk_B - 1) / chunk_B;
  plan.predicted_gpu_ms = 0.25 * n_chunks + xfer_ms + gpu_compute_ms;

  plan.device_index = gpu->index;
  plan.chunk_B = chunk_B;
  plan.local_size = local_sz;

  if (pref == DevicePreference::Gpu) {
    plan.mode = gpu_mode;
    plan.reason = std::string(launch_mode_label(gpu_mode)) + " (" + precision_label(prec) +
                  "): explicitly requested on " + gpu->name;
    return plan;
  }

  // Consult calibration cache for this hardware + precision + workload shape + thread count.
  if (cache != nullptr) {
    CalibrationEntry cal;
    const std::string key = PlanCache::make_key(gpu->fingerprint(), w.structure_hash, w.B, w.N,
                                                w.Kr, prec, host.cpu_threads);
    if (cache->lookup(key, cal)) {
      if (cal.has_cpu && cal.has_gpu) {
        if (cal.gpu_ms * 1.05 < cal.cpu_ms) {
          LaunchMode cached_mode = cal.best_gpu_mode;
          if (cached_mode == LaunchMode::GpuCohort && !(can_cohort && cohort_good)) {
            cached_mode = gpu_mode;
          } else if (cached_mode == LaunchMode::Gpu2DCoop && !can_2d) {
            cached_mode = gpu_mode;
          }
          plan.mode = force_cohort && can_cohort
                          ? LaunchMode::GpuCohort
                          : (force_1d ? LaunchMode::Gpu1D
                                      : (force_2d && can_2d ? LaunchMode::Gpu2DCoop : cached_mode));
          plan.local_size = (plan.mode == LaunchMode::Gpu2DCoop)
                                ? detail::choose_local_size_2d(*gpu, w.Kr)
                                : detail::choose_local_size_1d(*gpu, w.B);
          plan.chunk_B =
              detail::compute_vram_safe_chunk(*gpu, w, plan.mode, max_chunk_override, prec);
          plan.reason = std::string(launch_mode_label(plan.mode)) + " (" + precision_label(prec) +
                        "): calibrated winner on " + gpu->name;
        } else {
          plan.mode = LaunchMode::Cpu;
          plan.device_index = -1;
          plan.reason = "cpu: calibrated winner over " + gpu->name;
        }
        return plan;
      }
      if (cal.has_cpu && !cal.has_gpu) {
        // Skip GPU probe for sub-1.5ms CPU solves, shared-state batches (solved
        // once on CPU), and workloads where the analytical model predicts a slow
        // consumer FP64 GPU.
        const bool worth_probing = cal.cpu_ms >= 1.5 && !w.shared_states &&
                                   (plan.predicted_gpu_ms < plan.predicted_cpu_ms * 2.5 ||
                                    (cal.cpu_ms >= 25.0 && !consumer_fp64));
        if (worth_probing) {
          plan.mode = gpu_mode;
          plan.reason = std::string(launch_mode_label(gpu_mode)) + " (" + precision_label(prec) +
                        "): calibrating against CPU on " + gpu->name;
        } else {
          plan.mode = LaunchMode::Cpu;
          plan.device_index = -1;
          plan.reason = w.shared_states ? "cpu: shared-state group solved once on CPU"
                                        : "cpu: CPU predicted faster than " + gpu->name +
                                              "; skipping GPU probe";
        }
        return plan;
      }
      if (!cal.has_cpu && cal.has_gpu) {
        plan.mode = LaunchMode::Cpu;
        plan.device_index = -1;
        plan.reason = "cpu: calibrating against " + gpu->name;
        return plan;
      }
    }
  }

  // Analytical Auto decision: pick GPU when predicted time beats CPU by >= 15% margin.
  if (plan.predicted_gpu_ms * 1.15 < plan.predicted_cpu_ms) {
    plan.mode = gpu_mode;
    plan.reason = std::string(launch_mode_label(gpu_mode)) + " (" + precision_label(prec) +
                  "): " + std::to_string(gpu->compute_units) + " CUs (" +
                  (prec == Precision::Float32 ? "fp32" : fp64_tier_label(gpu->fp64_tier)) +
                  ", local=" + std::to_string(local_sz) + ", chunk=" + std::to_string(chunk_B) +
                  ") beats " + std::to_string(host.cpu_threads) + "-thread CPU";
  } else {
    plan.mode = LaunchMode::Cpu;
    plan.device_index = -1;
    plan.reason = "cpu: " + std::to_string(host.cpu_threads) + "-thread CPU beats " + gpu->name +
                  " (" + (prec == Precision::Float32 ? "fp32" : fp64_tier_label(gpu->fp64_tier)) +
                  ") for B=" + std::to_string(w.B) + ", N=" + std::to_string(w.N);
  }
  return plan;
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_PLANNER_H
