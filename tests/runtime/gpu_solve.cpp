// Standalone C++17 verification and benchmark for smkov's optional GPU engine.
//
// Builds without any GPU SDK or R runtime:
//   cmake -S . -B build-gpu -DSMKOV_BUILD_GPU_EXAMPLES=ON
//   cmake --build build-gpu && ctest --test-dir build-gpu
//
// Verifies strict IEEE-754 FP64 equivalence (< 1e-12 relative error) against
// smkov::Solver across three distinct models (point-only annuity, cyclic
// scalar Markov, and duration-dependent semi-Markov with tail limit and
// cashflows) in GPU 1D (coalesced SoA), GPU 2D Cooperative, VRAM-chunked,
// and transparent CPU-fallback modes, plus cross-vendor auto-planner tests.

#include <smkov/cpu/solver.h>
#include <smkov/glm/opencl.h>
#include <smkov/gpu/gpu.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <class V>
double max_rel_diff(const V& a, const V& b) {
  if (a.size() != b.size())
    return 1.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    const double diff = std::fabs(a[i] - b[i]);
    const double scale = std::max(1.0, std::max(std::fabs(a[i]), std::fabs(b[i])));
    worst = std::max(worst, diff / scale);
  }
  return worst;
}

template <class V>
double max_scale_diff(const V& a, const V& b) {
  if (a.size() != b.size())
    return 1.0;
  double scale = 1.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    scale = std::max(scale, std::max(std::fabs(a[i]), std::fabs(b[i])));
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / scale);
  }
  return worst;
}

double compare_solvers(const smkov::Solver& ref, const smkov::Solver& got) {
  double worst = 0.0;
  for (int type = 0; type < 5; ++type) {
    if (ref.rec_mask & (1 << type))
      worst = std::max(worst, max_rel_diff(ref.rec[type], got.rec[type]));
  }
  worst = std::max(worst, max_rel_diff(ref.stream_rec, got.stream_rec));
  worst = std::max(worst, max_rel_diff(ref.terminal, got.terminal));
  return worst;
}

double compare_solvers_scale(const smkov::Solver& ref, const smkov::Solver& got) {
  double worst = 0.0;
  for (int type = 0; type < 5; ++type) {
    if (ref.rec_mask & (1 << type))
      worst = std::max(worst, max_scale_diff(ref.rec[type], got.rec[type]));
  }
  worst = std::max(worst, max_scale_diff(ref.stream_rec, got.stream_rec));
  worst = std::max(worst, max_scale_diff(ref.terminal, got.terminal));
  return worst;
}

smkov::FactorSpec table_factor(const std::vector<double>& v, long sb, long sn, long sk) {
  smkov::FactorSpec f;
  f.v = v.data();
  f.len = v.size();
  f.sb = sb;
  f.sn = sn;
  f.sk = sk;
  return f;
}

smkov::ExprSpec single_table(const std::vector<double>& v, long sb, long sn, long sk) {
  smkov::ExprSpec e;
  e.terms.push_back({table_factor(v, sb, sn, sk)});
  return e;
}

void assert_true(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void check_packed_table_layout() {
  const std::vector<double> shared_rate{0.1, 0.2, 0.3};
  const std::vector<double> other_rate{0.4};
  const double initial[] = {1.0, 0.0, 0.0};
  smkov::ModelSpec spec;
  spec.B = 1;
  spec.S = 3;
  spec.Wt = 1;
  spec.Kr = 1;
  spec.N = 3;
  spec.h = 1.0;
  spec.whole = true;
  spec.point_init = initial;
  spec.point_init_len = 3;
  spec.states.resize(3);
  spec.states[0].has_point = true;
  spec.states[0].exits.push_back(
      {1, single_table(shared_rate, 0, 0, 0), single_table(shared_rate, 0, 1, 0)});
  spec.states[1].incoming = true;
  spec.states[1].exits.push_back({2, single_table(other_rate, 0, 0, 0), {}});
  spec.states[2].incoming = true;
  const smkov::Solver solver(spec);
  const auto shape = smkov::gpu::inspect_workload(solver);
  const auto kernel = smkov::gpu::generate_opencl_kernel(solver, smkov::gpu::LaunchMode::Gpu1D);
  const auto& packed = kernel.packed;
  assert_true(shape.gpu_eligible && shape.table_bytes == 4 * sizeof(double),
              "planner counts the largest extent of a shared table just once");
  assert_true(packed.tables == std::vector<double>({0.1, 0.2, 0.3, 0.4}) &&
                  packed.table_offset.at(shared_rate.data()) == 0 &&
                  packed.table_offset.at(other_rate.data()) == 3,
              "OpenCL tables preserve first-use order when a later use grows a shared table");
}

void parameter_hazard(double, const double*, int size, const double*, const double* par,
                      double* out) {
  std::fill_n(out, size, par[0] < 0.0 ? par[1] : par[0]);
}

void check_parameter_specific_ir() {
  const double shared[] = {0.1};
  const double override[] = {-1.0, 0.3};
  const double other_shared[] = {0.4};
  const double initial[] = {1.0, 0.0};
  const double zero = 0.0;
  smkov::gpu::IrRegistry registry;
  for (const double* params : {static_cast<const double*>(nullptr), override}) {
    const bool specific = params != nullptr;
    smkov::gpu::GpuIrBinding binding;
    binding.out =
        binding.graph.add("leaf", {}, smkov::ir::missing_value(), specific ? "p[2]" : "p[1]");
    binding.par_off.emplace("p", 0);
    registry.register_fn(&parameter_hazard, std::move(binding), params);
  }

  const auto row = [&](const double* params, std::size_t extent) {
    smkov::FactorSpec factor;
    factor.fn = &parameter_hazard;
    factor.t = {&zero, 1, 0, 0, 0};
    factor.d = factor.t;
    factor.x = &zero;
    factor.x_len = 1;
    factor.par = params;
    factor.par_len = extent;
    return factor;
  };
  smkov::ExprSpec rate;
  rate.terms = {{row(shared, 1)}, {row(override, 2)}, {row(other_shared, 1)}};
  smkov::ModelSpec spec;
  spec.B = 1;
  spec.S = 2;
  spec.Wt = 1;
  spec.Kr = 1;
  spec.N = 2;
  spec.h = 1.0;
  spec.whole = true;
  spec.point_init = initial;
  spec.point_init_len = 2;
  spec.states.resize(2);
  spec.states[0].has_point = true;
  spec.states[0].exits.push_back({1, {}, rate});
  spec.states[1].incoming = true;
  const smkov::Solver solver(spec);

  const auto shape = smkov::gpu::inspect_workload(solver, &registry);
  const auto kernel = smkov::gpu::generate_opencl_kernel(solver, false, &registry);
  const auto& packed = kernel.packed;
  assert_true(shape.gpu_eligible && shape.ir_ops == 2 && packed.fn_id.size() == 2 &&
                  packed.fn_id.at({&parameter_hazard, nullptr}) == 0 &&
                  packed.fn_id.at({&parameter_hazard, override}) == 1 &&
                  packed.tables == std::vector<double>({0.0, 0.1, -1.0, 0.3, 0.4}) &&
                  kernel.source.find(" = par[1];") != std::string::npos,
              "OpenCL shares repeated IR and preserves a parameter-specific binding and extent");
}

void check_unavailable_device(smkov::gpu::Runner& runner) {
  using smkov::gpu::DevicePreference;
  using smkov::gpu::LaunchMode;
  smkov::ModelSpec spec;
  spec.B = 1;
  spec.S = 1;
  spec.Kr = 1;
  spec.Wt = 1;
  spec.N = 1;
  spec.h = 1.0;
  spec.whole = true;
  spec.rec_mask = 1;
  spec.states.resize(1);
  spec.states.front().has_point = true;
  const double initial_mass = 1.0;
  spec.point_init = &initial_mass;
  spec.point_init_len = 1;

  smkov::gpu::SolveOptions options;
  options.preference = DevicePreference::Gpu;
  options.device_index = std::numeric_limits<int>::max();
  options.cpu_threads = 1;
  options.allow_cpu_fallback = false;
  smkov::Solver strict(spec);
  bool rejected = false;
  try {
    runner.solve(strict, options);
  } catch (const smkov::error& error) {
    rejected = std::string(error.what()).find("GPU") != std::string::npos;
  }
  assert_true(rejected, "an unavailable GPU raises an error when CPU fallback is disabled");

  options.allow_cpu_fallback = true;
  smkov::Solver permissive(spec);
  const auto report = runner.solve(permissive, options);
  assert_true(report.executed_mode == LaunchMode::Cpu && report.fell_back_to_cpu &&
                  !report.fallback_reason.empty() &&
                  smkov::recorded(permissive, 0) == std::vector<double>({1.0, 1.0}),
              "an unavailable GPU falls back with a reason and correct occupancy");
}

void run_planner_unit_tests() {
  using namespace smkov::gpu;
  HostInfo host;
  host.cpu_threads = 16;
  host.simd_doubles = 4;
  host.est_cpu_fp64_gflops = 180.0;

  WorkloadShape big_semi;
  big_semi.B = 50000;
  big_semi.S = 3;
  big_semi.n_dens_states = 1;
  big_semi.Kr = 120;
  big_semi.Wt = 121;
  big_semi.N = 240;
  big_semi.rec_every = 12;
  big_semi.rec_mask = 1;
  big_semi.n_exits = 3;
  big_semi.n_tasks = 2;
  big_semi.has_tail = true;
  big_semi.table_bytes = 2ULL << 20;
  big_semi.per_ind_output_bytes = 21 * 3 * sizeof(double);

  // A laptop or workstation GPU whose name contains that of a datacenter GPU has slow
  // float64. Taking it for one sends small solves to the GPU.
  {
    const auto fast = [](Vendor vendor, const char* name) {
      return smkov::gpu::detail::is_datacenter_fp64_gpu(vendor, name);
    };
    for (const char* name : {"NVIDIA A100-SXM4-80GB", "Tesla V100S-PCIE-32GB", "NVIDIA A30",
                             "Quadro GV100", "NVIDIA H100 80GB HBM3"})
      assert_true(fast(Vendor::Nvidia, name), "datacenter FP64 GPU is recognised");
    for (const char* name : {"Quadro P1000", "NVIDIA RTX A1000 Laptop GPU", "NVIDIA RTX A3000",
                             "Quadro K4000", "NVIDIA GeForce RTX 2060"})
      assert_true(!fast(Vendor::Nvidia, name), "workstation GPU is not a datacenter FP64 GPU");
    assert_true(fast(Vendor::Amd, "AMD Instinct MI300X") && fast(Vendor::Amd, "gfx90a"),
                "AMD datacenter GPUs are recognised");
  }

  // 1. NVIDIA H100 (datacenter FP64, warp 32, 80 GB) -> GPU 1D on large B
  DeviceInfo h100;
  h100.index = 0;
  h100.name = "NVIDIA H100 80GB HBM3";
  h100.vendor = Vendor::Nvidia;
  h100.device_type = cl::kDeviceTypeGpu;
  h100.compute_units = 132;
  h100.max_clock_mhz = 1830;
  h100.max_work_group_size = 1024;
  h100.local_mem_bytes = 49152;
  h100.global_mem_bytes = 80ULL << 30;
  h100.max_mem_alloc_bytes = 20ULL << 30;
  h100.available = true;
  h100.compiler_available = true;
  h100.subgroup_width = 32;
  h100.fp64_tier = Fp64Tier::Datacenter;
  h100.est_fp64_gflops = 30000.0;

  PlanCache empty_cache;
  ExecutionPlan p_h100 =
      choose_plan(host, &h100, big_semi, DevicePreference::Auto, false, false, 0, &empty_cache);
  assert_true(p_h100.mode == LaunchMode::Gpu1D, "H100 large B picks Gpu1D");
  assert_true(p_h100.local_size % 32 == 0, "H100 local_size aligned to warp 32");
  assert_true(p_h100.chunk_B == big_semi.B, "H100 80GB fits 50k in one chunk");

  // 2. Small B + large Kr on H100 -> picks GPU 2D Cooperative to saturate SMs
  WorkloadShape small_b_deep = big_semi;
  small_b_deep.B = 512;
  small_b_deep.Kr = 240;
  small_b_deep.Wt = 241;
  small_b_deep.N = 480;
  ExecutionPlan p_h100_2d =
      choose_plan(host, &h100, small_b_deep, DevicePreference::Auto, false, false, 0, &empty_cache);
  assert_true(p_h100_2d.mode == LaunchMode::Gpu2DCoop, "H100 small B + deep Kr picks Gpu2DCoop");

  // 3. AMD Instinct MI300X (wave64, 304 CUs, 192 GB) -> aligned to wavefront 64
  DeviceInfo mi300 = h100;
  mi300.name = "AMD Instinct MI300X";
  mi300.vendor = Vendor::Amd;
  mi300.compute_units = 304;
  mi300.subgroup_width = 64;
  mi300.global_mem_bytes = 192ULL << 30;
  mi300.max_mem_alloc_bytes = 64ULL << 30;
  mi300.est_fp64_gflops = 60000.0;
  ExecutionPlan p_mi300 =
      choose_plan(host, &mi300, big_semi, DevicePreference::Auto, false, false, 0, &empty_cache);
  assert_true(p_mi300.mode == LaunchMode::Gpu1D, "MI300X large B picks Gpu1D");
  assert_true(p_mi300.local_size % 64 == 0, "MI300X local_size aligned to wave64");

  // 4. Intel Data Center GPU Max 1550 (EU SIMD16) -> aligned to 16
  DeviceInfo intel_max = h100;
  intel_max.name = "Intel Data Center GPU Max 1550";
  intel_max.vendor = Vendor::Intel;
  intel_max.compute_units = 128;
  intel_max.subgroup_width = 16;
  intel_max.est_fp64_gflops = 20000.0;
  ExecutionPlan p_intel = choose_plan(host, &intel_max, big_semi, DevicePreference::Auto, false,
                                      false, 0, &empty_cache);
  assert_true(p_intel.mode == LaunchMode::Gpu1D, "Intel Max 1550 picks Gpu1D");
  assert_true(p_intel.local_size % 16 == 0, "Intel Max 1550 local_size aligned to 16");

  // 5. No-FP64 GPU (e.g. Apple Silicon without cl_khr_fp64) -> CPU in FP64, GPU in opt-in FP32
  DeviceInfo apple_no_fp64 = h100;
  apple_no_fp64.name = "Apple Silicon Max";
  apple_no_fp64.vendor = Vendor::Apple;
  apple_no_fp64.fp64_tier = Fp64Tier::None;
  apple_no_fp64.est_fp64_gflops = 0.0;
  apple_no_fp64.est_fp32_gflops = 10000.0;
  apple_no_fp64.unavailable_reason = "no IEEE-754 float64 (cl_khr_fp64)";
  ExecutionPlan p_apple = choose_plan(host, &apple_no_fp64, big_semi, DevicePreference::Auto, false,
                                      false, 0, &empty_cache);
  assert_true(p_apple.mode == LaunchMode::Cpu, "No-FP64 GPU selects CPU in FP64");
  ExecutionPlan p_apple_f32 = choose_plan(host, &apple_no_fp64, big_semi, DevicePreference::Auto,
                                          false, false, 0, &empty_cache, Precision::Float32);
  assert_true(p_apple_f32.mode != LaunchMode::Cpu && p_apple_f32.precision == Precision::Float32,
              "No-FP64 GPU unlocks GPU execution in opt-in FP32");

  // 5b. Cohort-eligible acyclic duration model selects GpuCohort automatically when Kr * 2 >= N
  WorkloadShape cohort_semi = big_semi;
  cohort_semi.cohort_eligible = true;
  cohort_semi.n_cohort_states = 1;
  cohort_semi.n_down_states = 1;
  ExecutionPlan p_coh =
      choose_plan(host, &h100, cohort_semi, DevicePreference::Auto, false, false, 0, &empty_cache);
  assert_true(p_coh.mode == LaunchMode::GpuCohort,
              "Acyclic duration model with Kr*2>=N picks GpuCohort");

  // 6. Low-VRAM 2 GB GPU with large full-density output -> chunks safely (< B)
  DeviceInfo low_vram = h100;
  low_vram.global_mem_bytes = 2ULL << 30;
  low_vram.max_mem_alloc_bytes = 512ULL << 20;
  WorkloadShape heavy_mem = big_semi;
  heavy_mem.B = 20000;
  heavy_mem.per_ind_output_bytes = 128ULL * 1024;  // 128 KB/ind -> 2.56 GB total
  ExecutionPlan p_chunk =
      choose_plan(host, &low_vram, heavy_mem, DevicePreference::Gpu, false, false, 0, &empty_cache);
  assert_true(p_chunk.chunk_B > 0 && p_chunk.chunk_B < heavy_mem.B,
              "Low-VRAM GPU chunks automatically");

  // 6b. Oversized read-only packed tables exceeding max_mem_alloc_bytes fall back cleanly to CPU
  WorkloadShape huge_tab = big_semi;
  huge_tab.table_bytes = low_vram.max_mem_alloc_bytes;  // > 80% of max_mem_alloc_bytes
  ExecutionPlan p_tab =
      choose_plan(host, &low_vram, huge_tab, DevicePreference::Gpu, false, false, 0, &empty_cache);
  assert_true(
      p_tab.mode == LaunchMode::Cpu && p_tab.reason.find("max allocation") != std::string::npos,
      "Packed tables exceeding GPU max allocation plan CPU");

  // 7. Calibration cache overrides analytical model (keyed by CPU thread count)
  PlanCache cal_cache;
  const std::string key =
      PlanCache::make_key(h100.fingerprint(), big_semi.structure_hash, big_semi.B, big_semi.N,
                          big_semi.Kr, Precision::Float64, host.cpu_threads);
  cal_cache.record_cpu(key, 8.0);
  cal_cache.record_gpu(key, LaunchMode::Gpu1D, 25.0);
  ExecutionPlan p_cal_cpu =
      choose_plan(host, &h100, big_semi, DevicePreference::Auto, false, false, 0, &cal_cache);
  assert_true(p_cal_cpu.mode == LaunchMode::Cpu, "Calibration cache picks measured CPU winner");

  // 7b. Single-threaded CPU calibration must not poison multi-threaded selection
  HostInfo host1 = host;
  host1.cpu_threads = 1;
  HostInfo host16 = host;
  host16.cpu_threads = 16;
  PlanCache th_cache;
  const std::string key_1t =
      PlanCache::make_key(h100.fingerprint(), big_semi.structure_hash, big_semi.B, big_semi.N,
                          big_semi.Kr, Precision::Float64, 1);
  th_cache.record_cpu(key_1t, 100.0);
  th_cache.record_gpu(key_1t, LaunchMode::Gpu1D, 20.0);
  ExecutionPlan p_1t =
      choose_plan(host1, &h100, big_semi, DevicePreference::Auto, false, false, 0, &th_cache);
  ExecutionPlan p_16t =
      choose_plan(host16, &h100, big_semi, DevicePreference::Auto, false, false, 0, &th_cache);
  assert_true(p_1t.mode == LaunchMode::Gpu1D, "1-thread key uses calibrated GPU winner");
  assert_true(p_16t.reason.find("calibrated") == std::string::npos,
              "16-thread key does not inherit 1-thread calibration");

  // 7c. Symmetric EMA + work-normalized timings across 4x (B, N) bucket
  {
    PlanCache norm_cache;
    const std::string k = PlanCache::make_key(h100.fingerprint(), big_semi.structure_hash, 513, 65,
                                              64, Precision::Float64, host.cpu_threads);
    // Same throughput per cell (10 ms at 513*65 vs 40 ms at 1024*128 -> both ~39.3 ms normalized).
    const double n_small = PlanCache::normalize_ms(10.0, 513, 65);
    const double n_large = PlanCache::normalize_ms(40.0, 1024, 128);
    assert_true(std::fabs(n_small - n_large) < 1.0,
                "normalize_ms aligns opposite ends of a 4x (B, N) bucket");
    // Symmetric EMA: noisy sequence [10, 30, 10, 30] yields identical estimate for CPU and GPU.
    for (double v : {10.0, 30.0, 10.0, 30.0}) {
      norm_cache.record_cpu(k, v);
      norm_cache.record_gpu(k, LaunchMode::Gpu1D, v);
    }
    CalibrationEntry ce;
    assert_true(norm_cache.lookup(k, ce) && std::fabs(ce.cpu_ms - ce.gpu_ms) < 1e-12,
                "record_cpu and record_gpu apply symmetric EMA without monotonic-min bias");
  }

  // 7d. Guard cached best_gpu_mode when cohort_good or can_2d no longer holds
  {
    WorkloadShape coh_ok = big_semi;
    coh_ok.cohort_eligible = true;
    coh_ok.n_cohort_states = 2;
    coh_ok.B = 4096;
    coh_ok.Kr = 400;
    coh_ok.N = 700;  // Kr * 2 = 800 >= 700 -> cohort_good == true
    PlanCache guard_cache;
    const std::string k_coh =
        PlanCache::make_key(h100.fingerprint(), coh_ok.structure_hash, coh_ok.B, coh_ok.N,
                            coh_ok.Kr, Precision::Float64, host.cpu_threads);
    guard_cache.record_cpu(k_coh, 100.0);
    guard_cache.record_gpu(k_coh, LaunchMode::GpuCohort, 10.0);
    // N = 1000 shares bucket 1024 with N = 700, but Kr * 2 = 800 < 1000 -> cohort_good == false!
    WorkloadShape coh_bad = coh_ok;
    coh_bad.N = 1000;
    ExecutionPlan p_guard =
        choose_plan(host, &h100, coh_bad, DevicePreference::Auto, false, false, 0, &guard_cache);
    assert_true(p_guard.mode != LaunchMode::GpuCohort,
                "cached GpuCohort is rejected when N > 2*Kr in same bucket");
    WorkloadShape coh_cyclic = coh_ok;
    coh_cyclic.cohort_eligible = false;
    ExecutionPlan p_cyc =
        choose_plan(host, &h100, coh_cyclic, DevicePreference::Auto, false, false, 0, &guard_cache);
    assert_true(p_cyc.mode != LaunchMode::GpuCohort,
                "cached GpuCohort is rejected when cohort_eligible is false");
  }

  // 8. Shared-state batch (solved once on CPU) stays on CPU even with a datacenter GPU
  WorkloadShape shared_semi = big_semi;
  shared_semi.shared_states = true;
  shared_semi.n_tasks = 0;
  ExecutionPlan p_shared_h100 =
      choose_plan(host, &h100, shared_semi, DevicePreference::Auto, false, false, 0, &empty_cache);
  assert_true(p_shared_h100.mode == LaunchMode::Cpu,
              "Shared-state batch stays on CPU even against H100");
  PlanCache shared_cal;
  const std::string shared_key =
      PlanCache::make_key(h100.fingerprint(), shared_semi.structure_hash, shared_semi.B,
                          shared_semi.N, shared_semi.Kr, Precision::Float64, host.cpu_threads);
  shared_cal.record_cpu(shared_key, 10.0);
  ExecutionPlan p_shared_probe =
      choose_plan(host, &h100, shared_semi, DevicePreference::Auto, false, false, 0, &shared_cal);
  assert_true(p_shared_probe.mode == LaunchMode::Cpu,
              "Shared-state batch skips GPU calibration probe");

  // 9. Consumer 1:32 FP64 GPU (e.g. RTX 2060) vs 12-thread AVX2+FMA CPU:
  //    stays on CPU in FP64 (including after CPU timing), uses GPU in opt-in FP32
  DeviceInfo rtx2060 = h100;
  rtx2060.name = "GeForce RTX 2060";
  rtx2060.compute_units = 30;
  rtx2060.max_clock_mhz = 1680;
  rtx2060.global_mem_bytes = 6ULL << 30;
  rtx2060.max_mem_alloc_bytes = 1536ULL << 20;
  rtx2060.fp64_tier = Fp64Tier::Consumer;
  rtx2060.est_fp64_gflops = 30.0 * 4.0 * 1.68;
  rtx2060.est_fp32_gflops = 30.0 * 128.0 * 1.68;
  HostInfo host12;
  host12.cpu_threads = 12;
  host12.simd_doubles = 4;
  host12.est_cpu_fp64_gflops = 10.6 * 4.0 * 3.5;
  WorkloadShape cov_8state = big_semi;
  cov_8state.B = 20000;
  cov_8state.S = 8;
  cov_8state.n_dens_states = 4;
  cov_8state.cohort_eligible = true;
  cov_8state.n_cohort_states = 4;
  ExecutionPlan p_rtx_f64 = choose_plan(host12, &rtx2060, cov_8state, DevicePreference::Auto, false,
                                        false, 0, &empty_cache, Precision::Float64);
  assert_true(p_rtx_f64.mode == LaunchMode::Cpu,
              "Consumer 1:32 FP64 RTX 2060 yields to 12-thread AVX2+FMA CPU in FP64");
  PlanCache rtx_cal;
  const std::string rtx_key =
      PlanCache::make_key(rtx2060.fingerprint(), cov_8state.structure_hash, cov_8state.B,
                          cov_8state.N, cov_8state.Kr, Precision::Float64, host12.cpu_threads);
  rtx_cal.record_cpu(rtx_key, 20.0);
  ExecutionPlan p_rtx_probe = choose_plan(host12, &rtx2060, cov_8state, DevicePreference::Auto,
                                          false, false, 0, &rtx_cal, Precision::Float64);
  assert_true(p_rtx_probe.mode == LaunchMode::Cpu,
              "Consumer 1:32 FP64 RTX 2060 skips slow GPU calibration probe");
  ExecutionPlan p_rtx_f32 = choose_plan(host12, &rtx2060, cov_8state, DevicePreference::Auto, false,
                                        false, 0, &empty_cache, Precision::Float32);
  assert_true(p_rtx_f32.mode != LaunchMode::Cpu, "Consumer RTX 2060 picks GPU in opt-in FP32");

  std::printf(
      "[PASS] Cross-vendor hardware planner unit tests "
      "(NVIDIA/AMD/Intel/Apple/Consumer/Shared/VRAM-chunk/Calibration)\n");
}

// Model 1: Point-only survival + annuity (B=2048, N=120)
void test_model1_point_annuity(smkov::gpu::Runner& runner) {
  const int B = 2048;
  const int S = 2;
  const int N = 120;
  const int rec_every = 12;
  const double h = 1.0 / 12.0;

  std::vector<double> mort(static_cast<std::size_t>(B) * N);
  std::vector<double> rate(N, 1200.0);
  std::vector<double> disc(N);
  std::vector<double> init0(static_cast<std::size_t>(B) * S, 0.0);
  for (int b = 0; b < B; ++b) {
    init0[static_cast<std::size_t>(b) * S + 0] = 1.0;
    const double age0 = 30.0 + 40.0 * (static_cast<double>(b) / static_cast<double>(B));
    for (int n = 0; n < N; ++n) {
      const double t = (n + 0.5) * h;
      mort[static_cast<std::size_t>(b) * N + n] = 0.002 * std::exp(0.08 * (age0 + t - 30.0));
    }
  }
  for (int n = 0; n < N; ++n)
    disc[n] = std::exp(-0.03 * (n + 0.5) * h);

  smkov::ModelSpec spec;
  spec.B = B;
  spec.S = S;
  spec.Wt = 1;
  spec.Kr = 1;
  spec.N = N;
  spec.h = h;
  spec.whole = true;
  spec.record_every = rec_every;
  spec.rec_mask = 1 | 4;  // state prob + point mass
  spec.point_init = init0.data();
  spec.point_init_len = init0.size();
  spec.init_sb = S;
  spec.init_ss = 1;

  spec.states.resize(S);
  spec.states[0].has_point = true;
  spec.states[0].incoming = false;
  smkov::ExitSpec ex;
  ex.target = 1;
  ex.point = single_table(mort, N, 1, 0);
  spec.states[0].exits.push_back(ex);
  spec.states[1].has_point = false;
  spec.states[1].incoming = true;

  smkov::TaskSpec tk;
  tk.kind = 0;  // STATE_RATE
  tk.state = 0;
  tk.point = single_table(rate, 0, 1, 0);
  spec.tasks.push_back(tk);

  smkov::AttachmentSpec att;
  att.task = 0;
  spec.atts.push_back(att);

  smkov::ViewSpec v_stream;
  v_stream.terminal = false;
  v_stream.sources = {{0}};
  smkov::ViewSpec v_pv;
  v_pv.terminal = true;
  v_pv.w_mid = single_table(disc, 0, 1, 0);
  v_pv.sources = {{0}};
  spec.views = {v_stream, v_pv};

  smkov::Solver s_cpu(spec), s_gpu(spec);
  smkov::gpu::SolveOptions opt_cpu;
  opt_cpu.preference = smkov::gpu::DevicePreference::Cpu;
  const auto r_cpu = runner.solve(s_cpu, opt_cpu);

  smkov::gpu::SolveOptions opt_gpu;
  opt_gpu.preference = smkov::gpu::DevicePreference::Gpu;
  opt_gpu.allow_cpu_fallback = false;
  const auto r_gpu = runner.solve(s_gpu, opt_gpu);

  const double err = compare_solvers(s_cpu, s_gpu);
  std::printf(
      "[Model 1: Point Annuity B=%d N=%d] CPU=%.2f ms | GPU-1D=%.2f ms (compile=%.2f h2d=%.2f "
      "kern=%.2f d2h=%.2f) | rel_err=%.2e\n",
      B, N, r_cpu.total_ms, r_gpu.total_ms, r_gpu.compile_ms, r_gpu.h2d_ms, r_gpu.kernel_ms,
      r_gpu.d2h_ms, err);
  assert_true(err < 1e-12, "Model 1 GPU 1D matches CPU within 1e-12");
}

// Model 2: 3-state cyclic scalar Markov (Healthy <-> Disabled -> Dead) with scheduled event
void test_model2_cyclic_markov(smkov::gpu::Runner& runner) {
  const int B = 1024;
  const int S = 3;
  const int N = 96;
  const int rec_every = 8;
  const double h = 1.0 / 12.0;

  std::vector<double> h_hd(static_cast<std::size_t>(B) * N), h_hx(static_cast<std::size_t>(B) * N);
  std::vector<double> h_dh(N), h_dx(static_cast<std::size_t>(B) * N);
  std::vector<double> prem(1, -1200.0), ben(1, 30000.0), lump(1, 100000.0), bonus(1, 5000.0);
  std::vector<double> disc_mid(N), disc_left(N);
  std::vector<double> init0(static_cast<std::size_t>(B) * S, 0.0);
  std::vector<int> ev_idx(B);

  for (int b = 0; b < B; ++b) {
    init0[static_cast<std::size_t>(b) * S + 0] = 0.9;
    init0[static_cast<std::size_t>(b) * S + 1] = 0.1;
    ev_idx[b] = (b % 3 == 0) ? -1 : (12 + (b % 70));
    const double shift = 0.001 * (b % 20);
    for (int n = 0; n < N; ++n) {
      const double t = (n + 0.5) * h;
      h_hd[static_cast<std::size_t>(b) * N + n] = 0.015 + shift + 0.001 * t;
      h_hx[static_cast<std::size_t>(b) * N + n] = 0.004 + 0.5 * shift + 0.0005 * t;
      h_dx[static_cast<std::size_t>(b) * N + n] = 0.03 + shift + 0.002 * t;
    }
  }
  for (int n = 0; n < N; ++n) {
    h_dh[n] = 0.08 + 0.002 * (n * h);
    disc_mid[n] = std::exp(-0.02 * (n + 0.5) * h);
    disc_left[n] = std::exp(-0.02 * n * h);
  }

  smkov::ModelSpec spec;
  spec.B = B;
  spec.S = S;
  spec.Wt = 1;
  spec.Kr = 1;
  spec.N = N;
  spec.h = h;
  spec.whole = true;
  spec.record_every = rec_every;
  spec.rec_mask = 1 | 2 | 4;  // state + marginal density + point mass
  spec.point_init = init0.data();
  spec.point_init_len = init0.size();
  spec.init_sb = S;
  spec.init_ss = 1;

  spec.states.resize(S);
  spec.states[0].has_point = true;
  spec.states[0].incoming = true;
  spec.states[0].exits.push_back({1, single_table(h_hd, N, 1, 0), single_table(h_hd, N, 1, 0)});
  spec.states[0].exits.push_back({2, single_table(h_hx, N, 1, 0), single_table(h_hx, N, 1, 0)});
  spec.states[1].has_point = true;
  spec.states[1].incoming = true;
  spec.states[1].exits.push_back({0, single_table(h_dh, 0, 1, 0), single_table(h_dh, 0, 1, 0)});
  spec.states[1].exits.push_back({2, single_table(h_dx, N, 1, 0), single_table(h_dx, N, 1, 0)});
  spec.states[2].has_point = false;
  spec.states[2].incoming = true;

  // Tasks: 0=healthy rate, 1=disabled rate, 2=death lump from healthy, 3=death lump from disabled, 4=scheduled bonus
  smkov::TaskSpec t0;
  t0.kind = 0;
  t0.state = 0;
  t0.grid = t0.point = t0.inflow = single_table(prem, 0, 0, 0);
  smkov::TaskSpec t1;
  t1.kind = 0;
  t1.state = 1;
  t1.grid = t1.point = t1.inflow = single_table(ben, 0, 0, 0);
  smkov::TaskSpec t2;
  t2.kind = 1;
  t2.state = 0;
  t2.exit = 1;
  t2.grid = t2.point = t2.chain = single_table(lump, 0, 0, 0);
  smkov::TaskSpec t3;
  t3.kind = 1;
  t3.state = 1;
  t3.exit = 3;
  t3.grid = t3.point = t3.chain = single_table(lump, 0, 0, 0);
  smkov::TaskSpec t4;
  t4.kind = 2;
  t4.state = 0;
  t4.grid = t4.point = single_table(bonus, 0, 0, 0);
  t4.ev_idx = ev_idx;
  spec.tasks = {t0, t1, t2, t3, t4};

  for (int i = 0; i < 5; ++i) {
    smkov::AttachmentSpec a;
    a.task = i;
    a.event = (i == 4);
    spec.atts.push_back(a);
  }
  smkov::ViewSpec v_pv;
  v_pv.terminal = true;
  v_pv.w_mid = single_table(disc_mid, 0, 1, 0);
  v_pv.w_left = single_table(disc_left, 0, 1, 0);
  v_pv.sources = {{0, 1, 2, 3, 4}};
  spec.views = {v_pv};

  smkov::Solver s_cpu(spec), s_gpu(spec);
  smkov::gpu::SolveOptions opt_cpu;
  opt_cpu.preference = smkov::gpu::DevicePreference::Cpu;
  const auto r_cpu = runner.solve(s_cpu, opt_cpu);

  smkov::gpu::SolveOptions opt_gpu;
  opt_gpu.preference = smkov::gpu::DevicePreference::Gpu;
  opt_gpu.allow_cpu_fallback = false;
  const auto r_gpu = runner.solve(s_gpu, opt_gpu);

  const double err = compare_solvers(s_cpu, s_gpu);
  std::printf(
      "[Model 2: Cyclic Scalar Markov B=%d N=%d] CPU=%.2f ms | GPU-1D=%.2f ms (kern=%.2f) | "
      "rel_err=%.2e\n",
      B, N, r_cpu.total_ms, r_gpu.total_ms, r_gpu.kernel_ms, err);
  assert_true(err < 1e-12, "Model 2 GPU 1D matches CPU within 1e-12");
}

// Model 3: Semi-Markov duration-dependent illness-death with tail limit,
// duration event, full density recording -> tests 1D, 2D Coop, Chunking, Fallback.
void test_model3_semimarkov_duration(smkov::gpu::Runner& runner) {
  const int B = 384;
  const int S = 3;
  const int Kr = 48;
  const int Wt = 49;
  const int N = 96;
  const int rec_every = 16;
  const double h = 1.0 / 12.0;

  std::vector<double> h_hd(static_cast<std::size_t>(B) * N);
  std::vector<double> h_hx(static_cast<std::size_t>(B) * N);
  std::vector<double> h_dx_base(static_cast<std::size_t>(B) * N);
  std::vector<double> h_dx_dur(Wt);
  std::vector<double> h_dh_dur(Wt);
  std::vector<double> pay_dis_dur(Wt);
  std::vector<double> pay_inflow(1, 24000.0), pay_lump(1, 50000.0), pay_dur_ev(1, 10000.0);
  std::vector<double> disc_mid(N), disc_left(N);
  std::vector<double> init0(static_cast<std::size_t>(B) * S, 0.0);
  std::vector<int> dur_cell(B), dur_trig(B, -1);

  for (int k = 0; k < Wt; ++k) {
    const double d = (k == Wt - 1) ? (Kr * h) : ((k + 0.5) * h);
    h_dx_dur[k] = 0.05 * std::exp(-0.4 * d);
    h_dh_dur[k] = 0.12 * std::exp(-0.6 * d);
    pay_dis_dur[k] = 24000.0 * (1.0 + 0.05 * d);
  }
  for (int b = 0; b < B; ++b) {
    init0[static_cast<std::size_t>(b) * S + 0] = 1.0;
    dur_cell[b] = 6 + (b % 24);
    const double age = 35.0 + 30.0 * (static_cast<double>(b) / static_cast<double>(B));
    for (int n = 0; n < N; ++n) {
      const double t = (n + 0.5) * h;
      h_hd[static_cast<std::size_t>(b) * N + n] = 0.02 + 0.0012 * (age + t - 35.0);
      h_hx[static_cast<std::size_t>(b) * N + n] = 0.005 + 0.0007 * (age + t - 35.0);
      h_dx_base[static_cast<std::size_t>(b) * N + n] = 0.015 + 0.001 * (age + t - 35.0);
    }
  }
  for (int n = 0; n < N; ++n) {
    disc_mid[n] = std::exp(-0.025 * (n + 0.5) * h);
    disc_left[n] = std::exp(-0.025 * n * h);
  }

  smkov::ModelSpec spec;
  spec.B = B;
  spec.S = S;
  spec.Wt = Wt;
  spec.Kr = Kr;
  spec.N = N;
  spec.has_tail = true;
  spec.h = h;
  spec.whole = true;
  spec.record_every = rec_every;
  spec.rec_mask = 1 | 8 | 16;  // state + tail + full density
  spec.need_density = true;
  spec.point_init = init0.data();
  spec.point_init_len = init0.size();
  spec.init_sb = S;
  spec.init_ss = 1;

  spec.states.resize(S);
  // State 0: Healthy (point + incoming from recovery!)
  spec.states[0].has_point = true;
  spec.states[0].incoming = true;
  spec.states[0].exits.push_back({1, single_table(h_hd, N, 1, 0), single_table(h_hd, N, 1, 0)});
  spec.states[0].exits.push_back({2, single_table(h_hx, N, 1, 0), single_table(h_hx, N, 1, 0)});

  // State 1: Disabled (duration-dependent recovery + duration-dependent mortality = sum of 2 terms!)
  spec.states[1].has_point = false;
  spec.states[1].incoming = true;
  smkov::ExprSpec dx_expr;
  dx_expr.terms.push_back({table_factor(h_dx_base, N, 1, 0)});
  dx_expr.terms.push_back({table_factor(h_dx_dur, 0, 0, 1)});
  spec.states[1].exits.push_back({0, single_table(h_dh_dur, 0, 0, 1), smkov::ExprSpec{}});
  spec.states[1].exits.push_back({2, dx_expr, smkov::ExprSpec{}});

  // State 2: Dead (absorbing)
  spec.states[2].has_point = false;
  spec.states[2].incoming = true;

  smkov::TaskSpec t_rate;
  t_rate.kind = 0;
  t_rate.state = 1;
  t_rate.grid = single_table(pay_dis_dur, 0, 0, 1);
  t_rate.inflow = single_table(pay_inflow, 0, 0, 0);

  smkov::TaskSpec t_lump;
  t_lump.kind = 1;
  t_lump.state = 1;
  t_lump.exit = 3;
  t_lump.grid = single_table(pay_lump, 0, 0, 0);
  t_lump.chain = single_table(pay_lump, 0, 0, 0);

  smkov::TaskSpec t_dur;
  t_dur.kind = 3;
  t_dur.state = 1;
  t_dur.value = single_table(pay_dur_ev, 0, 0, 0);
  t_dur.dur_cell = dur_cell;
  t_dur.dur_trig = dur_trig;

  spec.tasks = {t_rate, t_lump, t_dur};
  for (int i = 0; i < 3; ++i) {
    smkov::AttachmentSpec a;
    a.task = i;
    a.event = (i == 2);
    spec.atts.push_back(a);
  }
  smkov::ViewSpec v_stream;
  v_stream.terminal = false;
  v_stream.sources = {{0}, {1, 2}};
  smkov::ViewSpec v_pv;
  v_pv.terminal = true;
  v_pv.w_mid = single_table(disc_mid, 0, 1, 0);
  v_pv.w_left = single_table(disc_left, 0, 1, 0);
  v_pv.sources = {{0, 1, 2}};
  spec.views = {v_stream, v_pv};

  smkov::Solver s_cpu(spec), s_1d(spec), s_1d_warm(spec), s_2d(spec), s_chunk(spec), s_fb(spec);

  smkov::gpu::SolveOptions o_cpu;
  o_cpu.preference = smkov::gpu::DevicePreference::Cpu;
  const auto r_cpu = runner.solve(s_cpu, o_cpu);

  smkov::gpu::SolveOptions o_1d;
  o_1d.preference = smkov::gpu::DevicePreference::Gpu;
  o_1d.force_1d = true;
  o_1d.allow_cpu_fallback = false;
  const auto r_1d = runner.solve(s_1d, o_1d);
  const auto r_1d_warm =
      runner.solve(s_1d_warm, o_1d);  // verify program cache hit (compile_ms == 0)

  smkov::gpu::SolveOptions o_2d;
  o_2d.preference = smkov::gpu::DevicePreference::Gpu;
  o_2d.force_2d = true;
  o_2d.allow_cpu_fallback = false;
  const auto r_2d = runner.solve(s_2d, o_2d);

  smkov::gpu::SolveOptions o_chunk = o_1d;
  o_chunk.max_chunk_B = 97;  // non-divisible chunking across B = 384 (4 chunks)
  const auto r_chunk = runner.solve(s_chunk, o_chunk);

  smkov::gpu::SolveOptions o_fb = o_1d;
  o_fb.allow_cpu_fallback = true;
  o_fb.simulate_gpu_failure = true;
  const auto r_fb = runner.solve(s_fb, o_fb);

  const double e_1d = compare_solvers(s_cpu, s_1d);
  const double e_2d = compare_solvers(s_cpu, s_2d);
  const double e_chunk = compare_solvers(s_cpu, s_chunk);
  const double e_fb = compare_solvers(s_cpu, s_fb);

  std::printf("[Model 3: Semi-Markov + Tail + FullDensity B=%d Kr=%d N=%d]\n", B, Kr, N);
  std::printf("  CPU         : %.2f ms\n", r_cpu.total_ms);
  std::printf(
      "  GPU-1D cold : %.2f ms (compile=%.2f h2d=%.2f kern=%.2f d2h=%.2f local=%zu) | "
      "rel_err=%.2e\n",
      r_1d.total_ms, r_1d.compile_ms, r_1d.h2d_ms, r_1d.kernel_ms, r_1d.d2h_ms, r_1d.local_size,
      e_1d);
  std::printf("  GPU-1D warm : %.2f ms (compile=%.2f h2d=%.2f kern=%.2f d2h=%.2f)\n",
              r_1d_warm.total_ms, r_1d_warm.compile_ms, r_1d_warm.h2d_ms, r_1d_warm.kernel_ms,
              r_1d_warm.d2h_ms);
  std::printf("  GPU-2D Coop : %.2f ms (h2d=%.2f kern=%.2f d2h=%.2f local=%zu) | rel_err=%.2e\n",
              r_2d.total_ms, r_2d.h2d_ms, r_2d.kernel_ms, r_2d.d2h_ms, r_2d.local_size, e_2d);
  std::printf("  GPU Chunked : %.2f ms (chunks=%d) | rel_err=%.2e\n", r_chunk.total_ms,
              r_chunk.chunks, e_chunk);
  std::printf("  CPU Fallback: fell_back=%d (%s) | rel_err=%.2e\n", r_fb.fell_back_to_cpu ? 1 : 0,
              r_fb.fallback_reason.c_str(), e_fb);

  assert_true(e_1d < 1e-12, "Model 3 GPU 1D matches CPU within 1e-12");
  assert_true(r_1d_warm.compile_ms == 0.0, "Model 3 GPU warm run hits compiled binary cache");
  assert_true(r_2d.executed_mode == smkov::gpu::LaunchMode::Gpu2DCoop,
              "Model 3 2D ran in Gpu2DCoop mode");
  assert_true(e_2d < 1e-12, "Model 3 GPU 2D Cooperative matches CPU within 1e-12");
  assert_true(r_chunk.chunks == 4, "Model 3 chunked ran in 4 chunks");
  assert_true(e_chunk < 1e-12, "Model 3 chunked GPU matches CPU within 1e-12");
  assert_true(r_fb.fell_back_to_cpu && e_fb == 0.0,
              "Simulated GPU failure falls back cleanly to CPU");
}

// Model 4: Heavy 3-axis compute-bound neural-net hazard f(t, d, x0, x1)
// expressed as a real smkov::ir::Graph, executed inline on GPU (1D & 2D)
// and verified < 1e-12 against CPU sm_row_fn.
void mlp_hazard_cpu(double t, const double* d, int n, const double* x, const double* par,
                    double* out) {
  // 4 inputs -> 8 hidden (tanh) -> 1 output (exp), parameters in `par` (49 doubles)
  const double x0 = x[0];
  const double x1 = x[1];
  for (int k = 0; k < n; ++k) {
    const double dk = d[k];
    double acc = par[48];
    for (int h = 0; h < 8; ++h) {
      const double z = par[h * 5 + 0] * t + par[h * 5 + 1] * dk + par[h * 5 + 2] * x0 +
                       par[h * 5 + 3] * x1 + par[h * 5 + 4];
      acc += par[40 + h] * std::tanh(z);
    }
    out[k] = std::exp(acc);
  }
}

void test_model4_3axis_ir_neural_net(smkov::gpu::Runner& runner) {
  const int B = 512;
  const int S = 3;
  const int Kr = 60;
  const int Wt = 60;
  const int N = 60;
  const int rec_every = 15;
  const double h = 1.0 / 12.0;

  // Build exact smkov::ir::Graph for the 4->8->1 tanh MLP
  smkov::ir::Graph g;
  const int nt = g.add("leaf", {}, smkov::ir::missing_value(), "t");
  const int nd = g.add("leaf", {}, smkov::ir::missing_value(), "d");
  const int nx0 = g.add("leaf", {}, smkov::ir::missing_value(), "x0");
  const int nx1 = g.add("leaf", {}, smkov::ir::missing_value(), "x1");

  auto pnode = [&](int idx1) {
    const std::string nm = "w[" + std::to_string(idx1) + "]";
    return g.add("leaf", {}, smkov::ir::missing_value(), nm.c_str());
  };

  int acc = pnode(49);
  for (int hi = 0; hi < 8; ++hi) {
    const int base = hi * 5 + 1;
    const int z0 = g.add("*", {pnode(base + 0), nt});
    const int z1 = g.add("*", {pnode(base + 1), nd});
    const int z2 = g.add("*", {pnode(base + 2), nx0});
    const int z3 = g.add("*", {pnode(base + 3), nx1});
    const int zb = pnode(base + 4);
    const int z = g.add("sum", {z0, z1, z2, z3, zb});
    const int th = g.add("tanh", {z});
    const int term = g.add("*", {pnode(41 + hi), th});
    acc = g.add("+", {acc, term});
  }
  const int out_node = g.add("exp", {acc});

  smkov::gpu::GpuIrBinding bind;
  bind.graph = g;
  bind.out = out_node;
  bind.data_col["x0"] = 0;
  bind.data_col["x1"] = 1;
  bind.par_off["w"] = 0;
  bind.par_len = 49;
  smkov::gpu::global_ir_registry().register_fn(&mlp_hazard_cpu, bind);

  // Deterministic MLP weights
  std::vector<double> par(49);
  for (int i = 0; i < 40; ++i)
    par[i] = 0.08 * std::sin(1.3 * (i + 1));
  for (int i = 40; i < 48; ++i)
    par[i] = 0.15 * std::cos(0.7 * (i + 1));
  par[48] = -3.2;

  std::vector<double> t_mid(N), d_mid(Wt), x_cov(static_cast<std::size_t>(B) * 2);
  std::vector<double> h_hd(static_cast<std::size_t>(B) * N), h_hx(static_cast<std::size_t>(B) * N);
  std::vector<double> init0(static_cast<std::size_t>(B) * S, 0.0);
  for (int n = 0; n < N; ++n)
    t_mid[n] = (n + 0.5) * h;
  for (int k = 0; k < Wt; ++k)
    d_mid[k] = (k + 0.5) * h;
  for (int b = 0; b < B; ++b) {
    init0[static_cast<std::size_t>(b) * S + 0] = 1.0;
    const double u = static_cast<double>(b) / static_cast<double>(B);
    x_cov[static_cast<std::size_t>(b) * 2 + 0] = -1.0 + 2.0 * u;
    x_cov[static_cast<std::size_t>(b) * 2 + 1] = std::sin(6.0 * u);
    for (int n = 0; n < N; ++n) {
      h_hd[static_cast<std::size_t>(b) * N + n] = 0.025 + 0.01 * u;
      h_hx[static_cast<std::size_t>(b) * N + n] = 0.005 + 0.004 * u;
    }
  }

  smkov::ModelSpec spec;
  spec.B = B;
  spec.S = S;
  spec.Wt = Wt;
  spec.Kr = Kr;
  spec.N = N;
  spec.h = h;
  spec.whole = true;
  spec.record_every = rec_every;
  spec.rec_mask = 1;
  spec.point_init = init0.data();
  spec.point_init_len = init0.size();
  spec.init_sb = S;
  spec.init_ss = 1;

  spec.states.resize(S);
  spec.states[0].has_point = true;
  spec.states[0].incoming = false;
  spec.states[0].exits.push_back({1, smkov::ExprSpec{}, single_table(h_hd, N, 1, 0)});
  spec.states[0].exits.push_back({2, smkov::ExprSpec{}, single_table(h_hx, N, 1, 0)});

  // State 1 -> Dead uses the 3-axis IR MLP row function!
  spec.states[1].has_point = false;
  spec.states[1].incoming = true;
  smkov::FactorSpec mlp_f;
  mlp_f.fn = &mlp_hazard_cpu;
  mlp_f.t = {t_mid.data(), t_mid.size(), 0, 1, 0};
  mlp_f.d = {d_mid.data(), d_mid.size(), 0, 0, 1};
  mlp_f.x = x_cov.data();
  mlp_f.x_len = x_cov.size();
  mlp_f.nx = 2;
  mlp_f.par = par.data();
  mlp_f.par_len = par.size();
  smkov::ExprSpec mlp_expr;
  mlp_expr.terms.push_back({mlp_f});
  spec.states[1].exits.push_back({2, mlp_expr, smkov::ExprSpec{}});

  spec.states[2].has_point = false;
  spec.states[2].incoming = true;

  smkov::Solver s_cpu(spec), s_1d(spec), s_2d(spec), s_coh(spec), s_coh32(spec);
  smkov::gpu::SolveOptions o_cpu;
  o_cpu.preference = smkov::gpu::DevicePreference::Cpu;
  const auto r_cpu = runner.solve(s_cpu, o_cpu);

  smkov::gpu::SolveOptions o_1d;
  o_1d.preference = smkov::gpu::DevicePreference::Gpu;
  o_1d.force_1d = true;
  o_1d.allow_cpu_fallback = false;
  const auto r_1d = runner.solve(s_1d, o_1d);

  smkov::gpu::SolveOptions o_2d;
  o_2d.preference = smkov::gpu::DevicePreference::Gpu;
  o_2d.force_2d = true;
  o_2d.allow_cpu_fallback = false;
  const auto r_2d = runner.solve(s_2d, o_2d);

  smkov::gpu::SolveOptions o_coh;
  o_coh.preference = smkov::gpu::DevicePreference::Gpu;
  o_coh.force_cohort = true;
  o_coh.allow_cpu_fallback = false;
  const auto r_coh_cold = runner.solve(s_coh, o_coh);
  const auto r_coh = runner.solve(s_coh, o_coh);

  smkov::gpu::SolveOptions o_coh32 = o_coh;
  o_coh32.precision = smkov::gpu::Precision::Float32;
  const auto r_coh32_cold = runner.solve(s_coh32, o_coh32);
  const auto r_coh32 = runner.solve(s_coh32, o_coh32);

  const double e1 = compare_solvers(s_cpu, s_1d);
  const double e2 = compare_solvers(s_cpu, s_2d);
  const double ec = compare_solvers(s_cpu, s_coh);
  const double ec32 = compare_solvers(s_cpu, s_coh32);
  std::printf("[Model 4: 3-Axis IR Neural-Net Hazard B=%d Kr=%d N=%d]\n", B, Kr, N);
  std::printf("  CPU            : %.2f ms\n", r_cpu.total_ms);
  std::printf("  GPU-1D (f64)   : compile=%.2f h2d=%.2f kern=%.2f d2h=%.2f | rel_err=%.2e\n",
              r_1d.compile_ms, r_1d.h2d_ms, r_1d.kernel_ms, r_1d.d2h_ms, e1);
  std::printf("  GPU-2D (f64)   : compile=%.2f h2d=%.2f kern=%.2f d2h=%.2f | rel_err=%.2e\n",
              r_2d.compile_ms, r_2d.h2d_ms, r_2d.kernel_ms, r_2d.d2h_ms, e2);
  std::printf(
      "  GPU-Coh (f64)  : cold_compile=%.2f warm(h2d=%.2f kern=%.2f d2h=%.2f tot=%.2f) | "
      "rel_err=%.2e\n",
      r_coh_cold.compile_ms, r_coh.h2d_ms, r_coh.kernel_ms, r_coh.d2h_ms, r_coh.total_ms, ec);
  std::printf(
      "  GPU-Coh (f32)  : cold_compile=%.2f warm(h2d=%.2f kern=%.2f d2h=%.2f tot=%.2f) | "
      "rel_err=%.2e\n",
      r_coh32_cold.compile_ms, r_coh32.h2d_ms, r_coh32.kernel_ms, r_coh32.d2h_ms, r_coh32.total_ms,
      ec32);
  assert_true(e1 < 1e-12, "Model 4 3-axis IR MLP GPU 1D matches CPU within 1e-12");
  assert_true(e2 < 1e-12, "Model 4 3-axis IR MLP GPU 2D Cooperative matches CPU within 1e-12");
  assert_true(r_coh.executed_mode == smkov::gpu::LaunchMode::GpuCohort, "Model 4 runs GpuCohort");
  assert_true(r_coh.compile_ms == 0.0, "Model 4 warm GpuCohort hits program cache");
  assert_true(ec < 1e-12, "Model 4 3-axis IR MLP GPU Cohort FP64 matches CPU within 1e-12");
  assert_true(ec32 < 1e-5, "Model 4 3-axis IR MLP GPU Cohort FP32 matches CPU within 1e-5");
}

// Model 5: Acyclic illness-death portfolio (B=8192, N=180) with cashflows, streams,
// terminal PV, scheduled bonus, and optional tail limit — verifies Cohort FP64,
// Cohort FP32, and chunked Cohort against CPU.
void test_model5_cohort_illness_death(smkov::gpu::Runner& runner) {
  const int B = 8192;
  const int S = 3;
  const int N = 180;
  const int rec_every = 12;
  const int Kr = N;
  const int Wt = N;
  const double h = 1.0 / 12.0;

  std::vector<double> h_hd(static_cast<std::size_t>(B) * N);
  std::vector<double> h_hx(static_cast<std::size_t>(B) * N);
  std::vector<double> h_dx_base(static_cast<std::size_t>(B) * N);
  std::vector<double> h_dx_dur(Wt);
  std::vector<double> w_mid(N), w_left(N);
  std::vector<double> prem_rate(1, -1200.0), ben_rate(Wt), death_lump(1, 1e5), bonus_amt(1, 5000.0);
  std::vector<int> ev_idx(B);
  std::vector<double> init0(static_cast<std::size_t>(B) * S, 0.0);

  for (int n = 0; n < N; ++n) {
    w_mid[n] = std::exp(-0.03 * (n + 0.5) * h);
    w_left[n] = std::exp(-0.03 * n * h);
  }
  for (int k = 0; k < Wt; ++k) {
    const double d = (k + 0.5) * h;
    h_dx_dur[k] = 0.05 * std::exp(-0.4 * d);
    ben_rate[k] = 24000.0 * (1.0 + 0.02 * d);
  }
  for (int b = 0; b < B; ++b) {
    init0[static_cast<std::size_t>(b) * S + 0] = 1.0;
    const double age0 = 30.0 + 35.0 * (static_cast<double>(b) / static_cast<double>(B));
    ev_idx[b] = 12 + (b % 120);
    for (int n = 0; n < N; ++n) {
      const double at = age0 - 50.0 + (n + 0.5) * h;
      h_hd[static_cast<std::size_t>(b) * N + n] = std::max(0.0, 0.02 + 0.0015 * at);
      h_hx[static_cast<std::size_t>(b) * N + n] = std::max(0.0, 0.005 + 0.0008 * at);
      h_dx_base[static_cast<std::size_t>(b) * N + n] = std::max(0.0, 0.015 + 0.0012 * at);
    }
  }

  smkov::ModelSpec spec;
  spec.B = B;
  spec.S = S;
  spec.Wt = Wt;
  spec.Kr = Kr;
  spec.N = N;
  spec.h = h;
  spec.whole = true;
  spec.record_every = rec_every;
  spec.rec_mask = 1 | 2 | 4;  // state prob + density sum + point mass
  spec.point_init = init0.data();
  spec.point_init_len = init0.size();
  spec.init_sb = S;
  spec.init_ss = 1;

  spec.states.resize(S);
  spec.states[0].has_point = true;
  spec.states[0].incoming = false;
  spec.states[0].exits.push_back({1, smkov::ExprSpec{}, single_table(h_hd, N, 1, 0)});
  spec.states[0].exits.push_back({2, smkov::ExprSpec{}, single_table(h_hx, N, 1, 0)});

  spec.states[1].has_point = false;
  spec.states[1].incoming = true;
  smkov::ExprSpec e_dx;
  e_dx.terms.push_back({table_factor(h_dx_base, N, 1, 0)});
  e_dx.terms.push_back({table_factor(h_dx_dur, 0, 0, 1)});
  spec.states[1].exits.push_back({2, e_dx, smkov::ExprSpec{}});

  spec.states[2].has_point = false;
  spec.states[2].incoming = true;

  // Cashflows: premium (healthy rate), benefit (disabled duration-varying rate),
  // death benefit (both transitions), scheduled bonus (healthy).
  smkov::TaskSpec t_prem;
  t_prem.kind = 0;
  t_prem.state = 0;
  t_prem.point = single_table(prem_rate, 0, 0, 0);

  smkov::TaskSpec t_ben;
  t_ben.kind = 0;
  t_ben.state = 1;
  t_ben.grid = single_table(ben_rate, 0, 0, 1);
  t_ben.inflow = single_table(ben_rate, 0, 0, 0);

  smkov::TaskSpec t_dh;
  t_dh.kind = 1;
  t_dh.state = 0;
  t_dh.exit = 1;  // healthy -> dead
  t_dh.point = single_table(death_lump, 0, 0, 0);

  smkov::TaskSpec t_dd;
  t_dd.kind = 1;
  t_dd.state = 1;
  t_dd.exit = 2;  // disabled -> dead
  t_dd.grid = single_table(death_lump, 0, 0, 0);
  t_dd.chain = single_table(death_lump, 0, 0, 0);

  smkov::TaskSpec t_bonus;
  t_bonus.kind = 2;
  t_bonus.state = 0;
  t_bonus.point = single_table(bonus_amt, 0, 0, 0);
  t_bonus.ev_idx = ev_idx;

  spec.tasks = {t_prem, t_ben, t_dh, t_dd, t_bonus};
  spec.atts = {{0, false, {}}, {1, false, {}}, {2, false, {}}, {3, false, {}}, {4, true, {}}};

  smkov::ViewSpec v_stream;
  v_stream.terminal = false;
  v_stream.sources = {{0}, {1}, {2, 3}, {4}};
  smkov::ViewSpec v_pv;
  v_pv.terminal = true;
  v_pv.w_mid = single_table(w_mid, 0, 1, 0);
  v_pv.w_left = single_table(w_left, 0, 1, 0);
  v_pv.sources = {{0, 1, 2, 3, 4}};
  spec.views = {v_stream, v_pv};

  smkov::Solver s_cpu(spec), s_1d(spec), s_coh(spec), s_coh_chunk(spec), s_coh32(spec);

  smkov::gpu::SolveOptions o_cpu;
  o_cpu.preference = smkov::gpu::DevicePreference::Cpu;
  const auto r_cpu = runner.solve(s_cpu, o_cpu);

  smkov::gpu::SolveOptions o_1d;
  o_1d.preference = smkov::gpu::DevicePreference::Gpu;
  o_1d.force_1d = true;
  o_1d.allow_cpu_fallback = false;
  runner.solve(s_1d, o_1d);  // warm up JIT + buffer pool
  const auto r_1d = runner.solve(s_1d, o_1d);

  smkov::gpu::SolveOptions o_coh;
  o_coh.preference = smkov::gpu::DevicePreference::Gpu;
  o_coh.force_cohort = true;
  o_coh.allow_cpu_fallback = false;
  const auto r_coh_cold = runner.solve(s_coh, o_coh);
  const auto r_coh = runner.solve(s_coh, o_coh);

  smkov::gpu::SolveOptions o_coh_chunk = o_coh;
  o_coh_chunk.max_chunk_B = 2000;
  const auto r_coh_chunk = runner.solve(s_coh_chunk, o_coh_chunk);

  smkov::gpu::SolveOptions o_coh32 = o_coh;
  o_coh32.precision = smkov::gpu::Precision::Float32;
  const auto r_coh32_cold = runner.solve(s_coh32, o_coh32);
  const auto r_coh32 = runner.solve(s_coh32, o_coh32);

  const double e1 = compare_solvers(s_cpu, s_1d);
  const double ec = compare_solvers(s_cpu, s_coh);
  const double ecc = compare_solvers(s_cpu, s_coh_chunk);
  const double ec32_prob = max_rel_diff(s_cpu.rec[0], s_coh32.rec[0]);
  const double ec32 = compare_solvers_scale(s_cpu, s_coh32);

  std::printf("[Model 5: Illness-Death Cohort Portfolio B=%d N=%d (4 streams + PV)]\n", B, N);
  std::printf("  CPU            : %.2f ms\n", r_cpu.total_ms);
  std::printf("  GPU-1D  (f64)  : warm(h2d=%.2f kern=%.2f d2h=%.2f tot=%.2f) | rel_err=%.2e\n",
              r_1d.h2d_ms, r_1d.kernel_ms, r_1d.d2h_ms, r_1d.total_ms, e1);
  std::printf(
      "  GPU-Coh (f64)  : compile=%.2f warm(h2d=%.2f kern=%.2f d2h=%.2f tot=%.2f, chunks=%d) | "
      "rel_err=%.2e\n",
      r_coh_cold.compile_ms, r_coh.h2d_ms, r_coh.kernel_ms, r_coh.d2h_ms, r_coh.total_ms,
      r_coh.chunks, ec);
  std::printf("  GPU-Coh chunk  : chunks=%d tot=%.2f | rel_err=%.2e\n", r_coh_chunk.chunks,
              r_coh_chunk.total_ms, ecc);
  std::printf(
      "  GPU-Coh (f32)  : compile=%.2f warm(h2d=%.2f kern=%.2f d2h=%.2f tot=%.2f, chunks=%d) | "
      "prob=%.2e scale=%.2e\n",
      r_coh32_cold.compile_ms, r_coh32.h2d_ms, r_coh32.kernel_ms, r_coh32.d2h_ms, r_coh32.total_ms,
      r_coh32.chunks, ec32_prob, ec32);
  assert_true(e1 < 1e-12, "Model 5 GPU-1D FP64 matches CPU within 1e-12");
  assert_true(ec < 1e-12, "Model 5 GPU-Cohort FP64 matches CPU within 1e-12");
  assert_true(ecc < 1e-12 && r_coh_chunk.chunks > 1,
              "Model 5 chunked GPU-Cohort FP64 matches CPU within 1e-12");
  assert_true(ec32_prob < 1e-5 && ec32 < 1e-5,
              "Model 5 GPU-Cohort FP32 matches CPU scale within 1e-5");
}

}  // namespace

int main() {
  check_packed_table_layout();
  check_parameter_specific_ir();
  run_planner_unit_tests();

  smkov::gpu::Runner runner;
  check_unavailable_device(runner);
  const auto& devs = runner.devices();
  const auto host = smkov::gpu::probe_host();
  std::printf("Host CPU: %d threads, SIMD width=%d doubles, est=%.1f FP64 GFLOP/s\n",
              host.cpu_threads, host.simd_doubles, host.est_cpu_fp64_gflops);
  std::printf("Detected OpenCL devices: %zu\n", devs.size());
  for (const auto& d : devs) {
    std::printf(
        "  [%d] %s | %s | CUs=%u | %s | warp/wave=%u | VRAM=%.2f GB | est=%.1f FP64 / %.0f FP32 "
        "GFLOP/s | fp64=%s\n",
        d.index, d.name.c_str(), smkov::gpu::vendor_label(d.vendor), d.compute_units,
        smkov::gpu::fp64_tier_label(d.fp64_tier), d.subgroup_width,
        static_cast<double>(d.global_mem_bytes) / (1024.0 * 1024.0 * 1024.0), d.est_fp64_gflops,
        d.est_fp32_gflops, d.supports_fp64() ? "YES" : d.unavailable_reason.c_str());
  }

  if (!runner.has_fp64_gpu()) {
    std::printf("No IEEE-754 FP64 GPU detected on this machine; skipping live GPU kernel tests.\n");
    return 77;  // CTest reports a skipped test
  }

  // Verify GLM GPU device selection respects Runner::mark_device_blocked() and
  // executes an OpenCL FP64 fit matching CPU within 1e-12.
  {
    smkov::gpu::DeviceInfo glm_dev;
    std::string why;
    assert_true(smkov::gpu::detail::pick_glm_gpu_device(-1, glm_dev, why),
                "pick_glm_gpu_device finds available FP64 GPU");
    runner.mark_device_blocked(glm_dev.fingerprint(), "blocked in test");
    smkov::gpu::DeviceInfo blocked_dev;
    const bool picked_while_blocked =
        smkov::gpu::detail::pick_glm_gpu_device(glm_dev.index, blocked_dev, why);
    assert_true(!picked_while_blocked && why == "blocked in test",
                "pick_glm_gpu_device respects Runner::mark_device_blocked");
    smkov::gpu::Runner retry;
    assert_true(!retry.devices()[glm_dev.index].available,
                "A new runner applies the shared device block");
    std::string probe_reason;
    assert_true(retry.probe_device(glm_dev.index, probe_reason),
                "A safety probe can retry a blocked device");
    retry.clear_blocked_devices();
    assert_true(retry.devices()[glm_dev.index].available,
                "Clearing a device block restores the original device capabilities");
    runner.clear_blocked_devices();

    const std::size_t n = 64;
    std::vector<double> x0(n, 1.0);
    std::vector<double> x1(n);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
      x1[i] = static_cast<double>(i) * 0.05;
      y[i] = 1.5 + 2.25 * x1[i];
    }
    smkov::glm::DesignBlock blk;
    blk.kind = smkov::glm::BlockKind::kDense;
    blk.n_cols = 2;
    blk.num_cols = {x0.data(), x1.data()};
    smkov::glm::DesignMatrix dm;
    dm.n_rows = n;
    dm.n_cols = 2;
    dm.blocks.push_back(blk);
    smkov::glm::FamilySpec fspec;
    smkov::glm::FitOptions fopt;
    smkov::gpu::GlmGpuOptions gopt;
    gopt.mode = smkov::gpu::GlmDeviceMode::kGpu;
    gopt.allow_cpu_fallback = false;
    smkov::gpu::GlmGpuReport grep;
    const auto cpu_fit = smkov::glm::fit_glm(dm, y.data(), nullptr, nullptr, fspec, fopt);
    const auto gpu_fit =
        smkov::gpu::fit_glm_device(dm, y.data(), nullptr, nullptr, fspec, fopt, gopt, &grep);
    assert_true(grep.used_gpu, "fit_glm_device ran on OpenCL FP64 GPU");
    assert_true(max_rel_diff(cpu_fit.coefficients, gpu_fit.coefficients) < 1e-12,
                "fit_glm_device OpenCL FP64 matches CPU within 1e-12");

    fopt.keep_fitted = true;
    const auto fit = [&](const std::vector<double>& response) {
      smkov::gpu::GlmGpuReport report;
      auto result = smkov::gpu::fit_glm_device(dm, response.data(), nullptr, nullptr, fspec, fopt,
                                               gopt, &report);
      if (!report.used_gpu) {
        throw std::runtime_error("Expected a live OpenCL GLM fit");
      }
      return result;
    };
    std::vector<double> other_y(n);
    for (std::size_t row = 0; row < n; ++row) {
      other_y[row] = 4.0 - 0.75 * x1[row];
    }
    const auto expected = fit(y);
    const auto other_expected = fit(other_y);
    std::promise<void> start;
    const auto ready = start.get_future().share();
    const auto check_concurrent_fits = [&](const auto& response, const auto& reference) {
      ready.wait();
      for (int repeat = 0; repeat < 12; ++repeat) {
        const auto actual = fit(response);
        if (reference.coefficients != actual.coefficients ||
            reference.fitted_values != actual.fitted_values) {
          return false;
        }
      }
      return true;
    };
    auto other = std::async(std::launch::async,
                            [&] { return check_concurrent_fits(other_y, other_expected); });
    start.set_value();
    const bool first_matches = check_concurrent_fits(y, expected);
    assert_true(other.get() && first_matches, "Concurrent OpenCL GLM fits preserve both results");
  }

  test_model1_point_annuity(runner);
  test_model2_cyclic_markov(runner);
  test_model3_semimarkov_duration(runner);
  test_model4_3axis_ir_neural_net(runner);
  test_model5_cohort_illness_death(runner);
  {
    // Regression: NaN exit hazard must propagate NaN to STATE_RATE cashflows on GPU
    // 1D/2D/Cohort just like CPU, while negative exit hazards remain clamped to 0.
    const int B = 16;
    const int N = 16;
    const int Kr = 16;
    const double h = 0.25;
    std::vector<double> r01(N, 0.0);
    for (int n = 0; n < 4; ++n)
      r01[n] = 0.3;  // Enter disabled on steps 0..3; zero inflow on steps 4..15.
    std::vector<double> r12_nan(static_cast<std::size_t>(N) * Kr, 0.2);
    for (int n = 4; n < N; ++n) {
      for (int k = 1; k < Kr; ++k)
        r12_nan[static_cast<std::size_t>(n) * Kr + k] = std::numeric_limits<double>::quiet_NaN();
    }
    std::vector<double> r12_neg(static_cast<std::size_t>(N) * Kr, -0.5);
    std::vector<double> pay(Kr, 1.0);
    std::vector<double> init0(static_cast<std::size_t>(B) * 3u, 0.0);
    for (int b = 0; b < B; ++b)
      init0[static_cast<std::size_t>(b) * 3u + 0u] = 1.0;

    auto make_spec = [&](const std::vector<double>& r12) {
      smkov::ModelSpec spec;
      spec.B = B;
      spec.S = 3;
      spec.Wt = Kr;
      spec.Kr = Kr;
      spec.N = N;
      spec.has_tail = false;
      spec.h = h;
      spec.whole = true;
      spec.record_every = 1;
      spec.rec_mask = 1;
      spec.need_density = true;
      spec.point_init = init0.data();
      spec.point_init_len = init0.size();
      spec.init_sb = 3;
      spec.init_ss = 1;
      spec.states.resize(3);
      spec.states[0].has_point = true;
      spec.states[0].incoming = false;
      spec.states[0].exits.push_back({1, single_table(r01, 0, 1, 0), single_table(r01, 0, 1, 0)});
      spec.states[1].has_point = false;
      spec.states[1].incoming = true;
      spec.states[1].exits.push_back({2, single_table(r12, 0, Kr, 1), smkov::ExprSpec{}});
      spec.states[2].has_point = false;
      spec.states[2].incoming = true;

      smkov::TaskSpec t_rate;
      t_rate.kind = 0;
      t_rate.state = 1;
      t_rate.grid = single_table(pay, 0, 0, 1);
      t_rate.inflow = single_table(pay, 0, 0, 0);
      spec.tasks = {t_rate};
      smkov::AttachmentSpec att;
      att.task = 0;
      att.event = false;
      spec.atts.push_back(att);
      smkov::ViewSpec v_stream;
      v_stream.terminal = false;
      v_stream.sources = {{0}};
      spec.views = {v_stream};
      return spec;
    };

    smkov::gpu::SolveOptions o_cpu;
    o_cpu.preference = smkov::gpu::DevicePreference::Cpu;

    const auto spec_nan = make_spec(r12_nan);
    smkov::Solver cpu_nan(spec_nan);
    runner.solve(cpu_nan, o_cpu);
    bool cpu_has_nan = false;
    for (double v : cpu_nan.stream_rec) {
      if (std::isnan(v))
        cpu_has_nan = true;
    }
    assert_true(cpu_has_nan, "CPU reference propagates NaN exit hazard to STATE_RATE cashflow");

    for (int mode = 0; mode < 3; ++mode) {
      smkov::Solver gpu_nan(spec_nan);
      smkov::gpu::SolveOptions opt;
      opt.preference = smkov::gpu::DevicePreference::Gpu;
      opt.allow_cpu_fallback = false;
      opt.force_1d = (mode == 0);
      opt.force_2d = (mode == 1);
      opt.force_cohort = (mode == 2);
      auto rep = runner.solve(gpu_nan, opt);
      assert_true(rep.executed_mode != smkov::gpu::LaunchMode::Cpu, "NaN survival test ran on GPU");
      assert_true(gpu_nan.stream_rec.size() == cpu_nan.stream_rec.size(),
                  "NaN survival stream size matches CPU");
      for (int b = 0; b < B; ++b) {
        for (int n = 0; n < 4; ++n) {
          const std::size_t idx = static_cast<std::size_t>(b) * N + n;
          assert_true(std::isfinite(gpu_nan.stream_rec[idx]) &&
                          std::fabs(gpu_nan.stream_rec[idx] - cpu_nan.stream_rec[idx]) < 1e-12,
                      "Pre-NaN STATE_RATE cashflows match CPU within 1e-12");
        }
        const std::size_t nan_idx = static_cast<std::size_t>(b) * N + 4u;
        assert_true(
            std::isnan(cpu_nan.stream_rec[nan_idx]) && std::isnan(gpu_nan.stream_rec[nan_idx]),
            "GPU propagates NaN exit hazard to STATE_RATE cashflow matching CPU");
      }
    }

    const auto spec_neg = make_spec(r12_neg);
    smkov::Solver cpu_neg(spec_neg);
    runner.solve(cpu_neg, o_cpu);
    for (int mode = 0; mode < 3; ++mode) {
      smkov::Solver gpu_neg(spec_neg);
      smkov::gpu::SolveOptions opt;
      opt.preference = smkov::gpu::DevicePreference::Gpu;
      opt.allow_cpu_fallback = false;
      opt.force_1d = (mode == 0);
      opt.force_2d = (mode == 1);
      opt.force_cohort = (mode == 2);
      auto rep = runner.solve(gpu_neg, opt);
      assert_true(rep.executed_mode != smkov::gpu::LaunchMode::Cpu,
                  "Negative hazard clamp test ran on GPU");
      assert_true(compare_solvers(cpu_neg, gpu_neg) < 1e-12,
                  "GPU matches CPU 0-clamping on negative exit hazard");
    }
    std::printf("[PASS] GPU NaN survival propagation & negative hazard clamp parity.\n");
  }
  {
    // Emitted OpenCL constants match core definitions.
    const std::string preamble = smkov::gpu::detail::math_preamble(smkov::gpu::Precision::Float64);
    char poly_def[64];
    std::snprintf(poly_def, sizeof(poly_def), "#define SM_POLY_MAX %.17g\n",
                  smkov::scheme::kPolyMax);
    assert_true(preamble.find(poly_def) != std::string::npos,
                "math_preamble emits SM_POLY_MAX from smkov::scheme::kPolyMax");
    const std::string xgb_defs = smkov::gpu::detail::xgboost_opencl_constants();
    assert_true(xgb_defs.find("#define SM_XGB_FLOAT_MAX (") != std::string::npos &&
                    xgb_defs.find("#define SM_XGB_OVERFLOW_LIMIT (") != std::string::npos,
                "xgboost_opencl_constants emits SM_XGB_FLOAT_MAX and SM_XGB_OVERFLOW_LIMIT");

    // 2D __local memory budget on mocked 4/16/32/64 KiB devices.
    auto make_mock_dev = [](std::size_t local_mem) {
      smkov::gpu::DeviceInfo d;
      d.index = 0;
      d.available = true;
      d.compiler_available = true;
      d.fp64_tier = smkov::gpu::Fp64Tier::Datacenter;
      d.compute_units = 8;
      d.subgroup_width = 32;
      d.max_work_group_size = 256;
      d.local_mem_bytes = local_mem;
      d.global_mem_bytes = 4ULL << 30;
      d.max_mem_alloc_bytes = 2ULL << 30;
      d.est_fp64_gflops = 200.0;
      d.est_fp32_gflops = 400.0;
      return d;
    };
    const smkov::gpu::HostInfo host = smkov::gpu::probe_host(4);
    smkov::gpu::PlanCache empty_cache;

    // (a) 16 KiB device with 10 density states, Wt=128: planner picks 2D, emitter uses global dens.
    {
      smkov::gpu::WorkloadShape w;
      w.B = 64;
      w.S = 11;
      w.n_dens_states = 10;
      w.Kr = 128;
      w.Wt = 128;
      w.N = 64;
      w.max_red_channels_2d = 2;
      w.gpu_eligible = true;
      const auto dev16 = make_mock_dev(16384u);
      const auto ep = smkov::gpu::choose_plan(host, &dev16, w, smkov::gpu::DevicePreference::Gpu,
                                              false, true, 0, &empty_cache);
      assert_true(ep.mode == smkov::gpu::LaunchMode::Gpu2DCoop,
                  "16 KiB device with 10 density states allows global-dens 2D");
      const std::size_t slm = smkov::gpu::static_local_mem_2d_bytes(w.S, 0, false, sizeof(double));
      const std::size_t min_red = 32u * 2u * sizeof(double);
      const std::size_t cap = smkov::gpu::local_dens_budget_2d_bytes(16384u, slm, min_red);
      const std::size_t dens_need = 2u * 10u * 128u * sizeof(double);
      assert_true(dens_need > cap && slm + min_red <= 16384u,
                  "16 KiB device spills 20 KiB s_dens to global memory while fitting static + red");
    }

    // (b) 4 KiB device with S=600: static __local exceeds 4096 -> planner downgrades to Gpu1D.
    {
      smkov::gpu::WorkloadShape w;
      w.B = 64;
      w.S = 600;
      w.n_dens_states = 1;
      w.Kr = 64;
      w.Wt = 64;
      w.N = 64;
      w.max_red_channels_2d = 1;
      w.gpu_eligible = true;
      const auto dev4 = make_mock_dev(4096u);
      const auto ep = smkov::gpu::choose_plan(host, &dev4, w, smkov::gpu::DevicePreference::Gpu,
                                              false, true, 0, &empty_cache);
      assert_true(ep.mode == smkov::gpu::LaunchMode::Gpu1D,
                  "4 KiB device with S=600 downgrades force_2d to Gpu1D");
    }

    // (c) 64 KiB control device keeps local-dens 2D.
    {
      const std::size_t slm = smkov::gpu::static_local_mem_2d_bytes(3, 0, false, sizeof(double));
      const std::size_t min_red = 32u * 2u * sizeof(double);
      const std::size_t cap = smkov::gpu::local_dens_budget_2d_bytes(65536u, slm, min_red);
      assert_true(cap == 20480u, "64 KiB control device keeps full 20 KiB local-dens cap");
    }

    // Post-upload failure preserves cache; phase timings stay bounded.
    {
      const int B = 64;
      const int N = 32;
      const int Kr = 16;
      std::vector<double> r01(static_cast<std::size_t>(B) * N, 0.15);
      std::vector<double> r12(Kr, 0.08);
      std::vector<double> init0(static_cast<std::size_t>(B) * 3u, 0.0);
      for (int b = 0; b < B; ++b)
        init0[static_cast<std::size_t>(b) * 3u] = 1.0;

      smkov::ModelSpec spec;
      spec.B = B;
      spec.S = 3;
      spec.Wt = Kr;
      spec.Kr = Kr;
      spec.N = N;
      spec.h = 0.25;
      spec.whole = true;
      spec.record_every = 4;
      spec.rec_mask = 1;
      spec.need_density = true;
      spec.point_init = init0.data();
      spec.point_init_len = init0.size();
      spec.init_sb = 3;
      spec.init_ss = 1;
      spec.states.resize(3);
      spec.states[0].has_point = true;
      spec.states[0].exits.push_back({1, single_table(r01, N, 1, 0), single_table(r01, N, 1, 0)});
      spec.states[1].incoming = true;
      spec.states[1].exits.push_back({2, single_table(r12, 0, 0, 1), smkov::ExprSpec{}});
      spec.states[2].incoming = true;

      smkov::Solver s_ref(spec), s_fail(spec), s_ok1(spec), s_ok2(spec);
      smkov::gpu::SolveOptions o_cpu;
      o_cpu.preference = smkov::gpu::DevicePreference::Cpu;
      runner.solve(s_ref, o_cpu);

      smkov::gpu::SolveOptions o_fb;
      o_fb.preference = smkov::gpu::DevicePreference::Gpu;
      o_fb.allow_cpu_fallback = true;
      o_fb.simulate_gpu_failure = true;
      const auto r_fb = runner.solve(s_fail, o_fb);
      assert_true(r_fb.fell_back_to_cpu && compare_solvers(s_ref, s_fail) == 0.0,
                  "Post-failure CPU fallback matches reference");

      smkov::gpu::SolveOptions o_gpu;
      o_gpu.preference = smkov::gpu::DevicePreference::Gpu;
      o_gpu.allow_cpu_fallback = false;
      o_gpu.force_1d = true;
      const auto r1 = runner.solve(s_ok1, o_gpu);
      const auto r2 = runner.solve(s_ok2, o_gpu);
      assert_true(compare_solvers(s_ref, s_ok1) < 1e-12 && compare_solvers(s_ref, s_ok2) < 1e-12,
                  "Subsequent GPU solves match CPU within 1e-12 after fallback");
      assert_true(r1.h2d_ms + r1.kernel_ms + r1.d2h_ms <= r1.total_ms + 0.5 &&
                      r2.h2d_ms + r2.kernel_ms + r2.d2h_ms <= r2.total_ms + 0.5,
                  "GPU phase timings sum within total_ms");
    }
    std::printf("[PASS] GPU constants, 2D local-mem budget, and H2D sync/phase timing.\n");
  }
  {
    // Grouped table code validation on OpenCL GPU: non-integer, out-of-range,
    // +/-Inf, and NaN group codes must match CPU without truncating to a valid group.
    namespace tbl = smkov::interp_table;
    tbl::TableSpec tspec;
    tspec.has_t = true;
    tspec.has_by = true;
    tspec.t_method = tbl::kLinear;
    tspec.has_missing_val = true;
    tspec.missing_val = 0.05;
    tbl::GroupData g0{{0.0, 4.0}, {}, {0.10, 0.10}};
    tbl::GroupData g1{{0.0, 4.0}, {}, {0.20, 0.20}};
    tbl::GroupData g2{{0.0, 4.0}, {}, {0.30, 0.30}};
    const std::vector<double> par = tbl::pack(tspec, {g0, g1, g2});

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> gx{0.0, -0.0,         2.0,  -0.5, 1.9,  2.0000001, -1.0,
                                 3.0, 2147483648.0, 1e10, inf,  -inf, nan};
    const int B = static_cast<int>(gx.size());
    const int N = 16;
    const double h = 0.25;
    std::vector<double> t_grid(N);
    for (int n = 0; n < N; ++n)
      t_grid[n] = (n + 0.5) * h;
    const double d0 = 0.0;
    std::vector<double> init0(static_cast<std::size_t>(B) * 2u, 0.0);
    for (int b = 0; b < B; ++b)
      init0[static_cast<std::size_t>(b) * 2u] = 1.0;

    smkov::FactorSpec tf;
    tf.fn = &tbl::table_row;
    tf.t = {t_grid.data(), t_grid.size(), 0, 1, 0};
    tf.d = {&d0, 1u, 0, 0, 0};
    tf.x = gx.data();
    tf.x_len = gx.size();
    tf.nx = 1;
    tf.par = par.data();
    tf.par_len = par.size();
    smkov::ExprSpec rate_expr;
    rate_expr.terms.push_back({tf});

    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = 2;
    spec.N = N;
    spec.Wt = 1;
    spec.Kr = 1;
    spec.h = h;
    spec.whole = true;
    spec.record_every = 4;
    spec.rec_mask = 5;  // point + occupancy
    spec.need_density = false;
    spec.point_init = init0.data();
    spec.point_init_len = init0.size();
    spec.init_sb = 2;
    spec.init_ss = 1;
    spec.states.resize(2);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back({1, {}, rate_expr});
    spec.states[1].incoming = true;

    smkov::Solver s_cpu(spec);
    smkov::Solver s_gpu(spec);
    smkov::gpu::SolveOptions o_cpu;
    o_cpu.preference = smkov::gpu::DevicePreference::Cpu;
    runner.solve(s_cpu, o_cpu);

    smkov::gpu::SolveOptions o_gpu;
    o_gpu.preference = smkov::gpu::DevicePreference::Gpu;
    o_gpu.allow_cpu_fallback = false;
    o_gpu.force_1d = true;
    const auto rep = runner.solve(s_gpu, o_gpu);
    assert_true(rep.executed_mode != smkov::gpu::LaunchMode::Cpu,
                "Table group edge test ran on GPU");

    const std::size_t T_rec = static_cast<std::size_t>(N / 4) + 1u;
    const double expected_rates[] = {0.10, 0.10, 0.30, 0.05, 0.05, 0.05, 0.05,
                                     0.05, 0.05, 0.05, 0.05, 0.05, nan};
    for (int b = 0; b < B; ++b) {
      const double want_end =
          std::isnan(expected_rates[b]) ? nan : std::exp(-expected_rates[b] * (N * h));
      const std::size_t end_idx = static_cast<std::size_t>(b) * T_rec + (T_rec - 1u);
      const double cpu_v = s_cpu.rec[0][end_idx];
      const double gpu_v = s_gpu.rec[0][end_idx];
      if (std::isnan(want_end)) {
        assert_true(std::isnan(cpu_v) && std::isnan(gpu_v),
                    "Table NaN group code yields NaN on both CPU and GPU");
      } else {
        assert_true(std::isfinite(cpu_v) && std::fabs(cpu_v - want_end) < 1e-12,
                    "Table group edge code matches closed form on CPU");
        assert_true(std::isfinite(gpu_v) && std::fabs(gpu_v - want_end) < 1e-12,
                    "Table group edge code matches closed form on GPU");
      }
    }
    std::printf("[PASS] GPU table group-code edge validation parity.\n");
  }
  {
    // Workload structure_hash separates table vs IR/table_row, and execute_whole()
    // applies the unified small-table gate without blocking Kr=1 IR/table_row solves.
    namespace tbl = smkov::interp_table;
    const int B = 32;
    const int N = 32;
    const double h = 1.0 / 12.0;
    std::vector<double> r_tab(static_cast<std::size_t>(N), 0.05);
    std::vector<double> init0(static_cast<std::size_t>(B) * 2u, 0.0);
    for (int b = 0; b < B; ++b)
      init0[static_cast<std::size_t>(b) * 2u] = 1.0;

    smkov::ModelSpec sp_tab;
    sp_tab.B = B;
    sp_tab.S = 2;
    sp_tab.N = N;
    sp_tab.Wt = 1;
    sp_tab.Kr = 1;
    sp_tab.h = h;
    sp_tab.whole = true;
    sp_tab.record_every = 8;
    sp_tab.rec_mask = 1;
    sp_tab.point_init = init0.data();
    sp_tab.point_init_len = init0.size();
    sp_tab.init_sb = 2;
    sp_tab.init_ss = 1;
    sp_tab.states.resize(2);
    sp_tab.states[0].has_point = true;
    sp_tab.states[0].exits.push_back({1, {}, single_table(r_tab, 0, 1, 0)});
    sp_tab.states[1].incoming = true;

    tbl::TableSpec tspec;
    tspec.has_t = true;
    tspec.t_method = tbl::kLinear;
    const std::vector<double> par =
        tbl::pack(tspec, {tbl::GroupData{{0.0, 4.0}, {}, {0.05, 0.05}}});
    std::vector<double> t_grid(static_cast<std::size_t>(N));
    for (int n = 0; n < N; ++n)
      t_grid[static_cast<std::size_t>(n)] = (n + 0.5) * h;
    std::vector<double> dummy_x(static_cast<std::size_t>(B), 0.0);
    const double d0 = 0.0;
    smkov::FactorSpec tf;
    tf.fn = &tbl::table_row;
    tf.t = {t_grid.data(), t_grid.size(), 0, 1, 0};
    tf.d = {&d0, 1u, 0, 0, 0};
    tf.x = dummy_x.data();
    tf.x_len = dummy_x.size();
    tf.nx = 0;
    tf.par = par.data();
    tf.par_len = par.size();
    smkov::ExprSpec row_expr;
    row_expr.terms.push_back({tf});

    smkov::ModelSpec sp_row = sp_tab;
    sp_row.states[0].exits[0].point = row_expr;

    smkov::Solver s_tab(sp_tab);
    smkov::Solver s_row(sp_row);
    const auto w_tab = smkov::gpu::inspect_workload(s_tab);
    const auto w_row = smkov::gpu::inspect_workload(s_row);
    assert_true(w_tab.structure_hash != w_row.structure_hash,
                "structure_hash distinguishes plain table from table_row expression");

    // Small table-only Auto solve hits the unified O(1) "cpu: small solve" fast path;
    // Kr=1 row_fn solve bypasses it and enters the hardware-adaptive planner.
    smkov::gpu::SolveOptions o_auto;
    o_auto.preference = smkov::gpu::DevicePreference::Auto;
    o_auto.record_calibration = false;
    const auto rep_tab = smkov::gpu::execute_whole(
        s_tab, o_auto,
        [&](int th) {
          smkov::solve_whole(s_tab, th, nullptr, [] {});
          return 0.1;
        },
        [] {});
    const auto rep_row = smkov::gpu::execute_whole(
        s_row, o_auto,
        [&](int th) {
          smkov::solve_whole(s_row, th, nullptr, [] {});
          return 0.1;
        },
        [] {});
    assert_true(rep_tab.plan_reason == "cpu: small solve",
                "Small pure-table Auto solve takes unified small-solve fast path");
    assert_true(rep_row.plan_reason != "cpu: small solve",
                "Kr=1 non-table Auto solve bypasses small-table gate into planner");
    std::printf("[PASS] GPU structure_hash differentiation and unified auto gate.\n");
  }
  {
    // OpenCL binary disk cache pruning: byte limit, LRU mtime touch on load,
    // and stale *.tmp cleanup.
    namespace fs = std::filesystem;
    const fs::path cl_dir =
        fs::temp_directory_path() /
        ("smkov_opencl_cache_test_" + std::to_string(smkov::runtime::detail::cs_pid()));
    std::error_code ec;
    fs::remove_all(cl_dir, ec);
    fs::create_directories(cl_dir, ec);
    const std::string fp = "test-gpu-fp";
    const std::vector<unsigned char> payload(4000, 0xAB);

    // Save 5 binaries (~20 KB total) with staggered mtimes (hash 1 oldest, hash 5 newest).
    for (std::uint64_t h = 1; h <= 5; ++h) {
      smkov::gpu::detail::save_cached_binary(cl_dir.string(), fp, h, 100, payload, 1e9, 3600.0);
      const fs::path p =
          fs::u8path(smkov::gpu::detail::binary_cache_path(cl_dir.string(), fp, h, 100));
      fs::last_write_time(
          p,
          fs::file_time_type::clock::now() - std::chrono::seconds(600 - static_cast<int>(h) * 60),
          ec);
    }
    // Create an orphaned 2-hour-old .tmp file.
    const fs::path stale_tmp = cl_dir / "cl_deadbeef_0_0.clbin.123.tmp";
    std::ofstream(stale_tmp, std::ios::binary) << "partial";
    fs::last_write_time(stale_tmp, fs::file_time_type::clock::now() - std::chrono::hours(2), ec);

    // Touch hash 1 (oldest) via load_cached_binary so LRU keeps it alive.
    std::vector<unsigned char> loaded;
    assert_true(smkov::gpu::detail::load_cached_binary(cl_dir.string(), fp, 1, 100, loaded) &&
                    loaded.size() == payload.size(),
                "load_cached_binary reads cached binary and updates mtime");

    // Save hash 6 under a 14 KB limit -> prunes oldest unaccessed binaries and sweeps stale .tmp.
    smkov::gpu::detail::save_cached_binary(cl_dir.string(), fp, 6, 100, payload, 14000.0, 3600.0);

    std::size_t total_bytes = 0;
    for (const auto& entry : fs::directory_iterator(cl_dir, ec)) {
      if (entry.is_regular_file(ec)) {
        total_bytes += static_cast<std::size_t>(entry.file_size(ec));
      }
    }
    const auto p1 = fs::u8path(smkov::gpu::detail::binary_cache_path(cl_dir.string(), fp, 1, 100));
    const auto p2 = fs::u8path(smkov::gpu::detail::binary_cache_path(cl_dir.string(), fp, 2, 100));
    const auto p6 = fs::u8path(smkov::gpu::detail::binary_cache_path(cl_dir.string(), fp, 6, 100));
    assert_true(!fs::exists(stale_tmp), "stale OpenCL *.tmp file is swept during prune");
    assert_true(total_bytes <= 14000u, "OpenCL binary disk cache stays within byte cap");
    assert_true(fs::exists(p1) && fs::exists(p6) && !fs::exists(p2),
                "OpenCL disk prune preserves LRU-touched and newly saved binaries");
    fs::remove_all(cl_dir, ec);
    std::printf("[PASS] OpenCL disk cache LRU pruning and stale .tmp sweep.\n");
  }
  {
    // Precision switching f64 -> f32 -> f64 must not reuse mismatched static buffers,
    // view weights packed in tables must compile once across 10 weight sets, and
    // multi-chunk overlapped D2H must match single-chunk bit-for-bit and survive interrupts.
    const int B = 64;
    const int N = 24;
    const int Kr = 12;
    std::vector<double> r01(static_cast<std::size_t>(B) * N, 0.14);
    std::vector<double> r12(Kr, 0.09);
    std::vector<double> pay(Kr, 1.75);
    std::vector<double> init0(static_cast<std::size_t>(B) * 3u, 0.0);
    for (int b = 0; b < B; ++b)
      init0[static_cast<std::size_t>(b) * 3u] = 1.0;

    auto make_spec = [&](double weight) {
      smkov::ModelSpec spec;
      spec.B = B;
      spec.S = 3;
      spec.Wt = Kr;
      spec.Kr = Kr;
      spec.N = N;
      spec.h = 0.25;
      spec.whole = true;
      spec.record_every = 2;
      spec.rec_mask = 1;
      spec.need_density = true;
      spec.point_init = init0.data();
      spec.point_init_len = init0.size();
      spec.init_sb = 3;
      spec.init_ss = 1;
      spec.states.resize(3);
      spec.states[0].has_point = true;
      spec.states[0].exits.push_back({1, single_table(r01, N, 1, 0), single_table(r01, N, 1, 0)});
      spec.states[1].incoming = true;
      spec.states[1].exits.push_back({2, single_table(r12, 0, 0, 1), smkov::ExprSpec{}});
      spec.states[2].incoming = true;

      smkov::TaskSpec tk;
      tk.kind = 0;
      tk.state = 1;
      tk.grid = single_table(pay, 0, 0, 1);
      tk.inflow = single_table(pay, 0, 0, 0);
      spec.tasks = {tk};
      smkov::AttachmentSpec att;
      att.task = 0;
      att.event = false;
      spec.atts.push_back(att);
      smkov::ViewSpec v_stream;
      v_stream.terminal = false;
      v_stream.sources = {{0}};
      v_stream.coeffs = {{weight}};
      smkov::ViewSpec v_term;
      v_term.terminal = true;
      v_term.sources = {{0}};
      v_term.coeffs = {{weight}};
      spec.views = {v_stream, v_term};
      return spec;
    };

    const auto base_spec = make_spec(1.0);
    smkov::Solver s_cpu(base_spec);
    smkov::gpu::SolveOptions o_cpu;
    o_cpu.preference = smkov::gpu::DevicePreference::Cpu;
    runner.solve(s_cpu, o_cpu);

    // 1) Precision switching f64 -> f32 -> f64 with identical source pointers/contents.
    smkov::gpu::SolveOptions o_f64;
    o_f64.preference = smkov::gpu::DevicePreference::Gpu;
    o_f64.allow_cpu_fallback = false;
    o_f64.force_1d = true;
    o_f64.precision = smkov::gpu::Precision::Float64;
    smkov::gpu::SolveOptions o_f32 = o_f64;
    o_f32.precision = smkov::gpu::Precision::Float32;

    smkov::Solver s_g64_a(base_spec), s_g32(base_spec), s_g64_b(base_spec);
    runner.solve(s_g64_a, o_f64);
    runner.solve(s_g32, o_f32);
    runner.solve(s_g64_b, o_f64);
    assert_true(compare_solvers(s_cpu, s_g64_a) < 1e-12, "Initial f64 GPU solve matches CPU");
    assert_true(compare_solvers(s_cpu, s_g32) < 1e-4, "Intermediate f32 GPU solve stays accurate");
    assert_true(compare_solvers(s_g64_a, s_g64_b) == 0.0,
                "f64 -> f32 -> f64 switching preserves bit-identical f64 outputs");

    // 2) Ten distinct non-unit view-weight sets compile once (after unit-weight base) and match CPU.
    const auto builds_before = runner.source_build_attempts();
    for (int w = 0; w < 10; ++w) {
      const double weight = 0.5 + 0.17 * static_cast<double>(w);
      const auto wspec = make_spec(weight);
      smkov::Solver sw_cpu(wspec), sw_gpu(wspec);
      runner.solve(sw_cpu, o_cpu);
      runner.solve(sw_gpu, o_f64);
      assert_true(compare_solvers(sw_cpu, sw_gpu) < 1e-12,
                  "Table-packed view weight matches CPU within 1e-12");
    }
    assert_true(runner.source_build_attempts() == builds_before + 1u,
                "Ten distinct view-weight sets trigger exactly one OpenCL compilation");

    // 3) Multi-chunk overlapped D2H matches single-chunk bit-for-bit, keeps bounded
    // phase timings, and cleanly resets outputs on mid-solve interrupt.
    smkov::gpu::SolveOptions o_mc = o_f64;
    o_mc.max_chunk_B = 16;
    smkov::Solver s_mc(base_spec);
    const auto rep_mc = runner.solve(s_mc, o_mc);
    assert_true(rep_mc.chunks == 4, "Multi-chunk solve ran in 4 chunks");
    assert_true(compare_solvers(s_g64_a, s_mc) == 0.0,
                "Overlapped multi-chunk D2H matches single-chunk bit-for-bit");
    assert_true(rep_mc.h2d_ms + rep_mc.kernel_ms + rep_mc.d2h_ms <= rep_mc.total_ms + 0.5,
                "Overlapped multi-chunk phase timings sum within total_ms");

    smkov::Solver s_int(base_spec);
    int cb_calls = 0;
    bool interrupted = false;
    try {
      runner.solve(
          s_int, o_mc, [&](int) { return 0.0; },
          [&]() {
            if (++cb_calls == 2)
              throw std::runtime_error("test_gpu_interrupt");
          });
    } catch (const std::runtime_error&) {
      interrupted = true;
    }
    assert_true(interrupted && cb_calls == 2, "Overlapped multi-chunk solve honors interrupt");

    // A caller may stop with the engine's own error type. The CPU must not take over then.
    bool stopped = false;
    bool cpu_ran = false;
    int stop_calls = 0;
    smkov::Solver s_stop(base_spec);
    try {
      runner.solve(
          s_stop, o_mc,
          [&](int) {
            cpu_ran = true;
            return 0.0;
          },
          [&]() {
            if (++stop_calls == 2)
              smkov::fail("stopped by the caller");
          });
    } catch (const smkov::error&) {
      stopped = true;
    }
    assert_true(stopped && !cpu_ran,
                "An interrupt with smkov::error does not fall back to the CPU");
    bool all_zero = true;
    for (double v : s_int.stream_rec)
      all_zero = all_zero && (v == 0.0);
    for (double v : s_int.terminal)
      all_zero = all_zero && (v == 0.0);
    assert_true(all_zero, "Interrupted overlapped GPU solve clears partial outputs");
    smkov::Solver s_after(base_spec);
    runner.solve(s_after, o_mc);
    assert_true(compare_solvers(s_g64_a, s_after) == 0.0,
                "Subsequent overlapped GPU solve succeeds cleanly after interrupt");

    // 4) GLM OpenCL binary cache writes a .clbin artifact into the shared OpenCL cache dir.
    namespace fs = std::filesystem;
    const fs::path glm_cl_dir =
        fs::temp_directory_path() /
        ("smkov_glm_clbin_test_" + std::to_string(smkov::runtime::detail::cs_pid()));
    std::error_code ec;
    fs::remove_all(glm_cl_dir, ec);
    fs::create_directories(glm_cl_dir, ec);
    smkov::gpu::detail::set_shared_binary_cache_dir(glm_cl_dir.string());
    const std::size_t n_glm = 256;
    std::vector<double> gx0(n_glm, 1.0), gx1(n_glm), gy(n_glm);
    for (std::size_t i = 0; i < n_glm; ++i) {
      gx1[i] = static_cast<double>(i) / static_cast<double>(n_glm);
      gy[i] = 2.0 + 1.5 * gx1[i];
    }
    smkov::glm::DesignBlock gblk;
    gblk.kind = smkov::glm::BlockKind::kDense;
    gblk.n_cols = 2;
    gblk.num_cols = {gx0.data(), gx1.data()};
    smkov::glm::DesignMatrix gdm;
    gdm.n_rows = n_glm;
    gdm.n_cols = 2;
    gdm.blocks.push_back(gblk);
    smkov::glm::FamilySpec gfspec;
    smkov::glm::FitOptions gfopt;
    smkov::gpu::GlmGpuOptions ggopt;
    ggopt.mode = smkov::gpu::GlmDeviceMode::kGpu;
    ggopt.allow_cpu_fallback = false;
    smkov::gpu::GlmGpuReport ggrep;
    const auto gfit =
        smkov::gpu::fit_glm_device(gdm, gy.data(), nullptr, nullptr, gfspec, gfopt, ggopt, &ggrep);
    assert_true(ggrep.used_gpu && std::fabs(gfit.coefficients[0] - 2.0) < 1e-10 &&
                    std::fabs(gfit.coefficients[1] - 1.5) < 1e-10,
                "GLM OpenCL fit succeeds with shared binary cache");
    int clbin_count = 0;
    for (const auto& entry : fs::directory_iterator(glm_cl_dir, ec)) {
      if (entry.is_regular_file(ec) && entry.path().extension() == ".clbin") {
        ++clbin_count;
      }
    }
    // Note: if the GLM OpenCL program was already cached in-process earlier in main(),
    // clbin_count may be 0; exercise build_program_cached directly to verify .clbin write+load.
    if (clbin_count == 0) {
      const char* trivial_src =
          "__kernel void sm_noop(__global int* x) { if (get_global_id(0)==0) x[0]=1; }";
      const auto& devs = runner.devices();
      assert_true(!devs.empty(), "At least one GPU device available for binary cache check");
      const auto& a = smkov::gpu::cl::api();
      smkov::gpu::cl::cl_int cst = smkov::gpu::cl::kSuccess;
      smkov::gpu::cl::ScopedContext ctx(
          a.CreateContext(nullptr, 1, &devs[0].device_id, nullptr, nullptr, &cst));
      std::string berr;
      bool loaded1 = false;
      bool loaded2 = false;
      const std::string trivial_str(trivial_src);
      const std::uint64_t shash = 0x51a7f00dcafe1234ULL;
      const std::string fp = devs[0].fingerprint();
      auto p1 = smkov::gpu::detail::build_program_cached(ctx.get(), devs[0].device_id, fp,
                                                         glm_cl_dir.string(), trivial_str, shash,
                                                         loaded1, berr, "-cl-std=CL1.2");
      assert_true(static_cast<bool>(p1) && !loaded1,
                  "build_program_cached compiles and saves .clbin");
      auto p2 = smkov::gpu::detail::build_program_cached(ctx.get(), devs[0].device_id, fp,
                                                         glm_cl_dir.string(), trivial_str, shash,
                                                         loaded2, berr, "-cl-std=CL1.2");
      assert_true(static_cast<bool>(p2) && loaded2, "build_program_cached loads saved .clbin");
      for (const auto& entry : fs::directory_iterator(glm_cl_dir, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".clbin") {
          ++clbin_count;
        }
      }
    }
    assert_true(clbin_count >= 1, "Shared OpenCL binary cache creates .clbin artifact on disk");
    smkov::gpu::detail::set_shared_binary_cache_dir("");
    fs::remove_all(glm_cl_dir, ec);
    std::printf(
        "[PASS] GPU f32 switch, view-weight reuse, overlapped D2H, and GLM binary cache.\n");
  }
  {
    // Parametric buffer offsets/strides in __constant meta[]: varying B and N at
    // fixed Kr reuses a single compiled OpenCL program across 1D, 2D, and Cohort.
    const int Kr = 12;
    const int Bs[] = {32, 96, 160};
    const int Ns[] = {24, 48};
    smkov::gpu::SolveOptions o_cpu;
    o_cpu.preference = smkov::gpu::DevicePreference::Cpu;

    for (int mode = 0; mode < 3; ++mode) {
      smkov::gpu::SolveOptions o_gpu;
      o_gpu.preference = smkov::gpu::DevicePreference::Gpu;
      o_gpu.allow_cpu_fallback = false;
      o_gpu.force_1d = (mode == 0);
      o_gpu.force_2d = (mode == 1);
      o_gpu.force_cohort = (mode == 2);

      const auto builds_before = runner.source_build_attempts();
      for (int B : Bs) {
        for (int N : Ns) {
          std::vector<double> r01(static_cast<std::size_t>(B) * N);
          for (int b = 0; b < B; ++b) {
            for (int n = 0; n < N; ++n)
              r01[static_cast<std::size_t>(b) * N + n] = 0.08 + 0.001 * (b % 13) + 0.0005 * n;
          }
          std::vector<double> r12(static_cast<std::size_t>(N) * (Kr + 1), 0.05);
          for (int n = 0; n < N; ++n) {
            for (int k = 0; k <= Kr; ++k)
              r12[static_cast<std::size_t>(n) * (Kr + 1) + k] = 0.04 + 0.002 * k + 0.0003 * n;
          }
          std::vector<double> pay(static_cast<std::size_t>(Kr + 1), 1.5);
          std::vector<double> init0(static_cast<std::size_t>(B) * 3u, 0.0);
          for (int b = 0; b < B; ++b)
            init0[static_cast<std::size_t>(b) * 3u] = 1.0;

          smkov::ModelSpec spec;
          spec.B = B;
          spec.S = 3;
          spec.Wt = Kr + 1;
          spec.Kr = Kr;
          spec.N = N;
          spec.has_tail = true;
          spec.h = 0.25;
          spec.whole = true;
          spec.record_every = 4;
          spec.rec_mask = 1;
          spec.need_density = true;
          spec.point_init = init0.data();
          spec.point_init_len = init0.size();
          spec.init_sb = 3;
          spec.init_ss = 1;
          spec.states.resize(3);
          spec.states[0].has_point = true;
          spec.states[0].exits.push_back(
              {1, single_table(r01, N, 1, 0), single_table(r01, N, 1, 0)});
          spec.states[1].incoming = true;
          spec.states[1].exits.push_back({2, single_table(r12, 0, Kr + 1, 1), smkov::ExprSpec{}});
          spec.states[2].incoming = true;

          smkov::TaskSpec tk;
          tk.kind = 0;
          tk.state = 1;
          tk.grid = single_table(pay, 0, 0, 1);
          tk.inflow = single_table(pay, 0, 0, 0);
          spec.tasks = {tk};
          spec.atts = {{0, false, smkov::ExprSpec{}}};
          smkov::ViewSpec v;
          v.terminal = true;
          v.sources = {{0}};
          spec.views = {v};

          smkov::Solver sc(spec), sg(spec);
          runner.solve(sc, o_cpu);
          const auto rep = runner.solve(sg, o_gpu);
          assert_true(rep.executed_mode != smkov::gpu::LaunchMode::Cpu,
                      "Parametric offset/stride test ran on GPU");
          assert_true(compare_solvers(sc, sg) < 1e-12,
                      "Parametric offset/stride GPU solve matches CPU within 1e-12");
        }
      }
      assert_true(runner.source_build_attempts() <= builds_before + 1u,
                  "Varying B and N at fixed Kr compiles at most once per launch mode");
    }
    std::printf("[PASS] GPU parametric offset/stride reuse across B and N.\n");
  }
  {
    // Shared GLM constants/enums: verify CPU vs OpenCL FP64 parity <= 1e-14 across
    // logit, probit, cloglog, and log link clamp boundaries.
    const std::size_t n = 256;
    std::vector<double> x(n);
    std::vector<double> off(n);
    std::vector<double> y_bin(n);
    std::vector<double> y_pois(n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
      // Include extreme offsets near logit (+/-30), probit (+/-8.2), cloglog (-37/3.6).
      const int bucket = static_cast<int>(i % 8);
      off[i] = (bucket == 0)   ? -35.0
               : (bucket == 1) ? 35.0
               : (bucket == 2) ? -9.5
               : (bucket == 3) ? 9.5
               : (bucket == 4) ? -40.0
               : (bucket == 5) ? 4.5
                               : 0.25 * x[i];
      y_bin[i] = (off[i] + 0.4 * x[i] >= 0.0) ? 1.0 : 0.0;
      y_pois[i] = (i % 4 == 0) ? 0.0 : (1.0 + static_cast<double>(i % 5));
    }
    smkov::glm::DesignMatrix dm;
    dm.n_rows = n;
    dm.n_cols = 2;
    dm.n_terms = 1;
    dm.has_intercept = true;
    dm.intercept_col = 0;
    smkov::glm::DesignBlock b0;
    b0.kind = smkov::glm::BlockKind::kIntercept;
    b0.col_offset = 0;
    b0.n_cols = 1;
    b0.term_index = 0;
    smkov::glm::DesignBlock b1;
    b1.kind = smkov::glm::BlockKind::kDense;
    b1.col_offset = 1;
    b1.n_cols = 1;
    b1.term_index = 1;
    b1.num_cols = {x.data()};
    dm.blocks = {b0, b1};

    const smkov::glm::LinkKind links[] = {smkov::glm::LinkKind::kLogit,
                                          smkov::glm::LinkKind::kProbit,
                                          smkov::glm::LinkKind::kCloglog};
    for (smkov::glm::LinkKind lk : links) {
      smkov::glm::FamilySpec spec;
      spec.family = smkov::glm::FamilyKind::kBinomial;
      spec.link = lk;
      smkov::glm::FitOptions fopt;
      fopt.threads = 2;
      fopt.compress = smkov::glm::CompressMode::kOff;
      fopt.maxit = 25;
      const auto r_cpu = smkov::glm::fit_glm(dm, y_bin.data(), nullptr, off.data(), spec, fopt);
      smkov::gpu::GlmGpuOptions gopt;
      gopt.mode = smkov::gpu::GlmDeviceMode::kGpu;
      gopt.allow_cpu_fallback = false;
      smkov::gpu::GlmGpuReport grep;
      const auto r_gpu = smkov::gpu::fit_glm_device(dm, y_bin.data(), nullptr, off.data(), spec,
                                                    fopt, gopt, &grep);
      assert_true(grep.used_gpu, "GLM clamp-boundary test executed on GPU");
      assert_true(std::fabs(r_cpu.deviance - r_gpu.deviance) <=
                      1e-13 * std::max(1.0, std::fabs(r_cpu.deviance)),
                  "GLM clamp-boundary GPU deviance matches CPU");
      for (std::size_t j = 0; j < r_cpu.coefficients.size(); ++j) {
        assert_true(std::fabs(r_cpu.coefficients[j] - r_gpu.coefficients[j]) <= 1e-12,
                    "GLM clamp-boundary GPU coefficients match CPU");
      }
    }
    // Also check Poisson/log with extreme negative offset clamping.
    std::vector<double> off_log(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      off_log[i] = (i % 8 == 0) ? -750.0 : (0.1 * x[i]);
    }
    smkov::glm::FamilySpec pspec;
    pspec.family = smkov::glm::FamilyKind::kPoisson;
    pspec.link = smkov::glm::LinkKind::kLog;
    smkov::glm::FitOptions fopt;
    fopt.threads = 2;
    fopt.compress = smkov::glm::CompressMode::kOff;
    const auto p_cpu = smkov::glm::fit_glm(dm, y_pois.data(), nullptr, off_log.data(), pspec, fopt);
    smkov::gpu::GlmGpuOptions gopt;
    gopt.mode = smkov::gpu::GlmDeviceMode::kGpu;
    gopt.allow_cpu_fallback = false;
    smkov::gpu::GlmGpuReport prep;
    const auto p_gpu = smkov::gpu::fit_glm_device(dm, y_pois.data(), nullptr, off_log.data(), pspec,
                                                  fopt, gopt, &prep);
    assert_true(prep.used_gpu, "GLM Poisson clamp test executed on GPU");
    assert_true(std::fabs(p_cpu.deviance - p_gpu.deviance) <=
                    1e-13 * std::max(1.0, std::fabs(p_cpu.deviance)),
                "GLM Poisson clamp GPU deviance matches CPU");
    for (std::size_t j = 0; j < p_cpu.coefficients.size(); ++j) {
      assert_true(std::fabs(p_cpu.coefficients[j] - p_gpu.coefficients[j]) <= 1e-12,
                  "GLM Poisson clamp GPU coefficients match CPU");
    }
    std::printf("[PASS] GPU GLM shared constants/enums clamp-boundary parity.\n");
  }
  {
    // GlmBufferPool shrink rule: oversized (>32 MiB and >4x need) buffers shrink cleanly.
    const auto& devs = runner.devices();
    assert_true(!devs.empty(), "At least one GPU device for GLM buffer shrink test");
    auto* st = smkov::gpu::detail::glm_cl_cache().get_or_init(devs[0]);
    assert_true(st != nullptr && st->ok, "GLM OpenCL state initialized for shrink test");
    smkov::gpu::detail::GlmBufferSlot slot;
    const std::size_t big = 40ULL << 20;
    const std::size_t small = 1ULL << 20;
    assert_true(smkov::gpu::detail::ensure_glm_buffer(st->context.get(), slot,
                                                      smkov::gpu::cl::kMemReadOnly, big) &&
                    slot.bytes == big,
                "ensure_glm_buffer allocates 40 MiB buffer");
    assert_true(smkov::gpu::detail::ensure_glm_buffer(st->context.get(), slot,
                                                      smkov::gpu::cl::kMemReadOnly, 16ULL << 20) &&
                    slot.bytes == big,
                "ensure_glm_buffer keeps 40 MiB buffer when <= 4x need");
    assert_true(smkov::gpu::detail::ensure_glm_buffer(st->context.get(), slot,
                                                      smkov::gpu::cl::kMemReadOnly, small) &&
                    slot.bytes == small,
                "ensure_glm_buffer shrinks >32 MiB buffer when >4x need");
    std::printf("[PASS] GPU GLM buffer pool shrink rule.\n");
  }
  std::printf("[ALL PASS] smkov GPU backend verified.\n");
  return 0;
}
