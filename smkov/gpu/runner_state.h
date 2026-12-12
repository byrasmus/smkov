// smkov GPU runner: hardware-adaptive execution, program caching, VRAM
// chunking, and transparent CPU fallback.
//
// Executes any whole-horizon smkov::Solver via the optimal backend for the
// current host and GPU hardware:
//   * queries available OpenCL devices (zero build-time GPU SDK);
//   * chooses CPU vs GPU 1D (coalesced SoA) vs GPU 2D Cooperative (shared
//     memory duration reduction) using planner.h + driver kernel info;
//   * caches OpenCL contexts, command queues, and compiled binaries;
//   * chunks large portfolios automatically to fit within VRAM ceilings;
//   * falls back cleanly to smkov::solve_whole() on any GPU/driver error.

#ifndef SMKOV_GPU_RUNNER_STATE_H
#define SMKOV_GPU_RUNNER_STATE_H

#include <smkov/cpu/solver.h>
#include <smkov/gpu/binary_cache.h>
#include <smkov/gpu/device.h>
#include <smkov/gpu/kernel_source.h>
#include <smkov/gpu/opencl_loader.h>
#include <smkov/gpu/planner.h>
#include <smkov/module/calibration.h>
#include <smkov/module/compiled_module_cache.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace gpu {

enum class SimulatedFailure { None, NoFp64, BuildError, Oom, ExecutionError, LostDevice };

// Parse a simulated GPU failure name ("no_fp64", "build", "oom", "lost",
// "exec", "execution"). Unknown strings return SimulatedFailure::None.
inline SimulatedFailure parse_simulated_failure(std::string_view kind) {
  if (kind == "no_fp64") {
    return SimulatedFailure::NoFp64;
  }
  if (kind == "build") {
    return SimulatedFailure::BuildError;
  }
  if (kind == "oom") {
    return SimulatedFailure::Oom;
  }
  if (kind == "lost") {
    return SimulatedFailure::LostDevice;
  }
  if (kind == "exec" || kind == "execution") {
    return SimulatedFailure::ExecutionError;
  }
  return SimulatedFailure::None;
}

struct SolveOptions {
  DevicePreference preference = DevicePreference::Auto;
  Precision precision = Precision::Float64;  // Float64 default; Float32 opt-in
  int device_index = -1;                     // -1 = auto-select strongest GPU for precision
  int cpu_threads = 0;                       // 0 = all available threads
  bool allow_cpu_fallback = true;
  bool record_calibration = true;
  bool force_1d = false;
  bool force_2d = false;
  bool force_cohort = false;
  int max_chunk_B = 0;                // 0 = automatic VRAM-safe chunking
  bool simulate_gpu_failure = false;  // legacy flag: maps to ExecutionError
  SimulatedFailure sim_failure = SimulatedFailure::None;
  bool simulate_unavailable = false;
  const IrRegistry* functions = nullptr;  // of the solver's row functions, default the global one
};

// Apply a canonical device mode string ("auto", "cpu", "gpu", "gpu:1d",
// "gpu:2d", "gpu:cohort") to `opt`. Returns false if `mode` is unrecognized.
inline bool parse_device_mode(std::string_view mode, SolveOptions& opt, bool has_counters = false) {
  opt.force_1d = false;
  opt.force_2d = false;
  opt.force_cohort = false;
  if (mode == "auto") {
    opt.preference = has_counters ? DevicePreference::Cpu : DevicePreference::Auto;
    return true;
  }
  if (mode == "cpu") {
    opt.preference = DevicePreference::Cpu;
    return true;
  }
  if (mode == "gpu") {
    opt.preference = DevicePreference::Gpu;
    return true;
  }
  if (mode == "gpu:1d") {
    opt.preference = DevicePreference::Gpu;
    opt.force_1d = true;
    return true;
  }
  if (mode == "gpu:2d") {
    opt.preference = DevicePreference::Gpu;
    opt.force_2d = true;
    return true;
  }
  if (mode == "gpu:cohort") {
    opt.preference = DevicePreference::Gpu;
    opt.force_cohort = true;
    return true;
  }
  return false;
}

// Load persisted device calibrations from `path` directly into
// `global_plan_cache()` without round-tripping through a binding layer.
// Returns the cache revision after loading.
inline std::uint64_t load_plan_cache_file(const std::string& path, const std::string& machine) {
  const auto records = smkov::runtime::load_device_calibrations(path, machine);
  if (!records.empty()) {
    std::vector<CalibrationRecord> out;
    out.reserve(records.size());
    for (const auto& rec : records) {
      CalibrationRecord cr;
      cr.key = rec.key;
      cr.entry.cpu_ms = std::isfinite(rec.cpu_ms) ? rec.cpu_ms : 0.0;
      cr.entry.gpu_ms = std::isfinite(rec.gpu_ms) ? rec.gpu_ms : 0.0;
      cr.entry.best_gpu_mode = parse_gpu_launch_mode(rec.best_gpu_mode);
      // An unusable time is no measurement, not a run of zero milliseconds.
      cr.entry.has_cpu = rec.has_cpu && PlanCache::usable(rec.cpu_ms);
      cr.entry.has_gpu = rec.has_gpu && PlanCache::usable(rec.gpu_ms);
      out.push_back(std::move(cr));
    }
    global_plan_cache().import_all(out);
  }
  return global_plan_cache().revision();
}

// Persist `global_plan_cache()` directly to `path`. On success, sets
// `saved_revision` to the exported snapshot's revision and returns true.
inline bool save_plan_cache_file(const std::string& path, const std::string& machine,
                                 std::uint64_t& saved_revision) {
  std::uint64_t revision = 0;
  const auto snap = global_plan_cache().export_snapshot(revision);
  if (snap.empty()) {
    return false;
  }
  std::vector<smkov::runtime::DeviceCalibrationRecord> records;
  records.reserve(snap.size());
  for (const auto& rec : snap) {
    smkov::runtime::DeviceCalibrationRecord out;
    out.key = rec.key;
    out.cpu_ms = rec.entry.cpu_ms;
    out.gpu_ms = rec.entry.gpu_ms;
    out.best_gpu_mode = launch_mode_label(rec.entry.best_gpu_mode);
    out.has_cpu = rec.entry.has_cpu;
    out.has_gpu = rec.entry.has_gpu;
    records.push_back(std::move(out));
  }
  if (!smkov::runtime::save_device_calibrations(path, machine, records)) {
    return false;
  }
  saved_revision = revision;
  return true;
}

struct SolveReport {
  LaunchMode executed_mode = LaunchMode::Cpu;
  Precision precision = Precision::Float64;
  bool fell_back_to_cpu = false;
  std::string device_name = "CPU";
  std::string plan_reason;
  std::string fallback_reason;
  int chunks = 1;
  int row_groups = 0;
  std::size_t local_size = 0;
  double compile_ms = 0.0;
  double h2d_ms = 0.0;
  double kernel_ms = 0.0;
  double d2h_ms = 0.0;
  double total_ms = 0.0;
};

namespace detail {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline std::size_t prev_power_of_two(std::size_t n) {
  std::size_t p = 1;
  while ((p << 1) <= n)
    p <<= 1;
  return p;
}

inline void reset_solver_outputs(smkov::Solver& s) {
  const std::size_t T = static_cast<std::size_t>(s.R) + 1u;
  for (int type = 0; type < 5; ++type) {
    if (!(s.rec_mask & (1 << type)) || s.rec_ptr[type] == nullptr)
      continue;
    const std::size_t len = T * static_cast<std::size_t>(s.B) * static_cast<std::size_t>(s.S) *
                            (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
    std::memset(s.rec_ptr[type], 0, len * sizeof(double));
  }
  std::fill(s.stream_rec.begin(), s.stream_rec.end(), 0.0);
  std::fill(s.terminal.begin(), s.terminal.end(), 0.0);
}

inline void scatter_rec_chunk(const double* src, double* dst, int type, int b0, int chunk_B, int B,
                              int S, int Kr, int R) {
  const std::size_t T = static_cast<std::size_t>(R) + 1u;
  const std::size_t cB = static_cast<std::size_t>(chunk_B);
  const std::size_t gB = static_cast<std::size_t>(B);
  const std::size_t gS = static_cast<std::size_t>(S);
  const std::size_t slice = T * cB;
  const int K = (type == 4) ? Kr : 1;
  for (int k = 0; k < K; ++k) {
    for (int s = 0; s < S; ++s) {
      const std::size_t src_off =
          T * cB * (static_cast<std::size_t>(s) + gS * static_cast<std::size_t>(k));
      const std::size_t dst_off =
          T * (static_cast<std::size_t>(b0) +
               gB * (static_cast<std::size_t>(s) + gS * static_cast<std::size_t>(k)));
      std::memcpy(dst + dst_off, src + src_off, slice * sizeof(double));
    }
  }
}

struct CachedProgram {
  cl::ScopedProgram program;
  cl::ScopedKernel kernel;
  cl::ScopedKernel k_steps;
  cl::ScopedKernel k_evolve;
  cl::ScopedKernel k_collect;
  std::string source;
  LaunchMode mode = LaunchMode::Gpu1D;
  Precision precision = Precision::Float64;
  std::size_t max_wg = 64;
  std::size_t pref_mult = 32;
  std::uint64_t last_used = 0;
};

struct PooledBuffer {
  cl::ScopedBuffer buf;
  std::size_t cap = 0;
  cl::cl_ulong flags = 0;
  std::uint64_t epoch = 0;
  std::uint64_t content_hash = 0;
  std::size_t content_bytes = 0;
  bool content_is_f32 = false;
};

struct FailedProgramEntry {
  std::uint64_t source_hash = 0;
  std::size_t source_len = 0;
  LaunchMode mode = LaunchMode::Gpu1D;
  Precision precision = Precision::Float64;
  std::string error;
  std::uint64_t last_used = 0;
};

struct DeviceRuntime {
  static constexpr std::size_t kMaxCachedPrograms = 64;
  static constexpr std::size_t kMaxFailedPrograms = 64;
  std::mutex exec_mu;  // Per-device execution lock (allows concurrent multi-GPU solves)
  DeviceInfo info;
  cl::ScopedContext context;
  cl::ScopedQueue queue;
  cl::ScopedQueue d2h_queue;
  std::unordered_map<std::uint64_t, std::vector<std::unique_ptr<CachedProgram>>> programs;
  std::size_t program_count = 0;
  std::uint64_t program_clock = 0;
  std::vector<FailedProgramEntry> failed_programs;
  std::uint64_t source_build_attempts = 0;
  std::unordered_map<std::string, PooledBuffer> buffers;
  std::vector<float> f32_stage;
  std::uint64_t buffer_epoch = 0;
};

}  // namespace detail

class Runner {
 public:
  // Probes and resets use the original hardware capabilities even when the
  // device already has a shared block at construction time.
  Runner() : devices_(detail::device_registry().snapshot(&raw_devices_)) {}

  const std::vector<DeviceInfo>& devices() const {
    return devices_;
  }

  bool has_fp64_gpu() const {
    return pick_best_gpu(devices_, -1, Precision::Float64) >= 0;
  }
  bool has_gpu(Precision prec = Precision::Float64) const {
    return pick_best_gpu(devices_, -1, prec) >= 0;
  }

  void mark_device_blocked(const std::string& fingerprint, const std::string& reason) {
    const std::string msg = reason.empty() ? "driver safety probe failed" : reason;
    detail::device_registry().mark_blocked(fingerprint, msg);
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& d : devices_) {
      if (d.fingerprint() == fingerprint) {
        d.available = false;
        d.unavailable_reason = msg;
        d.fp32_unavailable_reason = msg;
      }
    }
  }

  void clear_blocked_devices() {
    detail::device_registry().clear_blocked();
    std::lock_guard<std::mutex> lock(mu_);
    devices_ = raw_devices_;
  }

  void set_binary_cache_dir(const std::string& dir) {
    std::lock_guard<std::mutex> lock(mu_);
    binary_cache_dir_ = dir;
    detail::set_shared_binary_cache_dir(dir);
  }

  // Waits for the solve that runs on each device, which uses its programs under `exec_mu`.
  void clear_program_cache() {
    std::vector<detail::DeviceRuntime*> runtimes;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto& kv : runtimes_)
        runtimes.push_back(kv.second.get());
    }
    for (detail::DeviceRuntime* runtime : runtimes) {
      std::lock_guard<std::mutex> lock(runtime->exec_mu);
      runtime->programs.clear();
      runtime->program_count = 0;
      runtime->failed_programs.clear();
      runtime->source_build_attempts = 0;
    }
  }

  std::uint64_t source_build_attempts() {
    std::lock_guard<std::mutex> lock(mu_);
    std::uint64_t total = 0;
    for (const auto& kv : runtimes_) {
      total += kv.second->source_build_attempts;
    }
    return total;
  }

  // Minimal IEEE-754 compile + execute probe on one OpenCL device.
  // Designed to run once per (vendor, device, driver) in an isolated subprocess
  // so a buggy OpenCL driver can never crash the caller's session.
  bool probe_device(int device_index, std::string& reason, Precision prec = Precision::Float64);

  ExecutionPlan plan(const smkov::Solver& s, const SolveOptions& opt = {}) const;
  SolveReport solve(smkov::Solver& s, const SolveOptions& opt = {});

  // Hosts provide their CPU kernel and interrupt hook together. The callback
  // receives the thread budget and returns elapsed CPU milliseconds.
  template <class RunCpu>
  SolveReport solve(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu);

  template <class RunCpu, class Interrupt>
  SolveReport solve(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu,
                    Interrupt&& interrupt);

 private:
  const DeviceInfo* selected_device(const SolveOptions& opt) const;
  std::string unavailable_reason(const SolveOptions& opt) const;

  detail::DeviceRuntime* ensure_runtime(const DeviceInfo& dev, std::string& err) {
    auto it = runtimes_.find(dev.device_id);
    if (it != runtimes_.end())
      return it->second.get();

    cl::ScopedContext ctx;
    cl::ScopedQueue q;
    if (!cl::create_context_and_queue(dev.device_id, ctx, q, err))
      return nullptr;

    auto rt = std::make_unique<detail::DeviceRuntime>();
    rt->info = dev;
    rt->context = std::move(ctx);
    rt->queue = std::move(q);
    const cl::Api& a = cl::api();
    if (a.Flush != nullptr && a.WaitForEvents != nullptr && a.ReleaseEvent != nullptr) {
      cl::cl_int qst = cl::kSuccess;
      cl::ScopedQueue dq(a.CreateCommandQueue(rt->context.get(), dev.device_id, 0, &qst));
      if (dq && qst == cl::kSuccess) {
        rt->d2h_queue = std::move(dq);
      }
    }
    detail::DeviceRuntime* raw = rt.get();
    runtimes_.emplace(dev.device_id, std::move(rt));
    return raw;
  }

  cl::cl_handle ensure_buffer(detail::DeviceRuntime& rt, const char* slot, cl::cl_ulong flags,
                              std::size_t bytes, std::string& err) {
    constexpr std::size_t kShrinkMinBytes = 32ULL << 20;
    const std::size_t need = std::max<std::size_t>(8, bytes);
    auto& entry = rt.buffers[slot];
    const bool oversized = (entry.cap > kShrinkMinBytes && entry.cap > need * 4u);
    if (entry.buf && entry.cap >= need && entry.flags == flags && !oversized) {
      entry.epoch = rt.buffer_epoch;
      return entry.buf.get();
    }
    // Release old buffer first so reallocation does not temporarily double VRAM.
    entry.buf.reset();
    entry.cap = 0;
    const cl::Api& a = cl::api();
    cl::cl_int st = cl::kSuccess;
    entry.buf.reset(a.CreateBuffer(rt.context.get(), flags, need, nullptr, &st));
    if (!entry.buf || st != cl::kSuccess) {
      // Reclaim inactive pooled buffers from earlier solves and retry once.
      for (auto& kv : rt.buffers) {
        if (kv.second.epoch != rt.buffer_epoch && kv.second.buf) {
          kv.second.buf.reset();
          kv.second.cap = 0;
          kv.second.content_hash = 0;
          kv.second.content_bytes = 0;
        }
      }
      st = cl::kSuccess;
      entry.buf.reset(a.CreateBuffer(rt.context.get(), flags, need, nullptr, &st));
    }
    if (!entry.buf || st != cl::kSuccess) {
      err = std::string("clCreateBuffer(") + slot + ") failed (" + std::to_string(st) +
            ", bytes=" + std::to_string(need) + ")";
      return nullptr;
    }
    entry.cap = need;
    entry.flags = flags;
    entry.epoch = rt.buffer_epoch;
    entry.content_hash = 0;
    entry.content_bytes = 0;
    entry.content_is_f32 = false;
    return entry.buf.get();
  }

  static std::uint64_t hash_bytes(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = 14695981039346656037ULL ^ static_cast<std::uint64_t>(bytes);
    std::size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
      std::uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      h ^= w;
      h *= 1099511628211ULL;
    }
    for (; i < bytes; ++i) {
      h ^= static_cast<std::uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
  }

  bool upload_static_buffer(detail::DeviceRuntime& rt, const char* name, std::size_t bytes,
                            const void* data, cl::cl_handle& out_buf, std::string& err) {
    out_buf = ensure_buffer(rt, name, cl::kMemReadOnly, bytes, err);
    if (!out_buf)
      return false;
    auto& entry = rt.buffers[name];
    // Deduplicate H2D writes for modest static inputs (<= 2 MiB) where hashing
    // is sub-millisecond and repeated prepared solves skip PCIe writes cleanly.
    const bool check_hash = (bytes <= (2u << 20));
    const std::uint64_t h = check_hash ? hash_bytes(data, bytes) : 0ULL;
    if (check_hash && !entry.content_is_f32 && entry.content_bytes == bytes &&
        entry.content_hash == h) {
      return true;  // Identical static read-only input already resident on GPU.
    }
    // Blocking write (CL_TRUE) ensures host staging buffers stay valid until DMA completes
    // and content_hash is recorded only after the device buffer holds the uploaded bytes.
    const cl::cl_int st = cl::api().EnqueueWriteBuffer(rt.queue.get(), out_buf, 1, 0, bytes, data,
                                                       0, nullptr, nullptr);
    if (st != cl::kSuccess) {
      entry.content_hash = 0;
      entry.content_bytes = 0;
      entry.content_is_f32 = false;
      err = std::string("clEnqueueWriteBuffer(") + name + ") failed (" + std::to_string(st) + ")";
      return false;
    }
    entry.content_hash = h;
    entry.content_bytes = check_hash ? bytes : 0u;
    entry.content_is_f32 = false;
    return true;
  }

  // Upload a static read-only double array in FP64 or FP32. Hashes the source
  // double bytes before any FP32 downcast so repeated solves skip both float
  // conversion and PCIe DMA while distinguishing f64 vs f32 resident content.
  bool upload_static_reals(detail::DeviceRuntime& rt, const char* name, const double* src,
                           std::size_t count, bool is_f32, cl::cl_handle& out_buf,
                           std::string& err) {
    const std::size_t src_bytes = count * sizeof(double);
    const std::size_t dev_bytes = count * (is_f32 ? sizeof(float) : sizeof(double));
    out_buf = ensure_buffer(rt, name, cl::kMemReadOnly, dev_bytes, err);
    if (!out_buf)
      return false;
    auto& entry = rt.buffers[name];
    const bool check_hash = (src_bytes <= (2u << 20));
    const std::uint64_t h = check_hash ? hash_bytes(src, src_bytes) : 0ULL;
    if (check_hash && entry.content_is_f32 == is_f32 && entry.content_bytes == src_bytes &&
        entry.content_hash == h) {
      return true;
    }
    const void* upload_ptr = src;
    if (is_f32) {
      constexpr std::size_t kStageShrinkFloats = (32ULL << 20) / sizeof(float);
      if (rt.f32_stage.capacity() > kStageShrinkFloats && rt.f32_stage.capacity() > count * 4u) {
        std::vector<float>().swap(rt.f32_stage);
      }
      rt.f32_stage.resize(count);
      float* dst = rt.f32_stage.data();
      if (count >= 65536u) {
        const int team = std::max(1, std::min(smkov::threading::max_threads(), 8));
        smkov::threading::for_static(team, count, [&](int, std::size_t i0, std::size_t i1) {
          for (std::size_t i = i0; i < i1; ++i)
            dst[i] = static_cast<float>(src[i]);
        });
      } else {
        for (std::size_t i = 0; i < count; ++i)
          dst[i] = static_cast<float>(src[i]);
      }
      upload_ptr = dst;
    }
    const cl::cl_int st = cl::api().EnqueueWriteBuffer(rt.queue.get(), out_buf, 1, 0, dev_bytes,
                                                       upload_ptr, 0, nullptr, nullptr);
    if (st != cl::kSuccess) {
      entry.content_hash = 0;
      entry.content_bytes = 0;
      entry.content_is_f32 = false;
      err = std::string("clEnqueueWriteBuffer(") + name + ") failed (" + std::to_string(st) + ")";
      return false;
    }
    entry.content_hash = h;
    entry.content_bytes = check_hash ? src_bytes : 0u;
    entry.content_is_f32 = is_f32;
    return true;
  }

  // Upload a pre-packed FP32 array directly without double staging or downcast.
  bool upload_static_f32(detail::DeviceRuntime& rt, const char* name, const float* src,
                         std::size_t count, cl::cl_handle& out_buf, std::string& err) {
    const std::size_t dev_bytes = count * sizeof(float);
    out_buf = ensure_buffer(rt, name, cl::kMemReadOnly, dev_bytes, err);
    if (!out_buf)
      return false;
    auto& entry = rt.buffers[name];
    const bool check_hash = (dev_bytes <= (2u << 20));
    const std::uint64_t h = check_hash ? hash_bytes(src, dev_bytes) : 0ULL;
    if (check_hash && entry.content_is_f32 && entry.content_bytes == dev_bytes &&
        entry.content_hash == h) {
      return true;
    }
    const cl::cl_int st = cl::api().EnqueueWriteBuffer(rt.queue.get(), out_buf, 1, 0, dev_bytes,
                                                       src, 0, nullptr, nullptr);
    if (st != cl::kSuccess) {
      entry.content_hash = 0;
      entry.content_bytes = 0;
      entry.content_is_f32 = false;
      err = std::string("clEnqueueWriteBuffer(") + name + ") failed (" + std::to_string(st) + ")";
      return false;
    }
    entry.content_hash = h;
    entry.content_bytes = check_hash ? dev_bytes : 0u;
    entry.content_is_f32 = true;
    return true;
  }

  detail::CachedProgram* ensure_program(detail::DeviceRuntime& rt, const GeneratedKernel& gk,
                                        Precision prec, double& compile_ms, std::string& err) {
    auto it = rt.programs.find(gk.source_hash);
    if (it != rt.programs.end()) {
      for (const auto& entry : it->second) {
        if (entry->mode == gk.mode && entry->precision == prec && entry->source == gk.source) {
          entry->last_used = ++rt.program_clock;
          compile_ms = 0.0;
          return entry.get();
        }
      }
    }

    for (auto& failed : rt.failed_programs) {
      if (failed.source_hash == gk.source_hash && failed.source_len == gk.source.size() &&
          failed.mode == gk.mode && failed.precision == prec) {
        failed.last_used = ++rt.program_clock;
        err = failed.error;
        compile_ms = 0.0;
        return nullptr;
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const cl::Api& a = cl::api();
    cl::cl_handle dev_id = rt.info.device_id;
    cl::cl_int st = cl::kSuccess;
    bool built_from_binary = false;
    cl::ScopedProgram prog = detail::build_program_cached(
        rt.context.get(), dev_id, rt.info.fingerprint(), binary_cache_dir_, gk.source,
        gk.source_hash, built_from_binary, err);
    if (!built_from_binary) {
      ++rt.source_build_attempts;
    }
    if (!prog) {
      if (rt.failed_programs.size() >= detail::DeviceRuntime::kMaxFailedPrograms) {
        auto oldest = std::min_element(
            rt.failed_programs.begin(), rt.failed_programs.end(),
            [](const detail::FailedProgramEntry& a, const detail::FailedProgramEntry& b) {
              return a.last_used < b.last_used;
            });
        if (oldest != rt.failed_programs.end()) {
          rt.failed_programs.erase(oldest);
        }
      }
      rt.failed_programs.push_back(
          {gk.source_hash, gk.source.size(), gk.mode, prec, err, ++rt.program_clock});
      return nullptr;
    }

    auto cp = std::make_unique<detail::CachedProgram>();
    cp->program = std::move(prog);
    cp->source = gk.source;
    cp->mode = gk.mode;
    cp->precision = prec;
    cp->last_used = ++rt.program_clock;
    cl::cl_handle wg_kern = nullptr;
    if (gk.mode == LaunchMode::GpuCohort) {
      cp->k_steps.reset(a.CreateKernel(cp->program.get(), "smkov_cohort_steps", &st));
      if (!cp->k_steps || st != cl::kSuccess) {
        err = "clCreateKernel(smkov_cohort_steps) failed (" + std::to_string(st) + ")";
        return nullptr;
      }
      cp->k_evolve.reset(a.CreateKernel(cp->program.get(), "smkov_cohort_evolve", &st));
      if (!cp->k_evolve || st != cl::kSuccess) {
        err = "clCreateKernel(smkov_cohort_evolve) failed (" + std::to_string(st) + ")";
        return nullptr;
      }
      cp->k_collect.reset(a.CreateKernel(cp->program.get(), "smkov_cohort_collect", &st));
      if (!cp->k_collect || st != cl::kSuccess) {
        err = "clCreateKernel(smkov_cohort_collect) failed (" + std::to_string(st) + ")";
        return nullptr;
      }
      wg_kern = cp->k_evolve.get();
    } else {
      const char* entry = (gk.mode == LaunchMode::Gpu2DCoop) ? "smkov_solve_2d" : "smkov_solve_1d";
      cp->kernel.reset(a.CreateKernel(cp->program.get(), entry, &st));
      if (!cp->kernel || st != cl::kSuccess) {
        err = std::string("clCreateKernel(") + entry + ") failed (" + std::to_string(st) + ")";
        return nullptr;
      }
      wg_kern = cp->kernel.get();
    }
    a.GetKernelWorkGroupInfo(wg_kern, dev_id, cl::kKernelWorkGroupSize, sizeof(cp->max_wg),
                             &cp->max_wg, nullptr);
    a.GetKernelWorkGroupInfo(wg_kern, dev_id, cl::kKernelPreferredWorkGroupSizeMultiple,
                             sizeof(cp->pref_mult), &cp->pref_mult, nullptr);
    if (cp->max_wg == 0)
      cp->max_wg = rt.info.max_work_group_size;
    if (cp->pref_mult == 0)
      cp->pref_mult = rt.info.subgroup_width;

    // Enforce bounded LRU program cache per device.
    while (rt.program_count >= detail::DeviceRuntime::kMaxCachedPrograms) {
      std::uint64_t victim_key = 0;
      std::size_t victim_idx = 0;
      std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
      bool found = false;
      for (const auto& kv : rt.programs) {
        for (std::size_t i = 0; i < kv.second.size(); ++i) {
          if (kv.second[i]->last_used < oldest) {
            oldest = kv.second[i]->last_used;
            victim_key = kv.first;
            victim_idx = i;
            found = true;
          }
        }
      }
      if (!found)
        break;
      auto& vec = rt.programs[victim_key];
      vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(victim_idx));
      if (vec.empty())
        rt.programs.erase(victim_key);
      --rt.program_count;
    }

    compile_ms = detail::elapsed_ms(t0);
    detail::CachedProgram* raw = cp.get();
    rt.programs[gk.source_hash].push_back(std::move(cp));
    ++rt.program_count;
    return raw;
  }

  bool execute_on_gpu(smkov::Solver& s, const DeviceInfo& dev, const ExecutionPlan& ep,
                      const detail::KernelFactorData& tables, SolveReport& rep, std::string& err,
                      const std::function<void()>& interrupt);

  std::vector<DeviceInfo> raw_devices_;
  std::vector<DeviceInfo> devices_;
  std::mutex mu_;
  std::string binary_cache_dir_;
  std::unordered_map<cl::cl_handle, std::unique_ptr<detail::DeviceRuntime>> runtimes_;
};

}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {

inline bool Runner::probe_device(int device_index, std::string& reason, Precision prec) {
  if (device_index < 0 || static_cast<std::size_t>(device_index) >= raw_devices_.size()) {
    reason = "invalid GPU device index";
    return false;
  }
  const DeviceInfo& dev = raw_devices_[static_cast<std::size_t>(device_index)];
  if (!dev.supports(prec)) {
    const std::string& why =
        (prec == Precision::Float32) ? dev.fp32_unavailable_reason : dev.unavailable_reason;
    reason = why.empty() ? "device lacks required floating-point support" : why;
    return false;
  }
  cl::ScopedContext ctx;
  cl::ScopedQueue q;
  if (!cl::create_context_and_queue(dev.device_id, ctx, q, reason)) {
    return false;
  }
  const cl::Api& a = cl::api();
  cl::cl_int st = cl::kSuccess;
  const char* probe_src = (prec == Precision::Float32)
                              ? "__kernel void smkov_probe(__global float* out) {\n"
                                "  if (get_global_id(0) == 0) out[0] = 1.5f + 2.5f;\n"
                                "}\n"
                              : "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                                "__kernel void smkov_probe(__global double* out) {\n"
                                "  if (get_global_id(0) == 0) out[0] = 1.5 + 2.5;\n"
                                "}\n";
  const auto prog = cl::build_program_from_source(ctx.get(), dev.device_id, probe_src, reason,
                                                  "OpenCL probe", 300);
  if (!prog) {
    return false;
  }
  cl::ScopedKernel kern(a.CreateKernel(prog.get(), "smkov_probe", &st));
  if (!kern || st != cl::kSuccess) {
    reason = "clCreateKernel(smkov_probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  const std::size_t elem_sz = (prec == Precision::Float32) ? sizeof(float) : sizeof(double);
  cl::ScopedBuffer buf(a.CreateBuffer(ctx.get(), cl::kMemWriteOnly, elem_sz, nullptr, &st));
  if (!buf || st != cl::kSuccess) {
    reason = "clCreateBuffer(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  cl::cl_handle bh = buf.get();
  st = a.SetKernelArg(kern.get(), 0, sizeof(cl::cl_handle), &bh);
  if (st != cl::kSuccess) {
    reason = "clSetKernelArg(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  const std::size_t gsz = 1;
  const std::size_t lsz = 1;
  st = a.EnqueueNDRangeKernel(q.get(), kern.get(), 1, nullptr, &gsz, &lsz, 0, nullptr, nullptr);
  if (st != cl::kSuccess) {
    reason = "clEnqueueNDRangeKernel(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  st = a.Finish(q.get());
  if (st != cl::kSuccess) {
    reason = "clFinish(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  double val = 0.0;
  if (prec == Precision::Float32) {
    float fval = 0.0f;
    st = a.EnqueueReadBuffer(q.get(), buf.get(), 1, 0, sizeof(float), &fval, 0, nullptr, nullptr);
    val = static_cast<double>(fval);
  } else {
    st = a.EnqueueReadBuffer(q.get(), buf.get(), 1, 0, sizeof(double), &val, 0, nullptr, nullptr);
  }
  if (st != cl::kSuccess) {
    reason = "clEnqueueReadBuffer(probe) failed (" + std::to_string(st) + ")";
    return false;
  }
  if (val != 4.0) {
    reason = "OpenCL probe returned wrong value";
    return false;
  }
  reason.clear();
  return true;
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_RUNNER_STATE_H
