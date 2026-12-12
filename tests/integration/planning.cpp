// The planning and table code of the smkov engine, used directly from C++.
//
// Checks the grid against the scheme's closed forms, the placing of events
// on it, the pruning of a model to what its outputs need, the IR table
// interpreter, the tabulation of a row function and an XGBoost forest, each
// against values worked out by hand.
//
//   cmake -S . -B build
//   cmake --build build && ctest --test-dir build

#include <smkov/cpu/aggregate.h>
#include <smkov/cpu/kernel.h>
#include <smkov/gpu/gpu.h>
#include <smkov/gpu/planner.h>
#include <smkov/ir/cpp_split.h>
#include <smkov/ir/lowering.h>
#include <smkov/model/model.h>
#include <smkov/model/plan.h>
#include <smkov/module/background_compiler.h>
#include <smkov/module/calibration.h>
#include <smkov/module/compiled_module_cache.h>
#include <smkov/module/compiler_diagnostics.h>
#include <smkov/module/header_dependencies.h>
#include <smkov/module/ir_cache.h>
#include <smkov/module/module_artifacts.h>
#include <smkov/module/module_runtime.h>
#include <smkov/module/module_source.h>
#include <smkov/module/thread_calibration.h>
#include <smkov/solve/answer.h>
#include <smkov/solve/batch.h>
#include <smkov/solve/native_block.h>
#include <smkov/table/tabulate.h>
#include <smkov/xgboost/codegen.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

bool close(double a, double b) {
  return std::fabs(a - b) <= 1e-14 * std::fmax(1.0, std::fabs(b));
}

template <class F>
bool throws(F f) {
  try {
    f();
  } catch (const smkov::error&) {
    return true;
  }
  return false;
}

void check_boundary_arithmetic() {
  using smkov::engine::Bounds;
  using smkov::engine::check_strided;
  Bounds bounds;
  bounds.B = (1L << 27) + 1;
  const std::size_t span = std::size_t{1} << 53;
  check(throws([&] { check_strided(bounds, "table", span, 1L << 26, 0, 0); }),
        "strided buffer must contain the element beyond offset 2^53");

  std::atomic<int> first{0};
  std::atomic<int> second{0};
  std::atomic<int> outside{0};
  smkov::threading::for_dynamic(2, 2, std::numeric_limits<int>::max(), [&](int, int index) {
    if (index == 0) {
      ++first;
    } else if (index == 1) {
      ++second;
    } else {
      ++outside;
    }
  });
  check(first == 1 && second == 1 && outside == 0,
        "dynamic chunk scheduling stays in range with the maximum chunk size");

  const auto extent = std::numeric_limits<std::int64_t>::max();
  std::int64_t starts[2] = {};
  std::int64_t ends[2] = {};
  smkov::threading::for_static(2, extent, [&](int worker, std::int64_t start, std::int64_t end) {
    starts[worker] = start;
    ends[worker] = end;
  });
  const bool serial = ends[0] == extent && ends[1] == 0;
  const bool partitioned = ends[0] == extent / 2 && starts[1] == ends[0] && ends[1] == extent;
  check(starts[0] == 0 && (serial || partitioned), "static partition covers the full index range");
}

void check_worker_exceptions() {
  check(throws([] {
          smkov::threading::run_team(2, [](int worker, int) {
            if (worker == 0) {
              smkov::fail("team worker failed");
            }
          });
        }),
        "team worker errors return to the calling thread");
  check(throws([] {
          smkov::threading::for_dynamic(2, 4, 1, [](int, int index) {
            if (index == 0) {
              smkov::fail("dynamic worker failed");
            }
          });
        }),
        "dynamic worker errors return to the calling thread");
}

void check_portable_host_plan() {
#if defined(SMKOV_NO_DISPATCH) && !defined(__AVX__) && !defined(__AVX512F__)
  const auto host = smkov::gpu::probe_host(1);
  check(host.cpu_threads == 1 && host.simd_doubles <= 2,
        "the GPU planner estimates the compiled CPU backend in a portable build");
#endif
}

void check_opencl_device_selection() {
  namespace gpu = smkov::gpu;
  gpu::DeviceInfo cpu;
  cpu.device_type = gpu::cl::kDeviceTypeCpu;
  cpu.available = true;
  cpu.compiler_available = true;
  cpu.fp64_tier = gpu::Fp64Tier::Consumer;
  gpu::DeviceInfo accelerator = cpu;
  accelerator.device_type = gpu::cl::kDeviceTypeGpu;
  const std::vector<gpu::DeviceInfo> devices{cpu, accelerator};
  check(gpu::pick_best_gpu(devices, 0) == -1 && gpu::pick_best_gpu(devices, 1) == 1 &&
            gpu::pick_best_gpu(devices) == 1,
        "GPU selection requires a GPU even when an OpenCL CPU supports the same precision");
}

void check_device_calibration_revision() {
  namespace gpu = smkov::gpu;
  gpu::PlanCache cache;
  for (std::size_t index = 0; index < gpu::PlanCache::kMaxEntries; ++index) {
    cache.record_gpu(std::to_string(index), gpu::LaunchMode::Gpu1D, 1.0);
  }
  const auto initial_revision = cache.revision();
  std::uint64_t snapshot_revision;
  cache.record_gpu("new workload", gpu::LaunchMode::Gpu1D, 1.0);
  const auto snapshot = cache.export_snapshot(snapshot_revision);
  const auto entry = std::find_if(snapshot.begin(), snapshot.end(),
                                  [](const auto& record) { return record.key == "new workload"; });
  check(snapshot.size() == gpu::PlanCache::kMaxEntries && entry != snapshot.end() &&
            snapshot_revision > initial_revision,
        "replacing a full calibration entry advances the persisted snapshot");
  cache.record_gpu("new workload", gpu::LaunchMode::Gpu1D, 0.5);
  check(cache.revision() == snapshot_revision,
        "refining a timing for the same backend does not force a disk write");
  cache.record_cpu("new workload", 0.25);
  check(cache.revision() > snapshot_revision,
        "the first measurement for another backend advances the persisted snapshot");

  // A clock that fails gives no measurement, so it must not decide between the backends.
  const auto revision = cache.revision();
  for (const double bad :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), -1.0}) {
    cache.record_cpu("bad clock", bad);
    cache.record_gpu("bad clock", gpu::LaunchMode::Gpu1D, bad);
  }
  gpu::CalibrationEntry found;
  check(!cache.lookup("bad clock", found) && cache.revision() == revision,
        "an unusable wall time is not recorded as a measurement");
}

void check_long_error_message() {
  const std::string log(5000, 'x');
  std::string message;
  try {
    smkov::fail("start %s end", log.c_str());
  } catch (const smkov::error& failure) {
    message = failure.what();
  }
  check(message == "start " + log + " end", "a long message keeps its end");
}

void check_group_thread_calibration() {
  using smkov::threading::GroupThreadCalibration;
  using smkov::threading::GroupThreadCalibrations;

  // Flat timings within the 1.5x pruning threshold explore every candidate twice.
  {
    GroupThreadCalibration calibration(12);
    const int expected[] = {12, 6, 4, 3, 2, 1};
    check(!calibration.record(12, std::numeric_limits<double>::infinity()),
          "thread calibration ignores non-finite observations");
    for (int round = 0; round < 2; ++round) {
      for (int threads : expected) {
        check(calibration.choice() == threads,
              "thread calibration tries every close candidate twice");
        const double time = (threads == 4 ? 0.008 : 0.01) + round * 0.02;
        const bool ready = calibration.record(threads, time);
        check(ready == (round == 1 && threads == 1),
              "thread calibration is saved once, when ready");
      }
    }
    check(calibration.choice() == 4 && !calibration.record(6, 0.0),
          "thread calibration keeps the candidate with the best minimum time");
  }

  // Linear scaling (12 threads fastest): 6 threads is >1.5x slower and stops
  // descending exploration immediately, finishing after 3 calls {12, 6, 12}.
  {
    GroupThreadCalibration linear(12);
    std::vector<int> seq;
    bool ready = false;
    for (int i = 0; i < 12 && !ready; ++i) {
      const int c = linear.choice();
      seq.push_back(c);
      ready = linear.record(c, 0.012 / static_cast<double>(c));
    }
    check(ready && seq == std::vector<int>({12, 6, 12}) && linear.choice() == 12,
          "linear-scaling calibration prunes smaller thread counts early");
  }

  // Overhead-dominated (1 thread fastest): descends to 1 and prunes slow high
  // thread counts from their second sample.
  {
    GroupThreadCalibration small(12);
    int calls = 0;
    bool ready = false;
    while (!ready && calls < 12) {
      const int c = small.choice();
      ready = small.record(c, 0.001 + 0.001 * static_cast<double>(c));
      ++calls;
    }
    check(ready && calls < 12 && small.choice() == 1,
          "overhead-dominated calibration still selects 1 thread with fewer trials");
  }

  // High-core-count budget keeps candidates in strictly descending order.
  {
    GroupThreadCalibration wide(24);
    bool descending = wide.size() >= 7;
    for (std::size_t i = 1; i < wide.size(); ++i) {
      descending = descending && (wide.trial(i - 1).threads > wide.trial(i).threads);
    }
    check(descending, "high-budget thread candidates are sorted strictly descending");
  }

  check(GroupThreadCalibration(12, 6).choice() == 6 && GroupThreadCalibration(12, 5).choice() == 12,
        "a saved thread count is used only when it is a candidate for that budget");

  GroupThreadCalibrations entries;
  for (std::size_t index = 0; index <= GroupThreadCalibrations::kCapacity; ++index) {
    entries.start(std::to_string(index), 1, 0);
  }
  check(entries.find("0") == nullptr && entries.find("1") != nullptr,
        "the bounded calibration registry evicts the oldest workload");

  std::vector<int> used;
  for (int run = 0; run < 13; ++run) {
    const double seconds = smkov::threading::run_calibrated("calibrated run", 12, [&](int threads) {
      used.push_back(threads);
      return threads == 3 ? 0.001 : 0.01;
    });
    check(seconds == (used.back() == 3 ? 0.001 : 0.01), "a calibrated run returns its time");
  }
  check(used.front() == 12 && used.back() == 3,
        "calibrated runs start with every thread and settle on the fastest number");

  // Persistent threads.tsv round-trip across two independent session registries
  // (simulating two fresh processes) plus unwritable path safety.
  {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("smkov_tcal_persist_" + std::to_string(smkov::runtime::detail::cs_pid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string tpath = (dir / "threads.tsv").string();

    GroupThreadCalibrations proc1;
    std::mutex m1;
    for (int i = 0; i < 12; ++i) {
      smkov::threading::run_calibrated_in(proc1, m1, "persist_key", 12, tpath, [](int t) {
        return t == 4 ? 0.004 : 0.005 + 0.0005 * std::abs(t - 4);
      });
    }
    check(std::filesystem::exists(dir / "threads.tsv"),
          "run_calibrated_in persists completed calibration to threads.tsv");

    GroupThreadCalibrations proc2;
    std::mutex m2;
    std::vector<int> proc2_used;
    for (int i = 0; i < 3; ++i) {
      smkov::threading::run_calibrated_in(proc2, m2, "persist_key", 12, tpath, [&](int t) {
        proc2_used.push_back(t);
        return 0.01;
      });
    }
    check(proc2_used == std::vector<int>({4, 4, 4}),
          "fresh process performs zero exploratory thread trials when threads.tsv matches");

    // Unwritable file path (path inside a regular file) degrades cleanly.
    const std::string bad_path = (dir / "threads.tsv" / "nested.tsv").string();
    GroupThreadCalibrations proc3;
    std::mutex m3;
    const double s = smkov::threading::run_calibrated_in(proc3, m3, "bad_dir_key", 4, bad_path,
                                                         [](int) { return 0.01; });
    check(close(s, 0.01), "unwritable calibration path does not fail solves");
    std::filesystem::remove_all(dir, ec);
  }
}

void check_compiled_module_eviction() {
  const double missing = std::numeric_limits<double>::quiet_NaN();
  const double sizes[] = {400, 400, 300, 400, missing};
  const double modified[] = {2, 3, 4, 1, 0};
  std::vector<std::size_t> attempted;
  smkov::cache::prune_compiled_modules(sizes, modified, 5, 1000, [&](std::size_t index) {
    attempted.push_back(index);
    return index != 3;
  });
  check(attempted == std::vector<std::size_t>({3, 0, 1}),
        "module eviction skips missing metadata and preserves bytes after a failed removal");

  const double costs[] = {30, 20, 10, 5};
  using smkov::cache::retained_module_count;
  check(retained_module_count(costs, 4, 2, 100) == 2 && retained_module_count(costs, 4, 4, 35) == 3,
        "the session module index retains newer entries within both limits");
  check(retained_module_count(costs, 4, 4, 4) == 0,
        "an oversized module cannot be pinned by the session index");
}

void check_module_header_dependencies() {
  using Source = std::vector<std::string>;
  const std::map<std::string, Source> files{
      {"nested/entry.h", {"#include <scope.h>", " # include \"local.h\"", "#include <vector>"}},
      {"nested/scope.h", {}},
      {"scope.h", {"#include \"common.h\""}},
      {"local.h", {}},
      {"nested/local.h", {"#include \"../common.h\"", "#include \"../../outside.h\""}},
      {"common.h", {"#include \"nested/entry.h\""}}};
  const auto read = [&files](const std::string& path) -> std::optional<Source> {
    const auto source = files.find(path);
    if (source == files.end()) {
      return std::nullopt;
    }
    return source->second;
  };
  auto headers = smkov::cache::header_dependencies({"nested\\entry.h"}, read);
  std::sort(headers.begin(), headers.end());
  check(headers == Source({"common.h", "nested/entry.h", "nested/local.h", "scope.h"}),
        "header fingerprints follow include search order and record a shared dependency once");
}

// Clang fuses the SIMD types' multiply-adds only with -ffp-contract=fast, also when the compiler
// refuses another flag and they are probed one by one.
void check_module_compile_flags() {
  using Flags = std::vector<std::string>;
  const auto has = [](const Flags& flags, const char* flag) {
    return std::find(flags.begin(), flags.end(), flag) != flags.end();
  };
  const auto resolve = [](auto&& probe) {
    const std::string flags =
        smkov::runtime::resolve_compile_flags_for_isa("-mavx2 -mfma", true, false, probe);
    return smkov::runtime::detail::split_ws_tokens(flags);
  };
  const Flags all = resolve([](const Flags&) { return true; });
  check(has(all, "-ffp-contract=fast") && has(all, "-mfma"),
        "modules fuse multiply-adds across SIMD operators");
  const Flags partial =
      resolve([&has](const Flags& flags) { return !has(flags, "-fno-trapping-math"); });
  check(has(partial, "-ffp-contract=fast") && has(partial, "-mfma") &&
            !has(partial, "-fno-trapping-math"),
        "an unsupported flag does not cost modules their multiply-adds");

  // Mocked Clang profile (-fvectorize fallback when -ftree-vectorize is rejected)
  // and minimal compiler profile (rejects all optimization flags).
  const std::string clang_str = smkov::runtime::resolve_compile_flags_for_isa(
      "-mavx2 -mfma", true, false,
      [&has](const Flags& flags) { return !has(flags, "-ftree-vectorize"); });
  check(clang_str ==
            "-fvectorize -fopenmp-simd -fno-math-errno -fno-trapping-math -ffp-contract=fast "
            "-mavx2 -mfma",
        "mocked Clang profile substitutes -fvectorize and keeps exact flag order");
  const std::string min_str = smkov::runtime::resolve_compile_flags_for_isa(
      "-mavx2 -mfma", true, false, [](const Flags&) { return false; });
  check(min_str.empty(), "minimal compiler profile yields empty flag string");
}

void check_initial_mass_normalisation() {
  using smkov::plan::InitialMassColumn;
  const double largest = std::numeric_limits<double>::max();
  const double first[] = {largest, 0.0};
  double normalised_first[2] = {};
  double normalised_second[2] = {};
  const std::vector<InitialMassColumn<const double>> masses{{first, 2}, {&largest, 1}};
  const std::vector<InitialMassColumn<double>> outputs{{normalised_first, 2},
                                                       {normalised_second, 2}};
  smkov::plan::normalise_initial_masses(masses, outputs, 2);
  check(normalised_first[0] == 0.5 && normalised_second[0] == 0.5 && normalised_first[1] == 0.0 &&
            normalised_second[1] == 1.0,
        "initial mass normalisation handles overflow and broadcasts scalar masses");
}

void check_factor_layout() {
  const auto strides = smkov::plan::factor_strides(24, {0, 1, 2}, 3, {2, 3, 4});
  check(strides == std::array<long, 3>{12, 4, 1}, "the last factor axis varies fastest");
  check(smkov::plan::factor_strides(8, {2, 0}, 2, {2, 3, 4}) == std::array<long, 3>{1, 0, 2},
        "sparse and reordered axes keep the caller's storage order");
  check(smkov::plan::factor_strides(1, {0, 1, 2}, 3, {2, 3, 4}) == std::array<long, 3>{0, 0, 0},
        "a scalar broadcasts over all axes");
  check(throws([] { smkov::plan::factor_strides(23, {0, 1, 2}, 3, {2, 3, 4}); }),
        "a factor with insufficient storage is rejected");
  check(throws([] { smkov::plan::factor_strides(25, {0, 1, 2}, 3, {2, 3, 4}); }),
        "a factor with values outside its axes is rejected");
}

void grid() {
  namespace plan = smkov::plan;
  plan::GridInput in;
  in.horizon = 3;
  in.steps_per_unit = 4;
  in.record_every = 2;
  plan::Grid g = plan::make_grid(in);
  check(g.N == 12 && g.Kr == 12 && g.Wt == 12 && !g.has_tail && g.h == 0.25, "grid sizes");
  bool mids = true;
  for (int k = 0; k < g.Kr; ++k)
    mids = mids && close(g.d_mid_pay[k], (k + 0.5) * g.h);
  for (int n = 0; n < g.N; ++n)
    mids = mids && close(g.t_mid[n], (n + 0.5) * g.h) && close(g.t_left[n], n * g.h);
  check(mids, "mid points are (k + 1/2) h");
  check(g.d_inflow == 0.125, "inflow is paid at half a step");

  // a probability limit of 1.1 keeps cells 0..4 and a tail evaluated at 1.1
  in.probability = {true, 1.1};
  in.intensity = {true, 0.5};
  in.payment = {true, 0.1};
  g = plan::make_grid(in);
  check(g.Kr == 5 && g.Wt == 6 && g.has_tail, "tail cell under a probability limit");
  check(g.d_mid_haz[5] == 0.5 && g.d_mid_haz[1] == 0.375 && g.d_mid_haz[2] == 0.5,
        "intensity limit");
  check(g.d_left_pay[0] == 0 && g.d_left_pay[1] == 0.1 && g.d_inflow == 0.1, "payment limit");
  // a limit within 1e-10 of a cell edge counts as the edge
  in.probability = {true, 1.0 - 1e-12};
  check(plan::make_grid(in).Kr == 5, "limit snapped to a cell edge");

  in.record_every = 5;
  check(throws([&] { plan::make_grid(in); }), "record_every must divide the steps");
  in.record_every = 1;
  in.horizon = 1 << 20;
  in.steps_per_unit = 1 << 12;
  check(throws([&] { plan::make_grid(in); }), "too many steps");

  in.steps = 12000;
  in.record_every = in.steps - 1;
  in.allow_partial_record = true;
  in.probability = {true, 1.1};
  const auto described = plan::describe_grid(in);
  check(described.N == in.steps && described.Kr == 4506 && described.Wt == 4507 &&
            described.has_tail && described.d_inflow == 0.5 / in.steps_per_unit,
        "grid description uses solve geometry for long horizons with a partial interval");
  check(described.t_left.capacity() == 0 && described.t_mid.capacity() == 0 &&
            described.d_mid_haz.capacity() == 0 && described.d_mid_pay.capacity() == 0 &&
            described.d_left_pay.capacity() == 0,
        "grid description allocates no arrays for grid points");
}

void events() {
  namespace plan = smkov::plan;
  plan::EventGrid g{12, 5, 0.25, {}};
  check(plan::snap(0.75, 0.25) == 3 && plan::snap(0.74, 0.25) == 2, "snapping");
  check(plan::snap(1.0 / 12 * 12, 1.0 / 12) == 12, "snapping within the tolerance");
  const double when[] = {0.75, -1, 3, 2.9};
  int step[4];
  double time[4];
  plan::scheduled_steps(g, when, 4, 4, "`when`", step, time);
  check(step[0] == 3 && step[1] == -1 && step[2] == -1 && step[3] == 11, "scheduled steps");
  check(time[0] == 0.75 && time[1] == 0 && time[3] == 2.75, "scheduled times");
  const double inf = std::numeric_limits<double>::infinity();
  check(throws([&] { plan::scheduled_steps(g, &inf, 1, 1, "`when`", step, time); }),
        "infinite event time");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(throws([&] { plan::scheduled_steps(g, &nan, 1, 1, "`when`", step, time); }),
        "a missing event time is an error, not a person without the event");

  const double at[] = {0.5, 2.0, -0.25};
  int cell[3];
  int trig[3];
  double duration[3];
  plan::duration_targets(g, at, 3, 3, "A duration target", cell, duration);
  check(cell[0] == 2 && cell[1] == -1 && cell[2] == -1, "duration cells");
  check(duration[0] == 0.5 && duration[1] == 2.0 && duration[2] == -0.25, "duration values");
  const double d0[] = {0.25, 0.25, 0.25};
  plan::duration_triggers(g, at, 3, d0, 3, 3, "A duration target", trig);
  check(trig[0] == 1 && trig[1] == 7 && trig[2] == -1, "duration triggers");
  check(throws([&] { plan::duration_targets(g, &nan, 1, 1, "A target", cell, duration); }) &&
            throws([&] { plan::duration_triggers(g, &nan, 1, d0, 1, 1, "A target", trig); }),
        "a missing duration target is an error");

  check(plan::record_mask(plan::OUTPUT_FULL, true) == (16 | 4 | 8), "record mask");
  check(plan::needs_density(plan::OUTPUT_TAIL) && !plan::needs_density(plan::OUTPUT_STATE),
        "density need");
  // 3 times x 2 individuals x 4 states, 1 point state, 5 duration cells:
  // density 120, point masses 6, tail mass and duration 2 x 24.
  check(plan::record_values(plan::record_mask(plan::OUTPUT_FULL, true), 3, 2, 4, 1, 5) == 174,
        "full output values");
  check(plan::record_values(plan::record_mask(plan::OUTPUT_COMPONENTS, false), 3, 2, 4, 1, 5) == 30,
        "components output values");
}

void graph() {
  namespace plan = smkov::plan;
  // 0 -> 1 -> 2, 3 -> 2, 4 alone
  const std::vector<int> from{0, 1, 3};
  const std::vector<int> to{1, 2, 2};
  const plan::Reduction r = plan::reduce(5, from, to, {1});
  check(r.states == std::vector<int>({1, 2}) && r.transitions == std::vector<int>({1}),
        "reduction");

  // exits 0 -> 1, 0 -> 2, 1 -> 3; only state 1 pays: 1 -> 3 and both exits of 0 stay
  const std::vector<int> source{0, 0, 1, 2};
  const std::vector<int> target{1, 2, 3, 3};
  plan::ExitRetention e = plan::retain_exits(4, source, target, {1}, false);
  check(e.keep == std::vector<char>({1, 1, 1, 0}) && e.index == std::vector<int>({0, 1, 2, -1}),
        "exit retention");
  check(e.incoming == std::vector<char>({0, 1, 1, 1}), "incoming after retention");
  e = plan::retain_exits(4, source, target, {}, true);
  check(e.index == std::vector<int>({0, 1, 2, 3}), "recorded probabilities keep every exit");

  // attachments 0, 1, 2 of tasks 0, 1, 1; the views read attachments 2 and 0
  const plan::AttachmentRetention a = plan::retain_attachments(2, {0, 1, 1}, {{{2}, {0}}}, false);
  check(a.changed && a.atts == std::vector<int>({0, 2}) && a.tasks == std::vector<int>({0, 1}),
        "kept attachments");
  check(a.att_task == std::vector<int>({0, 1}) && a.sources[0][0] == std::vector<int>({1}),
        "renumbered");
  check(!plan::retain_attachments(2, {0, 1, 1}, {{{}}}, true).changed,
        "empty weighted view keeps everything");
  check(plan::group_by({1, 0, 1}, 2)[1] == std::vector<int>({0, 2}), "group_by");
  check(plan::select_in({1, 0, 2}, {0, 1, 1}) == std::vector<int>({0, 2}), "select_in");
}

void ir_table() {
  namespace table = smkov::table;
  // exp(x) * 2 + (x < 1)
  const int op[] = {table::IR_INPUT, table::IR_LITERAL, table::IR_MATH + table::MATH_EXP,
                    table::IR_MUL,   table::IR_LITERAL, table::IR_LT,
                    table::IR_ADD};
  const int x[] = {0, 0, 0, 2, 0, 0, 3};
  const int y[] = {0, 0, 0, 1, 0, 4, 5};
  const double lit[] = {0, 2, 0, 0, 1, 0, 0};
  const double xs[] = {0.0, 0.5, 2.0};
  const table::IrInput in{xs, 3};
  const table::IrTable t(op, x, y, 7, lit, &in, 1, 3);
  std::vector<double> out(t.length()), visits(7), padding(7);
  check(t.run<true>(out.data(), visits.data(), padding.data()), "IR table runs");
  check(
      close(out[0], 3) && close(out[1], 2 * std::exp(0.5) + 1) && close(out[2], 2 * std::exp(2.0)),
      "IR values");
  check(visits[6] == 3, "IR counts");
  const double nan = std::nan("");
  const table::IrInput missing{&nan, 1};
  const table::IrTable u(op, x, y, 7, lit, &missing, 1, 3);
  check(u.uniform(), "uniform IR table");
  std::vector<double> one(1);
  check(!u.run<false>(one.data()), "a missing value rejects the table");

  // exp(c) * 2 + (r < 1) on a table of 2 rows x 3 columns: exp() runs once
  // per column, the comparison once per row, the sum at every point
  const int x2[] = {0, 0, 0, 2, 1, 0, 4, 3};
  const int y2[] = {0, 0, 0, 1, 0, 0, 5, 6};
  const int op2[] = {table::IR_INPUT, table::IR_LITERAL, table::IR_MATH + table::MATH_EXP,
                     table::IR_MUL,   table::IR_INPUT,   table::IR_LITERAL,
                     table::IR_LT,    table::IR_ADD};
  const double lit2[] = {0, 2, 0, 0, 0, 1, 0, 0};
  const double rs[] = {0.5, 1.5};
  const table::IrInput grid_in[] = {{xs, 3, table::IR_COLS}, {rs, 2, table::IR_ROWS}};
  const table::IrTable g(op2, x2, y2, 8, lit2, grid_in, 2, 2, 3);
  std::vector<double> cells(g.length()), gv(8), gp(8);
  check(g.length() == 6 && g.run<true>(cells.data(), gv.data(), gp.data()),
        "two-axis IR table runs");
  bool same = true;
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 3; ++c)
      same = same && cells[r * 3 + c] == 2 * std::exp(xs[c]) + (rs[r] < 1);
  }
  check(same, "two-axis IR values");
  check(gv[2] - gp[2] == 3 && gv[6] == 2 && gv[7] == 6, "each node on its own axes");
  // a long row in parts and short rows several at a time give the same values
  for (int cols : {1, 5, 191, 193, 500}) {
    std::vector<double> c_in(cols), r_in{0.25, 0.5, 2};
    for (int c = 0; c < cols; ++c)
      c_in[c] = 0.01 * c;
    const table::IrInput in3[] = {{c_in.data(), c_in.size(), table::IR_COLS},
                                  {r_in.data(), 3, table::IR_ROWS}};
    const table::IrTable h(op2, x2, y2, 8, lit2, in3, 2, 3, cols);
    std::vector<double> got(h.length());
    bool ok = h.run<false>(got.data());
    for (int r = 0; r < 3; ++r) {
      std::vector<double> e(cols);
      table::vector_math(c_in.data(), e.data(), cols, table::MATH_EXP);
      for (int c = 0; c < cols; ++c)
        ok = ok && got[r * cols + c] == e[c] * 2 + (r_in[r] < 1);
    }
    check(ok, "two-axis IR blocks");
  }
}

void row(double t, const double* d, int n, const double* x, const double* par, double* out) {
  for (int i = 0; i < n; ++i)
    out[i] = t + d[i] * par[0] + x[0];
}

void tabulate() {
  namespace table = smkov::table;
  const double ts[] = {0.5, 1.5};
  const double ds[] = {0.25, 0.75};
  const double xs[] = {10, 20};
  const double par[] = {2};
  table::TableCoord t{ts, 2, 0, 1, 0};
  table::TableCoord d{ds, 2, 0, 0, 1};
  std::vector<double> out(8);
  table::tabulate_rows(row, nullptr, t, d, xs, 2, 1, par, 1, 2, 2, 2, 1, out.data());
  // individual 1, step 1, cell 1: 1.5 + 0.75 * 2 + 20
  check(out[7] == 23 && out[0] == 11, "row function on a grid");
  check(throws([&] {
          table::tabulate_rows(row, nullptr, t, d, xs, 1, 1, par, 1, 2, 2, 2, 1, out.data());
        }),
        "short data block");
  // three cells clipped to two distinct durations: each computed once, then spread
  const int k_map[] = {0, 1, 1};
  std::vector<double> mapped(12);
  table::tabulate_rows(row, nullptr, t, d, xs, 2, 1, par, 1, 2, 2, 2, 1, mapped.data(), k_map, 3);
  check(mapped[0] == out[0] && mapped[1] == out[1] && mapped[2] == out[1] && mapped[11] == out[7],
        "row function with a duration map");
}

void forest() {
  namespace xgb = smkov::xgboost;
  // one tree: split on feature 0 (duration) at 1, leaves 0.5 and 2
  const double left[] = {1, -1, -1}, right[] = {2, -1, -1}, feature[] = {0, 0, 0},
               dflt[] = {1, 0, 0}, value[] = {1, 0.5, 2};
  xgb::Tree tree{left, right, feature, dflt, value, 3, 0};
  const int features[] = {0};
  const xgb::Packed p = xgb::pack({tree, tree}, features, 1, "model");
  check(p.nodes.size() == 3 && p.roots[0] == p.roots[1], "identical trees share their nodes");
  const xgb::Forest f = xgb::forest(p, {xgb::kDuration}, 0.0, false);
  const double d[] = {0.5, 1.5};
  double out[2];
  xgb::forest_row(0.0, d, 2, nullptr, f.params.data(), out);
  check(out[0] == 1.0 && out[1] == 4.0, "forest scores");
  // Multi-tree forest with covariate, time, and duration splits: verify
  // row and point-list incremental caches against pointwise predict, including NaN.
  {
    const double l1[] = {1, 3, -1, -1, -1}, r1[] = {2, 4, -1, -1, -1}, f1[] = {0, 1, 0, 0, 0},
                 df1[] = {1, 0, 0, 0, 0}, v1[] = {50.0, 2.0, 0.25, 0.5, 1.25};
    const double l2[] = {1, 3, -1, -1, -1}, r2[] = {2, 4, -1, -1, -1}, f2[] = {1, 2, 0, 0, 0},
                 df2[] = {0, 1, 0, 0, 0}, v2[] = {3.0, 1.0, 0.75, 0.1, 0.4};
    xgb::Tree t1{l1, r1, f1, df1, v1, 5, 0};
    xgb::Tree t2{l2, r2, f2, df2, v2, 5, 0};
    const int fm[] = {0, 1, 2};
    const xgb::Packed mp = xgb::pack({t1, t2}, fm, 3, "multi");
    const xgb::Forest mf = xgb::forest(mp, {0, xgb::kTime, xgb::kDuration}, 0.05, true);
    const double x_in[2] = {40.0, 60.0};
    std::vector<double> paths(2 * mf.n_jumps);
    xgb::prepare_paths(mf.params.data(), x_in, 2, 2, 1, 1, paths.data());
    const double d_seq[6] = {0.2, 0.8, 1.0, 2.5, std::nan(""), 0.5};
    const double t_seq[6] = {1.0, 2.5, 3.5, 3.5, 1.0, std::nan("")};
    double got_row[6];
    double got_pts[6];
    const xgb::Evaluator ev(mf.params.data());
    for (int b = 0; b < 2; ++b) {
      const double* xp = paths.data() + b * mf.n_jumps;
      xgb::forest_row(1.5, d_seq, 6, xp, mf.params.data(), got_row);
      xgb::forest_points(t_seq, d_seq, 6, xp, mf.params.data(), got_pts);
      bool ok = true;
      for (int k = 0; k < 6; ++k) {
        smkov::detail::XgbCoordinate<false> tc_r(1.5), dc_k(d_seq[k]), tc_k(t_seq[k]);
        const double ref_r = ev.predict(tc_r, dc_k, xp);
        const double ref_p = ev.predict(tc_k, dc_k, xp);
        ok = ok && std::fabs(got_row[k] - ref_r) <= 1e-6 * std::max(1.0, std::fabs(ref_r));
        ok = ok && std::fabs(got_pts[k] - ref_p) <= 1e-6 * std::max(1.0, std::fabs(ref_p));
      }
      check(ok, "forest row and points incremental caches match pointwise predict");
    }
    const std::string src = xgb::specialized_source(mf.nodes, mp.roots, mf.slots, true);
    check(src.find("struct sm_user") != std::string::npos &&
              src.find("static float jump(") != std::string::npos &&
              src.find("return std::exp(static_cast<double>(margin));") != std::string::npos,
          "specialized_source emits jump table and log-link predict for multi-axis forest");
    const std::string big =
        xgb::specialized_source(mf.nodes, std::vector<int>(257, 0), mf.slots, true);
    check(big.empty(), "specialized_source respects the 256-tree codegen limit");
  }
  const double bad_left[] = {1, -1, 1};
  xgb::Tree cycle{bad_left, right, feature, dflt, value, 3, 0};
  check(throws([&] { xgb::pack({cycle}, features, 1, "model"); }), "invalid tree");
}

// The solver rejects a malformed spec with an error instead of reading out
// of bounds.
void solver_checks() {
  smkov::ModelSpec m;
  m.B = 2;
  m.S = 1;
  m.Wt = m.Kr = m.N = 3;
  m.h = 1;
  m.states.resize(1);
  m.states[0].has_point = true;
  const double one[2] = {1, 1};
  m.point_init = one;
  m.point_init_len = 1;
  m.init_sb = 1;
  m.init_ss = 2;
  check(throws([&] { smkov::Solver s(m); }), "short point_init");
  m.point_init_len = 2;
  smkov::ExitSpec exit;
  exit.target = 5;
  m.states[0].exits = {exit};
  check(throws([&] { smkov::Solver s(m); }), "exit target out of range");
  const double two[2] = {1, 2};
  smkov::FactorSpec f;
  f.v = two;
  f.len = 2;
  f.sb = 1;
  f.sk = 1;
  m.states[0].exits[0].target = 0;
  m.states[0].exits[0].grid.terms = {{f}};
  check(throws([&] { smkov::Solver s(m); }), "table shorter than its strides");
  m.states[0].exits.clear();
  m.Kr = 5;
  check(throws([&] { smkov::Solver s(m); }), "cells beyond the grid");
  m.Kr = 3;
  smkov::Solver ok(m);
  check(throws([&] { smkov::run_steps(ok, 0, 10, nullptr, nullptr, 0, 1, [] {}); }),
        "steps out of bounds");
}

// A batch plans the contexts and requests of a model and assembles its spec.
void batch() {
  namespace plan = smkov::plan;
  plan::GridInput in;
  in.horizon = 2;
  in.steps_per_unit = 2;
  const plan::Grid g = plan::make_grid(in);
  smkov::batch::Model m;
  m.states.resize(2);
  m.states[0].has_point = true;
  m.states[0].exit_target = {1};
  m.states[0].mass = {1.0};
  m.states[0].d0 = {0.0, 0.5};
  m.states[1].incoming = true;
  m.tasks.push_back({smkov::batch::TASK_STATE_RATE, 1, -1, -1});
  m.atts.push_back({0, false, false});
  smkov::batch::View v;
  v.sources = {{0}};
  m.views.push_back(v);
  smkov::batch::Batch b(g, m, 2, true);
  check(b.state_requests().size() == 1 && b.state_requests()[0].slot == smkov::batch::EXIT_POINT,
        "exit request");
  const auto& pc = b.contexts()[b.state_requests()[0].context];
  check(pc.d.dims == std::vector<std::string>({"b", "n"}) && pc.d.v.size() == 8,
        "point context per individual");
  b.place_events({});
  check(b.task_requests().size() == 2, "rate on the grid and of the inflow");
  // a constant hazard and payment
  static const double mu = 0.1;
  static const double rate = 1.0;
  smkov::FactorSpec hz;
  smkov::FactorSpec pay;
  hz.v = &mu;
  hz.len = 1;
  pay.v = &rate;
  pay.len = 1;
  smkov::ExprSpec h;
  smkov::ExprSpec p;
  h.terms = {{hz}};
  p.terms = {{pay}};
  smkov::batch::Options o;
  o.whole = true;
  o.rec_mask = 1;
  const smkov::ModelSpec spec = b.assemble({h}, {p, p}, o);
  smkov::Solver s(spec);
  smkov::solve_whole(s, 1, nullptr, [] {});
  const std::vector<double>& occ = smkov::recorded(s, 0);
  // (time, individual, state): alive at time 2 is exp(-0.2) for both
  check(close(occ[4], std::exp(-0.2)) && close(occ[9], std::exp(-0.2)), "solved through a batch");

  m.states[0].mass = {0, 1};
  m.states[1].mass = {1, 0};
  m.states[1].has_point = true;
  m.states[1].d0 = m.states[0].d0;
  m.states[1].exit_target = {0};
  smkov::batch::Batch same(g, m, 2, true);
  same.place_events({});
  const int shared = same.state_requests()[0].context;
  check(same.state_requests()[2].context == shared && same.task_requests()[1].context == shared,
        "equal starting durations share one point grid across states and uses");
  smkov::batch::Batch apart(g, m, 2, false);
  check(apart.state_requests()[0].context != apart.state_requests()[2].context,
        "point grids respect disabled reuse");
  auto limited = g;
  limited.payment.set = true;
  limited.payment.value = 0.25;
  smkov::batch::Batch clipped(limited, m, 2, true);
  clipped.place_events({});
  check(clipped.state_requests()[2].context != clipped.task_requests()[1].context,
        "different point limits never share");
  m.states[1].d0[0] = 0.1;
  smkov::batch::Batch changed(g, m, 2, true);
  check(changed.state_requests()[0].context != changed.state_requests()[2].context,
        "different starting durations never share");
}

// Exits in solver order, and the tasks of cashflow components: payments of
// one shared core in one place share a task, other payments get their own.
void cashflow_plan() {
  namespace mdl = smkov::model;
  const mdl::StateSpace ss =
      mdl::make_state_space({"a", "b", "c"}, {{"b", "c"}, {"a", "c"}, {"a", "b"}});
  check(ss.from == std::vector<int>({0, 0, 1}) && ss.to == std::vector<int>({1, 2, 2}),
        "transitions in order");
  check(throws([] { mdl::make_state_space({"a", "b"}, {{"a", "x"}}); }), "unknown state");
  check(throws([] { mdl::make_state_space({"a", "a"}, {}); }), "duplicate state");
  check(mdl::exit_order({1, 0, 1, 0}, {2, 2, 0, 1}) == std::vector<int>({3, 1, 2, 0}),
        "exit order");
  // exits in solver order: 0 -> 1 (exit 0), 1 -> 2 (exit 1)
  const std::vector<int> exit_source{0, 1};
  mdl::Component rate;
  rate.kind = mdl::STATE_RATE;
  rate.payments = {{0, 0, false, ""},
                   {1, -1, false, ""},
                   {-1, 0, false, ""}};  // core 0 in state 0, own in 1, unreachable
  mdl::Component lump;
  lump.kind = mdl::TRANSITION_LUMP;
  lump.payments = {{1, -1, false, ""}};
  mdl::Component scaled;
  scaled.kind = mdl::STATE_RATE;
  scaled.payments = {{0, 0, true, ""}};  // core 0 in state 0 again, weighted
  const mdl::CashflowPlan p = mdl::plan_cashflows({rate, lump, scaled}, 3, exit_source);
  check(p.tasks.size() == 3 && p.atts.size() == 4, "one task per place and core");
  check(p.tasks[2].kind == mdl::TRANSITION_LUMP && p.tasks[2].state == 1 && p.tasks[2].exit == 1,
        "lump on exit 1");
  check(p.atts[3].task == 0 && p.atts[3].weighted && !p.atts[0].weighted,
        "shared core task and weight");
}

// SIMD mask reductions, vectorised sqrt/pow, survival row helpers and IR table ops.
void simd_and_math() {
#if SM_HAVE_SIMD
  auto check_mask_width = [](auto width_tag) {
    constexpr int W = decltype(width_tag)::value;
    using P = smkov::simd::pack<W>;
    double a[W];
    double b[W];
    for (int i = 0; i < W; ++i) {
      a[i] = 1.0;
      b[i] = 2.0;
    }
    const auto all_false = P::load(a) > P::load(b);
    const auto all_true = P::load(a) < P::load(b);
    check(!smkov::simd::any(all_false), "mask any false");
    check(!smkov::simd::all(all_false), "mask all false");
    check(smkov::simd::any(all_true), "mask any true");
    check(smkov::simd::all(all_true), "mask all true");
    for (int i = 0; i < W; ++i) {
      double one_hi[W];
      double one_lo[W];
      for (int j = 0; j < W; ++j) {
        one_hi[j] = (j == i) ? 3.0 : 1.0;
        one_lo[j] = (j == i) ? 1.0 : 3.0;
      }
      const auto single = P::load(one_hi) > P::load(b);
      const auto all_but = P::load(one_lo) > P::load(b);
      check(smkov::simd::any(single) && !smkov::simd::all(single), "mask single lane");
      check(smkov::simd::any(all_but) && !smkov::simd::all(all_but), "mask all-but-one lane");
    }
  };
  check_mask_width(std::integral_constant<int, 2>{});
  check_mask_width(std::integral_constant<int, 4>{});
  check_mask_width(std::integral_constant<int, 8>{});

  // Vector sqrt: bit-exact against std::sqrt including -0.0, < 0, Inf, NaN, subnormals
  const double sq_in[12] = {0.0,
                            -0.0,
                            1.0,
                            2.0,
                            1e-300,
                            1e300,
                            5e-324,
                            -1.0,
                            -1e-300,
                            std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()};
  auto check_sqrt = [&](auto width_tag) {
    constexpr int W = decltype(width_tag)::value;
    using P = smkov::simd::pack<W>;
    double out[12];
    for (int i = 0; i < 12; i += W)
      smkov::math::sqrt(P::load(sq_in + i)).store(out + i);
    for (int i = 0; i < 12; ++i) {
      const double ref = std::sqrt(sq_in[i]);
      uint64_t ba = 0;
      uint64_t br = 0;
      std::memcpy(&ba, &out[i], 8);
      std::memcpy(&br, &ref, 8);
      check((std::isnan(ref) && std::isnan(out[i])) || ba == br, "simd sqrt bit-exact");
    }
  };
  check_sqrt(std::integral_constant<int, 2>{});
  check_sqrt(std::integral_constant<int, 4>{});

  // Vector pow: normal range, extreme exponents, and IEEE edge cases
  const double pw_a[16] = {2.0,
                           0.5,
                           1.0001,
                           3.8e129,
                           0.0,
                           -0.0,
                           -2.0,
                           -2.0,
                           1.0,
                           1.0,
                           2.0,
                           1e-315,
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN(),
                           2.0};
  const double pw_b[16] = {10.5,
                           -3.25,
                           25000.0,
                           -0.89,
                           0.0,
                           3.0,
                           3.0,
                           0.5,
                           std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           1024.0,
                           2.0,
                           -1.0,
                           2.0,
                           0.0,
                           -1075.0};
  auto check_pow = [&](auto width_tag) {
    constexpr int W = decltype(width_tag)::value;
    using P = smkov::simd::pack<W>;
    double out[16];
    for (int i = 0; i < 16; i += W) {
      smkov::math::pow(P::load(pw_a + i), P::load(pw_b + i)).store(out + i);
    }
    for (int i = 0; i < 16; ++i) {
      // Exact IEEE-754 value for (double)1.0001^25000 (Windows UCRT pow() loses
      // ~3500 ulp near base 1 with large exponents).
      const double ref = (i == 2) ? 12.180971345627283 : std::pow(pw_a[i], pw_b[i]);
      if (std::isnan(ref)) {
        check(std::isnan(out[i]), "simd pow NaN");
      } else if (!std::isfinite(ref)) {
        check(out[i] == ref, "simd pow Inf");
      } else {
        const double tol = 4.0 * std::numeric_limits<double>::epsilon() * std::fabs(ref);
        check(std::fabs(out[i] - ref) <= tol, "simd pow accuracy");
      }
    }
  };
  check_pow(std::integral_constant<int, 2>{});
  check_pow(std::integral_constant<int, 4>{});
#endif

  // survival_terms and half_survival_terms across short, unaligned and long rows
  // including transitions across kPolyMax (0.125), negative values and NaN.
  const int lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 19, 64};
  for (int n : lengths) {
    std::vector<double> tot(n), em(n), tf(n), mf(n);
    for (int i = 0; i < n; ++i)
      tot[i] = (i % 11 == 5) ? 0.5 : (0.001 + 0.0015 * i);
    if (n >= 10)
      tot[9] = -0.05;
    smkov::scheme::survival_terms(tot.data(), em.data(), tf.data(), n);
    smkov::scheme::half_survival_terms(tot.data(), em.data(), mf.data(), n);
    for (int i = 0; i < n; ++i) {
      double e0 = 0;
      double f0 = 0;
      smkov::scheme::survival_one(tot[i], e0, f0);
      const double m0 = smkov::scheme::half_survival(tot[i], e0);
      check(close(em[i], e0) && close(tf[i], f0) && close(mf[i], m0), "survival row match");
    }
  }

  // IrTable SIMD paths for IR_MIN, IR_MAX, IR_FLOOR, IR_CEIL, IR_TRUNC, IR_POW
  namespace tb = smkov::table;
  const int n = 13;
  std::vector<double> x(n), y(n), out(n);
  for (int i = 0; i < n; ++i) {
    x[i] = 0.75 + 0.37 * i;
    y[i] = 2.5 - 0.21 * i;
  }
  const tb::IrInput in_xy[2] = {{x.data(), static_cast<std::size_t>(n), -1},
                                {y.data(), static_cast<std::size_t>(n), -1}};
  auto run_bin = [&](int op_code, auto ref_fn) {
    const int op[3] = {tb::IR_INPUT, tb::IR_INPUT, op_code};
    const int ix[3] = {0, 1, 0};
    const int iy[3] = {0, 0, 1};
    const double lit[3] = {0.0, 0.0, 0.0};
    tb::IrTable prog(op, ix, iy, 3, lit, in_xy, 2, n);
    check(prog.run<false>(out.data()), "ir binary eval ok");
    for (int i = 0; i < n; ++i)
      check(close(out[i], ref_fn(x[i], y[i])), "ir binary value");
  };
  run_bin(tb::IR_MIN, [](double a, double b) { return std::fmin(a, b); });
  run_bin(tb::IR_MAX, [](double a, double b) { return std::fmax(a, b); });
  run_bin(tb::IR_POW, [](double a, double b) { return std::pow(a, b); });
  // Constant exponents in IR_POW (0, 1, 2, -1, -2, 0.5)
  for (double ex : {0.0, 1.0, 2.0, -1.0, -2.0, 0.5}) {
    const int op[3] = {tb::IR_INPUT, tb::IR_LITERAL, tb::IR_POW};
    const int ix[3] = {0, 0, 0};
    const int iy[3] = {0, 0, 1};
    const double lit[3] = {0.0, ex, 0.0};
    const tb::IrInput in_x[1] = {{x.data(), static_cast<std::size_t>(n), -1}};
    tb::IrTable prog(op, ix, iy, 3, lit, in_x, 1, n);
    check(prog.run<false>(out.data()), "ir pow const eval ok");
    for (int i = 0; i < n; ++i)
      check(close(out[i], std::pow(x[i], ex)), "ir pow const value");
  }
  // Unary floor/ceil/trunc
  auto run_un = [&](int op_code, auto ref_fn) {
    const int op[2] = {tb::IR_INPUT, op_code};
    const int ix[2] = {0, 0};
    const int iy[2] = {0, 0};
    const double lit[2] = {0.0, 0.0};
    const tb::IrInput in_x[1] = {{x.data(), static_cast<std::size_t>(n), -1}};
    tb::IrTable prog(op, ix, iy, 2, lit, in_x, 1, n);
    check(prog.run<false>(out.data()), "ir unary eval ok");
    for (int i = 0; i < n; ++i)
      check(out[i] == ref_fn(x[i]), "ir unary value");
  };
  run_un(tb::IR_FLOOR, [](double v) { return std::floor(v); });
  run_un(tb::IR_CEIL, [](double v) { return std::ceil(v); });
  run_un(tb::IR_TRUNC, [](double v) { return std::trunc(v); });

  // Comparisons, R three-valued logic, ifelse and peephole-fused FMA/FMS/FNMA
  {
    const int op[] = {tb::IR_INPUT,  tb::IR_INPUT, tb::IR_GE,  tb::IR_LITERAL, tb::IR_LITERAL,
                      tb::IR_IFELSE, tb::IR_MUL,   tb::IR_ADD, tb::IR_SUB};
    const int ix[] = {0, 1, 0, 0, 0, 2, 0, 6, 5};
    const int iy[] = {0, 0, 1, 0, 0, 3, 1, 5, 6};
    const double lit[] = {0, 0, 0, 10.0, 20.0, 4.0, 0, 0, 0};
    // Node 6 (x*y) is used twice (by 7 and 8), so test single-use FMA/FMS/FNMA cleanly below
    tb::IrTable p_if(op, ix, iy, 6, lit, in_xy, 2, n);
    check(p_if.run<false>(out.data()), "ir ifelse eval ok");
    for (int i = 0; i < n; ++i)
      check(out[i] == (x[i] >= y[i] ? 10.0 : 20.0), "ir ifelse value");

    // FMA: x * y + 3.5; FMS: x * y - 3.5; FNMA: 3.5 - x * y (single-use IR_MUL -> fused)
    const int op_fma[] = {tb::IR_INPUT, tb::IR_INPUT, tb::IR_MUL, tb::IR_LITERAL, tb::IR_ADD};
    const int ix_fma[] = {0, 1, 0, 0, 2};
    const int iy_fma[] = {0, 0, 1, 0, 3};
    const double lit_fma[] = {0, 0, 0, 3.5, 0};
    tb::IrTable p_fma(op_fma, ix_fma, iy_fma, 5, lit_fma, in_xy, 2, n);
    std::vector<double> out_cnt(n);
    double visits[5] = {};
    double pad[5] = {};
    check(p_fma.run<false>(out.data()) && p_fma.run<true>(out_cnt.data(), visits, pad),
          "ir fma ok");
    for (int i = 0; i < n; ++i) {
      check(close(out[i], x[i] * y[i] + 3.5) && close(out[i], out_cnt[i]),
            "ir fma matches unfused");
    }

    const int op_fms[] = {tb::IR_INPUT, tb::IR_INPUT, tb::IR_MUL, tb::IR_LITERAL, tb::IR_SUB};
    tb::IrTable p_fms(op_fms, ix_fma, iy_fma, 5, lit_fma, in_xy, 2, n);
    check(p_fms.run<false>(out.data()), "ir fms ok");
    for (int i = 0; i < n; ++i)
      check(close(out[i], x[i] * y[i] - 3.5), "ir fms value");

    const int ix_fnma[] = {0, 1, 0, 0, 3};
    const int iy_fnma[] = {0, 0, 1, 0, 2};
    tb::IrTable p_fnma(op_fms, ix_fnma, iy_fnma, 5, lit_fma, in_xy, 2, n);
    check(p_fnma.run<false>(out.data()), "ir fnma ok");
    for (int i = 0; i < n; ++i)
      check(close(out[i], 3.5 - x[i] * y[i]), "ir fnma value");

    // R three-valued logic: 0 & NaN == 0, 1 | NaN == 1
    const double la[6] = {0.0, 1.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 2.0, 0.0};
    const double lb[6] = {std::numeric_limits<double>::quiet_NaN(), 2.0, 0.0, 0.0, 0.0, 1.0};
    const tb::IrInput in_l[2] = {{la, 6, -1}, {lb, 6, -1}};
    const int op_and[3] = {tb::IR_INPUT, tb::IR_INPUT, tb::IR_AND};
    const int ix_l[3] = {0, 1, 0};
    const int iy_l[3] = {0, 0, 1};
    const double lit_l[3] = {0, 0, 0};
    std::vector<double> ol(6);
    tb::IrTable p_and(op_and, ix_l, iy_l, 3, lit_l, in_l, 2, 6);
    check(p_and.run<false>(ol.data()), "ir and 0 & NaN is finite 0");
    check(ol[0] == 0.0 && ol[1] == 1.0 && ol[2] == 0.0 && ol[3] == 0.0 && ol[4] == 0.0 &&
              ol[5] == 0.0,
          "ir and R three-valued");
    const double oa[4] = {1.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    const double ob[4] = {std::numeric_limits<double>::quiet_NaN(), 3.0, 0.0, 1.0};
    const tb::IrInput in_o[2] = {{oa, 4, -1}, {ob, 4, -1}};
    const int op_or[3] = {tb::IR_INPUT, tb::IR_INPUT, tb::IR_OR};
    std::vector<double> oo(4);
    tb::IrTable p_or(op_or, ix_l, iy_l, 3, lit_l, in_o, 2, 4);
    check(p_or.run<false>(oo.data()), "ir or 1 | NaN is finite 1");
    check(oo[0] == 1.0 && oo[1] == 1.0 && oo[2] == 0.0 && oo[3] == 1.0, "ir or R three-valued");
  }

  // Parallel primitives: static, dynamic, and nested re-entrancy safety
  {
    const int m = 257;
    std::vector<int> s_out(m, 0), d_out(m, 0);
    smkov::threading::for_static(4, m, [&](int, int beg, int end) {
      for (int i = beg; i < end; ++i)
        s_out[i] = i * 3 + 1;
    });
    smkov::threading::for_dynamic(4, m, 7, [&](int, int g) { d_out[g] = g * 3 + 1; });
    bool par_ok = smkov::threading::num_procs() >= 1 && smkov::threading::max_threads() >= 1;
    for (int i = 0; i < m; ++i)
      par_ok = par_ok && s_out[i] == i * 3 + 1 && d_out[i] == i * 3 + 1;
    // Nested run_team must never deadlock
    int nested = 0;
    std::atomic<int> nest_sum{0};
    std::atomic<int> outer_sum{0};
    smkov::threading::run_team(4, [&](int tid, int) {
      outer_sum.fetch_add(tid + 1, std::memory_order_relaxed);
      smkov::threading::run_team(4, [&](int itid, int int_n) {
        if (itid == 0 && int_n >= 1)
          nest_sum.fetch_add(tid + 1, std::memory_order_relaxed);
      });
    });
    nested = nest_sum.load();
    check(par_ok && nested > 0 && nested == outer_sum.load(), "parallel static/dynamic/nested");
  }
  // Cyclic time-homogeneous FFT Volterra solver: verify exactness (<= 1e-12)
  // against direct solve_one() across probabilities (with tail), streamed and
  // terminal cashflows (state_rate, transition_lump, scheduled, duration),
  // non-power-of-2 horizon, and NaN fallback. `hazard_scale` 30 gives totals of
  // up to about 4 per step, beyond the polynomial range of the survival terms.
  const auto check_fft_volterra = [&](double hazard_scale, const char* what) {
    // has_tail = true, non-pow2 N
    constexpr int B = 3;
    constexpr int S = 3;
    constexpr int N = 220;
    constexpr int Kr = 80;
    constexpr int Wt = 81;
    constexpr double h = 1.0 / 12.0;
    std::vector<double> h01_k(Wt), h10_k(Wt), h12_k(Wt),
        h02_b = {0.01, 0.02, std::numeric_limits<double>::quiet_NaN()};
    std::vector<double> pay_k(Wt), lump_k(Wt), disc(N), init(B * S, 0.0);
    for (int b = 0; b < B; ++b)
      init[b * S + 0] = 1.0;
    for (int k = 0; k < Wt; ++k) {
      const double d = (k + 0.5) * h;
      h01_k[k] = hazard_scale * 0.06 * (1.0 + 0.4 * std::exp(-0.3 * d));
      h10_k[k] = hazard_scale * 0.30 * std::exp(-0.5 * d);
      h12_k[k] = hazard_scale * 0.08 * (1.0 + std::exp(-0.4 * d));
      pay_k[k] = 10.0 + 0.5 * d;
      lump_k[k] = 50.0 * (1.0 + 0.1 * d);
    }
    for (int n = 0; n < N; ++n)
      disc[n] = std::exp(-0.02 * (n + 0.5) * h);
    auto tab1 = [](const std::vector<double>& v, long sb, long sn, long sk) {
      smkov::ExprSpec e;
      smkov::FactorSpec f;
      f.v = v.data();
      f.len = v.size();
      f.sb = sb;
      f.sn = sn;
      f.sk = sk;
      e.terms.push_back({f});
      return e;
    };
    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = S;
    spec.N = N;
    spec.Kr = Kr;
    spec.Wt = Wt;
    spec.has_tail = true;
    spec.h = h;
    spec.whole = true;
    spec.slots = 1;
    spec.record_every = 20;
    spec.rec_mask = 15;  // rec0, rec1, rec2, rec3 (tail)
    spec.point_init = init.data();
    spec.point_init_len = init.size();
    spec.init_sb = S;
    spec.init_ss = 1;
    spec.states.resize(S);
    spec.states[0].has_point = true;
    spec.states[0].incoming = true;
    spec.states[1].has_point = false;
    spec.states[1].incoming = true;
    spec.states[2].has_point = false;
    spec.states[2].incoming = true;
    spec.states[0].exits.push_back({1, tab1(h01_k, 0, 0, 1), tab1(h01_k, 0, 0, 0)});
    spec.states[0].exits.push_back({2, tab1(h02_b, 1, 0, 0), tab1(h02_b, 1, 0, 0)});
    spec.states[1].exits.push_back({0, tab1(h10_k, 0, 0, 1), tab1(h10_k, 0, 0, 0)});
    spec.states[1].exits.push_back({2, tab1(h12_k, 0, 0, 1), tab1(h12_k, 0, 0, 0)});
    smkov::TaskSpec t0;
    smkov::TaskSpec t1;
    smkov::TaskSpec t2;
    smkov::TaskSpec t3;
    t0.kind = 0;
    t0.state = 1;
    t0.grid = tab1(pay_k, 0, 0, 1);
    t0.point = tab1(pay_k, 0, 0, 0);
    t0.inflow = tab1(pay_k, 0, 0, 0);
    t1.kind = 1;
    t1.state = 1;
    t1.exit = 3;
    t1.grid = tab1(lump_k, 0, 0, 1);
    t1.point = tab1(lump_k, 0, 0, 0);
    t1.chain = tab1(lump_k, 0, 0, 0);
    t2.kind = 2;
    t2.state = 1;
    t2.grid = tab1(pay_k, 0, 0, 1);
    t2.point = tab1(pay_k, 0, 0, 0);
    t2.ev_idx = {100, 140, 100};
    t3.kind = 3;
    t3.state = 1;
    t3.value = tab1(h02_b, 1, 0, 0);
    t3.dur_cell = {12, 24, 12};
    t3.dur_trig = {-1, -1, -1};
    spec.tasks = {t0, t1, t2, t3};
    spec.atts = {{0, false, {}}, {1, false, {}}, {2, true, {}}, {3, true, {}}};
    spec.views = {{tab1(disc, 0, 1, 0), tab1(disc, 0, 1, 0), true, {{0, 1, 2, 3}}},
                  {tab1(disc, 0, 1, 0), tab1(disc, 0, 1, 0), false, {{0, 1}}}};
    smkov::Solver s_fft(spec), s_ref(spec);
    check(smkov::fft_volterra::eligible(s_fft, false),
          "fft_volterra eligible on cyclic tail model");
    smkov::solve_whole(s_fft, 2, nullptr, [] {});
    s_ref.ensure_generic(1);
    for (int b = 0; b < B; ++b)
      s_ref.solve_one(b, 0);
    bool fft_ok = true;
    auto chk_vec = [&](const auto& a, const auto& ref) {
      if (a.size() != ref.size()) {
        fft_ok = false;
        return;
      }
      for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(ref[i])) {
          if (!std::isnan(a[i]))
            fft_ok = false;
        } else if (std::fabs(a[i] - ref[i]) > 1e-12 * std::max(1.0, std::fabs(ref[i]))) {
          fft_ok = false;
        }
      }
    };
    for (int t = 0; t < 4; ++t)
      chk_vec(s_fft.rec[t], s_ref.rec[t]);
    chk_vec(s_fft.terminal, s_ref.terminal);
    chk_vec(s_fft.stream_rec, s_ref.stream_rec);
    check(fft_ok, what);
  };
  check_fft_volterra(1.0,
                     "fft_volterra matches direct solve_one across probs, tail, cashflows, NaN");
  check_fft_volterra(30.0, "fft_volterra matches direct solve_one at large step hazards");

  // Parametrized horizon boundary (191/192 threshold and 255/256/257 power-of-2 wrap)
  // plus identical-individuals fast path and mid-solve interruption coverage.
  {
    auto run_case = [&](int N, int B, bool identical, int threads, const char* label,
                        bool cyclic = true) {
      constexpr int S = 3;
      constexpr int Kr = 64;
      constexpr int Wt = 65;
      constexpr double h = 1.0 / 12.0;
      std::vector<double> h01_k(Wt), h10_k(Wt), h12_k(Wt), pay_k(Wt), disc(N);
      std::vector<double> h02_b(B);
      std::vector<double> init(static_cast<std::size_t>(B) * S, 0.0);
      for (int b = 0; b < B; ++b) {
        init[static_cast<std::size_t>(b) * S + 0] = 1.0;
        h02_b[b] = identical ? 0.015 : (0.01 + 0.005 * b);
      }
      for (int k = 0; k < Wt; ++k) {
        const double d = (k + 0.5) * h;
        h01_k[k] = 0.05 * (1.0 + 0.3 * std::exp(-0.3 * d));
        h10_k[k] = 0.25 * std::exp(-0.5 * d);
        h12_k[k] = 0.07 * (1.0 + std::exp(-0.4 * d));
        pay_k[k] = 12.0 + 0.4 * d;
      }
      for (int n = 0; n < N; ++n)
        disc[n] = std::exp(-0.02 * (n + 0.5) * h);
      auto tab1 = [](const std::vector<double>& v, long sb, long sn, long sk) {
        smkov::ExprSpec e;
        smkov::FactorSpec f;
        f.v = v.data();
        f.len = v.size();
        f.sb = sb;
        f.sn = sn;
        f.sk = sk;
        e.terms.push_back({f});
        return e;
      };
      smkov::ModelSpec spec;
      spec.B = B;
      spec.S = S;
      spec.N = N;
      spec.Kr = Kr;
      spec.Wt = Wt;
      spec.has_tail = true;
      spec.h = h;
      spec.whole = true;
      spec.slots = 1;
      spec.record_every = 1;
      spec.rec_mask = 15;
      spec.point_init = init.data();
      spec.point_init_len = init.size();
      spec.init_sb = identical ? 0 : S;
      spec.init_ss = 1;
      spec.states.resize(S);
      spec.states[0].has_point = true;
      spec.states[0].incoming = true;
      spec.states[1].incoming = true;
      spec.states[2].incoming = true;
      spec.states[0].exits.push_back({1, tab1(h01_k, 0, 0, 1), tab1(h01_k, 0, 0, 0)});
      spec.states[0].exits.push_back(
          {2, tab1(h02_b, identical ? 0 : 1, 0, 0), tab1(h02_b, identical ? 0 : 1, 0, 0)});
      if (cyclic)
        spec.states[1].exits.push_back({0, tab1(h10_k, 0, 0, 1), tab1(h10_k, 0, 0, 0)});
      spec.states[1].exits.push_back({2, tab1(h12_k, 0, 0, 1), tab1(h12_k, 0, 0, 0)});
      smkov::TaskSpec t0;
      t0.kind = 0;
      t0.state = 1;
      t0.grid = tab1(pay_k, 0, 0, 1);
      t0.point = tab1(pay_k, 0, 0, 0);
      t0.inflow = tab1(pay_k, 0, 0, 0);
      spec.tasks = {t0};
      spec.atts = {{0, false, {}}};
      spec.views = {{tab1(disc, 0, 1, 0), tab1(disc, 0, 1, 0), true, {{0}}},
                    {tab1(disc, 0, 1, 0), tab1(disc, 0, 1, 0), false, {{0}}}};

      smkov::Solver s_fft(spec), s_ref(spec);
      if (N < 192) {
        check(!smkov::fft_volterra::eligible(s_fft, false),
              "fft_volterra ineligible below N=192 threshold");
        return;
      }
      check(smkov::fft_volterra::eligible(s_fft, false), label);
      // Below 384 steps a compiled kernel is the faster one, except for an acyclic model
      // of several people with hazards of their own.
      check(smkov::fft_volterra::eligible(s_fft, true) == (!cyclic && !identical && B >= 4),
            "fft_volterra replaces a compiled kernel only where it is faster");
      if (identical) {
        check(smkov::fft_volterra::outputs_identical_across_individuals(s_fft),
              "outputs_identical_across_individuals true for identical B=4 batch");
      }
      smkov::solve_whole(s_fft, threads, nullptr, [] {});
      s_ref.ensure_generic(1);
      for (int b = 0; b < B; ++b)
        s_ref.solve_one(b, 0);
      bool ok = true;
      auto cmp = [&](const auto& a, const auto& ref) {
        if (a.size() != ref.size()) {
          ok = false;
          return;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
          if (std::fabs(a[i] - ref[i]) > 1e-12 * std::max(1.0, std::fabs(ref[i])))
            ok = false;
        }
      };
      for (int t = 0; t < 4; ++t)
        cmp(s_fft.rec[t], s_ref.rec[t]);
      cmp(s_fft.terminal, s_ref.terminal);
      cmp(s_fft.stream_rec, s_ref.stream_rec);
      check(ok, label);
    };

    for (int N : {191, 192, 255, 256, 257}) {
      run_case(N, 4, false, 2, "fft_volterra horizon boundary distinct B=4");
    }
    run_case(256, 4, true, 2, "fft_volterra identical-individuals B=4 copy path");
    for (int people : {1, 3, 4, 9}) {
      run_case(256, people, false, 2, "fft_volterra acyclic model", false);
    }
    run_case(256, 4, true, 2, "fft_volterra acyclic model of identical people", false);

    // Mid-solve interruption inside single-individual FFT Volterra CDQ (N = 8192).
    const int N_int = 8192;
    std::vector<double> h01(65, 0.05), h10(65, 0.2), disc_i(N_int, 1.0);
    const double init1[2] = {1.0, 0.0};
    auto tab_s = [](const std::vector<double>& v, long sk) {
      smkov::ExprSpec e;
      smkov::FactorSpec f;
      f.v = v.data();
      f.len = v.size();
      f.sk = sk;
      e.terms.push_back({f});
      return e;
    };
    smkov::ModelSpec sp_i;
    sp_i.B = 1;
    sp_i.S = 2;
    sp_i.N = N_int;
    sp_i.Kr = 64;
    sp_i.Wt = 65;
    sp_i.has_tail = true;
    sp_i.h = 1.0 / 12.0;
    sp_i.whole = true;
    sp_i.slots = 1;
    sp_i.record_every = 64;
    sp_i.rec_mask = 1;
    sp_i.point_init = init1;
    sp_i.point_init_len = 2;
    sp_i.init_sb = 0;
    sp_i.init_ss = 1;
    sp_i.states.resize(2);
    sp_i.states[0].has_point = true;
    sp_i.states[0].incoming = true;
    sp_i.states[1].incoming = true;
    sp_i.states[0].exits.push_back({1, tab_s(h01, 1), tab_s(h01, 0)});
    sp_i.states[1].exits.push_back({0, tab_s(h10, 1), tab_s(h10, 0)});
    smkov::Solver s_int(sp_i);
    int checks_seen = 0;
    bool aborted = false;
    try {
      smkov::fft_volterra::solve_parallel(s_int, 1, [&] {
        if (++checks_seen >= 3)
          throw std::runtime_error("fft_cancelled");
      });
    } catch (const std::runtime_error& e) {
      aborted = std::string(e.what()) == "fft_cancelled";
    }
    check(aborted && checks_seen == 3,
          "fft_volterra checks interrupt mid-solve during coarse CDQ splits");
  }

  // Pre-solve linear portfolio aggregation: grouping + weighted PI + exact solver linearity
  {
    const int B = 6;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double covariate[B] = {0.0, -0.0, 0.0, -0.0, 0.0, nan};
    const int sex[B] = {0, 0, 0, 0, 1, 0};
    const double w[B] = {1.0, 2.5, 3.0, 1.5, 4.0, 1.0};
    const double m0[B] = {1.0, 0.8, 0.5, 1.0, 1.0, 1.0};
    const double d0[1] = {0.0};
    const double* num_cols[1] = {covariate};
    const int* int_cols[1] = {sex};
    const double* masses[1] = {m0};
    const int mlens[1] = {B};
    const double* durs[1] = {d0};
    const int dlens[1] = {1};
    const auto gp = smkov::aggregate::group_individuals(B, num_cols, 1, int_cols, 1, w, B, masses,
                                                        mlens, durs, dlens, 1);
    check(gp.n_groups == 4,
          "aggregate groups identical rows, separates signed zeros and isolates NaN");
    check(std::fabs(gp.total_weight - 13.0) < 1e-12, "aggregate sums total weight");
    check(std::fabs(gp.agg_mass[0][0] - (1.0 * 1.0 + 3.0 * 0.5)) < 1e-12,
          "aggregate sums weighted PI for group 0");
    check(std::fabs(gp.agg_mass[0][1] - (2.5 * 0.8 + 1.5 * 1.0)) < 1e-12,
          "aggregate sums weighted PI for group 1");
    // Verify sum_individuals_cm on a 2 x 3 x 2 column-major array
    const double arr[12] = {1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
    double summed[4] = {};
    smkov::aggregate::sum_individuals_cm(arr, 2, 3, 2, summed);
    check(summed[0] == 9.0 && summed[1] == 12.0 && summed[2] == 90.0 && summed[3] == 120.0,
          "sum_individuals_cm reduces axis 1");
  }
}

void check_cpp_expression_splitter() {
  namespace rt = smkov::runtime;
  const auto format_split = [](const std::optional<rt::CppSplitResult>& sp) -> std::string {
    if (!sp)
      return "whole";
    std::string out;
    for (std::size_t i = 0; i < sp->size(); ++i) {
      if (i > 0)
        out += " + ";
      const auto& term = (*sp)[i];
      for (std::size_t j = 0; j < term.size(); ++j) {
        if (j > 0)
          out += " * ";
        if (term[j].is_value) {
          char buf[64];
          std::snprintf(buf, sizeof(buf), "%.17g", term[j].value);
          out += buf;
        } else {
          out += "{" + term[j].text + "}";
        }
      }
    }
    return out;
  };

  check(format_split(rt::split_cpp_expression(
            "0.0002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))", {"age"})) ==
            "{(0.0002) * (exp(0.08 * (age + t - 20)))} * {((1 + 0.5 * exp(-d)))}",
        "cpp_split separates (b,t) and (d) product factors");
  check(format_split(rt::split_cpp_expression("1 + age * exp(-d)", {"age"})) ==
            "1 + {(age)} * {(exp(-d))}",
        "cpp_split folds standalone numeric constant term");
  check(format_split(rt::split_cpp_expression("-age * exp(-d) - t * 2 + 3", {"age"})) ==
            "{(-age)} * {(exp(-d))} + {-(t * 2) + (3)}",
        "cpp_split preserves unary and binary signs across terms");
  check(format_split(rt::split_cpp_expression("2 * 3 * t * age + 7 / 2 * d", {"age"})) ==
            "{(2) * (3) * (t)} * {(age)} + {(7 / 2 * d)}",
        "cpp_split keeps quotients as single factors");
  check(!rt::split_cpp_expression("real x = d; return x * age;", {"age"}).has_value() &&
            !rt::split_cpp_expression("exp(-d) * age // comment", {"age"}).has_value() &&
            !rt::split_cpp_expression("age++ + d", {"age"}).has_value() &&
            !rt::split_cpp_expression("t * *w_", {"age"}).has_value(),
        "cpp_split rejects statements, comments, increment ops, and dereferences");
  const auto ids = rt::cpp_identifiers("std::exp(-d) * age + w_[1]");
  check(ids == std::vector<std::string>({"std::exp", "d", "age", "w_"}),
        "cpp_identifiers preserves qualified names and parameter identifiers");
}

void check_module_source_and_calibration_store() {
  namespace rt = smkov::runtime;
  rt::NativeModuleSpec spec;
  spec.code = "0.02 * exp(0.05 * (age + t)) * (1.0 + scale * d)";
  spec.data_names = {"age"};
  spec.param_names = {"scale"};
  spec.flags = "-mavx2 -mfma";
  spec.headers_hash = "0123456789abcdef0123456789abcdef";

  const std::string simd_src = rt::emit_native_module(spec, true);
  check(simd_src.find("// smkov sm_cpp module, format 4; simd: 1;") == 0 &&
            simd_src.find("smkov::detail::row_simd<SM_NATIVE_WIDTH>") != std::string::npos &&
            simd_src.find("return (0.02 * exp(0.05 * (age + t)) * (1.0 + scale * d));") !=
                std::string::npos,
        "emit_native_module wraps expressions and emits SIMD entry points");

  rt::NativeModuleSpec commented = spec;
  commented.code = "0.02 * exp(0.05 * age) /* we return it */;  // return the rate";
  check(rt::emit_native_module(commented, true).find("return (0.02 * exp(0.05 * age));") !=
            std::string::npos,
        "a comment that says return does not stop an expression from being wrapped");

  const std::string pre_src =
      rt::emit_precompiled_native_module("sm_n1", spec, true, "// generated");
  check(pre_src.find("void sm_n1_row(") != std::string::npos &&
            pre_src.find("void sm_n1_row_avx2(") != std::string::npos &&
            pre_src.find("void sm_n1_points_avx2(") != std::string::npos,
        "emit_precompiled_native_module emits baseline and AVX2 entry points");

  const std::string fused_src =
      rt::emit_fused_module("sm_demo", "-mavx2", "abcdef0123456789abcdef0123456789");
  check(fused_src.find("SM_FUSED_KERNEL(\"sm_demo\", sm_demo)") != std::string::npos,
        "emit_fused_module emits fused kernel wrapper");

  const std::string fp = rt::machine_fingerprint(4);
  check(fp.find("|4") != std::string::npos, "machine_fingerprint includes processor count");

  const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                    ("smkov_cal_test_" + std::to_string(rt::detail::cs_pid()));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  const std::string root_text = "\xef\xbb\xbf#include \"leaf.h\"\r\n";
  const std::string leaf_text = "// no final newline";
  {
    std::ofstream header(dir / "root.h", std::ios::binary);
    header << root_text;
    std::ofstream leaf(dir / "leaf.h", std::ios::binary);
    leaf << leaf_text;
  }
  check(smkov::cache::installed_header_dependencies(dir, {"root.h"}) ==
            std::vector<std::string>{"root.h", "leaf.h"},
        "installed header discovery resolves quoted includes through CRLF files");
  const auto expected_fingerprint =
      rt::md5_lines_hex({"leaf.h " + rt::md5_hex(leaf_text), "root.h " + rt::md5_hex(root_text)});
  check(smkov::cache::header_fingerprint(dir, {"leaf.h", "root.h"}) == expected_fingerprint,
        "header fingerprints retain the caller's order and exact file bytes");

  const auto module = dir / "example.so";
  const auto marker = dir / "example.failed";
  const auto source = dir / "compiled";
  check(!rt::cached_module(module) && !rt::publish_module(source, module),
        "the module cache treats an absent artifact as a miss");
  {
    std::ofstream out(source, std::ios::binary);
    out << "machine code";
  }
  check(rt::publish_module(source, module) && rt::cached_module(module) &&
            std::filesystem::file_size(module) == std::filesystem::file_size(source),
        "the module cache publishes a complete artifact");
  rt::remember_compile_failure(marker, {"fatal error: out of memory"});
  check(!rt::cached_compile_failure(marker, {}, false), "transient failures are not cached");
  const std::vector<std::string> log{"example.cpp:1:1: error: invalid expression"};
  rt::remember_compile_failure(marker, log);
  check(rt::cached_compile_failure(marker, {}, false) == log &&
            !rt::cached_compile_failure(marker, {}, true) && !std::filesystem::exists(marker),
        "compile failures round-trip and rebuild invalidates the marker");

  // 1,500 bytes of modules against a limit of 1,000: the oldest go first, until
  // at most 750 are left.
  const auto modules = dir / "modules";
  std::filesystem::create_directory(modules);
  const auto add_file = [&](const char* name, int bytes, int age) {
    const auto path = modules / name;
    std::ofstream(path, std::ios::binary) << std::string(static_cast<std::size_t>(bytes), 'x');
    std::filesystem::last_write_time(
        path, std::filesystem::file_time_type::clock::now() - std::chrono::seconds(age));
    return path;
  };
  const auto oldest = add_file("sm_old.dll", 400, 300);
  const auto middle = add_file("sm_mid.so", 400, 200);
  const auto newest = add_file("sm_new.dll", 300, 100);
  const auto loaded = add_file("sm_loaded.dll", 400, 1000);
  const auto other = add_file("notes.txt", 5000, 5000);
  const auto prune = [&] {
    rt::prune_cache_directory(modules, 1000.0, {},
                              [&](const std::filesystem::path& path) { return path == loaded; });
  };
  prune();
  check(!std::filesystem::exists(oldest) && !std::filesystem::exists(middle) &&
            std::filesystem::exists(newest),
        "the module cache removes the modules used longest ago first");
  check(std::filesystem::exists(loaded) && std::filesystem::exists(other),
        "pruning keeps loaded modules and files that are not modules");
  prune();
  check(std::filesystem::exists(newest), "a module cache below its limit is left alone");

  const std::string tpath = (dir / "threads.tsv").string();
  rt::ThreadCalibrationRecord trec;
  trec.hash = "h1";
  trec.best = 4;
  trec.candidates = {12, 4, 1};
  trec.times = {0.008, 0.004, 0.009};
  trec.at = 100.0;
  check(rt::save_thread_calibration(tpath, fp, trec), "save_thread_calibration writes atomically");
  const auto tloaded = rt::load_thread_calibrations(tpath, fp);
  check(tloaded.size() == 1 && tloaded[0].hash == "h1" && tloaded[0].best == 4 &&
            tloaded[0].candidates == std::vector<int>({12, 4, 1}) && tloaded[0].times.size() == 3 &&
            close(tloaded[0].times[1], 0.004),
        "load_thread_calibrations round-trips records on matching machine");
  check(rt::load_thread_calibrations(tpath, "other-machine").empty(),
        "load_thread_calibrations ignores records from another machine");

  // Out-of-range and leading-whitespace integers must be rejected uniformly
  // across LP64 and LLP64 platforms.
  {
    const std::string bad_int_path = (dir / "bad_ints.tsv").string();
    std::ofstream out(bad_int_path, std::ios::binary);
    out << "smkov-cal-v1\tthreads\t" << rt::detail::cs_escape(fp) << "\n"
        << "ok\t4\t12,4\t0.01,0.004\t100\n"
        << "wrap64\t4294967297\t12\t0.01\t100\n"
        << "over32\t2147483648\t12\t0.01\t100\n"
        << "under32\t-2147483649\t12\t0.01\t100\n"
        << "padded\t 4\t12\t0.01\t100\n"
        << "badcand\t4\t4294967297\t0.01\t100\n";
    out.close();
    const auto parsed = rt::load_thread_calibrations(bad_int_path, fp);
    check(parsed.size() == 1 && parsed[0].hash == "ok" && parsed[0].best == 4,
          "load_thread_calibrations rejects out-of-range and whitespace-padded integers");
  }

  const std::string dpath = (dir / "devices.tsv").string();
  std::vector<rt::DeviceCalibrationRecord> old_devs;
  for (int i = 0; i < 4; ++i) {
    old_devs.push_back({"k" + std::to_string(i), 1.0, 2.0, "gpu-1d", true, true});
  }
  check(rt::save_device_calibrations(dpath, fp, old_devs, 4),
        "save_device_calibrations writes initial entries");
  check(rt::save_device_calibrations(dpath, fp, {{"k_new", 0.5, 0.4, "gpu-2d", true, true}}, 4),
        "save_device_calibrations merges and enforces max_entries cap");
  const auto dloaded = rt::load_device_calibrations(dpath, fp);
  check(dloaded.size() == 4 && dloaded[0].key == "k_new" && dloaded[0].best_gpu_mode == "gpu-2d",
        "load_device_calibrations keeps newest merged entries within cap");

  const std::string ppath = (dir / "gpu_probe.tsv").string();
  check(rt::save_gpu_probe(ppath, {"dev\tfp", false, "driver\ncrash", 200.0}),
        "save_gpu_probe escapes tabs and newlines");
  const auto ploaded = rt::load_gpu_probes(ppath);
  check(ploaded.size() == 1 && ploaded[0].fingerprint == "dev\tfp" && !ploaded[0].ok &&
            ploaded[0].reason == "driver\ncrash",
        "load_gpu_probes round-trips escaped fields");

  std::filesystem::remove_all(dir, ec);
}

}  // namespace

void check_extracted_core_services() {
  const auto close_to = [](double a, double b, double tol) { return std::fabs(a - b) <= tol; };
  // 1. Grid/horizon math & snap rule parity.
  check(smkov::plan::recording_intervals(24, 12) == 2, "recording_intervals exact");
  check(smkov::plan::recording_intervals(25, 12) == 3, "recording_intervals partial");
  check(smkov::plan::resolve_record_every(12, 1.0 / 12.0) == 1, "resolve_record_every 1/12");
  check(smkov::plan::resolve_record_every(12, 0.25) == 3, "resolve_record_every 0.25");
  {
    smkov::plan::Limit lim{true, 1.0 - 1e-12};
    // Must snap to 12 + 1 = 13 (same as make_grid), not floor(11.999999999988) + 1 = 12.
    check(smkov::plan::portfolio_max_kr(24, 12, lim) == 13, "portfolio_max_kr 1e-10 snap");
    smkov::plan::Limit no_lim{false, 0.0};
    check(smkov::plan::portfolio_max_kr(24, 12, no_lim) == 0, "portfolio_max_kr unset");
  }

  // 2. Weighted NA-ignoring reductions & batch concatenation.
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    // Shape [d0=2, B=3, d_rest=2] column-major.
    const double in[12] = {1.0, 2.0, qnan, 4.0, 5.0, qnan, 10.0, 20.0, 30.0, qnan, 50.0, 60.0};
    const double w[3] = {2.0, 3.0, 4.0};
    double out[4] = {};
    smkov::aggregate::sum_individuals_weighted_cm(in, 2, 3, 2, w, 3, true, out);
    check(close_to(out[0], 1.0 * 2.0 + 5.0 * 4.0, 1e-14), "weighted NA sum [0,0]");
    check(close_to(out[1], 2.0 * 2.0 + 4.0 * 3.0, 1e-14), "weighted NA sum [1,0]");
    check(close_to(out[2], 10.0 * 2.0 + 30.0 * 3.0 + 50.0 * 4.0, 1e-14), "weighted NA sum [0,1]");
    check(close_to(out[3], 20.0 * 2.0 + 60.0 * 4.0, 1e-14), "weighted NA sum [1,1]");
    // One weight for everybody is a branch of its own. Without `na_as_zero` a NaN stays.
    const double shared = 2.5;
    smkov::aggregate::sum_individuals_weighted_cm(in, 2, 3, 2, &shared, 1, true, out);
    const double totals[4] = {1.0 + 5.0, 2.0 + 4.0, 10.0 + 30.0 + 50.0, 20.0 + 60.0};
    for (int i = 0; i < 4; ++i)
      check(close_to(out[i], shared * totals[i], 1e-14), "one weight for all, without NaN");
    smkov::aggregate::sum_individuals_weighted_cm(in, 2, 3, 2, &shared, 1, false, out);
    check(std::isnan(out[0]) && std::isnan(out[1]) && std::isnan(out[3]),
          "one weight for all keeps NaN");
    check(close_to(out[2], shared * totals[2], 1e-14), "one weight for all, complete cell");
  }
  {
    // Concatenate [2, 2, 2] and [2, 1, 2] -> [2, 3, 2].
    const double p0[8] = {1, 2, 3, 4, 10, 20, 30, 40};
    const double p1[4] = {5, 6, 50, 60};
    const double* parts[2] = {p0, p1};
    const std::size_t bs[2] = {2, 1};
    double cat[12] = {};
    smkov::aggregate::concat_individuals_cm(parts, bs, 2, 2, 2, cat);
    const double expect[12] = {1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
    for (int i = 0; i < 12; ++i) {
      check(cat[i] == expect[i], "concat_individuals_cm exact");
    }
  }
  {
    // Above the parallel threshold the output ranges of the workers cut
    // through blocks; an empty part and uneven sizes test every boundary.
    const std::size_t d0 = 361;
    const std::size_t d_rest = 7;
    const std::size_t bs[4] = {97, 0, 64, 113};
    std::vector<std::vector<double>> src(4);
    std::vector<const double*> parts(4);
    for (std::size_t p = 0; p < 4; ++p) {
      src[p].resize(d0 * bs[p] * d_rest);
      for (std::size_t i = 0; i < src[p].size(); ++i)
        src[p][i] = static_cast<double>(p * 1000003 + i);
      parts[p] = src[p].data();
    }
    const std::size_t total = d0 * (97 + 64 + 113) * d_rest;
    check(total > smkov::threading::kParallelMinValues, "concat test crosses the threshold");
    std::vector<double> serial(total, -1.0);
    std::vector<double> threaded(total, -2.0);
    smkov::aggregate::concat_individuals_cm(parts.data(), bs, 4, d0, d_rest, serial.data(), 1);
    smkov::aggregate::concat_individuals_cm(parts.data(), bs, 4, d0, d_rest, threaded.data(), 5);
    check(serial == threaded, "concat_individuals_cm threaded == serial");
    // individual 97 + 64 (first of part 3), row 5, trailing index 2
    const std::size_t at = 5 + d0 * (161 + 274 * 2);
    check(serial[at] == src[3][5 + d0 * (0 + 113 * 2)], "concat_individuals_cm threaded block");
  }
  {
    // all_finite: NaN, NA and +-Inf anywhere, serial and threaded; finite
    // values whose sum overflows are still finite.
    std::vector<double> v(smkov::threading::kParallelMinValues * 3, 1e308);
    for (int threads : {1, 4}) {
      check(smkov::all_finite(v.data(), v.size(), threads), "all_finite huge finite values");
      for (std::size_t at : {std::size_t{0}, v.size() / 2 + 1, v.size() - 1}) {
        for (double bad :
             {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()}) {
          const double keep = v[at];
          v[at] = bad;
          check(!smkov::all_finite(v.data(), v.size(), threads), "all_finite finds a bad value");
          v[at] = keep;
        }
      }
    }
    check(smkov::all_finite(v.data(), 0, 4), "all_finite of nothing");
    std::fill(v.begin(), v.end(), std::numeric_limits<double>::denorm_min());
    v[7] = -0.0;
    check(smkov::all_finite(v.data(), v.size(), 4), "all_finite subnormal and signed zero");
  }

  // 3. Device mode & simulated failure parsers.
  {
    smkov::gpu::SolveOptions opt;
    check(smkov::gpu::parse_device_mode("gpu:2d", opt) &&
              opt.preference == smkov::gpu::DevicePreference::Gpu && opt.force_2d,
          "parse_device_mode gpu:2d");
    check(!smkov::gpu::parse_device_mode("bogus", opt), "parse_device_mode rejects unknown");
    check(smkov::gpu::parse_simulated_failure("oom") == smkov::gpu::SimulatedFailure::Oom,
          "parse_simulated_failure oom");
  }

  // 4. Runtime MD5, compiler diagnostics, reserved C++ names, and IR recompute text.
  check(smkov::runtime::md5_hex("") == "d41d8cd98f00b204e9800998ecf8427e", "md5 empty RFC 1321");
  check(smkov::runtime::md5_hex("abc") == "900150983cd24fb0d6963f7d28e17f72", "md5 abc RFC 1321");
  // The padding moves to a block of its own at 56 bytes, and 80 bytes fill two blocks.
  check(smkov::runtime::md5_hex("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") ==
            "d174ab98d277d9f5a5611c2c9f419d9f",
        "md5 62 bytes RFC 1321");
  check(
      smkov::runtime::md5_hex("1234567890123456789012345678901234567890123456789012345678901234567"
                              "8901234567890") == "57edf4a22be3c955ac49da2e2107b67a",
      "md5 80 bytes RFC 1321");
  check(smkov::runtime::is_toolchain_missing({"sh: g++: command not found"}),
        "is_toolchain_missing g++");
  check(smkov::runtime::is_compiler_oom({"cc1plus: out of memory allocating 65536 bytes"}),
        "is_compiler_oom");
  check(!smkov::runtime::is_compiler_oom({"warning: unused variable"}), "not oom");
  check(smkov::runtime::classify_direct_build(
            false, {"g++: error: unrecognized command-line option '-shared#'"}) ==
            smkov::runtime::DirectBuildAction::kFallback,
        "a rejected flag falls back to the standard build driver");
  check(smkov::runtime::classify_direct_build(
            false, {"model.cpp:3:1: error: expected ';' before '}' token"}) ==
            smkov::runtime::DirectBuildAction::kError,
        "a source error is final");
  check(smkov::runtime::is_reserved_cpp_name("sm_user") &&
            !smkov::runtime::is_reserved_cpp_name("age"),
        "is_reserved_cpp_name");
  check(smkov::ir::recompute_reason_text(smkov::ir::RECOMPUTE_CHEAP |
                                         smkov::ir::RECOMPUTE_UNEXPLAINED) == "cheap, unexplained",
        "recompute_reason_text");

  // 6. Native block packing, safety probe, and IR JIT LRU cache.
  {
    const double c0[2] = {10.0, 20.0};
    const double c1[2] = {1.0, 2.0};
    const double* cols[2] = {c0, c1};
    double x[4] = {};
    check(
        smkov::runtime::pack_covariates(cols, 2, 2, false, x) == smkov::runtime::CovariateError::Ok,
        "pack_covariates ok");
    check(x[0] == 10.0 && x[1] == 1.0 && x[2] == 20.0 && x[3] == 2.0, "pack_covariates transpose");

    const double g0[2] = {3.0, 4.0};
    const double* grps[1] = {g0};
    const std::size_t glens[1] = {2};
    std::vector<double> par(
        smkov::runtime::par_block_size(smkov::runtime::ParLayout::Module, 1, 2, 0));
    smkov::runtime::pack_par_block(smkov::runtime::ParLayout::Module, grps, glens, 1, nullptr, 0,
                                   par.data());
    check(par[0] == 2.0 && par[1] == 4.0 && par[2] == 3.0 && par[3] == 4.0 && std::isnan(par[4]),
          "pack_par_block module layout + sentinel end offset + NaN guard");

    auto good_fn = [](double t, const double* d, int n, const double*, const double*, double* out) {
      for (int k = 0; k < n; ++k)
        out[k] = t + d[k];
    };
    const auto ok_probe = smkov::runtime::probe_native_schedule(good_fn, 2, 0.0, 0.0, 1.0, 0.0, 0.0,
                                                                1.0, false, x, 2, par.data());
    check(ok_probe.ok, "probe_native_schedule ok");

    // Point probing, identical-row check, row-index appending, par meta,
    // staged budget, and staged parity.
    const double pts_t[2] = {0.5, 1.5};
    const double pts_d[2] = {0.25, 0.75};
    const int pts_r[2] = {0, 1};
    double pts_out[2] = {0.0, 0.0};
    smkov::runtime::probe_native_points(good_fn, pts_t, pts_d, x, 2, pts_r, 2, par.data(), pts_out);
    check(close(pts_out[0], 0.75) && close(pts_out[1], 2.25), "probe_native_points values");
    check(!smkov::runtime::covariates_all_identical(x, 2, 2),
          "covariates_all_identical detects distinct rows");
    const double x_same[4] = {10.0, 20.0, 10.0, 20.0};
    check(smkov::runtime::covariates_all_identical(x_same, 2, 2),
          "covariates_all_identical detects equal rows");
    double x_idx[6] = {};
    smkov::runtime::append_row_index_covariate(x, 2, 2, x_idx);
    check(x_idx[0] == x[0] && x_idx[1] == x[1] && x_idx[2] == 0.0 && x_idx[3] == x[2] &&
              x_idx[4] == x[3] && x_idx[5] == 1.0,
          "append_row_index_covariate appends 0-based row id");
    const auto offs = smkov::runtime::extract_par_offsets(smkov::runtime::ParLayout::Module,
                                                          par.data(), par.size(), 1);
    const auto lens = smkov::runtime::extract_par_lengths(smkov::runtime::ParLayout::Module,
                                                          par.data(), par.size(), 1);
    check(offs.size() == 1 && offs[0] == 2 && lens.size() == 1 && lens[0] == 2 &&
              smkov::runtime::par_payload_length(par.size()) == 4,
          "extract_par_offsets, extract_par_lengths, and par_payload_length");

    const double dur_idx[4] = {0.0, 1.0, 2.0, 2.0};
    const double base_cnt[1] = {4.0};
    const double ext_cnt[1] = {6.0};
    check(smkov::runtime::decide_staged_budget(10, 4, dur_idx, 4, true, base_cnt, 1, false, ext_cnt,
                                               1) == 1,
          "decide_staged_budget accepts base stage");
    const double huge_cnt[1] = {1e8};
    check(smkov::runtime::decide_staged_budget(10, 4, dur_idx, 4, true, huge_cnt, 1, false, ext_cnt,
                                               1) == 0,
          "decide_staged_budget rejects oversized stage");
    const double time_s[2] = {0.0, 1.0};
    const double dur_s[2] = {0.0, 1.0};
    check(smkov::runtime::probe_staged_parity(good_fn, x, 2, par.data(), good_fn, x_idx, 3,
                                              par.data(), time_s, 2, dur_s, dur_s, 2, 2),
          "probe_staged_parity accepts matching functions");

    // Table probe helpers, horizon resolution, GPU mode parsing, and single-pass XGBoost build.
    check(smkov::table::probe_values_agree(1.0, 1.0 + 5e-13) &&
              !smkov::table::probe_values_agree(1.0, 1.0 + 1e-10),
          "probe_values_agree tolerance");
    int blocks_seen = 0;
    const bool blocks_ok =
        smkov::table::check_table_blocks(5, 4, 2, [&](std::size_t, const int*, int count) {
          ++blocks_seen;
          return count == 3;
        });
    check(blocks_ok && blocks_seen == 3, "check_table_blocks covers all row blocks");

    const double h_vec[3] = {1.0, 2.5, 3.0};
    const auto steps = smkov::plan::resolve_horizons(h_vec, 3, 4, 3);
    check(steps.size() == 3 && steps[0] == 4 && steps[1] == 10 && steps[2] == 12,
          "resolve_horizons converts vector horizons");
    const double h_scalar[1] = {2.0};
    const auto steps_s = smkov::plan::resolve_horizons(h_scalar, 1, 12, 5);
    check(steps_s.size() == 5 && steps_s[4] == 24, "resolve_horizons broadcasts scalar horizon");
    check(throws([&] { (void)smkov::plan::resolve_horizons(h_scalar, 1, 12, 0); }),
          "resolve_horizons rejects an empty batch before broadcasting a scalar");
    bool bad_h = false;
    try {
      const double bad_val[1] = {1.3};
      (void)smkov::plan::resolve_horizons(bad_val, 1, 4, 1);
    } catch (const smkov::error&) {
      bad_h = true;
    }
    check(bad_h, "resolve_horizons rejects non-whole step count");

    check(
        smkov::gpu::parse_gpu_launch_mode("gpu-2d-coop") == smkov::gpu::LaunchMode::Gpu2DCoop &&
            smkov::gpu::parse_gpu_launch_mode("gpu-cohort") == smkov::gpu::LaunchMode::GpuCohort &&
            smkov::gpu::parse_gpu_launch_mode("gpu-1d") == smkov::gpu::LaunchMode::Gpu1D,
        "parse_gpu_launch_mode");

    const double tl[3] = {1, -1, -1};
    const double tr[3] = {2, -1, -1};
    const double tf[3] = {0, 0, 0};
    const double td[3] = {1, 0, 0};
    const double tv[3] = {50.0, 0.2, 0.5};
    smkov::xgboost::Tree tree;
    tree.left = tl;
    tree.right = tr;
    tree.feature = tf;
    tree.default_left = td;
    tree.value = tv;
    tree.size = 3;
    tree.deleted = 0;
    const auto bf = smkov::xgboost::build_forest({tree}, {"age", "d"}, 0.5, false, "test-xgb");
    check(bf.data_names.size() == 1 && bf.data_names[0] == "age" && !bf.uses_t && !bf.uses_d &&
              bf.n_jumps == 1 &&
              smkov::xgboost::paths_output_size(bf.params.data(), bf.params.size(), 4) == 4,
          "xgboost::build_forest single-pass build and paths_output_size");
  }
  {
    smkov::ir::Graph g;
    const double none = smkov::ir::missing_value();
    const int n_t = g.add("leaf", {}, none, "t");
    const int n_d = g.add("leaf", {}, none, "d");
    const int n_out = g.add("+", {n_t, n_d});
    auto m1 = smkov::jit::compile(g, n_out, {}, {}, false);
    check(m1 && m1->ok(), "jit::compile produces valid module for cache test");
    smkov::runtime::IrJitCache cache(2);
    cache.put("a", m1);
    cache.put("b", m1);
    check(cache.get("a") != nullptr, "IrJitCache hit a touches LRU");
    cache.put("c", m1);
    check(cache.get("b") == nullptr && cache.get("a") != nullptr && cache.get("c") != nullptr,
          "IrJitCache evicts least-recently-used key b");
  }

  // 7. Active 3D grid map + gather + scatter.
  {
    const double t_vals[3] = {0.5, 1.5, 2.5};
    const double d_vals[3] = {0.5, 1.5, 1.5};  // duplicate duration triggers deduplication
    const auto amap = smkov::table::build_active_map(t_vals, 3, d_vals, 3, true, 3, false);
    // Active cells: n=0 -> k=0 (1); n=1 -> k=0,1 (2); n=2 -> k=0,1,2 with d[1]==d[2] (2 unique).
    check(amap.n_active == 5 && amap.dst_idx.size() == 6, "build_active_map triangular dedup");
    const double bn[6] = {10, 20, 30, 100, 200, 300};  // B=2, N=3
    double gathered[10] = {};
    smkov::table::gather_active_3d(bn, 6, 5, 0, 2, 3, 3, amap.act_n.data(), amap.act_k.data(),
                                   amap.act_dst.data(), amap.n_active, gathered);
    check(gathered[0] == 10 && gathered[1] == 20 && gathered[3] == 30 && gathered[5] == 100,
          "gather_active_3d (b, n)");
    double out[18] = {};
    smkov::table::scatter_active_3d(out, 18, gathered, 10, 0, 2, 9, amap.n_active,
                                    amap.src_idx.data(), amap.dst_idx.data(), amap.src_idx.size());
    check(out[0] == 10 && out[7] == 30 && out[8] == 30 && out[9] == 100,
          "scatter_active_3d broadcasts deduplicated duration");
  }
}

void check_module_runtime() {
  namespace rt = smkov::runtime;
  namespace fs = std::filesystem;

  // Language-neutral header scopes never require R's smkov_plugin.h unless requested.
  const auto core_roots = rt::header_scope_roots("native");
  check(std::find(core_roots.begin(), core_roots.end(), "smkov/cpu/plugin.h") != core_roots.end() &&
            std::find(core_roots.begin(), core_roots.end(), "smkov_plugin.h") == core_roots.end(),
        "core native header scope is language-agnostic");
  const auto r_roots = rt::header_scope_roots("native", "smkov_plugin.h");
  check(std::find(r_roots.begin(), r_roots.end(), "smkov_plugin.h") != r_roots.end() &&
            std::find(r_roots.begin(), r_roots.end(), "smkov/cpu/plugin.h") != r_roots.end(),
        "binding native header scope appends adapter header");

  // SessionModuleCache enforces count and byte caps with LRU promotion.
  {
    rt::SessionModuleCache<int> cache(2, 1000.0);
    auto v1 = std::make_shared<int>(1);
    auto v2 = std::make_shared<int>(2);
    auto v3 = std::make_shared<int>(3);
    cache.put("k1", v1, 10.0);
    cache.put("k2", v2, 10.0);
    check(cache.get("k1") == v1, "SessionModuleCache promotes accessed entry");
    cache.put("k3", v3, 10.0);
    check(cache.size() == 2 && cache.get("k2") == nullptr && cache.get("k1") == v1 &&
              cache.get("k3") == v3,
          "SessionModuleCache evicts least-recently-used entry");
  }

  // build_module_artifact: cold build, cache hit, cached_only, failure marker, and LRU prune.
  const auto temp_dir =
      fs::temp_directory_path() / ("smkov_rt_test_" + std::to_string(rt::detail::cs_pid()));
  std::error_code ec;
  fs::remove_all(temp_dir, ec);
  fs::create_directories(temp_dir, ec);
  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(p, e);
    }
  } cleanup{temp_dir};

  rt::ModuleBuildConfig cfg;
  cfg.cache_dir = temp_dir;
  cfg.module_ext = ".dll";
  cfg.cache_limit_bytes = 1e6;

  int compile_calls = 0;
  const auto ok_compiler = [&](const fs::path& src, const fs::path& built,
                               const std::string& flags) -> rt::CompileInvocationResult {
    ++compile_calls;
    std::ifstream in(src, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(content.find("sm_test_source") != std::string::npos,
          "build_module_artifact writes source file");
    check(flags.find("-DSMKOV_OPENMP_SIMD") != std::string::npos,
          "build_module_artifact appends -DSMKOV_OPENMP_SIMD for -fopenmp-simd");
    std::ofstream out(built, std::ios::binary);
    out << "FAKE_MODULE_BYTES";
    return {true, {"compiled ok"}};
  };
  const auto no_protect = [](const fs::path&) { return false; };

  const auto r1 =
      rt::build_module_artifact("// sm_test_source", "-fopenmp-simd", cfg, ok_compiler, no_protect);
  check(r1.ok && !r1.from_cache && compile_calls == 1 && fs::is_regular_file(r1.module_path),
        "build_module_artifact compiles and publishes on cold cache");
  const auto r2 =
      rt::build_module_artifact("// sm_test_source", "-fopenmp-simd", cfg, ok_compiler, no_protect);
  check(r2.ok && r2.from_cache && compile_calls == 1 && r2.module_path == r1.module_path,
        "build_module_artifact hits disk cache on warm call");
  const auto module_alias = temp_dir / "." / r1.module_path.filename();
  const auto protected_paths = rt::canonicalize_paths({"", module_alias.u8string()});
  check(protected_paths.size() == 1 && rt::path_in_set(r1.module_path, protected_paths) &&
            !rt::path_in_set(temp_dir / "sm_other.dll", protected_paths),
        "cache protection matches the same module through a path alias");

  // cached_only skips missing artifacts.
  auto cfg_cached_only = cfg;
  cfg_cached_only.cached_only = true;
  const auto r_miss =
      rt::build_module_artifact("// unbuilt_source", "", cfg_cached_only, ok_compiler, no_protect);
  check(!r_miss.ok && r_miss.status == rt::ModuleStatus::kNoToolchain && compile_calls == 1,
        "build_module_artifact respects cached_only");

  // Deterministic C++ compile error is cached in .failed and skipped until rebuild = true.
  int fail_calls = 0;
  const auto fail_compiler = [&](const fs::path&, const fs::path&,
                                 const std::string&) -> rt::CompileInvocationResult {
    ++fail_calls;
    return {false, {"bad.cpp:1:1: error: syntax error"}};
  };
  const auto f1 = rt::build_module_artifact("// broken_source", "", cfg, fail_compiler, no_protect);
  const auto f2 = rt::build_module_artifact("// broken_source", "", cfg, fail_compiler, no_protect);
  check(!f1.ok && f1.status == rt::ModuleStatus::kCompileError && !f2.ok && fail_calls == 1,
        "build_module_artifact caches deterministic compile failure");
  auto cfg_rebuild = cfg;
  cfg_rebuild.rebuild = true;
  const auto f3 =
      rt::build_module_artifact("// broken_source", "", cfg_rebuild, fail_compiler, no_protect);
  check(!f3.ok && fail_calls == 2, "build_module_artifact retries failure when rebuild = true");

  // LoadedNativeFunction::from_ir compiles and evaluates an IR expression.
  {
    smkov::ir::Graph g;
    const double none = smkov::ir::missing_value();
    const int n_t = g.add("leaf", {}, none, "t");
    const int n_d = g.add("leaf", {}, none, "d");
    const int n_out = g.add("+", {n_t, g.add("*", {g.add("const", {}, 2.0), n_d})});
    const auto fn = rt::LoadedNativeFunction::from_ir(g, n_out, {}, {}, true);
    check(fn.ok(), "LoadedNativeFunction::from_ir succeeds");
    const double ds[3] = {0.5, 1.0, 2.0};
    double out[3] = {};
    const auto layout = fn.is_jit ? rt::ParLayout::Module : rt::ParLayout::IrInterp;
    std::vector<double> par(rt::par_block_size(layout, 0, 0, fn.bytecode.size()));
    rt::pack_par_block(layout, nullptr, nullptr, 0,
                       fn.bytecode.empty() ? nullptr : fn.bytecode.data(), fn.bytecode.size(),
                       par.data());
    const double dummy_x = 0.0;
    fn.row_fn(1.5, ds, 3, &dummy_x, par.data(), out);
    check(close(out[0], 2.5) && close(out[1], 3.5) && close(out[2], 5.5),
          "LoadedNativeFunction::from_ir evaluates accurately");
  }
}

void check_answers_batch_ownership_and_leaf_lru() {
  // (a) LeafTableCache LRU retains a hot entry across kMaxEntries + 10 cold inserts.
  {
    smkov::answer::detail::LeafTableCache cache;
    const double hot_val = 42.0;
    const std::vector<smkov::table::IrInput> hot_in = {{&hot_val, 1u, smkov::table::IR_UNIFORM}};
    smkov::answer::detail::LeafCacheKey hot_key;
    check(smkov::answer::detail::LeafTableCache::make_key(0, 0, 1, 1, hot_in, hot_key),
          "LeafTableCache::make_key succeeds for hot scalar");
    std::shared_ptr<double[]> hot_buf(new double[1]{3.14});
    cache.put(hot_key, hot_buf, 1u);

    for (std::size_t i = 0; i < smkov::answer::detail::LeafTableCache::kMaxEntries + 10u; ++i) {
      const double cold_val = static_cast<double>(i + 100);
      const std::vector<smkov::table::IrInput> cold_in = {
          {&cold_val, 1u, smkov::table::IR_UNIFORM}};
      smkov::answer::detail::LeafCacheKey cold_key;
      smkov::answer::detail::LeafTableCache::make_key(1, 0, 1, 1, cold_in, cold_key);
      std::shared_ptr<double[]> cold_buf(new double[1]{cold_val});
      cache.put(cold_key, cold_buf, 1u);
      // Periodically touch the hot entry so LRU keeps it resident.
      if (i % 16u == 0u) {
        std::shared_ptr<double[]> got;
        std::size_t got_len = 0;
        check(cache.find(hot_key, got, got_len) && got_len == 1u && got[0] == 3.14,
              "LeafTableCache hot entry remains resident on touch");
      }
    }
    std::shared_ptr<double[]> final_hot;
    std::size_t final_len = 0;
    check(cache.find(hot_key, final_hot, final_len) && final_len == 1u && final_hot[0] == 3.14,
          "LeafTableCache LRU preserves hot invariant leaf after >kMaxEntries churn");
  }

  // (b) Answers splits solve-scoped (global == true) vs batch-scoped ownership so
  //     repeated begin_batch() frees previous batch tables without invalidating global tables.
  {
    smkov::answer::Graph g;
    smkov::answer::Leaf l_global;
    l_global.kind = smkov::answer::Leaf::TABLE;
    l_global.uid = 1.0;
    l_global.t = true;
    l_global.b = false;
    l_global.exp = true;
    smkov::answer::Leaf l_batch;
    l_batch.kind = smkov::answer::Leaf::TABLE;
    l_batch.uid = 2.0;
    l_batch.t = false;
    l_batch.b = true;
    l_batch.exp = true;
    g.leaves = {l_global, l_batch};
    g.roots = {{{0}}, {{1}}};

    smkov::plan::GridInput gin;
    gin.horizon = 2;
    gin.steps_per_unit = 4;
    const smkov::plan::Grid grid = smkov::plan::make_grid(gin);
    smkov::batch::Model bmodel;
    bmodel.states.resize(2);
    bmodel.states[0].has_point = true;
    bmodel.states[0].exit_target = {1};
    bmodel.states[0].mass = {1.0};
    bmodel.states[0].d0 = {0.0};
    bmodel.states[1].incoming = true;

    struct CountingHost : smkov::answer::Host {
      std::vector<std::vector<double>> solve_storage;
      std::vector<std::vector<double>> batch_storage;
      int global_calls = 0;
      int batch_calls = 0;
      double cur_val = 0.0;
      bool table(int leaf, int, const std::vector<std::string>&, const double*& v, std::size_t& len,
                 bool global) override {
        if (global) {
          ++global_calls;
          solve_storage.push_back({0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8});
          v = solve_storage.back().data();
          len = solve_storage.back().size();
        } else {
          ++batch_calls;
          batch_storage.push_back({cur_val, cur_val + 0.1, cur_val + 0.2, cur_val + 0.3});
          v = batch_storage.back().data();
          len = batch_storage.back().size();
        }
        (void)leaf;
        return true;
      }
      smkov::FactorSpec factor(int, int, int) override {
        return {};
      }
      bool ready(int) override {
        return false;
      }
      bool check(int, const std::vector<smkov::table::IrInput>&, const double*, std::size_t, int,
                 int, int) override {
        return false;
      }
      void reject(int, int) override {}
    };

    smkov::answer::Answers ans(g);
    CountingHost host;
    const double* first_global_ptr = nullptr;
    for (int batch_i = 0; batch_i < 25; ++batch_i) {
      smkov::batch::Batch b(grid, bmodel, 4, true);
      b.place_events({});
      host.batch_storage.clear();
      host.cur_val = 0.05 * static_cast<double>(batch_i);
      ans.begin_batch(b, true, nullptr);
      const smkov::ExprSpec eg = ans.answer(0, 0, -1, host);
      const smkov::ExprSpec eb = ans.answer(1, 0, -1, host);
      const double* gptr = eg.terms.at(0).at(0).v;
      const double* bptr = eb.terms.at(0).at(0).v;
      if (batch_i == 0) {
        first_global_ptr = gptr;
      }
      check(gptr == first_global_ptr && close(gptr[0], std::exp(0.1)),
            "global solve-scoped table survives across batches without re-evaluation or UAF");
      check(close(bptr[0], std::exp(host.cur_val)),
            "batch-scoped exp table matches current batch value");
      check(ans.solve_owned_count() == 1u && ans.batch_owned_count() == 1u,
            "Answers keeps O(1) batch_owned_ and solve_owned_ across 25 batches");
    }
    check(host.global_calls == 1 && host.batch_calls == 25,
          "global table evaluated once while batch tables evaluate per batch");
  }
}

void check_bounded_lru_single_flight_and_recovery() {
  namespace rt = smkov::runtime;

  // Count + byte budgets, LRU promotion, overwrite cost update, and oversized rejection.
  {
    rt::BoundedLruCache<int> cache(3, 100.0);
    cache.put("a", std::make_shared<int>(1), 40.0);
    cache.put("b", std::make_shared<int>(2), 40.0);
    check(cache.size() == 2 && close(cache.total_bytes(), 80.0),
          "BoundedLruCache tracks running byte total in O(1)");
    check(cache.get("a") != nullptr, "BoundedLruCache promotes accessed key to MRU");
    cache.put("c", std::make_shared<int>(3), 40.0);
    check(cache.get("b") == nullptr && cache.get("a") != nullptr && cache.get("c") != nullptr,
          "BoundedLruCache evicts least-recently-used entry under byte budget");
    cache.put("a", std::make_shared<int>(10), 60.0);
    check(*cache.get("a") == 10 && close(cache.total_bytes(), 100.0),
          "BoundedLruCache updates running byte total on overwrite");
    cache.put("huge", std::make_shared<int>(99), 150.0);
    check(cache.get("huge") == nullptr && cache.size() == 2,
          "BoundedLruCache rejects oversized entries without evicting valid ones");
  }

  // Single-flight deduplication across 8 concurrent threads on identical key,
  // parallel execution across distinct keys, and clean exception wakeup.
  {
    rt::BoundedLruCache<int> cache(32, 1e6);
    std::atomic<int> build_calls{0};
    std::promise<void> go;
    auto ready = go.get_future().share();
    std::vector<std::thread> threads;
    std::vector<std::shared_ptr<int>> results(8);
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&, t] {
        ready.wait();
        results[static_cast<std::size_t>(t)] = cache.get_or_compile(
            "shared_key",
            [&] {
              build_calls.fetch_add(1);
              std::this_thread::sleep_for(std::chrono::milliseconds(15));
              return std::make_shared<int>(42);
            },
            [](const std::shared_ptr<int>& v) { return v != nullptr; },
            [](const std::shared_ptr<int>&) { return 8.0; });
      });
    }
    go.set_value();
    for (auto& th : threads) {
      th.join();
    }
    bool all_same = (build_calls.load() == 1);
    for (const auto& r : results) {
      all_same = all_same && (r == results[0]) && (r != nullptr && *r == 42);
    }
    check(all_same, "BoundedLruCache::get_or_compile deduplicates concurrent cold compiles");

    // Distinct keys compile concurrently without blocking each other.
    std::atomic<int> in_flight{0};
    std::atomic<int> max_in_flight{0};
    std::promise<void> go_distinct;
    auto ready_distinct = go_distinct.get_future().share();
    std::vector<std::thread> distinct_threads;
    for (int t = 0; t < 4; ++t) {
      distinct_threads.emplace_back([&, t] {
        ready_distinct.wait();
        cache.get_or_compile(
            "distinct_" + std::to_string(t),
            [&] {
              const int cur = in_flight.fetch_add(1) + 1;
              int prev = max_in_flight.load();
              while (cur > prev && !max_in_flight.compare_exchange_weak(prev, cur)) {
              }
              std::this_thread::sleep_for(std::chrono::milliseconds(20));
              in_flight.fetch_sub(1);
              return std::make_shared<int>(t);
            },
            [](const std::shared_ptr<int>& v) { return v != nullptr; },
            [](const std::shared_ptr<int>&) { return 8.0; });
      });
    }
    go_distinct.set_value();
    for (auto& th : distinct_threads) {
      th.join();
    }
    check(max_in_flight.load() >= 2,
          "BoundedLruCache::get_or_compile compiles distinct keys concurrently");

    // Exception wakeup: waiters receive the exception and subsequent retries succeed.
    std::atomic<int> caught{0};
    std::promise<void> go_fail;
    auto ready_fail = go_fail.get_future().share();
    std::vector<std::thread> fail_threads;
    for (int t = 0; t < 4; ++t) {
      fail_threads.emplace_back([&] {
        ready_fail.wait();
        try {
          cache.get_or_compile(
              "fail_key",
              []() -> std::shared_ptr<int> {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                throw std::runtime_error("compile boom");
              },
              [](const std::shared_ptr<int>& v) { return v != nullptr; },
              [](const std::shared_ptr<int>&) { return 8.0; });
        } catch (const std::runtime_error&) {
          caught.fetch_add(1);
        }
      });
    }
    go_fail.set_value();
    for (auto& th : fail_threads) {
      th.join();
    }
    auto recovered = cache.get_or_compile(
        "fail_key", [] { return std::make_shared<int>(7); },
        [](const std::shared_ptr<int>& v) { return v != nullptr; },
        [](const std::shared_ptr<int>&) { return 8.0; });
    check(caught.load() == 4 && recovered != nullptr && *recovered == 7,
          "BoundedLruCache::get_or_compile wakes all waiters on exception and allows retry");
  }

  // Compiler-mtime invalidation for .failed markers and single-rebuild recovery on corrupt modules.
  {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                      ("smkov_recov_test_" + std::to_string(rt::detail::cs_pid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    const auto marker = dir / "mod.failed";
    const auto compiler_bin = dir / "fake_cxx";
    const auto pkg_ver = dir / "DESCRIPTION";
    std::ofstream(pkg_ver, std::ios::binary) << "v1";
    std::ofstream(compiler_bin, std::ios::binary) << "cxx1";
    const auto old_t = std::filesystem::file_time_type::clock::now() - std::chrono::seconds(120);
    std::filesystem::last_write_time(pkg_ver, old_t, ec);
    std::filesystem::last_write_time(compiler_bin, old_t, ec);
    rt::remember_compile_failure(marker, {"mod.cpp:1:1: error: bad flag"});
    check(rt::cached_compile_failure(marker, pkg_ver, false, compiler_bin).has_value(),
          "fresh .failed marker is honored when compiler is unchanged");
    std::filesystem::last_write_time(
        compiler_bin, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(10), ec);
    check(!rt::cached_compile_failure(marker, pkg_ver, false, compiler_bin).has_value() &&
              !std::filesystem::exists(marker),
          "newer compiler binary invalidates stale .failed marker");

    // Corrupt cached artifact self-heals in 1 rebuild; persistent load error fails without looping.
    rt::ModuleBuildConfig cfg;
    cfg.cache_dir = dir / "cache";
    cfg.module_ext = ".bin";
    int compile_calls = 0;
    const auto compiler = [&](const std::filesystem::path&, const std::filesystem::path& built,
                              const std::string&) {
      ++compile_calls;
      std::ofstream(built, std::ios::binary) << "GOOD_BINARY";
      return rt::CompileInvocationResult{true, {}};
    };
    const auto loader = [](const std::filesystem::path& p) {
      std::ifstream in(p, std::ios::binary);
      std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      if (content != "GOOD_BINARY") {
        smkov::fail("corrupt binary");
      }
      return std::make_shared<std::string>(std::move(content));
    };
    rt::ModuleArtifactResult first_res;
    auto first = rt::load_or_rebuild_module(
        "src1", "-O2", cfg, compiler, [](const auto&) { return false; }, loader, first_res);
    check(first && *first == "GOOD_BINARY" && compile_calls == 1,
          "initial load_or_rebuild_module compiles and loads artifact");
    // Truncate cached artifact on disk to simulate corruption.
    std::ofstream(first_res.module_path, std::ios::binary | std::ios::trunc) << "BAD";
    rt::ModuleArtifactResult healed_res;
    auto healed = rt::load_or_rebuild_module(
        "src1", "-O2", cfg, compiler, [](const auto&) { return false; }, loader, healed_res);
    check(healed && *healed == "GOOD_BINARY" && compile_calls == 2,
          "corrupt cached artifact self-heals via single rebuild");
    // Fresh-build load failure must not retry in a loop.
    std::ofstream(first_res.module_path, std::ios::binary | std::ios::trunc) << "BAD";
    int bad_compiles = 0;
    bool threw = false;
    try {
      rt::ModuleArtifactResult bad_res;
      (void)rt::load_or_rebuild_module(
          "src1", "-O2", cfg,
          [&](const std::filesystem::path&, const std::filesystem::path& built,
              const std::string&) {
            ++bad_compiles;
            std::ofstream(built, std::ios::binary) << "STILL_BAD";
            return rt::CompileInvocationResult{true, {}};
          },
          [](const auto&) { return false; }, loader, bad_res);
    } catch (const smkov::error&) {
      threw = true;
    }
    check(threw && bad_compiles == 1,
          "load_or_rebuild_module caps recovery at one rebuild when fresh build still fails");
    std::filesystem::remove_all(dir, ec);
  }
}

void check_background_compiler() {
  namespace rt = smkov::runtime;
  rt::BackgroundKernelCompiler bg;
  const auto unknown = bg.poll("missing_key");
  check(unknown.state == rt::BgCompileState::kMissing, "bg compiler poll missing");

  // Submit a job with a deliberately nonexistent compiler binary to verify
  // non-blocking enqueue, background failure capture, wait, list, and forget.
  std::error_code ec;
  const auto dir = std::filesystem::temp_directory_path(ec) / "smkov_bg_compiler_test";
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  rt::BgCompileJob job;
  job.key = "test_missing_cxx";
  job.structure = "S2";
  job.source = "int f() { return 1; }\n";
  job.flags = "-O2";
  job.cfg.cache_dir = dir;
  job.cfg.module_ext = ".dll";
  job.cfg.plugin_abi = 1;
  job.cfg.cache_limit_bytes = 1024 * 1024;
  job.cfg.compiler_file = "__smkov_nonexistent_compiler_binary__";
  job.cxx_bin = "__smkov_nonexistent_compiler_binary__";
  job.cxx_prefix_args = {"-shared"};

  const auto sub = bg.submit(job);
  check(sub.state == rt::BgCompileState::kCompiling || sub.state == rt::BgCompileState::kFailed,
        "bg compiler submit state");
  check(bg.wait("test_missing_cxx", 10000), "bg compiler wait finishes");
  const auto done = bg.poll("test_missing_cxx");
  check(done.state == rt::BgCompileState::kFailed, "bg compiler captures missing toolchain");
  const auto all = bg.list();
  check(all.size() == 1 && all[0].key == "test_missing_cxx", "bg compiler list");
  bg.forget("test_missing_cxx");
  check(bg.poll("test_missing_cxx").state == rt::BgCompileState::kMissing, "bg compiler forget");

  // Jobs that still wait in the queue at shutdown do not stay "compiling" for ever.
  for (int i = 0; i < 20; ++i) {
    job.key = "queued_" + std::to_string(i);
    bg.submit(job);
  }
  bg.shutdown();
  check(bg.wait("", 1000), "bg compiler shutdown finishes the queued jobs");
  std::filesystem::remove_all(dir, ec);
}

int main() {
  check_background_compiler();
  check_bounded_lru_single_flight_and_recovery();
  check_answers_batch_ownership_and_leaf_lru();
  check_module_runtime();
  check_extracted_core_services();
  check_boundary_arithmetic();
  check_worker_exceptions();
  check_portable_host_plan();
  check_opencl_device_selection();
  check_device_calibration_revision();
  check_long_error_message();
  check_group_thread_calibration();
  check_compiled_module_eviction();
  check_module_header_dependencies();
  check_module_compile_flags();
  check_cpp_expression_splitter();
  check_module_source_and_calibration_store();
  check_initial_mass_normalisation();
  check_factor_layout();
  cashflow_plan();
  solver_checks();
  batch();
  grid();
  events();
  graph();
  ir_table();
  tabulate();
  forest();
  simd_and_math();
  if (failures == 0)
    std::printf("all planning checks passed\n");
  return failures == 0 ? 0 : 1;
}
