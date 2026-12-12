// Shared device selection, CPU fallback, and calibration.

#ifndef SMKOV_GPU_RUNNER_H
#define SMKOV_GPU_RUNNER_H

#include <smkov/gpu/runner_state.h>

#include <algorithm>
#include <utility>

namespace smkov {
namespace gpu {

inline bool Runner::execute_on_gpu(smkov::Solver& s, const DeviceInfo& dev, const ExecutionPlan& ep,
                                   const detail::KernelFactorData& tables, SolveReport& rep,
                                   std::string& err, const std::function<void()>& interrupt) {
  const cl::Api& a = cl::api();
  detail::DeviceRuntime* rt = nullptr;
  {
    std::lock_guard<std::mutex> lock(mu_);
    rt = ensure_runtime(dev, err);
  }
  if (rt == nullptr)
    return false;
  std::lock_guard<std::mutex> dev_lock(rt->exec_mu);
  ++rt->buffer_epoch;

  const Precision prec = ep.precision;
  const bool is_f32 = (prec == Precision::Float32);
  const std::size_t elem_sz = is_f32 ? sizeof(float) : sizeof(double);

  const std::size_t min_local_2d = std::max<std::size_t>(1u, dev.subgroup_width);
  const GeneratedKernel gk =
      detail::generate_opencl_kernel(s, ep.mode, prec, tables, dev.local_mem_bytes, min_local_2d);
  const LaunchMode mode = gk.mode;
  const bool use_2d = (mode == LaunchMode::Gpu2DCoop);
  const bool use_cohort = (mode == LaunchMode::GpuCohort);
  detail::CachedProgram* cp = ensure_program(*rt, gk, prec, rep.compile_ms, err);
  if (cp == nullptr)
    return false;

  // Refine work-group size with exact driver-reported kernel limits and warp/wavefront multiple.
  std::size_t local_sz = ep.local_size;
  const std::size_t max_wg = std::min(cp->max_wg, dev.max_work_group_size);
  const std::size_t red_ch = static_cast<std::size_t>(std::max(1, gk.max_red_channels));
  if (use_2d) {
    const std::size_t reserved_lmem = gk.static_local_bytes + gk.local_dens_bytes;
    if (dev.local_mem_bytes <= reserved_lmem ||
        (dev.local_mem_bytes - reserved_lmem) < elem_sz * red_ch) {
      err = "2D kernel __local memory exceeds device local_mem_bytes";
      return false;
    }
    const std::size_t max_lmem = (dev.local_mem_bytes - reserved_lmem) / (elem_sz * red_ch);
    local_sz = detail::prev_power_of_two(std::min({local_sz, max_wg, max_lmem}));
    if (local_sz < 1)
      local_sz = 1;
  } else {
    const std::size_t mult = std::max<std::size_t>(1, cp->pref_mult);
    local_sz = std::min(local_sz, max_wg);
    if (local_sz >= mult)
      local_sz = (local_sz / mult) * mult;
    if (local_sz < 1)
      local_sz = 1;
  }

  const int max_chunk = std::max(1, std::min(s.B, ep.chunk_B));
  const bool single_chunk = (max_chunk == s.B);
  bool use_overlap = !single_chunk && static_cast<bool>(rt->d2h_queue) && a.Flush != nullptr &&
                     a.WaitForEvents != nullptr && a.ReleaseEvent != nullptr &&
                     a.EnqueueMapBuffer != nullptr && a.EnqueueUnmapMemObject != nullptr;
  const std::size_t T = static_cast<std::size_t>(s.R) + 1u;

  // Upload static read-only tables, event ints, offset metadata, and init0 once across all chunks.
  const auto t_h2d = std::chrono::steady_clock::now();
  const std::size_t ints_bytes = gk.packed.ints.size() * sizeof(int);
  const std::size_t meta_bytes = gk.packed.meta.size() * sizeof(std::uint64_t);
  cl::cl_handle b_tables = nullptr;
  cl::cl_handle b_ints = nullptr;
  cl::cl_handle b_meta = nullptr;
  cl::cl_handle b_init = nullptr;
  cl::cl_int st = cl::kSuccess;
  const bool tables_ok = (is_f32 && !gk.packed.tables_f32.empty())
                             ? upload_static_f32(*rt, "tables", gk.packed.tables_f32.data(),
                                                 gk.packed.tables_f32.size(), b_tables, err)
                             : upload_static_reals(*rt, "tables", gk.packed.tables.data(),
                                                   gk.packed.tables.size(), is_f32, b_tables, err);
  if (!tables_ok ||
      !upload_static_buffer(*rt, "ints", ints_bytes, gk.packed.ints.data(), b_ints, err) ||
      !upload_static_buffer(*rt, "meta", meta_bytes, gk.packed.meta.data(), b_meta, err) ||
      !upload_static_reals(*rt, "init0", s.init0.data(), s.init0.size(), is_f32, b_init, err)) {
    return false;
  }
  rep.h2d_ms = detail::elapsed_ms(t_h2d);

  // Ensure scratch and chunk output buffers from the persistent pool.
  cl::cl_handle b_dens = nullptr;
  cl::cl_handle b_next0 = nullptr;
  cl::cl_handle b_next1 = nullptr;
  cl::cl_handle b_cmass = nullptr;
  cl::cl_handle b_cdown = nullptr;
  cl::cl_handle b_cstrm = nullptr;
  cl::cl_handle b_cterm = nullptr;
  const std::size_t max_stride =
      detail::round_up_multiple(static_cast<std::size_t>(max_chunk), local_sz);
  if (use_cohort) {
    const std::size_t N = static_cast<std::size_t>(std::max(1, s.N));
    const std::size_t R = static_cast<std::size_t>(std::max(1, s.R));
    const std::size_t nc = static_cast<std::size_t>(std::max(1, gk.n_cohort_states));
    const std::size_t nd = static_cast<std::size_t>(std::max(1, gk.n_down_states));
    const std::size_t n_next = nc * N * max_stride;
    const std::size_t n_mass = (s.rec_mask & (1 | 2 | 8 | 16)) ? (nc * R * N * max_stride) : 1u;
    const std::size_t n_down =
        ((s.rec_mask & (1 | 2 | 16)) && gk.n_down_states > 0) ? (nd * R * N * max_stride) : 1u;
    const std::size_t n_strm =
        (gk.n_cohort_stream_slots > 0)
            ? (static_cast<std::size_t>(gk.n_cohort_stream_slots) * R * N * max_stride)
            : 1u;
    const std::size_t n_term =
        (gk.n_cohort_term_slots > 0)
            ? (static_cast<std::size_t>(gk.n_cohort_term_slots) * N * max_stride)
            : 1u;
    b_next0 = ensure_buffer(*rt, "c_next0", cl::kMemReadWrite, n_next * elem_sz, err);
    b_next1 = ensure_buffer(*rt, "c_next1", cl::kMemReadWrite, n_next * elem_sz, err);
    b_cmass = ensure_buffer(*rt, "c_mass", cl::kMemReadWrite, n_mass * elem_sz, err);
    b_cdown = ensure_buffer(*rt, "c_down", cl::kMemReadWrite, n_down * elem_sz, err);
    b_cstrm = ensure_buffer(*rt, "c_strm", cl::kMemReadWrite, n_strm * elem_sz, err);
    b_cterm = ensure_buffer(*rt, "c_term", cl::kMemReadWrite, n_term * elem_sz, err);
    if (!b_next0 || !b_next1 || !b_cmass || !b_cdown || !b_cstrm || !b_cterm)
      return false;
  } else {
    const std::size_t dens_mult = use_2d ? 2u : 1u;
    const std::size_t dens_elems = static_cast<std::size_t>(max_chunk) *
                                   static_cast<std::size_t>(std::max(1, gk.n_dens_states)) *
                                   static_cast<std::size_t>(s.Wt) * dens_mult;
    b_dens = ensure_buffer(*rt, "dens", cl::kMemReadWrite, dens_elems * elem_sz, err);
    if (!b_dens)
      return false;
  }

  const int n_slots = use_overlap ? 2 : 1;
  cl::cl_handle b_rec[2][5] = {};
  std::size_t rec_chunk_elems[5] = {};
  const char* rec_names[2][5] = {
      {"rec0", "rec1", "rec2", "rec3", "rec4"},
      {"rec0_alt", "rec1_alt", "rec2_alt", "rec3_alt", "rec4_alt"},
  };
  const char* stream_names[2] = {"stream", "stream_alt"};
  const char* term_names[2] = {"term", "term_alt"};
  for (int type = 0; type < 5; ++type) {
    if (s.rec_mask & (1 << type)) {
      rec_chunk_elems[type] = T * static_cast<std::size_t>(max_chunk) *
                              static_cast<std::size_t>(s.S) *
                              (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
    }
  }
  const std::size_t stream_chunk_elems = static_cast<std::size_t>(max_chunk) *
                                         static_cast<std::size_t>(s.R) *
                                         static_cast<std::size_t>(s.n_stream);
  const std::size_t term_chunk_elems =
      static_cast<std::size_t>(max_chunk) * static_cast<std::size_t>(s.n_terminal);
  cl::cl_handle b_stream[2] = {};
  cl::cl_handle b_term[2] = {};
  for (int sl = 0; sl < n_slots; ++sl) {
    for (int type = 0; type < 5; ++type) {
      b_rec[sl][type] =
          ensure_buffer(*rt, rec_names[sl][type], cl::kMemReadWrite,
                        std::max<std::size_t>(1, rec_chunk_elems[type]) * elem_sz, err);
      if (!b_rec[sl][type])
        return false;
    }
    b_stream[sl] = ensure_buffer(*rt, stream_names[sl], cl::kMemReadWrite,
                                 std::max<std::size_t>(1, stream_chunk_elems) * elem_sz, err);
    b_term[sl] = ensure_buffer(*rt, term_names[sl], cl::kMemReadWrite,
                               std::max<std::size_t>(1, term_chunk_elems) * elem_sz, err);
    if (!b_stream[sl] || !b_term[sl])
      return false;
  }

  std::vector<double> rec_stage;
  std::vector<float> f32_stage;
  std::size_t rec_stage_off[5] = {};
  std::size_t total_rec_elems = 0;
  std::size_t max_rec_elems = 0;
  std::size_t max_out_elems = std::max(stream_chunk_elems, term_chunk_elems);
  for (int type = 0; type < 5; ++type) {
    rec_stage_off[type] = total_rec_elems;
    total_rec_elems += rec_chunk_elems[type];
    max_rec_elems = std::max(max_rec_elems, rec_chunk_elems[type]);
    max_out_elems = std::max(max_out_elems, rec_chunk_elems[type]);
  }
  const std::size_t stream_stage_off = total_rec_elems;
  const std::size_t term_stage_off = stream_stage_off + stream_chunk_elems;
  const std::size_t total_stage_elems = term_stage_off + term_chunk_elems;

  // Ensure any in-flight non-blocking D2H reads complete and pinned host
  // staging mappings are released before unwinding on OpenCL errors/interrupts.
  struct D2hDrainGuard {
    const cl::Api* api;
    cl::cl_handle queue;
    cl::cl_handle mapped_buf[2] = {nullptr, nullptr};
    void* mapped_ptr[2] = {nullptr, nullptr};
    bool active = false;
    void release_maps() {
      if (queue == nullptr)
        return;
      for (int sl = 0; sl < 2; ++sl) {
        if (mapped_ptr[sl] != nullptr && mapped_buf[sl] != nullptr) {
          api->EnqueueUnmapMemObject(queue, mapped_buf[sl], mapped_ptr[sl], 0, nullptr, nullptr);
          mapped_ptr[sl] = nullptr;
        }
      }
      api->Finish(queue);
    }
    ~D2hDrainGuard() {
      if (active && queue != nullptr) {
        api->Finish(queue);
      }
      release_maps();
    }
  } drain_guard{&a, use_overlap ? rt->d2h_queue.get() : nullptr};

  void* pinned_ptr[2] = {nullptr, nullptr};
  if (use_overlap && total_stage_elems > 0) {
    const char* h_names[2] = {"h_stage0", "h_stage1"};
    const std::size_t stage_bytes = total_stage_elems * elem_sz;
    bool pinned_ok = true;
    for (int sl = 0; sl < 2; ++sl) {
      std::string pin_err;
      cl::cl_handle hb = ensure_buffer(*rt, h_names[sl], cl::kMemReadWrite | cl::kMemAllocHostPtr,
                                       stage_bytes, pin_err);
      if (!hb) {
        pinned_ok = false;
        break;
      }
      cl::cl_int map_st = cl::kSuccess;
      void* p = a.EnqueueMapBuffer(rt->d2h_queue.get(), hb, 1, cl::kMapRead | cl::kMapWrite, 0,
                                   stage_bytes, 0, nullptr, nullptr, &map_st);
      if (map_st != cl::kSuccess || p == nullptr) {
        pinned_ok = false;
        break;
      }
      pinned_ptr[sl] = p;
      drain_guard.mapped_buf[sl] = hb;
      drain_guard.mapped_ptr[sl] = p;
    }
    if (!pinned_ok) {
      drain_guard.release_maps();
      pinned_ptr[0] = pinned_ptr[1] = nullptr;
      use_overlap = false;
    } else if (is_f32 && max_rec_elems > 0) {
      rec_stage.resize(max_rec_elems);
    }
  } else if (use_overlap) {
    use_overlap = false;
  }
  if (!use_overlap) {
    if (!single_chunk) {
      rec_stage.resize(max_rec_elems);
    }
    if (is_f32) {
      f32_stage.resize(std::max<std::size_t>(1, max_out_elems));
    }
  }

  auto set_buf = [&](cl::cl_handle kern, cl::cl_uint& arg, cl::cl_handle h) -> bool {
    const cl::cl_int r = a.SetKernelArg(kern, arg++, sizeof(cl::cl_handle), &h);
    if (r != cl::kSuccess) {
      err =
          "clSetKernelArg(buf " + std::to_string(arg - 1) + ") failed (" + std::to_string(r) + ")";
      return false;
    }
    return true;
  };
  auto set_i32 = [&](cl::cl_handle kern, cl::cl_uint& arg, int val) -> bool {
    const cl::cl_int r = a.SetKernelArg(kern, arg++, sizeof(int), &val);
    if (r != cl::kSuccess) {
      err =
          "clSetKernelArg(int " + std::to_string(arg - 1) + ") failed (" + std::to_string(r) + ")";
      return false;
    }
    return true;
  };
  auto set_real = [&](cl::cl_handle kern, cl::cl_uint& arg, double val) -> bool {
    cl::cl_int r = cl::kSuccess;
    if (is_f32) {
      const float fval = static_cast<float>(val);
      r = a.SetKernelArg(kern, arg++, sizeof(float), &fval);
    } else {
      r = a.SetKernelArg(kern, arg++, sizeof(double), &val);
    }
    if (r != cl::kSuccess) {
      err =
          "clSetKernelArg(real " + std::to_string(arg - 1) + ") failed (" + std::to_string(r) + ")";
      return false;
    }
    return true;
  };

  auto enqueue_chunk_kernels = [&](int sl, int b0, int chunk_B, cl::cl_handle* out_ev) -> bool {
    if (use_cohort) {
      const int stride =
          static_cast<int>(detail::round_up_multiple(static_cast<std::size_t>(chunk_B), local_sz));
      const std::size_t g_ind = static_cast<std::size_t>(stride);
      const std::size_t g_coh = static_cast<std::size_t>(stride) * static_cast<std::size_t>(s.N);

      {
        cl::cl_handle k = cp->k_steps.get();
        cl::cl_uint arg = 0;
        if (!set_buf(k, arg, b_tables) || !set_buf(k, arg, b_ints) || !set_buf(k, arg, b_meta) ||
            !set_buf(k, arg, b_init) || !set_buf(k, arg, b_next0) || !set_buf(k, arg, b_next1) ||
            !set_buf(k, arg, b_rec[sl][0]) || !set_buf(k, arg, b_rec[sl][1]) ||
            !set_buf(k, arg, b_rec[sl][2]) || !set_buf(k, arg, b_rec[sl][3]) ||
            !set_buf(k, arg, b_rec[sl][4]) || !set_buf(k, arg, b_stream[sl]) ||
            !set_buf(k, arg, b_term[sl]) || !set_i32(k, arg, b0) || !set_i32(k, arg, chunk_B) ||
            !set_i32(k, arg, stride) || !set_i32(k, arg, s.N) || !set_i32(k, arg, s.rec_every) ||
            !set_real(k, arg, s.h)) {
          return false;
        }
        st = a.EnqueueNDRangeKernel(rt->queue.get(), k, 1, nullptr, &g_ind, &local_sz, 0, nullptr,
                                    nullptr);
        if (st != cl::kSuccess) {
          err = "clEnqueueNDRangeKernel(cohort_steps) failed (" + std::to_string(st) + ")";
          return false;
        }
      }
      {
        cl::cl_handle k = cp->k_evolve.get();
        cl::cl_uint arg = 0;
        if (!set_buf(k, arg, b_tables) || !set_buf(k, arg, b_ints) || !set_buf(k, arg, b_meta) ||
            !set_buf(k, arg, b_next0) || !set_buf(k, arg, b_next1) || !set_buf(k, arg, b_cmass) ||
            !set_buf(k, arg, b_cdown) || !set_buf(k, arg, b_cstrm) || !set_buf(k, arg, b_cterm) ||
            !set_i32(k, arg, b0) || !set_i32(k, arg, chunk_B) || !set_i32(k, arg, stride) ||
            !set_i32(k, arg, s.N) || !set_i32(k, arg, s.rec_every) || !set_real(k, arg, s.h)) {
          return false;
        }
        st = a.EnqueueNDRangeKernel(rt->queue.get(), k, 1, nullptr, &g_coh, &local_sz, 0, nullptr,
                                    nullptr);
        if (st != cl::kSuccess) {
          err = "clEnqueueNDRangeKernel(cohort_evolve) failed (" + std::to_string(st) + ")";
          return false;
        }
      }
      {
        const std::size_t g_col =
            static_cast<std::size_t>(stride) * static_cast<std::size_t>(std::max(1, s.R));
        cl::cl_handle k = cp->k_collect.get();
        cl::cl_uint arg = 0;
        if (!set_buf(k, arg, b_ints) || !set_buf(k, arg, b_meta) || !set_buf(k, arg, b_next0) ||
            !set_buf(k, arg, b_cmass) || !set_buf(k, arg, b_cdown) || !set_buf(k, arg, b_cstrm) ||
            !set_buf(k, arg, b_cterm) || !set_buf(k, arg, b_rec[sl][0]) ||
            !set_buf(k, arg, b_rec[sl][1]) || !set_buf(k, arg, b_rec[sl][2]) ||
            !set_buf(k, arg, b_rec[sl][3]) || !set_buf(k, arg, b_rec[sl][4]) ||
            !set_buf(k, arg, b_stream[sl]) || !set_buf(k, arg, b_term[sl]) ||
            !set_i32(k, arg, b0) || !set_i32(k, arg, chunk_B) || !set_i32(k, arg, stride) ||
            !set_i32(k, arg, s.N) || !set_i32(k, arg, s.rec_every)) {
          return false;
        }
        st = a.EnqueueNDRangeKernel(rt->queue.get(), k, 1, nullptr, &g_col, &local_sz, 0, nullptr,
                                    out_ev);
        if (st != cl::kSuccess) {
          err = "clEnqueueNDRangeKernel(cohort_collect) failed (" + std::to_string(st) + ")";
          return false;
        }
      }
      return true;
    }

    cl::cl_handle kern = cp->kernel.get();
    cl::cl_uint arg = 0;
    if (!set_buf(kern, arg, b_tables) || !set_buf(kern, arg, b_ints) ||
        !set_buf(kern, arg, b_meta) || !set_buf(kern, arg, b_init) || !set_buf(kern, arg, b_dens) ||
        !set_buf(kern, arg, b_rec[sl][0]) || !set_buf(kern, arg, b_rec[sl][1]) ||
        !set_buf(kern, arg, b_rec[sl][2]) || !set_buf(kern, arg, b_rec[sl][3]) ||
        !set_buf(kern, arg, b_rec[sl][4]) || !set_buf(kern, arg, b_stream[sl]) ||
        !set_buf(kern, arg, b_term[sl])) {
      return false;
    }
    if (use_2d) {
      st = a.SetKernelArg(kern, arg++, local_sz * red_ch * elem_sz, nullptr);
      if (st != cl::kSuccess) {
        err = "clSetKernelArg(local) failed (" + std::to_string(st) + ")";
        return false;
      }
    }
    if (!set_i32(kern, arg, b0) || !set_i32(kern, arg, chunk_B) || !set_i32(kern, arg, s.N) ||
        !set_i32(kern, arg, s.rec_every) || !set_real(kern, arg, s.h)) {
      return false;
    }
    const std::size_t global_sz =
        use_2d ? (static_cast<std::size_t>(chunk_B) * local_sz)
               : detail::round_up_multiple(static_cast<std::size_t>(chunk_B), local_sz);
    st = a.EnqueueNDRangeKernel(rt->queue.get(), kern, 1, nullptr, &global_sz, &local_sz, 0,
                                nullptr, out_ev);
    if (st != cl::kSuccess) {
      err = "clEnqueueNDRangeKernel failed (" + std::to_string(st) + ")";
      return false;
    }
    return true;
  };

  int n_chunks = 0;
  double kern_ms_acc = 0.0;
  double d2h_ms_acc = 0.0;

  if (!use_overlap) {
    for (int b0 = 0; b0 < s.B; b0 += max_chunk) {
      const int chunk_B = std::min(max_chunk, s.B - b0);
      ++n_chunks;

      const auto t_k = std::chrono::steady_clock::now();
      if (!enqueue_chunk_kernels(0, b0, chunk_B, nullptr)) {
        return false;
      }
      st = a.Finish(rt->queue.get());
      if (st != cl::kSuccess) {
        err = "clFinish failed (" + std::to_string(st) + ")";
        return false;
      }
      kern_ms_acc += detail::elapsed_ms(t_k);

      const auto t_d2h = std::chrono::steady_clock::now();
      auto read_doubles = [&](cl::cl_handle buf, std::size_t elems, double* dst,
                              const char* label) -> bool {
        if (elems == 0)
          return true;
        if (is_f32) {
          st = a.EnqueueReadBuffer(rt->queue.get(), buf, 1, 0, elems * sizeof(float),
                                   f32_stage.data(), 0, nullptr, nullptr);
          if (st != cl::kSuccess) {
            err = std::string("clEnqueueReadBuffer(") + label + ") failed (" + std::to_string(st) +
                  ")";
            return false;
          }
          for (std::size_t i = 0; i < elems; ++i)
            dst[i] = static_cast<double>(f32_stage[i]);
          return true;
        }
        st = a.EnqueueReadBuffer(rt->queue.get(), buf, 1, 0, elems * sizeof(double), dst, 0,
                                 nullptr, nullptr);
        if (st != cl::kSuccess) {
          err =
              std::string("clEnqueueReadBuffer(") + label + ") failed (" + std::to_string(st) + ")";
          return false;
        }
        return true;
      };

      for (int type = 0; type < 5; ++type) {
        if (!(s.rec_mask & (1 << type)))
          continue;
        const std::size_t elems = T * static_cast<std::size_t>(chunk_B) *
                                  static_cast<std::size_t>(s.S) *
                                  (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
        double* target = single_chunk ? s.rec_ptr[type] : rec_stage.data();
        if (!read_doubles(b_rec[0][type], elems, target, rec_names[0][type]))
          return false;
        if (!single_chunk) {
          detail::scatter_rec_chunk(rec_stage.data(), s.rec_ptr[type], type, b0, chunk_B, s.B, s.S,
                                    s.Kr, s.R);
        }
      }
      if (s.n_stream > 0) {
        const std::size_t elems = static_cast<std::size_t>(chunk_B) *
                                  static_cast<std::size_t>(s.R) *
                                  static_cast<std::size_t>(s.n_stream);
        const std::size_t dst_off = static_cast<std::size_t>(b0) * static_cast<std::size_t>(s.R) *
                                    static_cast<std::size_t>(s.n_stream);
        if (!read_doubles(b_stream[0], elems, s.stream_rec.data() + dst_off, "stream"))
          return false;
      }
      if (s.n_terminal > 0) {
        const std::size_t elems =
            static_cast<std::size_t>(chunk_B) * static_cast<std::size_t>(s.n_terminal);
        const std::size_t dst_off =
            static_cast<std::size_t>(b0) * static_cast<std::size_t>(s.n_terminal);
        if (!read_doubles(b_term[0], elems, s.terminal.data() + dst_off, "terminal"))
          return false;
      }
      d2h_ms_acc += detail::elapsed_ms(t_d2h);
      if (interrupt) {
        try {
          interrupt();
        } catch (...) {
          detail::reset_solver_outputs(s);
          throw;
        }
      }
    }
  } else {
    struct PendingChunk {
      bool active = false;
      int slot = 0;
      int b0 = 0;
      int chunk_B = 0;
      cl::ScopedEvent kernel_event;
      std::vector<cl::ScopedEvent> read_events;
    };

    auto finish_chunk = [&](PendingChunk& pending) -> bool {
      if (!pending.active)
        return true;
      if (pending.kernel_event) {
        const auto t_kw = std::chrono::steady_clock::now();
        const cl::cl_handle kev = pending.kernel_event.get();
        st = a.WaitForEvents(1, &kev);
        pending.kernel_event.reset();
        kern_ms_acc += detail::elapsed_ms(t_kw);
        if (st != cl::kSuccess) {
          err = "clWaitForEvents(kernel) failed (" + std::to_string(st) + ")";
          return false;
        }
      }
      const auto t_w = std::chrono::steady_clock::now();
      if (!pending.read_events.empty()) {
        std::vector<cl::cl_handle> raw;
        raw.reserve(pending.read_events.size());
        for (const auto& ev : pending.read_events) {
          raw.push_back(ev.get());
        }
        st = a.WaitForEvents(static_cast<cl::cl_uint>(raw.size()), raw.data());
        pending.read_events.clear();
        if (st != cl::kSuccess) {
          err = "clWaitForEvents(d2h) failed (" + std::to_string(st) + ")";
          return false;
        }
      }
      const int sl = pending.slot;
      const int b0 = pending.b0;
      const int chunk_B = pending.chunk_B;
      const double* pin_d = static_cast<const double*>(pinned_ptr[sl]);
      const float* pin_f = static_cast<const float*>(pinned_ptr[sl]);
      for (int type = 0; type < 5; ++type) {
        if (!(s.rec_mask & (1 << type)))
          continue;
        const std::size_t elems = T * static_cast<std::size_t>(chunk_B) *
                                  static_cast<std::size_t>(s.S) *
                                  (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
        if (is_f32) {
          const float* src_f = pin_f + rec_stage_off[type];
          double* dst_d = rec_stage.data();
          for (std::size_t i = 0; i < elems; ++i)
            dst_d[i] = static_cast<double>(src_f[i]);
          detail::scatter_rec_chunk(dst_d, s.rec_ptr[type], type, b0, chunk_B, s.B, s.S, s.Kr, s.R);
        } else {
          detail::scatter_rec_chunk(pin_d + rec_stage_off[type], s.rec_ptr[type], type, b0, chunk_B,
                                    s.B, s.S, s.Kr, s.R);
        }
      }
      if (s.n_stream > 0) {
        const std::size_t elems = static_cast<std::size_t>(chunk_B) *
                                  static_cast<std::size_t>(s.R) *
                                  static_cast<std::size_t>(s.n_stream);
        const std::size_t dst_off = static_cast<std::size_t>(b0) * static_cast<std::size_t>(s.R) *
                                    static_cast<std::size_t>(s.n_stream);
        double* dst_d = s.stream_rec.data() + dst_off;
        if (is_f32) {
          const float* src_f = pin_f + stream_stage_off;
          for (std::size_t i = 0; i < elems; ++i)
            dst_d[i] = static_cast<double>(src_f[i]);
        } else {
          std::memcpy(dst_d, pin_d + stream_stage_off, elems * sizeof(double));
        }
      }
      if (s.n_terminal > 0) {
        const std::size_t elems =
            static_cast<std::size_t>(chunk_B) * static_cast<std::size_t>(s.n_terminal);
        const std::size_t dst_off =
            static_cast<std::size_t>(b0) * static_cast<std::size_t>(s.n_terminal);
        double* dst_d = s.terminal.data() + dst_off;
        if (is_f32) {
          const float* src_f = pin_f + term_stage_off;
          for (std::size_t i = 0; i < elems; ++i)
            dst_d[i] = static_cast<double>(src_f[i]);
        } else {
          std::memcpy(dst_d, pin_d + term_stage_off, elems * sizeof(double));
        }
      }
      d2h_ms_acc += detail::elapsed_ms(t_w);
      pending.active = false;
      return true;
    };

    drain_guard.active = true;
    PendingChunk prev;
    for (int b0 = 0; b0 < s.B; b0 += max_chunk) {
      const int chunk_B = std::min(max_chunk, s.B - b0);
      const int sl = n_chunks & 1;
      ++n_chunks;

      cl::cl_handle raw_kev = nullptr;
      if (!enqueue_chunk_kernels(sl, b0, chunk_B, &raw_kev)) {
        return false;
      }
      cl::ScopedEvent k_ev(raw_kev);
      st = a.Flush(rt->queue.get());
      if (st != cl::kSuccess) {
        err = "clFlush(compute) failed (" + std::to_string(st) + ")";
        return false;
      }

      PendingChunk cur;
      cur.active = true;
      cur.slot = sl;
      cur.b0 = b0;
      cur.chunk_B = chunk_B;
      const cl::cl_handle wait_ev = k_ev.get();
      cur.kernel_event = std::move(k_ev);
      auto enqueue_read = [&](cl::cl_handle buf, std::size_t bytes, void* dst,
                              const char* label) -> bool {
        if (bytes == 0)
          return true;
        cl::cl_handle raw_rev = nullptr;
        st = a.EnqueueReadBuffer(rt->d2h_queue.get(), buf, 0, 0, bytes, dst, 1, &wait_ev, &raw_rev);
        if (st != cl::kSuccess) {
          err =
              std::string("clEnqueueReadBuffer(") + label + ") failed (" + std::to_string(st) + ")";
          return false;
        }
        cur.read_events.emplace_back(raw_rev);
        return true;
      };

      char* pin_bytes = static_cast<char*>(pinned_ptr[sl]);
      for (int type = 0; type < 5; ++type) {
        if (!(s.rec_mask & (1 << type)))
          continue;
        const std::size_t elems = T * static_cast<std::size_t>(chunk_B) *
                                  static_cast<std::size_t>(s.S) *
                                  (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
        void* dst = pin_bytes + rec_stage_off[type] * elem_sz;
        if (!enqueue_read(b_rec[sl][type], elems * elem_sz, dst, rec_names[sl][type]))
          return false;
      }
      if (s.n_stream > 0) {
        const std::size_t elems = static_cast<std::size_t>(chunk_B) *
                                  static_cast<std::size_t>(s.R) *
                                  static_cast<std::size_t>(s.n_stream);
        void* dst = pin_bytes + stream_stage_off * elem_sz;
        if (!enqueue_read(b_stream[sl], elems * elem_sz, dst, stream_names[sl]))
          return false;
      }
      if (s.n_terminal > 0) {
        const std::size_t elems =
            static_cast<std::size_t>(chunk_B) * static_cast<std::size_t>(s.n_terminal);
        void* dst = pin_bytes + term_stage_off * elem_sz;
        if (!enqueue_read(b_term[sl], elems * elem_sz, dst, term_names[sl]))
          return false;
      }
      st = a.Flush(rt->d2h_queue.get());
      if (st != cl::kSuccess) {
        err = "clFlush(d2h) failed (" + std::to_string(st) + ")";
        return false;
      }

      if (!finish_chunk(prev)) {
        return false;
      }
      if (interrupt) {
        try {
          interrupt();
        } catch (...) {
          // Drain in-flight D2H before zeroing solver outputs and unwinding local staging buffers.
          a.Finish(rt->d2h_queue.get());
          drain_guard.active = false;
          detail::reset_solver_outputs(s);
          throw;
        }
      }
      prev = std::move(cur);
    }
    if (!finish_chunk(prev)) {
      return false;
    }
    drain_guard.active = false;
  }

  rep.executed_mode = mode;
  rep.precision = prec;
  rep.device_name = dev.name + " [" + vendor_label(dev.vendor) + "]";
  rep.chunks = n_chunks;
  rep.local_size = local_sz;
  rep.kernel_ms = kern_ms_acc;
  rep.d2h_ms = d2h_ms_acc;
  return true;
}

}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {
namespace detail {

template <class RunCpu>
inline SolveReport run_on_cpu(SolveReport report, int threads, int row_groups, RunCpu&& run_cpu) {
  report.executed_mode = LaunchMode::Cpu;
  report.precision = Precision::Float64;
  report.device_name = "CPU (" + std::to_string(threads) + " threads)";
  report.row_groups = row_groups;
  report.total_ms = run_cpu(threads);
  return report;
}

inline void report_unavailable_device(SolveReport& report, const SolveOptions& opt,
                                      const std::string& reason) {
  if (opt.preference != DevicePreference::Gpu) {
    return;
  }
  if (!opt.allow_cpu_fallback) {
    smkov::fail("GPU execution unavailable: %s", reason.c_str());
  }
  report.fell_back_to_cpu = true;
  report.fallback_reason = reason;
}

inline const char* simulated_execution_error(const SolveOptions& opt) {
  switch (opt.sim_failure) {
    case SimulatedFailure::BuildError:
      return "OpenCL driver compiler error (simulated build failure)";
    case SimulatedFailure::Oom:
      return "clCreateBuffer failed: CL_MEM_OBJECT_ALLOCATION_FAILURE (simulated OOM)";
    case SimulatedFailure::LostDevice:
      return "clFinish failed: CL_DEVICE_NOT_AVAILABLE (simulated lost device)";
    case SimulatedFailure::ExecutionError:
      return "simulated GPU execution failure";
    case SimulatedFailure::NoFp64:
    case SimulatedFailure::None:
      return opt.simulate_gpu_failure ? "simulated GPU execution failure" : nullptr;
  }
  return nullptr;
}

}  // namespace detail

inline const DeviceInfo* Runner::selected_device(const SolveOptions& opt) const {
  if (opt.simulate_unavailable || opt.sim_failure == SimulatedFailure::NoFp64) {
    return nullptr;
  }
  const int index = pick_best_gpu(devices_, opt.device_index, opt.precision);
  return index < 0 ? nullptr : &devices_[static_cast<std::size_t>(index)];
}

inline std::string Runner::unavailable_reason(const SolveOptions& opt) const {
  if (opt.sim_failure == SimulatedFailure::NoFp64) {
    return "GPU does not support IEEE-754 float64 (simulated no_fp64)";
  }
  if (opt.device_index >= 0 && !opt.simulate_unavailable) {
    return "OpenCL device index " + std::to_string(opt.device_index) +
           " must identify an available GPU supporting the requested precision";
  }
  const auto gpu = std::find_if(devices_.begin(), devices_.end(),
                                [](const DeviceInfo& device) { return device.is_gpu(); });
  const bool needs_fp64 = (opt.precision != Precision::Float32);
  if (gpu != devices_.end()) {
    const auto& reason = needs_fp64 ? gpu->unavailable_reason : gpu->fp32_unavailable_reason;
    if (!reason.empty()) {
      return reason;
    }
  }
  return needs_fp64 ? "no IEEE-754 float64 GPU available" : "no OpenCL GPU available";
}

inline ExecutionPlan Runner::plan(const smkov::Solver& s, const SolveOptions& opt) const {
  const DeviceInfo* device = selected_device(opt);
  const IrRegistry* functions = opt.functions != nullptr ? opt.functions : &global_ir_registry();
  ExecutionPlan plan =
      choose_plan(probe_host(opt.cpu_threads), device, inspect_workload(s, functions),
                  opt.preference, opt.force_1d, opt.force_2d, opt.max_chunk_B, &global_plan_cache(),
                  opt.precision, opt.force_cohort);
  if (device == nullptr && opt.preference != DevicePreference::Cpu) {
    plan.reason = "cpu: " + unavailable_reason(opt);
  }
  return plan;
}

inline SolveReport Runner::solve(smkov::Solver& s, const SolveOptions& opt) {
  const auto start = std::chrono::steady_clock::now();
  SolveOptions bounded = opt;
  bounded.cpu_threads = probe_host(opt.cpu_threads).cpu_threads;
  return solve(s, bounded, [&](int threads) {
    smkov::solve_whole(s, threads, nullptr, [] {});
    return detail::elapsed_ms(start);
  });
}

template <class RunCpu>
SolveReport Runner::solve(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu) {
  return solve(s, opt, std::forward<RunCpu>(run_cpu), [] {});
}

template <class RunCpu, class Interrupt>
SolveReport Runner::solve(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu,
                          Interrupt&& interrupt) {
  const auto start = std::chrono::steady_clock::now();
  const HostInfo host = probe_host(opt.cpu_threads);
  const int threads = opt.cpu_threads > 0 ? opt.cpu_threads : host.cpu_threads;
  SolveReport report;
  const DeviceInfo* device = selected_device(opt);
  if (device == nullptr && opt.preference != DevicePreference::Cpu) {
    const std::string reason = unavailable_reason(opt);
    report.plan_reason = "cpu: " + reason;
    detail::report_unavailable_device(report, opt, reason);
    return detail::run_on_cpu(std::move(report), threads, static_cast<int>(s.groups.size()),
                              run_cpu);
  }

  detail::KernelFactorData tables;
  const IrRegistry* functions = opt.functions != nullptr ? opt.functions : &global_ir_registry();
  const WorkloadShape shape = detail::inspect_workload(s, functions, tables);
  const ExecutionPlan plan =
      choose_plan(host, device, shape, opt.preference, opt.force_1d, opt.force_2d, opt.max_chunk_B,
                  &global_plan_cache(), opt.precision, opt.force_cohort);
  report.precision = plan.precision;
  report.plan_reason = plan.reason;
  const auto calibration_key = [&] {
    return PlanCache::make_key(device->fingerprint(), shape.structure_hash, shape.B, shape.N,
                               shape.Kr, plan.precision, host.cpu_threads);
  };
  if (plan.mode == LaunchMode::Cpu) {
    detail::report_unavailable_device(report, opt, plan.reason);
    report =
        detail::run_on_cpu(std::move(report), threads, static_cast<int>(s.groups.size()), run_cpu);
    if (opt.record_calibration && device != nullptr && shape.gpu_eligible) {
      global_plan_cache().record_cpu(calibration_key(),
                                     PlanCache::normalize_ms(report.total_ms, shape.B, shape.N));
    }
    return report;
  }

  std::string error;
  bool executed = false;
  bool interrupted = false;
  if (const char* simulated = detail::simulated_execution_error(opt)) {
    error = simulated;
  } else {
    try {
      std::function<void()> interrupt_fn = [&] {
        try {
          interrupt();
        } catch (...) {
          interrupted = true;
          throw;
        }
      };
      executed = execute_on_gpu(s, *device, plan, tables, report, error, interrupt_fn);
    } catch (const smkov::error& failure) {
      // The caller asked to stop, so the CPU must not run the solve instead.
      if (interrupted)
        throw;
      error = failure.what();
    } catch (const std::bad_alloc&) {
      if (interrupted)
        throw;
      error = "host memory allocation failed during GPU staging";
    }
  }
  if (executed) {
    report.row_groups = static_cast<int>(tables.ir_groups.size());
    report.total_ms = detail::elapsed_ms(start);
    if (opt.record_calibration) {
      const double warm_ms = report.h2d_ms + report.kernel_ms + report.d2h_ms;
      const double measured = warm_ms > 0.0 ? warm_ms : report.total_ms;
      global_plan_cache().record_gpu(calibration_key(), report.executed_mode,
                                     PlanCache::normalize_ms(measured, shape.B, shape.N));
    }
    return report;
  }

  if (!opt.allow_cpu_fallback) {
    smkov::fail("GPU execution failed on '%s': %s", device->name.c_str(), error.c_str());
  }
  // The driver may have written only part of the caller's buffers.
  detail::reset_solver_outputs(s);
  report.fell_back_to_cpu = true;
  report.fallback_reason = std::move(error);
  return detail::run_on_cpu(std::move(report), threads, static_cast<int>(s.groups.size()), run_cpu);
}

// Process-wide GPU runner instance shared by language bindings.
inline Runner& global_runner() {
  static Runner instance;
  return instance;
}

namespace detail {

// O(1) scan checking whether any transition, payment, or weight expression uses
// a non-table factor (e.g. compiled IR, neural net, or XGBoost forest).
inline bool has_non_table_expression(const smkov::Solver& s) noexcept {
  for (const auto& x : s.exits) {
    if (!smkov::detail::is_table_expression(x.grid) || !smkov::detail::is_table_expression(x.point))
      return true;
  }
  for (const auto& tk : s.tasks) {
    if (!smkov::detail::is_table_expression(tk.grid) ||
        !smkov::detail::is_table_expression(tk.point) ||
        !smkov::detail::is_table_expression(tk.inflow) ||
        !smkov::detail::is_table_expression(tk.chain) ||
        !smkov::detail::is_table_expression(tk.value)) {
      return true;
    }
  }
  for (const auto& at : s.atts) {
    if (!smkov::detail::is_table_expression(at.weight))
      return true;
  }
  for (const auto& vw : s.views) {
    if (!smkov::detail::is_table_expression(vw.w_mid) ||
        !smkov::detail::is_table_expression(vw.w_left)) {
      return true;
    }
  }
  return false;
}

}  // namespace detail

// Small pure-table solves finish faster on CPU than OpenCL inspection takes.
// Models with IR/MLP/XGBoost expressions bypass this gate so Kr = 1 Markov
// models with expensive rates still reach the hardware-adaptive planner.
constexpr double kMinTableCellsForGpu = 2e6;

// Execute a whole-horizon solve via CPU or OpenCL GPU according to `opt`.
// When `opt.preference == DevicePreference::Cpu` or a tiny table-only Auto
// solve falls below `kMinTableCellsForGpu`, runs directly on CPU without
// touching `global_runner()` or initializing the OpenCL driver.
template <class RunCpu, class Interrupt>
inline SolveReport execute_whole(smkov::Solver& s, const SolveOptions& opt, RunCpu&& run_cpu,
                                 Interrupt&& interrupt) {
  if (opt.preference == DevicePreference::Cpu) {
    SolveReport report;
    report.plan_reason = "cpu: requested or diagnostic counters active";
    const int budget = opt.cpu_threads > 0 ? opt.cpu_threads : smkov::openmp_threads();
    return detail::run_on_cpu(std::move(report), budget, static_cast<int>(s.groups.size()),
                              std::forward<RunCpu>(run_cpu));
  }
  if (opt.preference == DevicePreference::Auto && s.whole) {
    const double cells =
        static_cast<double>(s.B) * static_cast<double>(s.N) * static_cast<double>(s.Kr);
    if (cells < kMinTableCellsForGpu && !detail::has_non_table_expression(s)) {
      SolveReport report;
      report.plan_reason = "cpu: small solve";
      const int budget = opt.cpu_threads > 0 ? opt.cpu_threads : smkov::openmp_threads();
      return detail::run_on_cpu(std::move(report), budget, static_cast<int>(s.groups.size()),
                                std::forward<RunCpu>(run_cpu));
    }
  }
  return global_runner().solve(s, opt, std::forward<RunCpu>(run_cpu),
                               std::forward<Interrupt>(interrupt));
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_RUNNER_H
