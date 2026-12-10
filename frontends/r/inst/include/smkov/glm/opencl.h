// Optional OpenCL 1.2+ FP64 GPU backend for smkov::glm.
//
// Public facade over gpu/detail/glm_opencl_source.h (OpenCL C kernels) and
// gpu/detail/glm_opencl_runner.h (device cache, chunked packing, IRLS loop).
// Zero build-time GPU SDK required; falls back transparently to CPU when no
// FP64 GPU is available or on any OpenCL runtime/driver failure.

#ifndef SMKOV_GLM_OPENCL_H
#define SMKOV_GLM_OPENCL_H

#include <smkov/glm/glm.h>
#include <smkov/glm/opencl_source.h>
#include <smkov/gpu/binary_cache.h>
#include <smkov/gpu/device.h>
#include <smkov/gpu/opencl_loader.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace gpu {
namespace detail {

struct GlmBufferSlot {
  cl::ScopedBuffer buf;
  std::size_t bytes = 0;
  cl::cl_ulong flags = 0;
};

struct GlmBufferPool {
  GlmBufferSlot d_X;
  GlmBufferSlot d_y;
  GlmBufferSlot d_pw;
  GlmBufferSlot d_off;
  GlmBufferSlot d_init_eta;
  GlmBufferSlot d_beta;
  GlmBufferSlot d_w;
  GlmBufferSlot d_g;
  GlmBufferSlot d_dev_wg;
  GlmBufferSlot d_val_wg;
  GlmBufferSlot d_H_parts;
  GlmBufferSlot d_g_parts;
  GlmBufferSlot d_H_out;
  GlmBufferSlot d_g_out;
};

inline bool ensure_glm_buffer(cl::cl_handle context, GlmBufferSlot& slot, cl::cl_ulong flags,
                              std::size_t bytes) {
  constexpr std::size_t kShrinkMinBytes = 32ULL << 20;
  const std::size_t need = std::max<std::size_t>(bytes, sizeof(double));
  const bool oversized = (slot.bytes > kShrinkMinBytes && slot.bytes > need * 4u);
  if (slot.buf && slot.flags == flags && slot.bytes >= need && !oversized) {
    return true;
  }
  // Release old buffer before allocating so growth or shrink never doubles VRAM.
  slot.buf.reset();
  slot.bytes = 0;
  cl::cl_int err = cl::kSuccess;
  cl::ScopedBuffer fresh(cl::api().CreateBuffer(context, flags, need, nullptr, &err));
  if (!fresh || err != cl::kSuccess) {
    return false;
  }
  slot.buf = std::move(fresh);
  slot.bytes = need;
  slot.flags = flags;
  return true;
}

struct GlmClState {
  cl::ScopedContext context;
  cl::ScopedQueue queue;
  cl::ScopedProgram program;
  DeviceInfo info;
  std::mutex pool_mu;
  GlmBufferPool pool;
  bool ok = false;
  std::string err;
};

template <class... Args>
bool enqueue_glm_kernel(cl::cl_handle queue, cl::cl_handle kernel, cl::cl_uint dimensions,
                        const std::size_t* global, const std::size_t* local, const Args&... args) {
  cl::cl_uint index = 0;
  return (cl::set_kernel_arg(kernel, index++, args) && ...) &&
         cl::api().EnqueueNDRangeKernel(queue, kernel, dimensions, nullptr, global, local, 0,
                                        nullptr, nullptr) == cl::kSuccess;
}

struct GlmClCache {
  std::mutex mu;
  std::unordered_map<cl::cl_handle, std::unique_ptr<GlmClState>> by_device;

  GlmClState* get_or_init(const DeviceInfo& dev, const std::string& cache_dir = {}) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = by_device.find(dev.device_id);
    if (it != by_device.end()) {
      return it->second.get();
    }
    auto st = std::make_unique<GlmClState>();
    st->info = dev;
    const auto store = [&](std::unique_ptr<GlmClState> entry) -> GlmClState* {
      GlmClState* raw = entry.get();
      by_device[dev.device_id] = std::move(entry);
      return raw;
    };
    if (!cl::create_context_and_queue(dev.device_id, st->context, st->queue, st->err)) {
      return store(std::move(st));
    }
    const std::string resolved_dir = cache_dir.empty() ? shared_binary_cache_dir() : cache_dir;
    const std::string_view src(glm_opencl_source());
    const std::uint64_t src_hash = binary_cache_fnv1a(src);
    bool from_bin = false;
    st->program =
        build_program_cached(st->context.get(), dev.device_id, dev.fingerprint(), resolved_dir, src,
                             src_hash, from_bin, st->err, "OpenCL GLM", 300);
    if (!st->program) {
      return store(std::move(st));
    }
    st->ok = true;
    return store(std::move(st));
  }
};

inline GlmClCache& glm_cl_cache() {
  static GlmClCache cache;
  return cache;
}

template <bool OnehotA, bool OnehotB>
SM_INLINE void pack_catcat_columns(const glm::DesignBlock& blk, const std::int32_t* codes_a,
                                   const std::int32_t* codes_b, int width_a, int width_b,
                                   std::size_t count, double* dst) {
  for (int col_b = 0; col_b < width_b; ++col_b) {
    const int level_b = OnehotB ? glm::detail::onehot_level_code(col_b, blk.ref_level_b) : 0;
    for (int col_a = 0; col_a < width_a; ++col_a) {
      const int level_a = OnehotA ? glm::detail::onehot_level_code(col_a, blk.ref_level) : 0;
      double* column = dst + static_cast<std::size_t>(col_b * width_a + col_a) * count;
      for (std::size_t row = 0; row < count; ++row) {
        const double a =
            OnehotA ? static_cast<double>(codes_a[row] == level_a)
                    : blk.contrasts[static_cast<std::size_t>(codes_a[row] - 1) * width_a + col_a];
        const double b =
            OnehotB ? static_cast<double>(codes_b[row] == level_b)
                    : blk.contrasts_b[static_cast<std::size_t>(codes_b[row] - 1) * width_b + col_b];
        column[row] = a * b;
      }
    }
  }
}

// Materialise one row chunk [row_beg, row_beg + cnt) of DesignMatrix into
// column-major host staging buffer `x_cm` (size cnt * p) for coalesced GPU upload.
// Dense columns copy directly in parallel without a redundant full-buffer zero-fill.
inline void pack_chunk_col_major(const glm::DesignMatrix& dm, std::size_t row_beg, std::size_t cnt,
                                 double* x_cm, int threads = 1) {
  const int team = std::max(1, threads);
  for (const glm::DesignBlock& blk : dm.blocks) {
    double* dst_base = x_cm + static_cast<std::size_t>(blk.col_offset) * cnt;
    switch (blk.kind) {
      case glm::BlockKind::kIntercept:
        std::fill_n(dst_base, cnt, 1.0);
        break;
      case glm::BlockKind::kDense:
        if (team > 1 && blk.n_cols >= 4 && cnt >= 4096) {
          smkov::threading::for_static(
              std::min(team, blk.n_cols), static_cast<std::size_t>(blk.n_cols),
              [&](int, std::size_t jb, std::size_t je) {
                for (std::size_t j = jb; j < je; ++j) {
                  std::memcpy(dst_base + j * cnt, blk.num_cols[j] + row_beg, cnt * sizeof(double));
                }
              });
        } else {
          for (int j = 0; j < blk.n_cols; ++j) {
            std::memcpy(dst_base + static_cast<std::size_t>(j) * cnt,
                        blk.num_cols[static_cast<std::size_t>(j)] + row_beg, cnt * sizeof(double));
          }
        }
        break;
      case glm::BlockKind::kCategorical:
        if (blk.is_fast_onehot()) {
          std::fill_n(dst_base, cnt * static_cast<std::size_t>(blk.n_cols), 0.0);
          const std::int32_t* codes = blk.cat_codes + row_beg;
          for (std::size_t i = 0; i < cnt; ++i) {
            const int c = blk.code_to_col(codes[i]);
            if (c >= 0) {
              dst_base[static_cast<std::size_t>(c) * cnt + i] = 1.0;
            }
          }
        } else {
          const std::int32_t* codes = blk.cat_codes + row_beg;
          for (int k = 0; k < blk.cat_ncols; ++k) {
            double* col = dst_base + static_cast<std::size_t>(k) * cnt;
            for (std::size_t i = 0; i < cnt; ++i) {
              col[i] = blk.contrasts[static_cast<std::size_t>(codes[i] - 1) * blk.cat_ncols + k];
            }
          }
        }
        break;
      case glm::BlockKind::kCatNum: {
        const std::int32_t* codes = blk.cat_codes + row_beg;
        const int cw = blk.cat_width();
        const int n_num = static_cast<int>(blk.num_cols.size());
        if (blk.is_fast_onehot()) {
          std::fill_n(dst_base, cnt * static_cast<std::size_t>(blk.n_cols), 0.0);
        }
        for (int nj = 0; nj < n_num; ++nj) {
          const double* col = blk.num_cols[static_cast<std::size_t>(nj)] + row_beg;
          if (blk.is_fast_onehot()) {
            for (std::size_t i = 0; i < cnt; ++i) {
              const int c = blk.code_to_col(codes[i]);
              if (c >= 0) {
                dst_base[static_cast<std::size_t>(blk.catnum_local_col(nj, c, cw, n_num)) * cnt +
                         i] = col[i];
              }
            }
          } else {
            for (int k = 0; k < cw; ++k) {
              double* out_c =
                  dst_base + static_cast<std::size_t>(blk.catnum_local_col(nj, k, cw, n_num)) * cnt;
              for (std::size_t i = 0; i < cnt; ++i) {
                out_c[i] = col[i] * blk.contrasts[static_cast<std::size_t>(codes[i] - 1) * cw + k];
              }
            }
          }
        }
        break;
      }
      case glm::BlockKind::kCatCat: {
        const std::int32_t* ca = blk.cat_codes + row_beg;
        const std::int32_t* cb = blk.cat_codes_b + row_beg;
        const int wa = blk.cat_width();
        const int wb = blk.cat_width_b();
        if (blk.is_fast_onehot() && blk.is_fast_onehot_b()) {
          std::fill_n(dst_base, cnt * static_cast<std::size_t>(blk.n_cols), 0.0);
          for (std::size_t i = 0; i < cnt; ++i) {
            const int ia = blk.code_to_col(ca[i]);
            const int ib = blk.code_to_col_b(cb[i]);
            if (ia >= 0 && ib >= 0) {
              dst_base[static_cast<std::size_t>(ib * wa + ia) * cnt + i] = 1.0;
            }
          }
        } else if (blk.is_fast_onehot()) {
          pack_catcat_columns<true, false>(blk, ca, cb, wa, wb, cnt, dst_base);
        } else if (blk.is_fast_onehot_b()) {
          pack_catcat_columns<false, true>(blk, ca, cb, wa, wb, cnt, dst_base);
        } else {
          pack_catcat_columns<false, false>(blk, ca, cb, wa, wb, cnt, dst_base);
        }
        break;
      }
      case glm::BlockKind::kNumNum:
        for (int j = 0; j < blk.n_cols; ++j) {
          const double* ca = blk.num_cols[static_cast<std::size_t>(j)] + row_beg;
          const double* cb = blk.num_cols_b[static_cast<std::size_t>(j)] + row_beg;
          double* out_c = dst_base + static_cast<std::size_t>(j) * cnt;
          for (std::size_t i = 0; i < cnt; ++i) {
            out_c[i] = ca[i] * cb[i];
          }
        }
        break;
      case glm::BlockKind::kInteraction:
        fail("internal: interaction blocks must be expanded before GPU fitting.");
    }
  }
}

// Select the target FP64 GPU device using the shared device registry and
// ranking/blocking rules, or return false with a reason when unavailable.
inline bool pick_glm_gpu_device(int requested_idx, DeviceInfo& out_dev, std::string& reason) {
  if (!cl::api().ok) {
    reason = "OpenCL runtime not available";
    return false;
  }
  const std::vector<DeviceInfo> devs = available_devices();
  if (devs.empty()) {
    reason = "no OpenCL devices found";
    return false;
  }
  const int chosen = pick_best_gpu(devs, requested_idx, Precision::Float64);
  if (chosen >= 0) {
    out_dev = devs[static_cast<std::size_t>(chosen)];
    return true;
  }
  if (requested_idx >= 0) {
    const auto idx = static_cast<std::size_t>(requested_idx);
    if (idx >= devs.size()) {
      reason = "requested GPU device index not found";
    } else if (!devs[idx].is_gpu()) {
      reason = "requested OpenCL device is not a GPU";
    } else if (!devs[idx].unavailable_reason.empty()) {
      reason = devs[idx].unavailable_reason;
    } else {
      reason = "requested device lacks IEEE-754 FP64 support";
    }
    return false;
  }
  for (const DeviceInfo& d : devs) {
    if (d.is_gpu() && !d.unavailable_reason.empty()) {
      reason = d.unavailable_reason;
      return false;
    }
  }
  reason = "no FP64-capable OpenCL GPU found";
  return false;
}

// Hardware-aware crossover check for device = "auto":
// GPU wins when dense SYRK work (N * P^2) outweighs PCIe upload + launch overhead.
// Consumer 1:32 FP64 GPUs win only on very large dense P (>= 128) & N (>= 200k);
// datacenter full-rate FP64 GPUs win much earlier (P >= 32, N >= 50k).
inline bool should_use_gpu_auto(const DeviceInfo& dev, const glm::DesignMatrix& dm) {
  const double n = static_cast<double>(dm.n_rows);
  const double p = static_cast<double>(dm.n_cols);
  const bool mostly_dense =
      std::all_of(dm.blocks.begin(), dm.blocks.end(), [](const glm::DesignBlock& b) {
        return b.kind == glm::BlockKind::kIntercept || b.kind == glm::BlockKind::kDense ||
               b.kind == glm::BlockKind::kNumNum;
      });
  if (!mostly_dense) {
    // Structured 1-hot categorical CPU path is O(N) instead of O(N * P^2).
    return false;
  }
  if (dev.fp64_tier == Fp64Tier::Datacenter) {
    return (n >= 50000.0 && p >= 32.0 && n * p * p >= 1e8);
  }
  return (n >= 200000.0 && p >= 128.0 && n * p * p >= 4e9);
}

// Execute IRLS on the OpenCL FP64 GPU for an already-validated active dataset.
inline bool run_glm_opencl(GlmClState* st, const glm::detail::PreparedFitRows& rows,
                           const glm::FamilySpec& spec, const glm::FitOptions& opt,
                           glm::FitResult& res_out, int& chunks_used, std::string& fail_reason) {
  const cl::Api& a = cl::api();
  // Kernel arguments are mutable. Own the handles for the whole fit so
  // concurrent fits can share the compiled program and command queue safely.
  cl::ScopedKernel k_row;
  cl::ScopedKernel k_dev;
  cl::ScopedKernel k_syrk;
  cl::ScopedKernel k_reduce;
  const auto create_kernel = [&](cl::ScopedKernel& kernel, const char* name) {
    cl::cl_int status = cl::kSuccess;
    kernel.reset(a.CreateKernel(st->program.get(), name, &status));
    return kernel && status == cl::kSuccess;
  };
  if (!create_kernel(k_row, "glm_row_eval_kernel") ||
      !create_kernel(k_dev, "glm_dev_only_kernel") ||
      !create_kernel(k_syrk, "glm_gram_syrk_kernel") ||
      !create_kernel(k_reduce, "glm_gram_reduce_kernel")) {
    fail_reason = "OpenCL CreateKernel failed for GLM kernels";
    return false;
  }
  const auto& active = rows.active;
  const auto& dm_act = active.design;
  const double* y_act = active.response;
  const double* pw_act = active.weights;
  const double* off_act = active.offset;
  const bool intercept_penalised = glm::detail::is_intercept_penalised(dm_act, opt);
  glm::detail::CentredDesignData centred;
  bool centred_active =
      glm::detail::maybe_centre_dense_columns(dm_act, pw_act, intercept_penalised, centred, false);
  const glm::DesignMatrix* dm_solve_ptr = centred_active ? &centred.design : &dm_act;

  const int p = dm_solve_ptr->n_cols;
  const std::size_t n_act = dm_solve_ptr->n_rows;

  // Determine VRAM-safe chunk size (at most 40% of VRAM and max_mem_alloc_bytes).
  const std::size_t bytes_per_row = static_cast<std::size_t>(p + 6) * sizeof(double);
  const std::uint64_t vram_cap =
      std::min<std::uint64_t>(st->info.max_mem_alloc_bytes, (st->info.global_mem_bytes * 4) / 10);
  const std::size_t max_chunk = static_cast<std::size_t>(
      std::max<std::uint64_t>(4096, vram_cap / std::max<std::size_t>(1, bytes_per_row)));
  const std::size_t chunk_rows = std::min(n_act, max_chunk);
  const int n_chunks = static_cast<int>((n_act + chunk_rows - 1) / chunk_rows);
  chunks_used = n_chunks;

  // Staging buffers for single-chunk resident mode vs multi-chunk streaming.
  const bool resident = (n_chunks == 1);
  const std::size_t buf_n = chunk_rows;

  // Fast path: when dm_solve is a single contiguous column-major dense matrix
  // (e.g. sm_glm.fit() without centring), upload columns directly without host copy.
  const auto check_direct_dense_cm = [&](const glm::DesignMatrix& dm_cur) {
    if (!resident || dm_cur.blocks.size() != 1 || dm_cur.blocks[0].kind != glm::BlockKind::kDense ||
        dm_cur.blocks[0].n_cols != p || p <= 0) {
      return false;
    }
    const auto& cols = dm_cur.blocks[0].num_cols;
    for (int j = 1; j < p; ++j) {
      if (cols[static_cast<std::size_t>(j)] != cols[0] + static_cast<std::size_t>(j) * n_act) {
        return false;
      }
    }
    return true;
  };
  bool direct_dense_cm = check_direct_dense_cm(*dm_solve_ptr);

  std::vector<double> h_x_stage;
  if (!direct_dense_cm) {
    h_x_stage.resize(buf_n * static_cast<std::size_t>(p));
  }

  // Borrow pooled VRAM buffers when uncontended; fall back to local pool for concurrent fits.
  std::unique_lock<std::mutex> pool_lock(st->pool_mu, std::try_to_lock);
  GlmBufferPool local_pool;
  GlmBufferPool& bp = pool_lock.owns_lock() ? st->pool : local_pool;

  const int n_wg_row = static_cast<int>(std::min<std::size_t>(512, (buf_n + 255) / 256));
  const int n_tiles = (p + 31) / 32;
  const int n_upper_tiles = n_tiles * (n_tiles + 1) / 2;
  const std::size_t target_wg =
      std::max<std::size_t>(64, static_cast<std::size_t>(st->info.compute_units) * 4);
  const std::size_t splits_for_occ =
      std::max<std::size_t>(1, (target_wg + static_cast<std::size_t>(n_upper_tiles) - 1) /
                                   static_cast<std::size_t>(n_upper_tiles));
  const std::size_t h_one_bytes =
      static_cast<std::size_t>(p) * static_cast<std::size_t>(p) * sizeof(double);
  const std::size_t max_splits_mem = std::max<std::size_t>(
      1, static_cast<std::size_t>(vram_cap / 4) / std::max<std::size_t>(1, h_one_bytes));
  const std::size_t max_splits_rows = std::max<std::size_t>(1, buf_n / 2048);
  const int n_splits = static_cast<int>(
      std::min<std::size_t>({std::max<std::size_t>(64, splits_for_occ), max_splits_rows,
                             max_splits_mem, static_cast<std::size_t>(256)}));

  const auto alloc = [&](GlmBufferSlot& slot, cl::cl_ulong flags, std::size_t bytes) {
    return ensure_glm_buffer(st->context.get(), slot, flags, bytes);
  };
  if (!alloc(bp.d_X, cl::kMemReadOnly, buf_n * static_cast<std::size_t>(p) * sizeof(double))) {
    fail_reason = "OpenCL VRAM allocation failed for X";
    return false;
  }
  if (!alloc(bp.d_y, cl::kMemReadOnly, buf_n * sizeof(double)) ||
      !alloc(bp.d_pw, cl::kMemReadOnly, (pw_act != nullptr ? buf_n : 1) * sizeof(double)) ||
      !alloc(bp.d_off, cl::kMemReadOnly, (off_act != nullptr ? buf_n : 1) * sizeof(double)) ||
      !alloc(bp.d_init_eta, cl::kMemReadOnly, buf_n * sizeof(double)) ||
      !alloc(bp.d_beta, cl::kMemReadOnly, static_cast<std::size_t>(p) * sizeof(double)) ||
      !alloc(bp.d_w, cl::kMemReadWrite, buf_n * sizeof(double)) ||
      !alloc(bp.d_g, cl::kMemReadWrite, buf_n * sizeof(double)) ||
      !alloc(bp.d_dev_wg, cl::kMemWriteOnly, static_cast<std::size_t>(n_wg_row) * sizeof(double)) ||
      !alloc(bp.d_val_wg, cl::kMemWriteOnly, static_cast<std::size_t>(n_wg_row) * sizeof(int)) ||
      !alloc(bp.d_H_parts, cl::kMemReadWrite, static_cast<std::size_t>(n_splits) * h_one_bytes) ||
      !alloc(bp.d_g_parts, cl::kMemReadWrite,
             static_cast<std::size_t>(n_splits) * static_cast<std::size_t>(p) * sizeof(double)) ||
      !alloc(bp.d_H_out, cl::kMemWriteOnly, h_one_bytes) ||
      !alloc(bp.d_g_out, cl::kMemWriteOnly, static_cast<std::size_t>(p) * sizeof(double))) {
    fail_reason = "OpenCL VRAM buffer allocation failed";
    return false;
  }
  const auto& d_X = bp.d_X.buf;
  const auto& d_y = bp.d_y.buf;
  const auto& d_pw = bp.d_pw.buf;
  const auto& d_off = bp.d_off.buf;
  const auto& d_init_eta = bp.d_init_eta.buf;
  const auto& d_beta = bp.d_beta.buf;
  const auto& d_w = bp.d_w.buf;
  const auto& d_g = bp.d_g.buf;
  const auto& d_dev_wg = bp.d_dev_wg.buf;
  const auto& d_val_wg = bp.d_val_wg.buf;
  const auto& d_H_parts = bp.d_H_parts.buf;
  const auto& d_g_parts = bp.d_g_parts.buf;
  const auto& d_H_out = bp.d_H_out.buf;
  const auto& d_g_out = bp.d_g_out.buf;

  // Initial eta / beta setup (shared with CPU fit_glm_fixed_family).
  std::vector<double> init_beta;
  std::vector<double> init_eta;
  bool use_init_eta_first = false;
  glm::detail::init_beta_and_eta(
      *dm_solve_ptr, y_act, pw_act, spec, opt, rows.compressed, centred.has_shifts,
      centred.has_shifts ? &centred.col_shifts : nullptr,
      centred.has_scales ? &centred.col_scales : nullptr, init_beta, init_eta, use_init_eta_first);

  auto upload_chunk = [&](std::size_t row_beg, std::size_t cnt) -> bool {
    const double* x_src = nullptr;
    if (direct_dense_cm) {
      x_src = dm_solve_ptr->blocks[0].num_cols[0];
    } else {
      pack_chunk_col_major(*dm_solve_ptr, row_beg, cnt, h_x_stage.data(), opt.threads);
      x_src = h_x_stage.data();
    }
    const auto write = [&](const cl::ScopedBuffer& buffer, const double* source, std::size_t size) {
      return a.EnqueueWriteBuffer(st->queue.get(), buffer.get(), 0, 0, size * sizeof(double),
                                  source, 0, nullptr, nullptr) == cl::kSuccess;
    };
    const bool uploaded =
        write(d_X, x_src, cnt * static_cast<std::size_t>(p)) && write(d_y, y_act + row_beg, cnt) &&
        (pw_act == nullptr || write(d_pw, pw_act + row_beg, cnt)) &&
        (off_act == nullptr || write(d_off, off_act + row_beg, cnt)) &&
        (!use_init_eta_first || write(d_init_eta, init_eta.data() + row_beg, cnt));
    // Drain queued writes even if a later upload failed, before host buffers can be released.
    return a.Finish(st->queue.get()) == cl::kSuccess && uploaded;
  };

  if (resident) {
    if (!upload_chunk(0, n_act)) {
      fail_reason = "OpenCL H2D upload failed";
      return false;
    }
  }

  const int fam_id = static_cast<int>(spec.family);
  const int link_id = static_cast<int>(spec.link);
  const int canonical = glm::detail::is_canonical_link(spec) ? 1 : 0;
  const int has_pw = pw_act != nullptr ? 1 : 0;
  const int has_off = off_act != nullptr ? 1 : 0;

  std::vector<double> h_dev_wg(static_cast<std::size_t>(n_wg_row));
  std::vector<int> h_val_wg(static_cast<std::size_t>(n_wg_row));
  std::vector<double> h_H_chunk(static_cast<std::size_t>(p) * p);
  std::vector<double> h_g_chunk(static_cast<std::size_t>(p));

  auto gpu_irls_pass = [&](const double* cur_beta, bool use_init, double* h_out, double* g_out,
                           double& dev_out, bool& valid_out) -> bool {
    if (a.EnqueueWriteBuffer(st->queue.get(), d_beta.get(), 1, 0,
                             static_cast<std::size_t>(p) * sizeof(double), cur_beta, 0, nullptr,
                             nullptr) != cl::kSuccess) {
      return false;
    }
    std::fill_n(h_out, static_cast<std::size_t>(p) * p, 0.0);
    std::fill_n(g_out, p, 0.0);
    dev_out = 0.0;
    valid_out = true;

    for (int ch = 0; ch < n_chunks; ++ch) {
      const std::size_t r0 = static_cast<std::size_t>(ch) * chunk_rows;
      const std::size_t cnt = std::min(chunk_rows, n_act - r0);
      if (!resident && !upload_chunk(r0, cnt)) {
        return false;
      }
      const std::int64_t n_cl = static_cast<std::int64_t>(cnt);
      const int u_init = use_init ? 1 : 0;

      // Launch glm_row_eval_kernel
      const std::size_t lsz1 = 256;
      const std::size_t gsz1 = static_cast<std::size_t>(n_wg_row) * lsz1;
      if (!enqueue_glm_kernel(st->queue.get(), k_row.get(), 1, &gsz1, &lsz1, d_X.get(),
                              d_beta.get(), d_y.get(), d_pw.get(), d_off.get(), d_init_eta.get(),
                              d_w.get(), d_g.get(), d_dev_wg.get(), d_val_wg.get(), n_cl, p, has_pw,
                              has_off, u_init, fam_id, link_id, canonical, spec.quasi_var_kind,
                              spec.var_power, spec.link_power, spec.theta)) {
        return false;
      }

      // Launch glm_gram_syrk_kernel (2D packed upper-triangle 32x32 tiles x n_splits)
      const std::size_t lsz2[2] = {16, 16};
      const std::size_t gsz2[2] = {static_cast<std::size_t>(n_upper_tiles) * 16,
                                   static_cast<std::size_t>(n_splits) * 16};
      if (!enqueue_glm_kernel(st->queue.get(), k_syrk.get(), 2, gsz2, lsz2, d_X.get(), d_w.get(),
                              d_g.get(), d_H_parts.get(), d_g_parts.get(), n_cl, p, n_splits)) {
        return false;
      }

      const std::size_t lsz_red = 256;
      const std::size_t total_el = static_cast<std::size_t>(p) * static_cast<std::size_t>(p);
      const std::size_t gsz_red = ((total_el + lsz_red - 1) / lsz_red) * lsz_red;
      if (!enqueue_glm_kernel(st->queue.get(), k_reduce.get(), 1, &gsz_red, &lsz_red,
                              d_H_parts.get(), d_g_parts.get(), d_H_out.get(), d_g_out.get(), p,
                              n_splits)) {
        return false;
      }

      double* h_dst = resident ? h_out : h_H_chunk.data();
      double* g_dst = resident ? g_out : h_g_chunk.data();
      if (a.EnqueueReadBuffer(st->queue.get(), d_dev_wg.get(), 0, 0,
                              static_cast<std::size_t>(n_wg_row) * sizeof(double), h_dev_wg.data(),
                              0, nullptr, nullptr) != cl::kSuccess ||
          a.EnqueueReadBuffer(st->queue.get(), d_val_wg.get(), 0, 0,
                              static_cast<std::size_t>(n_wg_row) * sizeof(int), h_val_wg.data(), 0,
                              nullptr, nullptr) != cl::kSuccess ||
          a.EnqueueReadBuffer(st->queue.get(), d_H_out.get(), 0, 0, h_one_bytes, h_dst, 0, nullptr,
                              nullptr) != cl::kSuccess ||
          a.EnqueueReadBuffer(st->queue.get(), d_g_out.get(), 1, 0,
                              static_cast<std::size_t>(p) * sizeof(double), g_dst, 0, nullptr,
                              nullptr) != cl::kSuccess) {
        // A failed read can follow already queued writes to the host result buffers.
        a.Finish(st->queue.get());
        return false;
      }

      for (int w = 0; w < n_wg_row; ++w) {
        dev_out += h_dev_wg[static_cast<std::size_t>(w)];
        if (!h_val_wg[static_cast<std::size_t>(w)]) {
          valid_out = false;
        }
      }
      if (!resident) {
        for (int r = 0; r < p; ++r) {
          g_out[r] += h_g_chunk[static_cast<std::size_t>(r)];
          const std::size_t ro = static_cast<std::size_t>(r) * p;
          for (int c = r; c < p; ++c) {
            h_out[ro + c] += h_H_chunk[ro + c];
          }
        }
      }
    }
    return true;
  };

  auto gpu_dev_pass = [&](const double* cur_beta, double& dev_out, bool& valid_out) -> bool {
    if (a.EnqueueWriteBuffer(st->queue.get(), d_beta.get(), 1, 0,
                             static_cast<std::size_t>(p) * sizeof(double), cur_beta, 0, nullptr,
                             nullptr) != cl::kSuccess) {
      return false;
    }
    dev_out = 0.0;
    valid_out = true;
    for (int ch = 0; ch < n_chunks; ++ch) {
      const std::size_t r0 = static_cast<std::size_t>(ch) * chunk_rows;
      const std::size_t cnt = std::min(chunk_rows, n_act - r0);
      if (!resident && !upload_chunk(r0, cnt)) {
        return false;
      }
      const std::int64_t n_cl = static_cast<std::int64_t>(cnt);
      const std::size_t lsz1 = 256;
      const std::size_t gsz1 = static_cast<std::size_t>(n_wg_row) * lsz1;
      if (!enqueue_glm_kernel(st->queue.get(), k_dev.get(), 1, &gsz1, &lsz1, d_X.get(),
                              d_beta.get(), d_y.get(), d_pw.get(), d_off.get(), d_dev_wg.get(),
                              d_val_wg.get(), n_cl, p, has_pw, has_off, fam_id, link_id,
                              spec.quasi_var_kind, spec.var_power, spec.link_power, spec.theta) ||
          a.EnqueueReadBuffer(st->queue.get(), d_dev_wg.get(), 1, 0,
                              static_cast<std::size_t>(n_wg_row) * sizeof(double), h_dev_wg.data(),
                              0, nullptr, nullptr) != cl::kSuccess ||
          a.EnqueueReadBuffer(st->queue.get(), d_val_wg.get(), 1, 0,
                              static_cast<std::size_t>(n_wg_row) * sizeof(int), h_val_wg.data(), 0,
                              nullptr, nullptr) != cl::kSuccess) {
        return false;
      }
      for (int w = 0; w < n_wg_row; ++w) {
        dev_out += h_dev_wg[static_cast<std::size_t>(w)];
        if (!h_val_wg[static_cast<std::size_t>(w)]) {
          valid_out = false;
        }
      }
    }
    return true;
  };

  auto checked_irls_pass = [&](const double* cur_beta, bool use_init, double* h_out, double* g_out,
                               double& dev_out, bool& valid_out) -> bool {
    if (!gpu_irls_pass(cur_beta, use_init, h_out, g_out, dev_out, valid_out)) {
      fail_reason = "OpenCL IRLS kernel execution failed";
      return false;
    }
    return true;
  };
  auto checked_dev_pass = [&](const double* cur_beta, double& dev_out, bool& valid_out) -> bool {
    if (!gpu_dev_pass(cur_beta, dev_out, valid_out)) {
      fail_reason = "OpenCL deviance kernel execution failed";
      return false;
    }
    return true;
  };

  glm::detail::IrlsDriverState state;
  if (!glm::detail::run_irls_driver(
          *dm_solve_ptr, y_act, pw_act, off_act, spec, opt, rows.compression_deviance,
          rows.weight_sum, centred.has_shifts, centred.has_shifts ? &centred.col_shifts : nullptr,
          centred.has_scales ? &centred.col_scales : nullptr, init_beta,
          init_eta.empty() ? nullptr : init_eta.data(), use_init_eta_first, checked_irls_pass,
          checked_dev_pass, state, /*allow_full_scale_retry=*/true)) {
    return false;
  }

  if (state.needs_full_scale_retry) {
    glm::detail::CentredDesignData centred_full;
    const bool active_full = glm::detail::maybe_centre_dense_columns(
        dm_act, pw_act, intercept_penalised, centred_full, true);
    bool used_retry = false;
    if (centred_full.has_scales) {
      centred = std::move(centred_full);
      centred_active = active_full;
      dm_solve_ptr = centred_active ? &centred.design : &dm_act;
      direct_dense_cm = check_direct_dense_cm(*dm_solve_ptr);
      if (!direct_dense_cm && h_x_stage.empty()) {
        h_x_stage.resize(buf_n * static_cast<std::size_t>(p));
      }
      glm::detail::init_beta_and_eta(*dm_solve_ptr, y_act, pw_act, spec, opt, rows.compressed,
                                     centred.has_shifts,
                                     centred.has_shifts ? &centred.col_shifts : nullptr,
                                     centred.has_scales ? &centred.col_scales : nullptr, init_beta,
                                     init_eta, use_init_eta_first);
      if (resident && !upload_chunk(0, n_act)) {
        fail_reason = "OpenCL H2D upload failed";
        return false;
      }
      used_retry = true;
    }
    state = glm::detail::IrlsDriverState{};
    if (!glm::detail::run_irls_driver(
            *dm_solve_ptr, y_act, pw_act, off_act, spec, opt, rows.compression_deviance,
            rows.weight_sum, centred.has_shifts, centred.has_shifts ? &centred.col_shifts : nullptr,
            centred.has_scales ? &centred.col_scales : nullptr, init_beta,
            init_eta.empty() ? nullptr : init_eta.data(), use_init_eta_first, checked_irls_pass,
            checked_dev_pass, state, /*allow_full_scale_retry=*/false)) {
      return false;
    }
    state.used_full_scale_retry = used_retry;
  }

  res_out = glm::detail::finish_fit(std::move(state), rows, spec, opt);
  return true;
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {

enum class GlmDeviceMode : int { kAuto = 0, kCpu = 1, kGpu = 2 };

struct GlmGpuOptions {
  GlmDeviceMode mode = GlmDeviceMode::kAuto;
  int device_index = -1;  // -1 = strongest FP64 GPU
  bool allow_cpu_fallback = true;
  std::string binary_cache_dir;  // empty uses shared_binary_cache_dir()
};

struct GlmGpuReport {
  bool used_gpu = false;
  bool fell_back_to_cpu = false;
  std::string device_name = "CPU";
  std::string reason;
  int chunks = 1;
};

// Hardware-adaptive GLM fit: runs on OpenCL FP64 GPU when requested or chosen by
// auto crossover, with transparent CPU fallback (or error when fallback disabled).
inline glm::FitResult fit_glm_device(const glm::DesignMatrix& dm, const double* y,
                                     const double* prior_weights, const double* offset,
                                     const glm::FamilySpec& spec, const glm::FitOptions& opt,
                                     const GlmGpuOptions& gpu_opt, GlmGpuReport* report = nullptr) {
  GlmGpuReport rep;
  if (gpu_opt.mode == GlmDeviceMode::kCpu) {
    rep.reason = "cpu requested";
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  const bool estimate_theta = spec.family == glm::FamilyKind::kNegBinomial && spec.estimate_theta;
  if (estimate_theta && gpu_opt.mode == GlmDeviceMode::kGpu && !gpu_opt.allow_cpu_fallback) {
    smkov::fail("A GPU cannot estimate theta. Supply theta or allow the CPU fit.");
  }

  DeviceInfo dev;
  std::string why;
  const bool have_gpu = detail::pick_glm_gpu_device(gpu_opt.device_index, dev, why);
  if (!have_gpu) {
    if (gpu_opt.mode == GlmDeviceMode::kGpu && !gpu_opt.allow_cpu_fallback) {
      smkov::fail("The GPU cannot fit this GLM: %s.", why.c_str());
    }
    rep.fell_back_to_cpu = (gpu_opt.mode == GlmDeviceMode::kGpu);
    rep.reason = why;
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  if (gpu_opt.mode == GlmDeviceMode::kAuto && !detail::should_use_gpu_auto(dev, dm)) {
    rep.reason = "CPU faster than GPU for this problem size/structure";
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  // NegBin with estimated theta alternates IRLS + theta MLE; use CPU for outer theta loop
  // when small or dispatch fixed-theta fits cleanly.
  if (estimate_theta) {
    rep.fell_back_to_cpu = (gpu_opt.mode == GlmDeviceMode::kGpu);
    rep.reason = "NegBin profile-MLE theta loop runs on CPU";
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  glm::detail::OwnedDesignData comp_data;
  const auto rows =
      glm::detail::prepare_fit_rows({dm, y, prior_weights, offset}, spec, opt, comp_data);

  detail::GlmClState* st = detail::glm_cl_cache().get_or_init(dev, gpu_opt.binary_cache_dir);
  if (!st || !st->ok) {
    const std::string err_msg = st ? st->err : "OpenCL init failed";
    if (!gpu_opt.allow_cpu_fallback) {
      smkov::fail("The GPU cannot fit this GLM: %s.", err_msg.c_str());
    }
    rep.fell_back_to_cpu = true;
    rep.reason = err_msg;
    if (report)
      *report = rep;
    return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
  }

  glm::FitResult gpu_res;
  int chunks = 1;
  std::string fail_msg;
  if (detail::run_glm_opencl(st, rows, spec, opt, gpu_res, chunks, fail_msg)) {
    rep.used_gpu = true;
    rep.device_name = dev.name;
    rep.chunks = chunks;
    rep.reason = "OpenCL FP64 GPU";
    if (report)
      *report = rep;
    return gpu_res;
  }

  if (!gpu_opt.allow_cpu_fallback) {
    smkov::fail("The GPU cannot fit this GLM: %s.", fail_msg.c_str());
  }
  rep.fell_back_to_cpu = true;
  rep.reason = fail_msg;
  if (report)
    *report = rep;
  return glm::fit_glm(dm, y, prior_weights, offset, spec, opt);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GLM_OPENCL_H
