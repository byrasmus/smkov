// smkov in-process IR evaluator and SIMD JIT compiler.
//
// Compiles any smkov::ir::Graph (IR contract v2) directly in memory into
// sm_row_fn / sm_points_fn entry points without invoking an external compiler:
//   * On x86-64 CPUs with AVX2+FMA (and when W^X RX pages are permitted),
//     emits native 4-wide AVX2+FMA machine code in < 1 ms (zero external
//     dependencies, zero temporary files).
//   * On ARM64, older x86-64 CPUs, -DSMKOV_NO_DISPATCH builds, or hardened
//     systems that deny RX pages, falls back transparently to the portable
//     SIMD bytecode row/points evaluator (smkov/jit/eval.h).
//
// No language runtime is included. R, C++ and other language bindings share
// the same entry points and plugin ABI (smkov/plugin.h).

#ifndef SMKOV_JIT_H
#define SMKOV_JIT_H

#include <smkov/jit/eval.h>
#include <smkov/jit/program.h>
#include <smkov/jit/x86_64.h>

#include <climits>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace smkov {
namespace jit {

inline bool jit_available() {
#if SMKOV_HAVE_X86_64_JIT
  return smkov::detail::cpu_has_avx2_fma();
#else
  return false;
#endif
}

inline const char* jit_arch() {
  return jit_available() ? "x86_64-avx2" : "none";
}

// Which entry points CompiledIr::build() lowers and emits. Callers that only
// invoke row_fn() can pass kEntryRow to skip emitting points_fn and x_batch_fn.
enum EntryMask : unsigned {
  kEntryRow = 1u,
  kEntryPoints = 2u,
  kEntryXBatch = 4u,
  kEntryAll = kEntryRow | kEntryPoints | kEntryXBatch
};

// Compiled in-process IR module. Owns its executable memory (when is_jit() is
// true) or its encoded bytecode (when using the portable SIMD evaluator).
class CompiledIr {
 public:
  bool ok() const {
    return ok_;
  }
  bool is_jit() const {
    return is_jit_;
  }
  sm_row_fn row_fn() const {
    return row_fn_;
  }
  sm_points_fn points_fn() const {
    return points_fn_;
  }
  // One value per individual, in machine code only. `d` is a block of columns with
  // jit::kXBatchTile values each: the data, the time and the duration. `n` is a multiple
  // of four of at most kXBatchTile, and the arguments `t` and `x` are not read.
  sm_row_fn x_batch_fn() const {
    return x_batch_fn_;
  }
  const std::vector<double>& bytecode() const {
    return bytecode_;
  }
  std::size_t code_bytes() const {
    return code_bytes_;
  }

  static std::shared_ptr<CompiledIr> build(const smkov::ir::Graph& g, int out,
                                           const std::vector<std::string>& data_names,
                                           const std::vector<std::string>& param_names,
                                           bool allow_jit = true,
                                           const StageConfig& stage = StageConfig{},
                                           unsigned entries = kEntryAll, int grid_tiles = 0) {
    auto mod = std::make_shared<CompiledIr>();
    if (out < 0 || out >= g.size())
      return mod;
    if (stage.active && stage.cuts.size() != stage.cut_varies_d.size())
      return mod;
    if (grid_tiles > 0) {
      if (!stage.active || stage.cuts.empty() ||
          stage.cuts.size() >
              static_cast<std::size_t>((INT_MAX - 32) / 8 / kXBatchTile / grid_tiles))
        return mod;
      for (char varies : stage.cut_varies_d)
        if (!varies)
          return mod;
    }
    const bool need_pts = grid_tiles == 0 && (entries & kEntryPoints) != 0;
    const bool need_xb = grid_tiles == 0 && (entries & kEntryXBatch) != 0;
    const smkov::ir::StagedGraph staged = smkov::ir::staged_graph(g, {out}, stage);
    const IrProgram row_prog = lower_staged_ir(staged, data_names, param_names,
                                               /*points_mode=*/false, stage, false, grid_tiles);
    if (!row_prog.ok)
      return mod;
    IrProgram pts_prog;
    if (need_pts) {
      pts_prog = lower_staged_ir(staged, data_names, param_names, /*points_mode=*/true, stage);
      if (!pts_prog.ok)
        return mod;
    }

#if SMKOV_HAVE_X86_64_JIT
    if (allow_jit && jit_available()) {
      x64::Asm a;
      const std::size_t row_off = 0;
      const bool ok_row = x64::emit_function(a, row_prog);
      std::size_t pts_off = 0;
      bool ok_pts = true;
      if (need_pts) {
        a.align(16, 0xCC);
        pts_off = a.pos();
        ok_pts = ok_row && x64::emit_function(a, pts_prog);
      }
      std::size_t xbatch_off = 0;
      bool has_xbatch = false;
      if (ok_row && ok_pts && need_xb && !stage.active) {
        const IrProgram xb_prog =
            lower_staged_ir(staged, data_names, param_names, false, stage, true);
        if (xb_prog.ok && !xb_prog.loop.empty()) {
          const std::size_t saved_pos = a.pos();
          a.align(16, 0xCC);
          xbatch_off = a.pos();
          if (x64::emit_function(a, xb_prog)) {
            has_xbatch = true;
          } else {
            a.buf.resize(saved_pos);
          }
        }
      }
      if (ok_row && ok_pts && mod->mem_.commit(a.buf.data(), a.buf.size())) {
        mod->row_fn_ = mod->mem_.entry<sm_row_fn>(row_off);
        if (need_pts)
          mod->points_fn_ = mod->mem_.entry<sm_points_fn>(pts_off);
        if (has_xbatch)
          mod->x_batch_fn_ = mod->mem_.entry<sm_row_fn>(xbatch_off);
        mod->code_bytes_ = a.buf.size();
        mod->is_jit_ = true;
        mod->ok_ = (mod->row_fn_ != nullptr && (!need_pts || mod->points_fn_ != nullptr));
        if (mod->ok_)
          return mod;
      }
    }
#else
    (void)allow_jit;
#endif

    // Portable SIMD bytecode fallback (works on every platform and under W^X
    // restrictions; zero global state).
    if (grid_tiles > 0)
      return mod;
    if (!need_pts) {
      pts_prog = lower_staged_ir(staged, data_names, param_names, /*points_mode=*/true, stage);
      if (!pts_prog.ok)
        return mod;
    }
    mod->bytecode_ = encode_bytecode(row_prog, pts_prog);
    mod->row_fn_ = &ir_row_eval;
    mod->points_fn_ = &ir_points_eval;
    mod->is_jit_ = false;
    mod->ok_ = true;
    return mod;
  }

 private:
  bool ok_ = false;
  bool is_jit_ = false;
  sm_row_fn row_fn_ = nullptr;
  sm_points_fn points_fn_ = nullptr;
  sm_row_fn x_batch_fn_ = nullptr;
  std::vector<double> bytecode_;
  std::size_t code_bytes_ = 0;
#if SMKOV_HAVE_X86_64_JIT
  x64::ExecMem mem_;
#endif
};

// Compiled multi-output IR module (shared trunk evaluated once per row, writing
// output m to out[m * out_stride + k]). Uses native AVX2+FMA machine code when
// permitted and falls back to the portable SIMD bytecode evaluator otherwise.
class CompiledMultiIr {
 public:
  bool ok() const {
    return ok_;
  }
  bool is_jit() const {
    return is_jit_;
  }
  int n_outputs() const {
    return static_cast<int>(prog_.result_slots.size());
  }
  sm_multi_row_fn multi_row_fn() const {
    return multi_row_fn_;
  }
  const std::vector<double>& bytecode() const {
    return bytecode_;
  }
  std::size_t code_bytes() const {
    return code_bytes_;
  }

  void eval(double t, const double* d, int n, const double* x, const double* par, double* out,
            int out_stride) const {
    if (!ok_ || n <= 0)
      return;
    if (is_jit_ && multi_row_fn_ != nullptr) {
      multi_row_fn_(t, d, n, x, par, out, out_stride);
    } else {
      eval_multi_row(prog_, t, d, n, x, par, out, out_stride, has_bc_ ? &bc_ : nullptr);
    }
  }

  static std::shared_ptr<CompiledMultiIr> build(
      const smkov::ir::Graph& g, const std::vector<int>& outs,
      const std::vector<std::string>& data_names, const std::vector<std::string>& param_names,
      bool allow_jit = true, const StageConfig& stage = StageConfig{}, int grid_tiles = 0) {
    auto mod = std::make_shared<CompiledMultiIr>();
    if (grid_tiles > 0) {
      if (!stage.active || stage.cuts.empty() || stage.cuts.size() != stage.cut_varies_d.size() ||
          stage.cuts.size() >
              static_cast<std::size_t>((INT_MAX - 32) / 8 / kXBatchTile / grid_tiles))
        return mod;
      for (char varies : stage.cut_varies_d)
        if (!varies)
          return mod;
      mod->prog_ = lower_staged_ir(smkov::ir::staged_graph(g, outs, stage), data_names, param_names,
                                   false, stage, false, grid_tiles);
    } else {
      mod->prog_ = lower_ir_multi(g, outs, data_names, param_names, false, stage);
    }
    if (!mod->prog_.ok)
      return mod;

#if SMKOV_HAVE_X86_64_JIT
    if (allow_jit && jit_available()) {
      x64::Asm a;
      if (x64::emit_function(a, mod->prog_, /*multi_output=*/true) &&
          mod->mem_.commit(a.buf.data(), a.buf.size())) {
        mod->multi_row_fn_ = mod->mem_.entry<sm_multi_row_fn>(0);
        mod->code_bytes_ = a.buf.size();
        mod->is_jit_ = (mod->multi_row_fn_ != nullptr);
        mod->ok_ = mod->is_jit_;
        if (mod->ok_)
          return mod;
      }
    }
#else
    (void)allow_jit;
#endif

    if (grid_tiles > 0)
      return mod;  // The caller keeps its ordinary row module on platforms without JIT.
    mod->bytecode_ = encode_multi_bytecode(mod->prog_);
    mod->has_bc_ = detail::view_one(mod->bytecode_.data() + 2, mod->bc_);
    mod->multi_row_fn_ = mod->has_bc_ ? &ir_multi_row_eval : nullptr;
    mod->is_jit_ = false;
    mod->ok_ = mod->has_bc_;
    return mod;
  }

 private:
  bool ok_ = false;
  bool is_jit_ = false;
  bool has_bc_ = false;
  sm_multi_row_fn multi_row_fn_ = nullptr;
  std::size_t code_bytes_ = 0;
  IrProgram prog_;
  std::vector<double> bytecode_;
  BytecodeView bc_{};
#if SMKOV_HAVE_X86_64_JIT
  x64::ExecMem mem_;
#endif
};

// Convenience wrapper returning a compiled IR module (JIT when available and
// permitted, portable SIMD bytecode evaluator otherwise).
inline std::shared_ptr<CompiledIr> compile(const smkov::ir::Graph& g, int out,
                                           const std::vector<std::string>& data_names,
                                           const std::vector<std::string>& param_names,
                                           bool allow_jit = true,
                                           const StageConfig& stage = StageConfig{}) {
  return CompiledIr::build(g, out, data_names, param_names, allow_jit, stage);
}

inline std::shared_ptr<CompiledMultiIr> compile_multi(const smkov::ir::Graph& g,
                                                      const std::vector<int>& outs,
                                                      const std::vector<std::string>& data_names,
                                                      const std::vector<std::string>& param_names,
                                                      bool allow_jit = true,
                                                      const StageConfig& stage = StageConfig{}) {
  return CompiledMultiIr::build(g, outs, data_names, param_names, allow_jit, stage);
}

}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_H
