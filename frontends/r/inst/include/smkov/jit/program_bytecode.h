// Bytecode layout, encoding, and decoding.

#ifndef SMKOV_JIT_DETAIL_PROGRAM_BYTECODE_H
#define SMKOV_JIT_DETAIL_PROGRAM_BYTECODE_H

#include <smkov/jit/program_types.h>

namespace smkov {
namespace jit {

// ---- stateless bytecode encoding (finite IEEE-754 doubles in `par`) ---------

// Magic tag identifying an encoded IrProgram pair in `par`.
constexpr double kBytecodeMagic = 197382461.0;

// Zero-allocation read-only view over an encoded IrProgram in `par`.
struct BytecodeView {
  bool points_mode = false;
  bool result_is_vec = false;
  int result_slot = 0;
  int n_scalar = 0;
  int n_vec = 0;
  int max_live_vec = 0;
  int n_consts = 0;
  int n_prologue = 0;
  int n_loop = 0;
  int n_scalar_dots = 0;
  int n_vec_dots = 0;
  int n_tables = 0;
  const double* base = nullptr;
  const double* consts = nullptr;
  const double* prologue = nullptr;  // n_prologue * 5
  const double* loop = nullptr;      // n_loop * 5
  const double* vec_phys = nullptr;  // n_vec
  const double* scalar_dots_off = nullptr;
  const double* vec_dots_off = nullptr;
  const double* tables_off = nullptr;
};

namespace detail {

inline void push_int(std::vector<double>& out, int v) {
  out.push_back(static_cast<double>(v));
}

inline void encode_one(const IrProgram& p, std::vector<double>& out) {
  const std::size_t start = out.size();
  push_int(out, p.points_mode ? 1 : 0);
  push_int(out, p.result_is_vec ? 1 : 0);
  push_int(out, p.result_slot);
  push_int(out, p.n_scalar);
  push_int(out, p.n_vec);
  push_int(out, p.max_live_vec);
  push_int(out, static_cast<int>(p.consts.size()));
  push_int(out, static_cast<int>(p.prologue.size()));
  push_int(out, static_cast<int>(p.loop.size()));
  push_int(out, static_cast<int>(p.scalar_dots.size()));
  push_int(out, static_cast<int>(p.vec_dots.size()));
  push_int(out, static_cast<int>(p.tables.size()));
  for (double c : p.consts)
    out.push_back(c);
  for (const auto& in : p.prologue) {
    push_int(out, static_cast<int>(in.op));
    push_int(out, in.dst);
    push_int(out, in.a);
    push_int(out, in.b);
    push_int(out, in.c);
  }
  for (const auto& in : p.loop) {
    push_int(out, static_cast<int>(in.op));
    push_int(out, in.dst);
    push_int(out, in.a);
    push_int(out, in.b);
    push_int(out, in.c);
  }
  for (int ph : p.vec_phys)
    push_int(out, ph);
  const std::size_t sd_off_pos = out.size();
  for (std::size_t i = 0; i < p.scalar_dots.size(); ++i)
    push_int(out, 0);
  const std::size_t vd_off_pos = out.size();
  for (std::size_t i = 0; i < p.vec_dots.size(); ++i)
    push_int(out, 0);
  const std::size_t tb_off_pos = out.size();
  for (std::size_t i = 0; i < p.tables.size(); ++i)
    push_int(out, 0);

  auto write_dots = [&](const std::vector<DotSpan>& ds, std::size_t off_pos) {
    for (std::size_t i = 0; i < ds.size(); ++i) {
      out[off_pos + i] = static_cast<double>(out.size() - start);
      const auto& d = ds[i];
      push_int(out, d.par_idx);
      push_int(out, d.par_offset);
      push_int(out, d.init_slot);
      push_int(out, static_cast<int>(d.args.size()));
      for (int s : d.args)
        push_int(out, s);
      for (int o : d.offsets)
        push_int(out, o);
    }
  };
  write_dots(p.scalar_dots, sd_off_pos);
  write_dots(p.vec_dots, vd_off_pos);
  for (std::size_t i = 0; i < p.tables.size(); ++i) {
    out[tb_off_pos + i] = static_cast<double>(out.size() - start);
    const auto& ts = p.tables[i];
    push_int(out, ts.par_idx);
    push_int(out, ts.par_offset);
    push_int(out, ts.len);
    push_int(out, ts.vec_elems ? 1 : 0);
    push_int(out, static_cast<int>(ts.elem_slots.size()));
    for (int s : ts.elem_slots)
      push_int(out, s);
  }
}

inline bool view_one(const double* p, BytecodeView& v) {
  v.base = p;
  v.points_mode = static_cast<int>(p[0]) != 0;
  v.result_is_vec = static_cast<int>(p[1]) != 0;
  v.result_slot = static_cast<int>(p[2]);
  v.n_scalar = static_cast<int>(p[3]);
  v.n_vec = static_cast<int>(p[4]);
  v.max_live_vec = static_cast<int>(p[5]);
  v.n_consts = static_cast<int>(p[6]);
  v.n_prologue = static_cast<int>(p[7]);
  v.n_loop = static_cast<int>(p[8]);
  v.n_scalar_dots = static_cast<int>(p[9]);
  v.n_vec_dots = static_cast<int>(p[10]);
  v.n_tables = static_cast<int>(p[11]);
  if (v.n_scalar < 0 || v.n_vec < 0 || v.max_live_vec < 0 || v.n_consts < 0 || v.n_prologue < 0 ||
      v.n_loop < 0 || v.n_scalar_dots < 0 || v.n_vec_dots < 0 || v.n_tables < 0) {
    return false;
  }
  const double* cur = p + 12;
  v.consts = cur;
  cur += v.n_consts;
  v.prologue = cur;
  cur += static_cast<std::ptrdiff_t>(v.n_prologue) * 5;
  v.loop = cur;
  cur += static_cast<std::ptrdiff_t>(v.n_loop) * 5;
  v.vec_phys = cur;
  cur += v.n_vec;
  v.scalar_dots_off = cur;
  cur += v.n_scalar_dots;
  v.vec_dots_off = cur;
  cur += v.n_vec_dots;
  v.tables_off = cur;
  return true;
}

}  // namespace detail

// Encode row and points programs together into one finite-double vector.
// Layout: [kBytecodeMagic, points_rel_offset, <row_program>, <points_program>].
inline std::vector<double> encode_bytecode(const IrProgram& row_prog,
                                           const IrProgram& points_prog) {
  std::vector<double> out;
  out.push_back(kBytecodeMagic);
  out.push_back(0.0);  // placeholder for points_rel_offset
  detail::encode_one(row_prog, out);
  out[1] = static_cast<double>(out.size());
  detail::encode_one(points_prog, out);
  return out;
}

}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_JIT_DETAIL_PROGRAM_BYTECODE_H
