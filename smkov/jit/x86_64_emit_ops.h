// Stack frame, helper addresses and instruction sequences shared by the scalar
// prologue, the 4-wide loop and the 8-wide loop of the AVX2+FMA JIT.

#ifndef SMKOV_JIT_DETAIL_X86_64_EMIT_OPS_H
#define SMKOV_JIT_DETAIL_X86_64_EMIT_OPS_H

#include <smkov/jit/x86_64_asm.h>

#if SMKOV_HAVE_X86_64_JIT

namespace smkov {
namespace jit {
namespace x64 {

// Offsets from the 32-byte aligned stack pointer; emit_function() documents
// the whole frame.
constexpr std::int32_t kArg0Off = 32;
constexpr std::int32_t kArg1Off = 64;
constexpr std::int32_t kResOff = 96;
constexpr std::int32_t kDbOff = 128;
constexpr std::int32_t kTbOff = 160;
constexpr std::int32_t kObOff = 192;
constexpr std::int32_t kTArgOff = 224;
constexpr std::int32_t kOutTailOff = 232;
constexpr std::int32_t kTailNOff = 240;
constexpr std::int32_t kXArgOff = 248;
constexpr std::int32_t kOutStrideOff = 256;
constexpr std::int32_t kOrigStrideOff = 264;
constexpr std::int32_t kWinXmmOff = 288;
constexpr std::int32_t kCallSaveOff = 448;
constexpr std::int32_t kScalarBase = 864;

constexpr std::int32_t scalar_off(int slot) {
  return kScalarBase + slot * 8;
}

// Comparison predicates of vcmpsd and vcmppd. All but kCmpUnordered are false
// when an operand is NaN.
constexpr std::uint8_t kCmpEqual = 0x00;
constexpr std::uint8_t kCmpUnordered = 0x03;
constexpr std::uint8_t kCmpOrdered = 0x07;
constexpr std::uint8_t kCmpNotEqual = 0x0C;
constexpr std::uint8_t kCmpLess = 0x11;
constexpr std::uint8_t kCmpLessEqual = 0x12;
constexpr std::uint8_t kCmpGreaterEqual = 0x1D;
constexpr std::uint8_t kCmpGreater = 0x1E;

inline std::uint8_t cmp_pred(Op op) {
  switch (op) {
    case OP_LT:
      return kCmpLess;
    case OP_LE:
      return kCmpLessEqual;
    case OP_GT:
      return kCmpGreater;
    case OP_GE:
      return kCmpGreaterEqual;
    case OP_NE:
      return kCmpNotEqual;
    default:
      return kCmpEqual;
  }
}

inline std::uint8_t round_mode(Op op) {
  return op == OP_FLOOR ? 0x09 : (op == OP_CEIL ? 0x0A : 0x0B);
}

// R's three-valued `&` and `|`: an operand that satisfies `decides` fixes the
// result at the constant `decided` even when the other one is NA; otherwise NA
// in either operand gives NA, and the result is `neutral` without one.
struct LogicRule {
  std::uint8_t decides;
  PoolIndex decided;
  PoolIndex neutral;
};

inline LogicRule logic_rule(Op op) {
  return op == OP_AND ? LogicRule{kCmpEqual, kPoolZero, kPoolOne}
                      : LogicRule{kCmpNotEqual, kPoolOne, kPoolZero};
}

// d = x op y for OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MIN and OP_MAX, on one
// double or on four.
inline void emit_arith(Asm& a, Op op, bool vec, int d, int x, int y) {
  switch (op) {
    case OP_ADD:
      return vec ? a.vaddpd(d, x, y) : a.vaddsd(d, x, y);
    case OP_SUB:
      return vec ? a.vsubpd(d, x, y) : a.vsubsd(d, x, y);
    case OP_MUL:
      return vec ? a.vmulpd(d, x, y) : a.vmulsd(d, x, y);
    case OP_DIV:
      return vec ? a.vdivpd(d, x, y) : a.vdivsd(d, x, y);
    case OP_MIN:
      return vec ? a.vminpd(d, x, y) : a.vminsd(d, x, y);
    default:
      return vec ? a.vmaxpd(d, x, y) : a.vmaxsd(d, x, y);
  }
}

// d = d * y + z, d * y - z or -(d * y) + z for OP_FMA, OP_FMS and OP_FNMA.
inline void emit_fma213(Asm& a, Op op, bool vec, int d, int y, int z) {
  if (op == OP_FMA)
    return vec ? a.vfmadd213pd(d, y, z) : a.vfmadd213sd(d, y, z);
  if (op == OP_FMS)
    return vec ? a.vfmsub213pd(d, y, z) : a.vfmsub213sd(d, y, z);
  return vec ? a.vfnmadd213pd(d, y, z) : a.vfnmadd213sd(d, y, z);
}

template <class Fn>
inline std::uint64_t fn_addr(Fn fn) {
  std::uint64_t addr = 0;
  std::memcpy(&addr, &fn, sizeof addr);
  return addr;
}

inline std::uint64_t unary_helper_addr(Op op, bool vec) {
  namespace d = smkov::jit::detail;
  switch (op) {
    case OP_EXP:
      return vec ? fn_addr(&d::jit_exp_4) : fn_addr(&d::jit_exp_1);
    case OP_EXPM1:
      return vec ? fn_addr(&d::jit_expm1_4) : fn_addr(&d::jit_expm1_1);
    case OP_LOG:
      return vec ? fn_addr(&d::jit_log_4) : fn_addr(&d::jit_log_1);
    case OP_LOG1P:
      return vec ? fn_addr(&d::jit_log1p_4) : fn_addr(&d::jit_log1p_1);
    case OP_SIN:
      return vec ? fn_addr(&d::jit_sin_4) : fn_addr(&d::jit_sin_1);
    case OP_COS:
      return vec ? fn_addr(&d::jit_cos_4) : fn_addr(&d::jit_cos_1);
    case OP_TANH:
      return vec ? fn_addr(&d::jit_tanh_4) : fn_addr(&d::jit_tanh_1);
    default:
      return 0;
  }
}

inline std::uint64_t binary_helper_addr(Op op, bool vec) {
  namespace d = smkov::jit::detail;
  switch (op) {
    case OP_POW:
      return vec ? fn_addr(&d::jit_pow_4) : fn_addr(&d::jit_pow_1);
    case OP_MOD:
      return vec ? fn_addr(&d::jit_mod_4) : fn_addr(&d::jit_mod_1);
    case OP_IDIV:
      return vec ? fn_addr(&d::jit_idiv_4) : fn_addr(&d::jit_idiv_1);
    default:
      return 0;
  }
}

// reg = par + (int64)par[par_idx], the start of a parameter block. Clobbers kTmp0.
inline void emit_par_base(Asm& a, int par_idx, int reg) {
  a.vmovsd_xm(kTmp0, kR15, par_idx * 8);
  a.vcvttsd2si(reg, kTmp0);
  a.lea_sib8(reg, kR15, reg);
}

inline void emit_call(Asm& a, std::uint64_t addr) {
  a.mov_imm64(kRax, addr);
  a.call_r(kRax);
}

// The C helpers below read their operands at [rsp + arg0] and [rsp + arg1] and
// write the result to [rsp + res]: one double, or four when `vec`. They clobber
// every caller-saved register.

// x^y, x %% y or x %/% y.
inline void emit_binary_call(Asm& a, Op op, bool vec, std::int32_t arg0, std::int32_t arg1,
                             std::int32_t res) {
  a.lea(kArg0, kRsp, arg0);
  a.lea(kArg1, kRsp, arg1);
  a.lea(kArg2, kRsp, res);
  emit_call(a, binary_helper_addr(op, vec));
}

// sm_lookup() or sm_interp() in a table of the parameter block.
inline void emit_table_call(Asm& a, const IrProgram& prog, const Inst& in, bool vec,
                            std::int32_t arg0, std::int32_t res) {
  namespace d = smkov::jit::detail;
  const TableSpan& ts = prog.tables[in.b];
  emit_par_base(a, ts.par_idx, kArg1);
  if (ts.par_offset != 0)
    a.add_ri(kArg1, ts.par_offset * 8);
  a.lea(kArg0, kRsp, arg0);
  a.mov_imm32(kArg2, ts.len);
  a.lea(kArg3, kRsp, res);
  if (in.op == OP_LOOKUP)
    emit_call(a, vec ? fn_addr(&d::jit_lookup_4) : fn_addr(&d::jit_lookup_1));
  else
    emit_call(a, vec ? fn_addr(&d::jit_interp_4) : fn_addr(&d::jit_interp_1));
}

// Inline 4-wide AVX2 sm_lookup() or sm_interp() for `x_ymm` (must not be kTmp1
// or kTmp2; may be kTmp0). Leaves result in kTmp2 and clobbers kTmp0, kTmp1,
// kRax, kArg1, and (for OP_INTERP with len >= 2) stack scratch kArg0Off/kArg1Off/kResOff.
// Caller must emit `emit_par_base` BEFORE loading `x_ymm` into kTmp0 if `x_ymm == kTmp0`,
// so `base_ready` tells whether `kArg1` already holds the table pointer.
inline void emit_inline_table4(Asm& a, const IrProgram& prog, const Inst& in, int x_ymm) {
  const TableSpan& ts = prog.tables[in.b];
  if (ts.len < 1) {
    a.vbroadcastsd_pool(kTmp2, kPoolNaN);
    return;
  }
  const int max_pool = kPoolFixed + static_cast<int>(prog.consts.size()) + in.b;
  // Ordered mask in kTmp1 (all-1s for ordered lanes, all-0s for NaN lanes).
  a.vcmppd(kTmp1, x_ymm, x_ymm, kCmpOrdered);
  // Clamp to [0.0, len - 1.0]: vmaxpd(x, 0.0) maps NaN and <= 0 to 0.0, then
  // vminpd clamps +Inf and >= len - 1 to len - 1, guaranteeing in-bounds indices.
  a.vbroadcastsd_pool(kTmp2, kPoolZero);
  a.vmaxpd(kTmp0, x_ymm, kTmp2);
  a.vbroadcastsd_pool(kTmp2, max_pool);
  a.vminpd(kTmp0, kTmp0, kTmp2);

  if (in.op == OP_LOOKUP || ts.len == 1) {
    a.vcvttpd2dq(kTmp0, kTmp0);
    a.vbroadcastsd_pool(kTmp2, kPoolNaN);
    a.vgatherdpd(kTmp2, kArg1, kTmp0, kTmp1);
    return;
  }

  // OP_INTERP with len >= 2: gather t0 = table[i0] and t1 = table[min(i0+1, len-1)],
  // returning exact t0 whenever frac == 0 (covers x <= 0, x >= len - 1, and NaN).
  a.vmovapd_my(kRsp, kArg0Off, kTmp0);  // clamped c
  a.vmovapd_my(kRsp, kArg1Off, kTmp1);  // ordered mask
  a.vcvttpd2dq(kTmp0, kTmp0);           // i0 in [0, len - 1]
  a.vbroadcastsd_pool(kTmp2, kPoolNaN);
  a.vgatherdpd(kTmp2, kArg1, kTmp0, kTmp1);  // t0 (qNaN on NaN lanes)
  a.vmovapd_my(kRsp, kResOff, kTmp2);        // save t0

  a.vcvtdq2pd(kTmp0, kTmp0);            // i0 as double
  a.vmovapd_ym(kTmp1, kRsp, kArg0Off);  // reload c
  a.vsubpd(kTmp1, kTmp1, kTmp0);        // frac = c - i0 in [0, 1)
  a.vmovapd_my(kRsp, kArg0Off, kTmp1);  // save frac

  a.vbroadcastsd_pool(kTmp2, kPoolOne);
  a.vaddpd(kTmp0, kTmp0, kTmp2);  // i0 + 1
  a.vbroadcastsd_pool(kTmp2, max_pool);
  a.vminpd(kTmp0, kTmp0, kTmp2);  // min(i0 + 1, len - 1)
  a.vcvttpd2dq(kTmp0, kTmp0);     // i1 in [1, len - 1]

  a.vmovapd_ym(kTmp1, kRsp, kArg1Off);  // reload ordered mask
  a.vbroadcastsd_pool(kTmp2, kPoolNaN);
  a.vgatherdpd(kTmp2, kArg1, kTmp0, kTmp1);  // t1

  a.vmovapd_ym(kTmp0, kRsp, kResOff);   // t0
  a.vsubpd(kTmp2, kTmp2, kTmp0);        // t1 - t0
  a.vmovapd_ym(kTmp1, kRsp, kArg0Off);  // frac
  a.vfmadd213pd(kTmp2, kTmp1, kTmp0);   // t0 + frac * (t1 - t0)
  a.vbroadcastsd_pool(kTmp0, kPoolZero);
  a.vcmppd(kTmp1, kTmp1, kTmp0, kCmpNotEqual);  // frac != 0
  a.vmovapd_ym(kTmp0, kRsp, kResOff);           // t0
  a.vblendvpd(kTmp2, kTmp0, kTmp2, kTmp1);      // frac != 0 ? interp : t0
}

// Store the coordinates of pack `pack` of the current iteration that a 4-wide
// stage instruction reads: durations or times at kArg0Off. OP_STAGE_ROW also
// takes the times at kArg1Off in points mode, and one time otherwise, followed
// by its value in x; those share kResOff with the result. Returns false for an
// instruction the mode does not support.
inline bool emit_stage_inputs(Asm& a, const IrProgram& prog, const Inst& in, int pack) {
  const bool reads_time = in.op == OP_STAGE_TIME || in.op == OP_STAGE_SCALAR;
  if (reads_time && !prog.points_mode)
    return false;
  a.vmovupd_ym(kTmp0, reads_time ? kR14 : kR12, pack * 32);
  a.vmovapd_my(kRsp, kArg0Off, kTmp0);
  if (in.op != OP_STAGE_ROW)
    return true;
  std::int32_t x_off = kResOff;
  if (prog.points_mode) {
    a.vmovupd_ym(kTmp0, kR14, pack * 32);
    a.vmovapd_my(kRsp, kArg1Off, kTmp0);
  } else {
    a.vmovsd_xm(kTmp0, kRsp, kTArgOff);
    a.vmovsd_mx(kRsp, kResOff, kTmp0);
    x_off += 8;
  }
  a.mov_rm(kRax, kRsp, kXArgOff);
  a.vmovsd_xm(kTmp0, kRax, in.b * 8);
  a.vmovsd_mx(kRsp, x_off, kTmp0);
  return true;
}

// Call the helper of a 4-wide stage instruction after emit_stage_inputs().
// OP_STAGE_ROW overwrites its inputs, so its `res` must be kResOff.
inline void emit_stage_call(Asm& a, const IrProgram& prog, const Inst& in, std::int32_t res) {
  namespace d = smkov::jit::detail;
  switch (in.op) {
    case OP_STAGE_TIME:
    case OP_STAGE_DUR:
      emit_par_base(a, in.a, kArg1);
      a.lea(kArg0, kRsp, kArg0Off);
      a.lea(kArg2, kRsp, res);
      emit_call(
          a, in.op == OP_STAGE_TIME ? fn_addr(&d::jit_stage_time_4) : fn_addr(&d::jit_stage_dur_4));
      break;
    case OP_STAGE_SCALAR:
      emit_par_base(a, in.a, kArg2);
      a.lea(kArg0, kRsp, kArg0Off);
      a.mov_rm(kArg1, kRsp, kXArgOff);
      if (in.b != 0)
        a.add_ri(kArg1, in.b * 8);
      a.lea(kArg3, kRsp, res);
      emit_call(a, fn_addr(&d::jit_stage_scalar_4));
      break;
    default:
      emit_par_base(a, in.a, kArg1);
      emit_par_base(a, in.c, kArg2);
      a.lea(kArg0, kRsp, kArg0Off);
      a.lea(kArg3, kRsp, res);
      emit_call(a,
                prog.points_mode ? fn_addr(&d::jit_stage_row_pts_4) : fn_addr(&d::jit_stage_row_4));
      break;
  }
}

// Number of consecutive dot products from loop instruction `i` on, at most
// four, that share inputs and parameter block and so load each input once.
// Short dot products are not tiled.
inline int dot_tile_size(const IrProgram& prog, int i) {
  const DotSpan& first = prog.vec_dots[prog.loop[i].a];
  const int n_loop = static_cast<int>(prog.loop.size());
  int size = 1;
  if (first.args.size() < 4)
    return size;
  while (size < 4 && i + size < n_loop) {
    const Inst& next = prog.loop[i + size];
    if (next.op != OP_DOT_SPAN)
      break;
    const DotSpan& dot = prog.vec_dots[next.a];
    if (dot.par_idx != first.par_idx || dot.args != first.args)
      break;
    ++size;
  }
  return size;
}

// Start value of a dot product in all four lanes of `reg`.
inline void emit_dot_init(Asm& a, const DotSpan& dot, int reg) {
  if (dot.init_slot >= 0)
    a.vbroadcastsd_m(reg, kRsp, scalar_off(dot.init_slot));
  else
    a.vbroadcastsd_pool(reg, kPoolZero);
}

}  // namespace x64
}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_HAVE_X86_64_JIT

#endif  // SMKOV_JIT_DETAIL_X86_64_EMIT_OPS_H
