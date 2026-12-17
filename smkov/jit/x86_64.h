// In-process x86-64 AVX2+FMA machine-code JIT for smkov::jit::IrProgram.
//
// Emits standalone sm_row_fn and sm_points_fn native functions directly in
// memory (W^X: allocated RW, switched to RX before execution; returns empty on
// failure so callers fall back to the portable SIMD evaluator).
//
// Supports both Windows x64 and System V AMD64 calling conventions. Transcendental
// operations and table lookups call the host binary's AVX2+FMA C-ABI helpers in
// eval.h via pointer arguments, avoiding cross-ABI YMM call differences.

#ifndef SMKOV_JIT_X86_64_H
#define SMKOV_JIT_X86_64_H

#include <smkov/jit/x86_64_asm.h>

#include <array>
#include <utility>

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
    // Of two equal operands the instruction returns its second one and R the first.
    case OP_MIN:
      return vec ? a.vminpd(d, y, x) : a.vminsd(d, y, x);
    default:
      return vec ? a.vmaxpd(d, y, x) : a.vmaxsd(d, y, x);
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

template <bool Vector, int... Flags>
constexpr auto interval_helpers(std::integer_sequence<int, Flags...>) {
  return std::array{
      (Vector ? &detail::jit_find_interval_4<Flags> : &detail::jit_find_interval_1<Flags>)...};
}

inline std::uint64_t find_interval_helper_addr(int flags, bool vec) {
  using Flags = std::make_integer_sequence<int, math::kIntervalFlagMask + 1>;
  static constexpr auto k1 = interval_helpers<false>(Flags{});
  static constexpr auto k4 = interval_helpers<true>(Flags{});
  const int f = flags & math::kIntervalFlagMask;
  return vec ? fn_addr(k4[f]) : fn_addr(k1[f]);
}

// sm_lookup(), sm_interp(), or sm_find_interval() in a table of the parameter block.
inline void emit_table_call(Asm& a, const IrProgram& prog, const Inst& in, bool vec,
                            std::int32_t arg0, std::int32_t res) {
  namespace d = smkov::jit::detail;
  const TableSpan& ts = prog.tables[in.b];
  emit_par_base(a, ts.par_idx, kArg1);
  if (ts.par_offset != 0)
    a.add_ri(kArg1, ts.par_offset * 8);
  a.lea(kArg0, kRsp, arg0);
  if (ts.len < 0) {
    a.vmovsd_xm(kTmp0, kR15, (ts.par_idx + 1) * 8);
    a.vmovsd_xm(kTmp1, kR15, ts.par_idx * 8);
    a.vsubsd(kTmp0, kTmp0, kTmp1);
    a.vcvttsd2si(kArg2, kTmp0);
    if (ts.par_offset != 0)
      a.sub_ri(kArg2, ts.par_offset);
  } else {
    a.mov_imm32(kArg2, ts.len);
  }
  a.lea(kArg3, kRsp, res);
  if (in.op == OP_LOOKUP)
    emit_call(a, vec ? fn_addr(&d::jit_lookup_4) : fn_addr(&d::jit_lookup_1));
  else if (in.op == OP_INTERP)
    emit_call(a, vec ? fn_addr(&d::jit_interp_4) : fn_addr(&d::jit_interp_1));
  else
    emit_call(a, find_interval_helper_addr(in.c, vec));
}

// Inline 4-wide AVX2 sm_lookup() or sm_interp() for `x_ymm` (must not be kTmp1
// or kTmp2; may be kTmp0). Leaves result in kTmp2 and clobbers kTmp0, kTmp1,
// kRax, kArg1, and stack scratch kArg0Off/kArg1Off/kResOff.
// Caller must emit `emit_par_base` BEFORE loading `x_ymm` into kTmp0 if `x_ymm == kTmp0`.
// For dynamic runtime-length OP_LOOKUP (`ts.len < 0`), loads `len - 1` from the
// parameter block's trailing end-offset and masks empty tables to NaN branchlessly.
inline void emit_inline_table4(Asm& a, const IrProgram& prog, const Inst& in, int x_ymm) {
  const TableSpan& ts = prog.tables[in.b];
  if (ts.len == 0) {
    a.vbroadcastsd_pool(kTmp2, kPoolNaN);
    return;
  }
  if (ts.len < 0) {
    // Dynamic-length OP_LOOKUP: len = par[par_idx + 1] - par[par_idx] (par_offset == 0).
    a.vbroadcastsd_m(kTmp2, kR15, (ts.par_idx + 1) * 8);
    a.vbroadcastsd_m(kTmp1, kR15, ts.par_idx * 8);
    a.vsubpd(kTmp2, kTmp2, kTmp1);  // len
    a.vbroadcastsd_pool(kTmp1, kPoolOne);
    a.vsubpd(kTmp2, kTmp2, kTmp1);  // len - 1.0 (>= 0 iff len >= 1)
    a.vbroadcastsd_pool(kTmp1, kPoolZero);
    a.vcmppd(kTmp1, kTmp2, kTmp1, kCmpGreaterEqual);  // mask: len >= 1
    a.vmovapd_my(kRsp, kArg0Off, kTmp2);              // save len - 1.0
    a.vcmppd(kTmp2, x_ymm, x_ymm, kCmpOrdered);       // ordered(x)
    a.vandpd(kTmp1, kTmp1, kTmp2);                    // valid = (len >= 1) & ordered(x)
    a.vbroadcastsd_pool(kTmp2, kPoolZero);
    a.vmaxpd(kTmp0, x_ymm, kTmp2);        // max(x, 0.0)
    a.vmovapd_ym(kTmp2, kRsp, kArg0Off);  // reload len - 1.0
    a.vminpd(kTmp0, kTmp0, kTmp2);        // min(max(x, 0.0), len - 1.0)
    a.vbroadcastsd_pool(kTmp2, kPoolZero);
    a.vmaxpd(kTmp0, kTmp0, kTmp2);  // >= 0.0 even when len == 0
    a.vcvttpd2dq(kTmp0, kTmp0);
    a.vbroadcastsd_pool(kTmp2, kPoolNaN);
    a.vgatherdpd(kTmp2, kArg1, kTmp0, kTmp1);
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

// Gather 4 doubles from `[base_gpr + clamp(idx[0..3], 0, nk - 1) * 8]` into kTmp2,
// where `nk` is the double at `[len_base_gpr + len_disp]` and `idx` is at
// `[idx_base_gpr + idx_disp]`. NaN index or nk < 1 yields NaN.
// Uses kTmp0..2, kRax, kArg0, kArg2; preserves base_gpr, len_base_gpr, idx_base_gpr.
inline void emit_inline_stage_load4(Asm& a, int base_gpr, int len_base_gpr, std::int32_t len_disp,
                                    int idx_base_gpr, std::int32_t idx_disp) {
  a.vmovupd_ym(kTmp0, idx_base_gpr, idx_disp);
  // Contiguous fast path: if idx == [i0, i0+1, i0+2, i0+3] with 0 <= i0 and i0 + 4 <= nk,
  // replace the 20-cycle vgatherdpd with a single contiguous vmovupd (bit-identical).
  a.vcvttsd2si(kRax, kTmp0);
  a.test_rr(kRax, kRax);
  const std::size_t j_slow_neg = a.jcc_rel32(0x88);  // JS slow (i0 < 0 or NaN/Inf)
  a.vmovsd_xm(kTmp1, len_base_gpr, len_disp);
  a.vcvttsd2si(kArg2, kTmp1);
  a.lea(kArg0, kRax, 4);
  a.cmp_rr(kArg0, kArg2);
  const std::size_t j_slow_oob = a.jcc_rel32(0x8F);  // JG slow (i0 + 4 > nk or nk NaN)
  a.vcvtsi2sd(kTmp1, kRax);
  a.vbroadcastsd_x(kTmp1, kTmp1);
  a.vmovupd_pool(kTmp2, kPoolRamp0);
  a.vaddpd(kTmp1, kTmp1, kTmp2);
  a.vcmppd(kTmp1, kTmp0, kTmp1, kCmpEqual);
  a.vmovmskpd(kArg0, kTmp1);
  a.cmp_ri8(kArg0, 0x0F);
  const std::size_t j_slow_seq = a.jnz_rel32();
  a.lea_sib8(kArg0, base_gpr, kRax);
  a.vmovupd_ym(kTmp2, kArg0, 0);
  const std::size_t j_fast_done = a.jmp_rel32();

  const std::size_t slow = a.pos();
  a.patch_rel32(j_slow_neg, slow);
  a.patch_rel32(j_slow_oob, slow);
  a.patch_rel32(j_slow_seq, slow);
  a.vbroadcastsd_m(kTmp2, len_base_gpr, len_disp);
  a.vbroadcastsd_pool(kTmp1, kPoolOne);
  a.vsubpd(kTmp2, kTmp2, kTmp1);                     // nk - 1.0
  a.vbroadcastsd_pool(kTmp1, kPoolZero);
  a.vcmppd(kTmp1, kTmp2, kTmp1, kCmpGreaterEqual);   // nk >= 1
  a.vmovapd_my(kRsp, kArg0Off, kTmp2);               // save nk - 1.0
  a.vcmppd(kTmp2, kTmp0, kTmp0, kCmpOrdered);        // ordered(idx)
  a.vandpd(kTmp1, kTmp1, kTmp2);                     // valid = (nk >= 1) & ordered(idx)
  a.vbroadcastsd_pool(kTmp2, kPoolZero);
  a.vmaxpd(kTmp0, kTmp0, kTmp2);                     // max(idx, 0.0)
  a.vmovapd_ym(kTmp2, kRsp, kArg0Off);               // reload nk - 1.0
  a.vminpd(kTmp0, kTmp0, kTmp2);                     // min(max(idx, 0.0), nk - 1.0)
  a.vbroadcastsd_pool(kTmp2, kPoolZero);
  a.vmaxpd(kTmp0, kTmp0, kTmp2);                     // >= 0.0 even when nk == 0
  a.vcvttpd2dq(kTmp0, kTmp0);
  a.vbroadcastsd_pool(kTmp2, kPoolNaN);
  a.vgatherdpd(kTmp2, base_gpr, kTmp0, kTmp1);
  a.patch_rel32(j_fast_done, a.pos());
}

// Inline row-mode OP_STAGE_ROW: resolves row offset `t_scalar * tab[1] + x[b] * tab[2]`
// against `[0, tab[0] - nk]` and gathers 4 doubles into kTmp2 without a C-ABI call.
inline void emit_inline_stage_row4(Asm& a, const Inst& in, int pack) {
  emit_par_base(a, in.a, kR10);                      // tab
  emit_par_base(a, in.c, kR11);                      // dur_tab
  a.vmovsd_xm(kTmp0, kRsp, kTArgOff);                // t_scalar
  a.vmovsd_xm(kTmp1, kR10, 8);                       // tab[1] (sn)
  a.vmulsd(kTmp0, kTmp0, kTmp1);
  a.mov_rm(kRax, kRsp, kXArgOff);                    // x
  a.vmovsd_xm(kTmp1, kRax, in.b * 8);                // x[b]
  a.vmovsd_xm(kTmp2, kR10, 16);                      // tab[2] (sb)
  a.vmulsd(kTmp1, kTmp1, kTmp2);
  a.vaddsd(kTmp0, kTmp0, kTmp1);                     // off
  a.vmovsd_xm(kTmp1, kR10, 0);                       // tab[0]
  a.vmovsd_xm(kTmp2, kR11, 0);                       // nk
  a.vsubsd(kTmp1, kTmp1, kTmp2);                     // tab[0] - nk
  a.vcmpsd(kTmp1, kTmp0, kTmp1, kCmpLessEqual);      // off <= tab[0] - nk
  a.vmovsd_pool(kTmp2, kPoolZero);
  a.vcmpsd(kTmp2, kTmp0, kTmp2, kCmpGreaterEqual);   // off >= 0.0
  a.vandpd_x(kTmp1, kTmp1, kTmp2);
  a.vmovmskpd(kRax, kTmp1);
  a.and_ri8(kRax, 1);
  const std::size_t j_oob = a.jz_rel32();
  a.vcvttsd2si(kRax, kTmp0);
  a.lea(kArg1, kR10, 24);                            // tab + 3
  a.lea_sib8(kArg1, kArg1, kRax);                    // tab + 3 + (ptrdiff_t)off
  emit_inline_stage_load4(a, kArg1, kR11, 0, kR12, pack * 32);
  const std::size_t j_done = a.jmp_rel32();
  a.patch_rel32(j_oob, a.pos());
  a.vbroadcastsd_pool(kTmp2, kPoolNaN);
  a.patch_rel32(j_done, a.pos());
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

#if SMKOV_HAVE_X86_64_JIT

namespace smkov {
namespace jit {
namespace x64 {

inline int sub_unary_index(Op op) {
  switch (op) {
    case OP_EXP:
      return 0;
    case OP_TANH:
      return 1;
    case OP_EXPM1:
      return 2;
    case OP_LOG:
      return 3;
    case OP_LOG1P:
      return 4;
    case OP_SIN:
      return 5;
    case OP_COS:
      return 6;
    default:
      return -1;
  }
}

constexpr int kNumSubUnary = 7;

struct SubCallSites {
  std::vector<std::size_t> sub4[kNumSubUnary];
  std::vector<std::size_t> sub8_exp;
  std::vector<std::size_t> sub8_tanh;
};

// Branch on the lane mask in `mask_ymm` (all ones where an input is in range):
// when all four lanes are in range run `emit_fast`, else `emit_slow` for the
// whole vector. Both leave their result in kTmp0.
template <class EmitFast, class EmitSlow>
inline void emit_fast_or_slow4(Asm& a, int mask_ymm, EmitFast&& emit_fast, EmitSlow&& emit_slow) {
  a.vmovmskpd(kRax, mask_ymm);
  a.cmp_ri8(kRax, 0x0F);
  const std::size_t j_slow = a.jnz_rel32();
  emit_fast();
  const std::size_t j_done = a.jmp_rel32();
  a.patch_rel32(j_slow, a.pos());
  emit_slow();
  a.patch_rel32(j_done, a.pos());
}

// Cody-Waite reduction of x in kTmp0: k = round(x / ln 2) in kTmp1 and
// r = x - k ln 2 in kTmp0, with ln 2 split in a high and a low part. A
// non-negative `k_off` also stores k at [rsp + k_off] once it is rounded.
inline void emit_exp_reduce4(Asm& a, std::int32_t k_off = -1) {
  a.vbroadcastsd_pool(kTmp1, kPoolInvLn2);
  a.vmulpd(kTmp1, kTmp0, kTmp1);
  a.vroundpd(kTmp1, kTmp1, 0x08);
  if (k_off >= 0)
    a.vmovapd_my(kRsp, k_off, kTmp1);
  a.vbroadcastsd_pool(kTmp2, kPoolLn2Hi);
  a.vfnmadd231pd(kTmp0, kTmp1, kTmp2);
  a.vbroadcastsd_pool(kTmp2, kPoolLn2Lo);
  a.vfnmadd231pd(kTmp0, kTmp1, kTmp2);
}

// kTmp1 = 2^(k + bias - 1023) for the integer-valued k in kTmp1, built in the
// exponent field; `bias_pool` is kPoolBias1023 for 2^k or kPoolBias1022 for
// 2^(k - 1). Clobbers kTmp2.
inline void emit_pow2_4(Asm& a, int bias_pool) {
  a.vbroadcastsd_pool(kTmp2, kPoolShift);
  a.vaddpd(kTmp1, kTmp1, kTmp2);
  a.vbroadcastsd_pool(kTmp2, bias_pool);
  a.vpaddq(kTmp1, kTmp1, kTmp2);
  a.vpsllq_imm(kTmp1, kTmp1, 52);
}

// For the reduced r in kTmp0, evaluate the Taylor series of exp as an even
// and an odd Horner chain in r^2 and leave kTmp1 = 1 + r q(r), so that
// exp(r) = 1 + r kTmp1 and expm1(r) = r kTmp1. Leaves r in kTmp0 and 1.0 in
// kTmp2; uses the call-save area at [rsp + sp_off + kCallSaveOff] as scratch.
inline void emit_exp_series4(Asm& a, std::int32_t sp_off) {
  a.vmovapd_my(kRsp, sp_off + kCallSaveOff, kTmp0);
  a.vmulpd(kTmp0, kTmp0, kTmp0);
  a.vbroadcastsd_pool(kTmp1, kPoolExpC12);
  for (int cp = kPoolExpC10; cp >= kPoolExpC2; cp -= 2) {
    a.vbroadcastsd_pool(kTmp2, cp);
    a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
  }
  a.vmovapd_my(kRsp, sp_off + kCallSaveOff + 32, kTmp1);
  a.vbroadcastsd_pool(kTmp1, kPoolExpC13);
  for (int cp = kPoolExpC11; cp >= kPoolExpC3; cp -= 2) {
    a.vbroadcastsd_pool(kTmp2, cp);
    a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
  }
  a.vmovapd_ym(kTmp0, kRsp, sp_off + kCallSaveOff);
  a.vmovapd_ym(kTmp2, kRsp, sp_off + kCallSaveOff + 32);
  a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
  a.vbroadcastsd_pool(kTmp2, kPoolOne);
  a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
}

// Exponent of the offset bits in kTmp0 (x + kPoolLogOff, so that the
// mantissa falls in [sqrt(1/2), sqrt(2))) as a double, stored at
// [rsp + sp_off + kArg0Off]. Clobbers kTmp1 and kTmp2.
inline void emit_log_exponent4(Asm& a, std::int32_t sp_off) {
  a.vpsrlq_imm(kTmp1, kTmp0, 52);
  a.vbroadcastsd_pool(kTmp2, kPoolTwo52);
  a.vorpd(kTmp1, kTmp1, kTmp2);
  a.vbroadcastsd_pool(kTmp2, kPoolTwo52Plus1023);
  a.vsubpd(kTmp1, kTmp1, kTmp2);
  a.vmovapd_my(kRsp, sp_off + kArg0Off, kTmp1);
}

// log(x) in kTmp2 from the offset bits in kTmp0 and the exponent k that
// emit_log_exponent4() stored: f = m - 1 for the mantissa m, s = f / (2 + f),
// and log(x) = k ln 2 + f - f^2 / 2 + s (f^2 / 2 + R(s^2)).
inline void emit_log_mantissa4(Asm& a, std::int32_t sp_off) {
  a.vbroadcastsd_pool(kTmp1, kPoolMantMask);
  a.vandpd(kTmp0, kTmp0, kTmp1);
  a.vbroadcastsd_pool(kTmp1, kPoolSqrtHalf);
  a.vpaddq(kTmp0, kTmp0, kTmp1);
  a.vbroadcastsd_pool(kTmp1, kPoolOne);
  a.vsubpd(kTmp0, kTmp0, kTmp1);
  a.vmovapd_my(kRsp, sp_off + kArg1Off, kTmp0);
  a.vbroadcastsd_pool(kTmp1, kPoolTwo);
  a.vaddpd(kTmp1, kTmp0, kTmp1);
  a.vdivpd(kTmp1, kTmp0, kTmp1);
  a.vmovapd_my(kRsp, sp_off + kResOff, kTmp1);
  a.vmulpd(kTmp0, kTmp1, kTmp1);

  a.vbroadcastsd_pool(kTmp1, kPoolLg7);
  for (int cp = kPoolLg6; cp >= kPoolLg1; --cp) {
    a.vbroadcastsd_pool(kTmp2, cp);
    a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
  }
  a.vmulpd(kTmp1, kTmp1, kTmp0);

  a.vmovapd_ym(kTmp0, kRsp, sp_off + kArg1Off);
  a.vmulpd(kTmp2, kTmp0, kTmp0);
  a.vbroadcastsd_pool(kTmp0, kPoolHalf);
  a.vmulpd(kTmp0, kTmp2, kTmp0);
  a.vaddpd(kTmp1, kTmp0, kTmp1);
  a.vmovapd_ym(kTmp2, kRsp, sp_off + kResOff);
  a.vmovapd_my(kRsp, sp_off + kResOff, kTmp0);
  a.vmulpd(kTmp1, kTmp2, kTmp1);
  a.vmovapd_ym(kTmp2, kRsp, sp_off + kArg0Off);
  a.vbroadcastsd_pool(kTmp0, kPoolLn2Lo);
  a.vfmadd231pd(kTmp1, kTmp2, kTmp0);
  a.vmovapd_ym(kTmp0, kRsp, sp_off + kResOff);
  a.vsubpd(kTmp1, kTmp0, kTmp1);
  a.vmovapd_ym(kTmp0, kRsp, sp_off + kArg1Off);
  a.vsubpd(kTmp1, kTmp1, kTmp0);
  a.vbroadcastsd_pool(kTmp0, kPoolLn2Hi);
  a.vfmsub213pd(kTmp2, kTmp0, kTmp1);
}

// Emit a single 4-wide inline transcendental body operating on `kTmp0` in/out,
// clobbering only `kTmp0..kTmp2` and `kRax` on the fast path, and calling
// `emit_slow` on the rare slow path. `sp_off` is 0 when inlined in the caller
// or 8 inside an internal subroutine called via `call_rel32()`.
template <class EmitSlow>
inline void emit_unary4_body(Asm& a, Op op, std::int32_t sp_off, EmitSlow&& emit_slow) {
  switch (op) {
    case OP_EXP: {
      a.vbroadcastsd_pool(kTmp1, kPoolAbsMask);
      a.vandpd(kTmp1, kTmp0, kTmp1);
      a.vbroadcastsd_pool(kTmp2, kPoolExpLim);
      a.vcmppd(kTmp1, kTmp1, kTmp2, kCmpLessEqual);
      emit_fast_or_slow4(
          a, kTmp1,
          [&]() {
            emit_exp_reduce4(a);
            emit_pow2_4(a, kPoolBias1023);
            a.vmovapd_my(kRsp, sp_off + kResOff, kTmp1);
            emit_exp_series4(a, sp_off);
            a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kResOff);
            a.vmulpd(kTmp0, kTmp1, kTmp2);
          },
          emit_slow);
      break;
    }
    case OP_TANH: {
      a.vbroadcastsd_pool(kTmp2, kPoolAbsMask);
      a.vandpd(kTmp1, kTmp0, kTmp2);
      a.vbroadcastsd_pool(kTmp2, kPoolTwenty);
      a.vcmppd(kTmp2, kTmp1, kTmp2, kCmpLessEqual);
      emit_fast_or_slow4(
          a, kTmp2,
          [&]() {
            // Keep the sign of x and reduce z = -2 |x|; with h = 2^(k - 1),
            // u = h expm1(r) + (h - 0.5) and |tanh(x)| = |u / (-1 - u)|.
            a.vbroadcastsd_pool(kTmp2, kPoolSignBit);
            a.vandpd(kTmp2, kTmp0, kTmp2);
            a.vmovapd_my(kRsp, sp_off + kArg0Off, kTmp2);
            a.vbroadcastsd_pool(kTmp2, kPoolNegTwo);
            a.vmulpd(kTmp0, kTmp1, kTmp2);
            emit_exp_reduce4(a);
            emit_pow2_4(a, kPoolBias1022);
            a.vmovapd_my(kRsp, sp_off + kResOff, kTmp1);
            emit_exp_series4(a, sp_off);
            a.vmulpd(kTmp1, kTmp1, kTmp0);

            a.vmovapd_ym(kTmp0, kRsp, sp_off + kResOff);
            a.vbroadcastsd_pool(kTmp2, kPoolHalf);
            a.vsubpd(kTmp2, kTmp0, kTmp2);
            a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
            a.vbroadcastsd_pool(kTmp2, kPoolNegOne);
            a.vsubpd(kTmp2, kTmp2, kTmp1);
            a.vdivpd(kTmp1, kTmp1, kTmp2);
            a.vbroadcastsd_pool(kTmp2, kPoolAbsMask);
            a.vandpd(kTmp1, kTmp1, kTmp2);
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kArg0Off);
            a.vorpd(kTmp0, kTmp1, kTmp2);
          },
          emit_slow);
      break;
    }
    case OP_EXPM1: {
      a.vbroadcastsd_pool(kTmp2, kPoolNegForty);
      a.vcmppd(kTmp1, kTmp0, kTmp2, kCmpGreaterEqual);
      a.vbroadcastsd_pool(kTmp2, kPoolExpLim);
      a.vcmppd(kTmp2, kTmp0, kTmp2, kCmpLessEqual);
      a.vandpd(kTmp1, kTmp1, kTmp2);
      // Route -0.0 (only; +0.0 stays fast) to slow path to preserve signbit.
      a.vbroadcastsd_pool(kTmp2, kPoolZero);
      a.vcmppd(kTmp2, kTmp0, kTmp2, kCmpEqual);
      a.vandpd(kTmp2, kTmp2, kTmp0);
      a.vxorpd(kTmp1, kTmp1, kTmp2);
      emit_fast_or_slow4(
          a, kTmp1,
          [&]() {
            // With h = 2^(k - 1), expm1(x) = 2 (h expm1(r) + (h - 0.5)); k = 0
            // returns expm1(r) itself to keep its relative accuracy near 0.
            emit_exp_reduce4(a, sp_off + kArg0Off);
            emit_pow2_4(a, kPoolBias1022);
            a.vmovapd_my(kRsp, sp_off + kResOff, kTmp1);
            emit_exp_series4(a, sp_off);
            a.vmulpd(kTmp1, kTmp1, kTmp0);

            a.vmovapd_ym(kTmp0, kRsp, sp_off + kResOff);
            a.vbroadcastsd_pool(kTmp2, kPoolHalf);
            a.vsubpd(kTmp2, kTmp0, kTmp2);
            a.vmulpd(kTmp0, kTmp0, kTmp1);
            a.vaddpd(kTmp0, kTmp0, kTmp2);
            a.vaddpd(kTmp0, kTmp0, kTmp0);
            a.vmovapd_my(kRsp, sp_off + kResOff, kTmp0);
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kArg0Off);
            a.vbroadcastsd_pool(kTmp0, kPoolZero);
            a.vcmppd(kTmp2, kTmp2, kTmp0, kCmpEqual);
            a.vmovapd_ym(kTmp0, kRsp, sp_off + kResOff);
            a.vblendvpd(kTmp0, kTmp0, kTmp1, kTmp2);
          },
          emit_slow);
      break;
    }
    case OP_LOG: {
      a.vbroadcastsd_pool(kTmp2, kPoolMinNormal);
      a.vcmppd(kTmp1, kTmp0, kTmp2, kCmpGreaterEqual);
      a.vbroadcastsd_pool(kTmp2, kPoolMaxFinite);
      a.vcmppd(kTmp2, kTmp0, kTmp2, kCmpLessEqual);
      a.vandpd(kTmp1, kTmp1, kTmp2);
      emit_fast_or_slow4(
          a, kTmp1,
          [&]() {
            a.vbroadcastsd_pool(kTmp1, kPoolLogOff);
            a.vpaddq(kTmp0, kTmp0, kTmp1);
            emit_log_exponent4(a, sp_off);
            emit_log_mantissa4(a, sp_off);
            a.vmovapd_yy(kTmp0, kTmp2);
          },
          emit_slow);
      break;
    }
    case OP_LOG1P: {
      a.vbroadcastsd_pool(kTmp1, kPoolOne);
      a.vaddpd(kTmp1, kTmp0, kTmp1);
      a.vmovapd_my(kRsp, sp_off + kArg1Off, kTmp1);
      a.vbroadcastsd_pool(kTmp2, kPoolMinNormal);
      a.vcmppd(kTmp2, kTmp1, kTmp2, kCmpGreaterEqual);
      a.vmovapd_my(kRsp, sp_off + kResOff, kTmp2);
      a.vbroadcastsd_pool(kTmp2, kPoolLog1pMax);
      a.vcmppd(kTmp1, kTmp1, kTmp2, kCmpLessEqual);
      a.vmovapd_ym(kTmp2, kRsp, sp_off + kResOff);
      a.vandpd(kTmp1, kTmp1, kTmp2);
      a.vbroadcastsd_pool(kTmp2, kPoolZero);
      a.vcmppd(kTmp2, kTmp0, kTmp2, kCmpEqual);
      a.vandpd(kTmp2, kTmp2, kTmp0);
      a.vxorpd(kTmp1, kTmp1, kTmp2);
      emit_fast_or_slow4(
          a, kTmp1,
          [&]() {
            // log1p(x) = log(u) + c / u for u = 1 + x and its rounding error
            // c = x - (u - 1), with c / u formed as c 2^-k / m from the parts of u.
            a.vmovapd_ym(kTmp1, kRsp, sp_off + kArg1Off);
            a.vbroadcastsd_pool(kTmp2, kPoolOne);
            a.vsubpd(kTmp2, kTmp1, kTmp2);
            a.vsubpd(kTmp2, kTmp0, kTmp2);
            a.vmovapd_my(kRsp, sp_off + kCallSaveOff, kTmp2);

            a.vbroadcastsd_pool(kTmp2, kPoolLogOff);
            a.vpaddq(kTmp0, kTmp1, kTmp2);
            emit_log_exponent4(a, sp_off);

            a.vbroadcastsd_pool(kTmp2, kPoolSignBit);
            a.vxorpd(kTmp1, kTmp1, kTmp2);
            emit_pow2_4(a, kPoolBias1023);
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kCallSaveOff);
            a.vmulpd(kTmp1, kTmp2, kTmp1);
            a.vmovapd_my(kRsp, sp_off + kCallSaveOff, kTmp1);

            emit_log_mantissa4(a, sp_off);
            a.vmovapd_my(kRsp, sp_off + kResOff, kTmp2);

            a.vmovapd_ym(kTmp0, kRsp, sp_off + kArg1Off);
            a.vbroadcastsd_pool(kTmp2, kPoolOne);
            a.vsubpd(kTmp1, kTmp2, kTmp0);
            a.vfmadd213pd(kTmp0, kTmp0, kTmp2);
            a.vmulpd(kTmp1, kTmp1, kTmp0);
            a.vmovapd_ym(kTmp0, kRsp, sp_off + kCallSaveOff);
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kResOff);
            a.vfmadd231pd(kTmp2, kTmp0, kTmp1);
            a.vmovapd_yy(kTmp0, kTmp2);
          },
          emit_slow);
      break;
    }
    case OP_SIN:
    case OP_COS: {
      a.vbroadcastsd_pool(kTmp1, kPoolAbsMask);
      a.vandpd(kTmp1, kTmp0, kTmp1);
      a.vbroadcastsd_pool(kTmp2, kPoolTrigMax);
      a.vcmppd(kTmp1, kTmp1, kTmp2, kCmpLess);
      if (op == OP_SIN) {
        a.vbroadcastsd_pool(kTmp2, kPoolZero);
        a.vcmppd(kTmp2, kTmp0, kTmp2, kCmpEqual);
        a.vandpd(kTmp2, kTmp2, kTmp0);
        a.vxorpd(kTmp1, kTmp1, kTmp2);
      }
      emit_fast_or_slow4(
          a, kTmp1,
          [&]() {
            a.vbroadcastsd_pool(kTmp1, kPoolTwoOverPi);
            a.vmulpd(kTmp1, kTmp0, kTmp1);
            a.vroundpd(kTmp1, kTmp1, 0x08);
            a.vbroadcastsd_pool(kTmp2, kPoolPi2Hi);
            a.vfnmadd231pd(kTmp0, kTmp1, kTmp2);
            a.vbroadcastsd_pool(kTmp2, kPoolPi2Mid);
            a.vfnmadd231pd(kTmp0, kTmp1, kTmp2);
            a.vbroadcastsd_pool(kTmp2, kPoolPi2Lo);
            a.vfnmadd231pd(kTmp0, kTmp1, kTmp2);
            a.vmovapd_my(kRsp, sp_off + kArg0Off, kTmp0);

            a.vbroadcastsd_pool(kTmp2, kPoolShift);
            a.vaddpd(kTmp1, kTmp1, kTmp2);
            a.vmovapd_my(kRsp, sp_off + kCallSaveOff, kTmp1);

            a.vmulpd(kTmp0, kTmp0, kTmp0);
            a.vmovapd_my(kRsp, sp_off + kArg1Off, kTmp0);

            a.vbroadcastsd_pool(kTmp1, kPoolSin6);
            for (int cp = kPoolSin5; cp >= kPoolSin1; --cp) {
              a.vbroadcastsd_pool(kTmp2, cp);
              a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
            }
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kArg0Off);
            a.vmulpd(kTmp0, kTmp0, kTmp2);
            a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
            a.vmovapd_my(kRsp, sp_off + kResOff, kTmp1);

            a.vmovapd_ym(kTmp0, kRsp, sp_off + kArg1Off);
            a.vbroadcastsd_pool(kTmp1, kPoolCos6);
            for (int cp = kPoolCos5; cp >= kPoolCos1; --cp) {
              a.vbroadcastsd_pool(kTmp2, cp);
              a.vfmadd213pd(kTmp1, kTmp0, kTmp2);
            }
            a.vmulpd(kTmp1, kTmp1, kTmp0);
            a.vmulpd(kTmp1, kTmp1, kTmp0);
            a.vmovapd_my(kRsp, sp_off + kArg1Off, kTmp1);
            a.vbroadcastsd_pool(kTmp2, kPoolHalf);
            a.vmulpd(kTmp0, kTmp0, kTmp2);
            a.vbroadcastsd_pool(kTmp1, kPoolOne);
            a.vsubpd(kTmp2, kTmp1, kTmp0);
            a.vsubpd(kTmp1, kTmp1, kTmp2);
            a.vsubpd(kTmp1, kTmp1, kTmp0);
            a.vmovapd_ym(kTmp0, kRsp, sp_off + kArg1Off);
            a.vaddpd(kTmp1, kTmp1, kTmp0);
            a.vaddpd(kTmp1, kTmp2, kTmp1);

            a.vmovapd_ym(kTmp0, kRsp, sp_off + kResOff);
            a.vmovapd_ym(kTmp2, kRsp, sp_off + kCallSaveOff);
            a.vpsllq_imm(kTmp2, kTmp2, 63);
            if (op == OP_SIN) {
              a.vblendvpd(kTmp0, kTmp0, kTmp1, kTmp2);
              a.vmovapd_ym(kTmp2, kRsp, sp_off + kCallSaveOff);
              a.vpsllq_imm(kTmp2, kTmp2, 62);
              a.vbroadcastsd_pool(kTmp1, kPoolSignBit);
              a.vandpd(kTmp2, kTmp2, kTmp1);
              a.vxorpd(kTmp0, kTmp0, kTmp2);
            } else {
              a.vblendvpd(kTmp0, kTmp1, kTmp0, kTmp2);
              a.vmovapd_ym(kTmp2, kRsp, sp_off + kCallSaveOff);
              a.vpsrlq_imm(kTmp1, kTmp2, 1);
              a.vxorpd(kTmp2, kTmp2, kTmp1);
              a.vpsllq_imm(kTmp2, kTmp2, 63);
              a.vxorpd(kTmp0, kTmp0, kTmp2);
            }
          },
          emit_slow);
      break;
    }
    default:
      break;
  }
}

// Start an internal subroutine at a 16-byte boundary and point its recorded
// call sites at it. Returns false, and emits nothing, when nothing calls it.
inline bool begin_subroutine(Asm& a, const std::vector<std::size_t>& call_sites) {
  if (call_sites.empty())
    return false;
  a.align(16, 0x90);
  const std::size_t entry = a.pos();
  for (std::size_t site : call_sites)
    a.patch_rel32(site, entry);
  return true;
}

// Emit shared 4-wide internal subroutine (input/output in kTmp0, preserves
// ymm0..ymm12 even across the rare C slow path).
inline void emit_sub4_unary(Asm& a, Op op, std::uint64_t helper_addr,
                            const std::vector<std::size_t>& call_sites) {
  if (!begin_subroutine(a, call_sites))
    return;
  emit_unary4_body(a, op, /*sp_off=*/8, [&]() {
    // Caller rsp is 32B-aligned; call pushed 8B, so sub 24 gives 32B alignment
    // plus fresh 32B Win64 shadow space at [rsp+0..31], caller frame at rsp+32.
    a.sub_ri(kRsp, 24);
    a.vmovapd_my(kRsp, 32 + kArg0Off, kTmp0);
    for (int p = 0; p < kNumAllocYmm; ++p)
      a.vmovapd_my(kRsp, 32 + kCallSaveOff + p * 32, p);
    a.lea(kArg0, kRsp, 32 + kArg0Off);
    a.lea(kArg1, kRsp, 32 + kResOff);
    a.mov_imm64(kRax, helper_addr);
    a.call_r(kRax);
    for (int p = 0; p < kNumAllocYmm; ++p)
      a.vmovapd_ym(p, kRsp, 32 + kCallSaveOff + p * 32);
    a.vmovapd_ym(kTmp0, kRsp, 32 + kResOff);
    a.add_ri(kRsp, 24);
  });
  a.ret();
}

// The 8-wide subroutines below take lo in ymm0 and hi in ymm1 and return the
// result there. They clobber ymm2..ymm15 and kRax; exp and tanh keep different
// values live, so the scratch registers of a shared step are its arguments.

// Jump to the slow path unless |x| <= the pool constant `limit_pool` in all
// eight lanes. Returns the jump to patch.
inline std::size_t emit_abs_guard8(Asm& a, int limit_pool) {
  a.vbroadcastsd_pool(15, kPoolAbsMask);
  a.vandpd(2, 0, 15);
  a.vandpd(3, 1, 15);
  a.vbroadcastsd_pool(14, limit_pool);
  a.vcmppd(4, 2, 14, kCmpLessEqual);
  a.vcmppd(5, 3, 14, kCmpLessEqual);
  a.vandpd(4, 4, 5);
  a.vmovmskpd(kRax, 4);
  a.cmp_ri8(kRax, 0x0F);
  return a.jnz_rel32();
}

// Cody-Waite reduction on lo (ymm0) and hi (ymm1): k in ymm2/ymm3 and
// r = x - k ln 2 in ymm0/ymm1.
inline void emit_exp_reduce8(Asm& a, int inv_ln2_ymm, int ln2_hi_ymm, int ln2_lo_ymm) {
  a.vbroadcastsd_pool(inv_ln2_ymm, kPoolInvLn2);
  a.vmulpd(2, 0, inv_ln2_ymm);
  a.vmulpd(3, 1, inv_ln2_ymm);
  a.vroundpd(2, 2, 0x08);
  a.vroundpd(3, 3, 0x08);
  a.vbroadcastsd_pool(ln2_hi_ymm, kPoolLn2Hi);
  a.vfnmadd231pd(0, 2, ln2_hi_ymm);
  a.vfnmadd231pd(1, 3, ln2_hi_ymm);
  a.vbroadcastsd_pool(ln2_lo_ymm, kPoolLn2Lo);
  a.vfnmadd231pd(0, 2, ln2_lo_ymm);
  a.vfnmadd231pd(1, 3, ln2_lo_ymm);
}

// 2^(k + bias - 1023) in ymm12 (lo) and ymm13 (hi) from k in ymm2/ymm3.
inline void emit_pow2_8(Asm& a, int shift_ymm, int bias_ymm, int bias_pool) {
  a.vbroadcastsd_pool(shift_ymm, kPoolShift);
  a.vaddpd(12, 2, shift_ymm);
  a.vaddpd(13, 3, shift_ymm);
  a.vbroadcastsd_pool(bias_ymm, bias_pool);
  a.vpaddq(12, 12, bias_ymm);
  a.vpaddq(13, 13, bias_ymm);
  a.vpsllq_imm(12, 12, 52);
  a.vpsllq_imm(13, 13, 52);
}

// The series of emit_exp_series4() on both halves with four parallel Horner
// chains (ymm6/7 even, ymm8/9 odd): leaves 1 + r q(r) in ymm8 (lo) and ymm9
// (hi), r in ymm0/ymm1 and 1.0 in ymm10.
inline void emit_exp_series8(Asm& a) {
  a.vmulpd(2, 0, 0);
  a.vmulpd(3, 1, 1);
  a.vbroadcastsd_pool(6, kPoolExpC12);
  a.vmovapd_yy(7, 6);
  a.vbroadcastsd_pool(8, kPoolExpC13);
  a.vmovapd_yy(9, 8);
  for (int cp = kPoolExpC10; cp >= kPoolExpC2; cp -= 2) {
    a.vbroadcastsd_pool(10, cp);
    a.vbroadcastsd_pool(11, cp + 1);
    a.vfmadd213pd(6, 2, 10);
    a.vfmadd213pd(7, 3, 10);
    a.vfmadd213pd(8, 2, 11);
    a.vfmadd213pd(9, 3, 11);
  }
  a.vfmadd213pd(8, 0, 6);
  a.vfmadd213pd(9, 1, 7);
  a.vbroadcastsd_pool(10, kPoolOne);
  a.vfmadd213pd(8, 0, 10);
  a.vfmadd213pd(9, 1, 10);
}

// Slow path of an 8-wide subroutine: patch `j_slow` here and call the 4-wide
// C helper on each half.
inline void emit_sub8_slow(Asm& a, std::size_t j_slow, std::uint64_t helper_addr) {
  a.patch_rel32(j_slow, a.pos());
  a.sub_ri(kRsp, 24);
  a.vmovapd_my(kRsp, 32 + kArg0Off, 0);
  a.vmovapd_my(kRsp, 32 + kArg1Off, 1);
  a.lea(kArg0, kRsp, 32 + kArg0Off);
  a.lea(kArg1, kRsp, 32 + kCallSaveOff);
  a.mov_imm64(kRax, helper_addr);
  a.call_r(kRax);
  a.lea(kArg0, kRsp, 32 + kArg1Off);
  a.lea(kArg1, kRsp, 32 + kResOff);
  a.mov_imm64(kRax, helper_addr);
  a.call_r(kRax);
  a.vmovapd_ym(0, kRsp, 32 + kCallSaveOff);
  a.vmovapd_ym(1, kRsp, 32 + kResOff);
  a.add_ri(kRsp, 24);
  a.ret();
}

// Emit zero-spill 8-wide interleaved internal subroutine for OP_EXP.
inline void emit_sub8_exp(Asm& a, std::uint64_t helper_addr,
                          const std::vector<std::size_t>& call_sites) {
  if (!begin_subroutine(a, call_sites))
    return;
  const std::size_t j_slow = emit_abs_guard8(a, kPoolExpLim);
  emit_exp_reduce8(a, 15, 14, 15);
  emit_pow2_8(a, 14, 15, kPoolBias1023);
  emit_exp_series8(a);
  a.vfmadd213pd(8, 0, 10);
  a.vfmadd213pd(9, 1, 10);
  a.vmulpd(0, 8, 12);
  a.vmulpd(1, 9, 13);
  a.ret();
  emit_sub8_slow(a, j_slow, helper_addr);
}

// Emit zero-spill 8-wide interleaved internal subroutine for OP_TANH.
inline void emit_sub8_tanh(Asm& a, std::uint64_t helper_addr,
                           const std::vector<std::size_t>& call_sites) {
  if (!begin_subroutine(a, call_sites))
    return;
  const std::size_t j_slow = emit_abs_guard8(a, kPoolTwenty);

  // Save sign bits in ymm14 (lo) and ymm15 (hi), form z = -2 * |x| in ymm0, ymm1.
  a.vbroadcastsd_pool(13, kPoolSignBit);
  a.vandpd(14, 0, 13);
  a.vandpd(15, 1, 13);
  a.vbroadcastsd_pool(13, kPoolNegTwo);
  a.vmulpd(0, 2, 13);
  a.vmulpd(1, 3, 13);

  emit_exp_reduce8(a, 13, 13, 13);
  emit_pow2_8(a, 4, 4, kPoolBias1022);  // half = 2^(k - 1)
  emit_exp_series8(a);
  a.vmulpd(8, 8, 0);
  a.vmulpd(9, 9, 1);

  // u = half * em + (half - 0.5); |tanh(x)| = |u / (-1 - u)|.
  a.vbroadcastsd_pool(10, kPoolHalf);
  a.vsubpd(4, 12, 10);
  a.vsubpd(5, 13, 10);
  a.vfmadd213pd(8, 12, 4);
  a.vfmadd213pd(9, 13, 5);
  a.vbroadcastsd_pool(10, kPoolNegOne);
  a.vsubpd(4, 10, 8);
  a.vsubpd(5, 10, 9);
  a.vdivpd(8, 8, 4);
  a.vdivpd(9, 9, 5);
  a.vbroadcastsd_pool(10, kPoolAbsMask);
  a.vandpd(8, 8, 10);
  a.vandpd(9, 9, 10);
  a.vorpd(0, 8, 14);
  a.vorpd(1, 9, 15);
  a.ret();
  emit_sub8_slow(a, j_slow, helper_addr);
}

// Emit the 8-wide dual-vector loop body (`while kRbx >= 8`) into `a`.
// All virtual vector slots live in L1-aligned 64B pairs `[rsp + dual_base + phys*64]`,
// leaving all 16 YMM registers free for every instruction, 2x4 GEMM tile, and
// zero-spill interleaved transcendental subroutine.
inline bool emit_dual_loop(Asm& a, const IrProgram& prog, bool multi_output, std::int32_t dual_base,
                           SubCallSites& calls) {
  // Offset of half 0 (lo) or 1 (hi) of a vector slot.
  auto dual_off = [&](int vslot, int half) -> std::int32_t {
    return dual_base + prog.vec_phys[vslot] * 64 + half * 32;
  };
  auto load_dual = [&](int vslot, int r_lo, int r_hi) {
    a.vmovapd_ym(r_lo, kRsp, dual_off(vslot, 0));
    a.vmovapd_ym(r_hi, kRsp, dual_off(vslot, 1));
  };
  auto store_dual = [&](int vslot, int r_lo, int r_hi) {
    a.vmovapd_my(kRsp, dual_off(vslot, 0), r_lo);
    a.vmovapd_my(kRsp, dual_off(vslot, 1), r_hi);
  };

  // Skip materialising OP_BROADCAST into 64B stack slots when the slot is only
  // consumed by arithmetic/logic ops (broadcast directly from scalar_off).
  std::vector<int> lazy_bcast(static_cast<std::size_t>(prog.n_vec), -1);
  for (const auto& in : prog.loop) {
    if (in.op == OP_BROADCAST && in.dst >= 0)
      lazy_bcast[in.dst] = in.a;
  }
  auto pin_slot = [&](int vslot) {
    if (vslot >= 0 && vslot < prog.n_vec)
      lazy_bcast[vslot] = -1;
  };
  for (std::size_t m = 0; m < prog.result_slots.size(); ++m) {
    if (prog.result_is_vecs[m])
      pin_slot(prog.result_slots[m]);
  }
  for (const auto& in : prog.loop) {
    if (in.op == OP_POW || in.op == OP_MOD || in.op == OP_IDIV) {
      pin_slot(in.a);
      pin_slot(in.b);
    } else if (in.op == OP_LOOKUP || in.op == OP_INTERP || in.op == OP_FIND_INTERVAL ||
               in.op == OP_EXPM1 || in.op == OP_LOG || in.op == OP_LOG1P || in.op == OP_SIN ||
               in.op == OP_COS) {
      pin_slot(in.a);
    } else if (in.op == OP_DOT_SPAN) {
      for (int s : prog.vec_dots[in.a].args)
        pin_slot(s);
    }
  }
  auto load_arg = [&](int vslot, int r_lo, int r_hi, int& out_hi) {
    const int sc = lazy_bcast[vslot];
    if (sc >= 0) {
      a.vbroadcastsd_m(r_lo, kRsp, scalar_off(sc));
      out_hi = r_lo;
    } else {
      load_dual(vslot, r_lo, r_hi);
      out_hi = r_hi;
    }
  };

  a.cmp_ri8(kRbx, 8);
  const std::size_t j_skip_dual = a.jl_rel32();

  const std::size_t dual_body = a.pos();
  const int nloop = static_cast<int>(prog.loop.size());
  for (int i = 0; i < nloop; ++i) {
    const Inst& in = prog.loop[i];
    switch (in.op) {
      case OP_D:
        a.vmovupd_ym(0, kR12, 0);
        a.vmovupd_ym(1, kR12, 32);
        store_dual(in.dst, 0, 1);
        break;
      case OP_T:
        a.vmovupd_ym(0, kR14, 0);
        a.vmovupd_ym(1, kR14, 32);
        store_dual(in.dst, 0, 1);
        break;
      case OP_DATA: {
        const std::int32_t off = in.a * kXBatchTile * 8;
        a.vmovupd_ym(0, kR12, off);
        a.vmovupd_ym(1, kR12, off + 32);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_BROADCAST:
        if (lazy_bcast[in.dst] < 0) {
          a.vbroadcastsd_m(0, kRsp, scalar_off(in.a));
          store_dual(in.dst, 0, 0);
        }
        break;
      case OP_ADD:
      case OP_SUB:
      case OP_MUL:
      case OP_DIV: {
        int ah = 1;
        int bh = 3;
        load_arg(in.a, 0, 1, ah);
        load_arg(in.b, 2, 3, bh);
        emit_arith(a, in.op, true, 1, ah, bh);
        emit_arith(a, in.op, true, 0, 0, 2);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_FMA:
      case OP_FMS:
      case OP_FNMA: {
        int ah = 1;
        int bh = 3;
        int ch = 5;
        load_arg(in.a, 0, 1, ah);
        load_arg(in.b, 2, 3, bh);
        load_arg(in.c, 4, 5, ch);
        if (ah == 0)
          a.vmovapd_yy(1, 0);
        emit_fma213(a, in.op, true, 1, bh, ch);
        emit_fma213(a, in.op, true, 0, 2, 4);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_NEG: {
        int ah = 1;
        load_arg(in.a, 0, 1, ah);
        a.vbroadcastsd_pool(2, kPoolSignBit);
        a.vxorpd(1, ah, 2);
        a.vxorpd(0, 0, 2);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_ABS: {
        int ah = 1;
        load_arg(in.a, 0, 1, ah);
        a.vbroadcastsd_pool(2, kPoolAbsMask);
        a.vandpd(1, ah, 2);
        a.vandpd(0, 0, 2);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_SQRT: {
        int ah = 1;
        load_arg(in.a, 0, 1, ah);
        a.vsqrtpd(1, ah);
        a.vsqrtpd(0, 0);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_FLOOR:
      case OP_CEIL:
      case OP_TRUNC: {
        const std::uint8_t rm = round_mode(in.op);
        int ah = 1;
        load_arg(in.a, 0, 1, ah);
        a.vroundpd(1, ah, rm);
        a.vroundpd(0, 0, rm);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_MIN:
      case OP_MAX: {
        int ah = 1;
        int bh = 3;
        load_arg(in.a, 0, 1, ah);
        load_arg(in.b, 2, 3, bh);
        a.vcmppd(4, 0, 2, kCmpUnordered);
        a.vcmppd(5, ah, bh, kCmpUnordered);
        emit_arith(a, in.op, true, 1, ah, bh);
        emit_arith(a, in.op, true, 0, 0, 2);
        a.vbroadcastsd_pool(6, kPoolNaN);
        a.vblendvpd(0, 0, 6, 4);
        a.vblendvpd(1, 1, 6, 5);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_LT:
      case OP_LE:
      case OP_GT:
      case OP_GE:
      case OP_EQ:
      case OP_NE: {
        const std::uint8_t pred = cmp_pred(in.op);
        int ah = 1;
        int bh = 3;
        load_arg(in.a, 0, 1, ah);
        load_arg(in.b, 2, 3, bh);
        a.vcmppd(4, 0, 2, kCmpUnordered);
        a.vcmppd(5, ah, bh, kCmpUnordered);
        a.vcmppd(1, ah, bh, pred);
        a.vcmppd(0, 0, 2, pred);
        a.vbroadcastsd_pool(6, kPoolOne);
        a.vandpd(0, 0, 6);
        a.vandpd(1, 1, 6);
        a.vbroadcastsd_pool(7, kPoolNaN);
        a.vblendvpd(0, 0, 7, 4);
        a.vblendvpd(1, 1, 7, 5);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_NOT: {
        int ah = 1;
        load_arg(in.a, 0, 1, ah);
        a.vbroadcastsd_pool(2, kPoolZero);
        a.vcmppd(4, 0, 0, kCmpUnordered);
        a.vcmppd(5, ah, ah, kCmpUnordered);
        a.vcmppd(1, ah, 2, kCmpEqual);
        a.vcmppd(0, 0, 2, kCmpEqual);
        a.vbroadcastsd_pool(6, kPoolOne);
        a.vandpd(0, 0, 6);
        a.vandpd(1, 1, 6);
        a.vbroadcastsd_pool(7, kPoolNaN);
        a.vblendvpd(0, 0, 7, 4);
        a.vblendvpd(1, 1, 7, 5);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_AND:
      case OP_OR: {
        const LogicRule rule = logic_rule(in.op);
        const int decided = rule.decided == kPoolZero ? 8 : 9;
        const int neutral = rule.neutral == kPoolZero ? 8 : 9;
        int ah = 1;
        int bh = 3;
        load_arg(in.a, 0, 1, ah);
        load_arg(in.b, 2, 3, bh);
        a.vbroadcastsd_pool(8, kPoolZero);
        a.vcmppd(4, 0, 8, rule.decides);
        a.vcmppd(5, ah, 8, rule.decides);
        a.vcmppd(6, 2, 8, rule.decides);
        a.vcmppd(7, bh, 8, rule.decides);
        a.vorpd(4, 4, 6);
        a.vorpd(5, 5, 7);
        a.vcmppd(6, 0, 2, kCmpUnordered);
        a.vcmppd(7, ah, bh, kCmpUnordered);
        a.vbroadcastsd_pool(9, kPoolOne);
        a.vbroadcastsd_pool(10, kPoolNaN);
        a.vblendvpd(0, neutral, 10, 6);
        a.vblendvpd(1, neutral, 10, 7);
        a.vblendvpd(0, 0, decided, 4);
        a.vblendvpd(1, 1, decided, 5);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_IFELSE: {
        int ah = 1;
        int bh = 3;
        int ch = 5;
        load_arg(in.a, 0, 1, ah);
        load_arg(in.b, 2, 3, bh);
        load_arg(in.c, 4, 5, ch);
        a.vbroadcastsd_pool(8, kPoolZero);
        a.vcmppd(6, 0, 8, kCmpNotEqual);
        a.vcmppd(7, ah, 8, kCmpNotEqual);
        a.vblendvpd(5, ch, bh, 7);
        a.vblendvpd(4, 4, 2, 6);
        a.vcmppd(6, 0, 0, kCmpUnordered);
        a.vcmppd(7, ah, ah, kCmpUnordered);
        a.vbroadcastsd_pool(9, kPoolNaN);
        a.vblendvpd(0, 4, 9, 6);
        a.vblendvpd(1, 5, 9, 7);
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_EXP:
      case OP_TANH: {
        int ah = 1;
        load_arg(in.a, 0, 1, ah);
        if (ah == 0)
          a.vmovapd_yy(1, 0);
        (in.op == OP_EXP ? calls.sub8_exp : calls.sub8_tanh).push_back(a.call_rel32());
        store_dual(in.dst, 0, 1);
        break;
      }
      case OP_EXPM1:
      case OP_LOG:
      case OP_LOG1P:
      case OP_SIN:
      case OP_COS: {
        const int si = sub_unary_index(in.op);
        for (int half = 0; half < 2; ++half) {
          a.vmovapd_ym(kTmp0, kRsp, dual_off(in.a, half));
          calls.sub4[si].push_back(a.call_rel32());
          a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp0);
        }
        break;
      }
      case OP_POW:
      case OP_MOD:
      case OP_IDIV:
        for (int half = 0; half < 2; ++half) {
          emit_binary_call(a, in.op, true, dual_off(in.a, half), dual_off(in.b, half),
                           dual_off(in.dst, half));
        }
        break;
      case OP_DOT_SPAN: {
        const DotSpan& ds = prog.vec_dots[in.a];
        const int tile_n = dot_tile_size(prog, i);
        const std::size_t K = ds.args.size();
        // Initialize lo accumulators (ymm0..tile_n-1) and hi accumulators (ymm4..4+tile_n-1).
        for (int m = 0; m < tile_n; ++m) {
          emit_dot_init(a, prog.vec_dots[prog.loop[i + m].a], m);
          a.vmovapd_yy(4 + m, m);
        }
        emit_par_base(a, ds.par_idx, kRax);

        // Partition 0..K into maximal runs with constant physical slot stride and
        // uniform weight stride across all outputs in the tile. Runs of length >= 6
        // emit a compact 2x-unrolled hardware loop (staying inside the uOp cache);
        // short edge elements (e.g. a reused register slot) emit inline.
        static constexpr int w_regs[4] = {kRcx, kRdx, kR8, kR9};
        std::size_t j0 = 0;
        while (j0 < K) {
          std::size_t run_end = j0 + 1;
          int arg_step = 0;
          int w_step = 0;
          if (j0 + 2 <= K) {
            arg_step = prog.vec_phys[ds.args[j0 + 1]] - prog.vec_phys[ds.args[j0]];
            w_step = ds.offsets[j0 + 1] - ds.offsets[j0];
            bool ok_step = true;
            for (int m = 1; m < tile_n; ++m) {
              const DotSpan& dm = prog.vec_dots[prog.loop[i + m].a];
              if (dm.offsets[j0 + 1] - dm.offsets[j0] != w_step) {
                ok_step = false;
                break;
              }
            }
            if (ok_step) {
              run_end = j0 + 2;
              while (run_end < K) {
                if (prog.vec_phys[ds.args[run_end]] - prog.vec_phys[ds.args[run_end - 1]] !=
                    arg_step) {
                  break;
                }
                bool ok_m = true;
                for (int m = 0; m < tile_n; ++m) {
                  const DotSpan& dm = prog.vec_dots[prog.loop[i + m].a];
                  if (dm.offsets[run_end] - dm.offsets[run_end - 1] != w_step) {
                    ok_m = false;
                    break;
                  }
                }
                if (!ok_m)
                  break;
                ++run_end;
              }
            }
          }

          const std::size_t run_len = run_end - j0;
          if (run_len >= 6) {
            for (int m = 0; m < tile_n; ++m) {
              const DotSpan& dm = prog.vec_dots[prog.loop[i + m].a];
              a.lea(w_regs[m], kRax, dm.offsets[j0] * 8);
            }
            a.lea(kR10, kRsp, dual_off(ds.args[j0], 0));
            const std::int32_t x_bytes = arg_step * 64;
            const std::int32_t w_bytes = w_step * 8;
            const std::size_t pairs = run_len / 2;
            a.mov_imm32(kR11, static_cast<std::int32_t>(pairs));

            const std::size_t lp = a.pos();
            for (int u = 0; u < 2; ++u) {
              const std::int32_t xo = u * x_bytes;
              const std::int32_t wo = u * w_bytes;
              a.vmovapd_ym(8, kR10, xo);
              a.vmovapd_ym(9, kR10, xo + 32);
              for (int m = 0; m < tile_n; ++m) {
                a.vbroadcastsd_m(10 + m, w_regs[m], wo);
                a.vfmadd231pd(m, 8, 10 + m);
                a.vfmadd231pd(4 + m, 9, 10 + m);
              }
            }
            a.add_ri(kR10, 2 * x_bytes);
            for (int m = 0; m < tile_n; ++m)
              a.add_ri(w_regs[m], 2 * w_bytes);
            a.dec_r(kR11);
            a.patch_rel32(a.jnz_rel32(), lp);

            if ((run_len & 1u) != 0) {
              a.vmovapd_ym(8, kR10, 0);
              a.vmovapd_ym(9, kR10, 32);
              for (int m = 0; m < tile_n; ++m) {
                a.vbroadcastsd_m(10 + m, w_regs[m], 0);
                a.vfmadd231pd(m, 8, 10 + m);
                a.vfmadd231pd(4 + m, 9, 10 + m);
              }
            }
            j0 = run_end;
          } else {
            load_dual(ds.args[j0], 8, 9);
            for (int m = 0; m < tile_n; ++m) {
              const DotSpan& dm = prog.vec_dots[prog.loop[i + m].a];
              a.vbroadcastsd_m(10 + m, kRax, dm.offsets[j0] * 8);
              a.vfmadd231pd(m, 8, 10 + m);
              a.vfmadd231pd(4 + m, 9, 10 + m);
            }
            ++j0;
          }
        }

        for (int m = 0; m < tile_n; ++m) {
          store_dual(prog.loop[i + m].dst, m, 4 + m);
        }
        i += tile_n - 1;
        break;
      }
      case OP_LOOKUP:
      case OP_INTERP:
      case OP_FIND_INTERVAL: {
        const TableSpan& ts = prog.tables[in.b];
        const bool use_call = (in.op == OP_FIND_INTERVAL) || (in.op == OP_INTERP && ts.len < 0);
        if (use_call) {
          for (int half = 0; half < 2; ++half) {
            emit_table_call(a, prog, in, true, dual_off(in.a, half), dual_off(in.dst, half));
          }
          break;
        }
        if (ts.len != 0) {
          emit_par_base(a, ts.par_idx, kArg1);
          if (ts.par_offset != 0)
            a.add_ri(kArg1, ts.par_offset * 8);
        }
        for (int half = 0; half < 2; ++half) {
          a.vmovapd_ym(kTmp0, kRsp, dual_off(in.a, half));
          emit_inline_table4(a, prog, in, kTmp0);
          a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp2);
        }
        break;
      }
      case OP_STAGE_TIME:
        if (!prog.points_mode)
          return false;
        emit_par_base(a, in.a, kR11);
        a.lea(kArg1, kR11, 8);
        for (int half = 0; half < 2; ++half) {
          emit_inline_stage_load4(a, kArg1, kR11, 0, kR14, half * 32);
          a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp2);
        }
        break;
      case OP_STAGE_DUR:
        emit_par_base(a, in.a, kR11);
        a.lea(kArg1, kR11, 8);
        for (int half = 0; half < 2; ++half) {
          emit_inline_stage_load4(a, kArg1, kR11, 0, kR12, half * 32);
          a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp2);
        }
        break;
      case OP_STAGE_SCALAR:
        for (int half = 0; half < 2; ++half) {
          if (!emit_stage_inputs(a, prog, in, half))
            return false;
          emit_stage_call(a, prog, in, dual_off(in.dst, half));
        }
        break;
      case OP_STAGE_ROW:
        for (int half = 0; half < 2; ++half) {
          if (!prog.points_mode) {
            emit_inline_stage_row4(a, in, half);
            a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp2);
          } else {
            emit_stage_inputs(a, prog, in, half);
            emit_stage_call(a, prog, in, kResOff);
            a.vmovapd_ym(kTmp0, kRsp, kResOff);
            a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp0);
          }
        }
        break;
      default:
        return false;
    }
  }

  // Store 8-wide result(s) to [kR13] (+ m * out_stride_bytes when multi_output).
  const int n_outs = static_cast<int>(prog.result_slots.size());
  if (!multi_output) {
    load_dual(prog.result_slot, 0, 1);
    a.vmovupd_my(kR13, 0, 0);
    a.vmovupd_my(kR13, 32, 1);
  } else {
    a.mov_rr(kR10, kR13);
    a.mov_rm(kR11, kRsp, kOutStrideOff);
    for (int m = 0; m < n_outs; ++m) {
      if (prog.result_is_vecs[m]) {
        load_dual(prog.result_slots[m], 0, 1);
        a.vmovupd_my(kR10, 0, 0);
        a.vmovupd_my(kR10, 32, 1);
      } else {
        a.vbroadcastsd_m(0, kRsp, scalar_off(prog.result_slots[m]));
        a.vmovupd_my(kR10, 0, 0);
        a.vmovupd_my(kR10, 32, 0);
      }
      if (m + 1 < n_outs)
        a.add_rr(kR10, kR11);
    }
  }

  a.add_ri(kR12, 64);
  a.add_ri(kR13, 64);
  if (prog.points_mode)
    a.add_ri(kR14, 64);
  a.sub_ri(kRbx, 8);
  a.cmp_ri8(kRbx, 8);
  a.patch_rel32(a.jcc_rel32(0x8D), dual_body);  // JGE dual_body

  a.patch_rel32(j_skip_dual, a.pos());
  return true;
}

}  // namespace x64
}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_HAVE_X86_64_JIT

#if SMKOV_HAVE_X86_64_JIT

namespace smkov {
namespace jit {
namespace x64 {

// Restore what the prologue of emit_function() saved, in reverse order: the
// upper YMM state, XMM6-15 on Windows, the stack pointer and the callee-saved
// registers; then return.
inline void emit_epilogue(Asm& a) {
  a.vzeroupper();
  if (kWin64) {
    for (int r = 6; r <= 15; ++r)
      a.vmovapd_xm(r, kRsp, kWinXmmOff + (r - 6) * 16);
  }
  a.lea(kRsp, kRbp, kWin64 ? -56 : -40);
  if (kWin64) {
    a.pop(kRsi);
    a.pop(kRdi);
  }
  a.pop(kR15);
  a.pop(kR14);
  a.pop(kR13);
  a.pop(kR12);
  a.pop(kRbx);
  a.pop(kRbp);
  a.ret();
}

// Emit one complete function (either sm_row_fn or sm_points_fn) into `a`
// together with its constant pool. Returns false if the program uses an
// unsupported table shape (dynamic expression tables fall back cleanly).
inline bool emit_function(Asm& a, const IrProgram& prog, bool multi_output = false) {
  if (!prog.ok || prog.result_slots.empty())
    return false;
  if (multi_output && prog.points_mode)
    return false;
  // Require contiguous parameter spans for lookup/interp in JIT (arbitrary
  // computed tables fall back to the portable SIMD evaluator).
  for (const auto& ts : prog.tables) {
    if (ts.par_idx < 0)
      return false;
  }
  const std::size_t fixup_start = a.pool_fixups.size();
  auto emit_pool_and_patch = [&]() -> bool {
    a.align(32, 0x00);
    const std::size_t pool_start = a.pos();
    namespace fm = smkov::math::detail;
#define SM_JIT_POOL_VALUE(name, value) PoolValue(value),
    static const PoolValue fixed[] = {SM_JIT_POOL(SM_JIT_POOL_VALUE)};
#undef SM_JIT_POOL_VALUE
    for (const PoolValue& v : fixed)
      a.u64(v.bits);
    for (double c : prog.consts)
      a.u64(PoolValue(c).bits);
    for (const TableSpan& ts : prog.tables)
      a.u64(PoolValue(static_cast<double>(std::max(0, ts.len - 1))).bits);
    if (a.overflow || a.buf.size() > Asm::kMaxCodeBytes)
      return false;
    for (std::size_t fi = fixup_start; fi < a.pool_fixups.size(); ++fi) {
      const auto& fx = a.pool_fixups[fi];
      const std::size_t target = pool_start + static_cast<std::size_t>(fx.pool_index) * 8;
      const std::ptrdiff_t disp =
          static_cast<std::ptrdiff_t>(target) - static_cast<std::ptrdiff_t>(fx.next_ip);
      if (disp < std::numeric_limits<std::int32_t>::min() ||
          disp > std::numeric_limits<std::int32_t>::max()) {
        return false;
      }
      a.patch_i32(fx.disp_pos, static_cast<std::int32_t>(disp));
    }
    return true;
  };
  const int n_outs = static_cast<int>(prog.result_slots.size());
  bool any_vec_out = false;
  for (int m = 0; m < n_outs; ++m) {
    if (prog.result_is_vecs[m])
      any_vec_out = true;
  }

  // ---- Stack frame layout (kRsp is 32-byte aligned after prologue) ----
  // [rsp + 0   .. 31 ] : Win64 shadow space (32B)
  // [rsp + 32  .. 63 ] : arg0_buf (4 doubles, 32B aligned)
  // [rsp + 64  .. 95 ] : arg1_buf (4 doubles, 32B aligned)
  // [rsp + 96  .. 127] : res_buf  (4 doubles, 32B aligned)
  // [rsp + 128 .. 159] : db_buf   (4 doubles, tail d padding)
  // [rsp + 160 .. 191] : tb_buf   (4 doubles, tail t padding)
  // [rsp + 192 .. 223] : ob_buf   (4 doubles, single-output tail staging)
  // [rsp + 224 .. 287] : frame scalars:
  //   +224: t_scalar (double) / t_vec_ptr (points_mode)
  //   +232: out_tail_ptr
  //   +240: tail_n
  //   +248: x_ptr (const double*)
  //   +256: active out_stride_bytes (multi_output)
  //   +264: original out_stride_bytes (multi_output)
  // [rsp + 288 .. 447] : Win64 saved XMM6..XMM15 (10 * 16 = 160B)
  // [rsp + 448 .. 863] : call_save area for YMM0..YMM12 (13 * 32 = 416B, 32B aligned!)
  // [rsp + 864 ..    ] : scalar slots (n_scalar * 8, rounded up to 32B)
  // [rsp + spill_off ] : vector spill slots (max(0, max_live_vec - 13) * 32)
  // [rsp + ob_base   ] : multi-output tail staging (n_outs * 32 when multi_output)
  // [rsp + dual_base ] : 8-wide dual-vector L1 slots (max_live_vec * 64 when use_dual)
  int unary_counts[kNumSubUnary] = {};
  int dot_wide_count = 0;
  int heavy_unary_count = 0;
  for (const auto& in : prog.loop) {
    const int si = sub_unary_index(in.op);
    if (si >= 0) {
      ++unary_counts[si];
      ++heavy_unary_count;
    } else if (in.op == OP_DOT_SPAN && prog.vec_dots[in.a].args.size() >= 4) {
      ++dot_wide_count;
    }
  }

  const std::int32_t scalar_bytes = ((prog.n_scalar * 8) + 31) & ~31;
  const std::int32_t n_spills = std::max(0, prog.max_live_vec - kNumAllocYmm);
  const std::int32_t spill_base = kScalarBase + scalar_bytes;
  const std::int32_t ob_base = spill_base + n_spills * 32;
  const std::int32_t dual_base = ob_base + (multi_output ? n_outs * 32 : 0);
  const bool want_dual = any_vec_out && prog.max_live_vec > 0 &&
                         (dot_wide_count >= 2 || (prog.max_live_vec > kNumAllocYmm &&
                                                  (dot_wide_count >= 1 || heavy_unary_count >= 4)));
  const std::int32_t dual_bytes = want_dual ? prog.max_live_vec * 64 : 0;
  const bool use_dual = want_dual && (dual_base + dual_bytes <= 128 * 1024);
  const std::int32_t frame_size = dual_base + (use_dual ? dual_bytes : 0);
  // Cap stack frame to 128 KB so Windows stack probing (__chkstk) is never needed.
  if (frame_size > 128 * 1024)
    return false;
  if (prog.x_batch_mode && prog.n_data + 2 > 4096)
    return false;
  SubCallSites sub_calls;

  auto spill_off = [&](int phys) -> std::int32_t {
    return spill_base + (phys - kNumAllocYmm) * 32;
  };

  // ---- Function prologue ----
  a.push(kRbp);
  a.mov_rr(kRbp, kRsp);
  a.push(kRbx);
  a.push(kR12);
  a.push(kR13);
  a.push(kR14);
  a.push(kR15);
  if (kWin64) {
    a.push(kRdi);
    a.push(kRsi);
  }
  // Align kRsp to 32 bytes and allocate frame.
  a.and_ri8(kRsp, -32);
  // On Windows, touch stack every 4096 bytes if frame_size >= 4096 to satisfy
  // stack guard page probing without calling __chkstk.
  if (kWin64 && frame_size >= 4096) {
    std::int32_t rem = frame_size;
    while (rem > 4096) {
      a.sub_ri(kRsp, 4096);
      a.mov_mr(kRsp, 0, kRax);  // probe guard page
      rem -= 4096;
    }
    a.sub_ri(kRsp, rem);
  } else {
    a.sub_ri(kRsp, frame_size);
  }
  if (kWin64) {
    for (int r = 6; r <= 15; ++r) {
      a.vmovapd_mx(kRsp, kWinXmmOff + (r - 6) * 16, r);
    }
  }

  // ---- Capture arguments into callee-saved GPRs ----
  // row_fn(double t, const double* d, int n, const double* x, const double* par, double* out)
  // points_fn(const double* t, const double* d, int n, const double* x, const double* par, double* out)
  if (kWin64) {
    // At entry [kRbp+0]=old_rbp, [kRbp+8]=ret, [kRbp+16..47]=shadow, [kRbp+48]=arg4(par), [kRbp+56]=arg5(out).
    if (prog.points_mode) {
      a.mov_mr(kRsp, kTArgOff, kRcx);  // t_vec
    } else {
      a.vmovsd_mx(kRsp, kTArgOff, 0);  // t_scalar (XMM0)
    }
    a.mov_rr(kR12, kRdx);      // d
    a.movsxd_rr(kRbx, kR8);    // n
    a.mov_rr(kR14, kR9);       // x
    a.mov_rm(kR15, kRbp, 48);  // par
    a.mov_rm(kR13, kRbp, 56);  // out
    if (multi_output) {
      a.mov_rm(kRax, kRbp, 64);  // out_stride (int)
      a.movsxd_rr(kRax, kRax);
      a.shl_ri8(kRax, 3);  // out_stride * 8 bytes
      a.mov_mr(kRsp, kOutStrideOff, kRax);
      a.mov_mr(kRsp, kOrigStrideOff, kRax);
    }
  } else {
    if (prog.points_mode) {
      // SysV: kRdi=t, kRsi=d, kRdx=n, kRcx=x, kR8=par, kR9=out
      a.mov_mr(kRsp, kTArgOff, kRdi);
      a.mov_rr(kR12, kRsi);
      a.movsxd_rr(kRbx, kRdx);
      a.mov_rr(kR14, kRcx);
      a.mov_rr(kR15, kR8);
      a.mov_rr(kR13, kR9);
    } else {
      // SysV: XMM0=t, kRdi=d, kRsi=n, kRdx=x, kRcx=par, kR8=out, kR9=out_stride
      a.vmovsd_mx(kRsp, kTArgOff, 0);
      a.mov_rr(kR12, kRdi);
      a.movsxd_rr(kRbx, kRsi);
      a.mov_rr(kR14, kRdx);
      a.mov_rr(kR15, kRcx);
      a.mov_rr(kR13, kR8);
      if (multi_output) {
        a.movsxd_rr(kRax, kR9);
        a.shl_ri8(kRax, 3);
        a.mov_mr(kRsp, kOutStrideOff, kRax);
        a.mov_mr(kRsp, kOrigStrideOff, kRax);
      }
    }
  }
  a.mov_mr(kRsp, kXArgOff, kR14);

  // Early exit if n <= 0.
  a.cmp_ri8(kRbx, 0);
  const std::size_t j_empty = a.jle_rel32();

  // ---- Prologue IR (scalar hoisted ops) ----
  // Every scalar slot lives in [rsp + scalar_off(s)]; prologue runs once per row.
  for (const auto& in : prog.prologue) {
    switch (in.op) {
      case OP_CONST:
        a.vmovsd_pool(0, kPoolFixed + in.a);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_T:
        a.vmovsd_xm(0, kRsp, kTArgOff);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_DATA:
        a.vmovsd_xm(0, kR14, in.a * 8);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_PARAM:
        emit_par_base(a, in.a, kRax);
        a.vmovsd_xm(0, kRax, in.b * 8);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_ADD:
      case OP_SUB:
      case OP_MUL:
      case OP_DIV:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_xm(1, kRsp, scalar_off(in.b));
        emit_arith(a, in.op, false, 0, 0, 1);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_FMA:
      case OP_FMS:
      case OP_FNMA:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_xm(1, kRsp, scalar_off(in.b));
        a.vmovsd_xm(2, kRsp, scalar_off(in.c));
        emit_fma213(a, in.op, false, 0, 1, 2);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_NEG:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_pool(1, kPoolSignBit);
        a.vxorpd_x(0, 0, 1);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_ABS:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_pool(1, kPoolAbsMask);
        a.vandpd_x(0, 0, 1);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_SQRT:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vsqrtsd(0, 0);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_FLOOR:
      case OP_CEIL:
      case OP_TRUNC:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vroundsd(0, 0, round_mode(in.op));
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      case OP_MIN:
      case OP_MAX:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_xm(1, kRsp, scalar_off(in.b));
        a.vcmpsd(2, 0, 1, kCmpUnordered);
        emit_arith(a, in.op, false, 3, 0, 1);
        a.vmovsd_pool(4, kPoolNaN);
        a.vblendvpd_x(3, 3, 4, 2);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 3);
        break;
      case OP_LT:
      case OP_LE:
      case OP_GT:
      case OP_GE:
      case OP_EQ:
      case OP_NE:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_xm(1, kRsp, scalar_off(in.b));
        a.vcmpsd(2, 0, 1, kCmpUnordered);
        a.vcmpsd(3, 0, 1, cmp_pred(in.op));
        a.vmovsd_pool(4, kPoolOne);
        a.vandpd_x(3, 3, 4);
        a.vmovsd_pool(4, kPoolNaN);
        a.vblendvpd_x(3, 3, 4, 2);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 3);
        break;
      case OP_NOT:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_pool(1, kPoolZero);
        a.vcmpsd(2, 0, 0, kCmpUnordered);
        a.vcmpsd(3, 0, 1, kCmpEqual);
        a.vmovsd_pool(4, kPoolOne);
        a.vandpd_x(3, 3, 4);
        a.vmovsd_pool(4, kPoolNaN);
        a.vblendvpd_x(3, 3, 4, 2);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 3);
        break;
      case OP_AND:
      case OP_OR: {
        const LogicRule rule = logic_rule(in.op);
        const int decided = rule.decided == kPoolZero ? 2 : 5;
        const int neutral = rule.neutral == kPoolZero ? 2 : 5;
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_xm(1, kRsp, scalar_off(in.b));
        a.vmovsd_pool(2, kPoolZero);
        a.vcmpsd(3, 0, 2, rule.decides);
        a.vcmpsd(4, 1, 2, rule.decides);
        a.vorpd_x(3, 3, 4);
        a.vcmpsd(4, 0, 1, kCmpUnordered);
        a.vmovsd_pool(5, kPoolOne);
        a.vmovsd_pool(6, kPoolNaN);
        a.vblendvpd_x(0, neutral, 6, 4);
        a.vblendvpd_x(0, 0, decided, 3);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      }
      case OP_IFELSE:
        a.vmovsd_xm(0, kRsp, scalar_off(in.a));
        a.vmovsd_xm(1, kRsp, scalar_off(in.b));
        a.vmovsd_xm(2, kRsp, scalar_off(in.c));
        a.vmovsd_pool(3, kPoolZero);
        a.vcmpsd(4, 0, 0, kCmpUnordered);  // isnan(test)
        a.vcmpsd(5, 0, 3, kCmpNotEqual);   // test != 0 (ordered)
        a.vblendvpd_x(2, 2, 1, 5);
        a.vmovsd_pool(3, kPoolNaN);
        a.vblendvpd_x(2, 2, 3, 4);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 2);
        break;
      case OP_EXP:
      case OP_EXPM1:
      case OP_LOG:
      case OP_LOG1P:
      case OP_SIN:
      case OP_COS:
      case OP_TANH: {
        a.lea(kArg0, kRsp, scalar_off(in.a));
        a.lea(kArg1, kRsp, scalar_off(in.dst));
        emit_call(a, unary_helper_addr(in.op, false));
        break;
      }
      case OP_POW:
      case OP_MOD:
      case OP_IDIV:
        emit_binary_call(a, in.op, false, scalar_off(in.a), scalar_off(in.b), scalar_off(in.dst));
        break;
      case OP_DOT_SPAN: {
        const DotSpan& ds = prog.scalar_dots[in.a];
        emit_par_base(a, ds.par_idx, kRax);
        if (ds.init_slot >= 0)
          a.vmovsd_xm(0, kRsp, scalar_off(ds.init_slot));
        else
          a.vmovsd_pool(0, kPoolZero);
        for (std::size_t j = 0; j < ds.args.size(); ++j) {
          a.vmovsd_xm(1, kRsp, scalar_off(ds.args[j]));
          a.vmovsd_xm(2, kRax, ds.offsets[j] * 8);
          a.vfmadd231sd(0, 1, 2);
        }
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      }
      case OP_TABLE_LEN: {
        a.vmovsd_xm(0, kR15, (in.a + 1) * 8);
        a.vmovsd_xm(1, kR15, in.a * 8);
        a.vsubsd(0, 0, 1);
        a.vmovsd_mx(kRsp, scalar_off(in.dst), 0);
        break;
      }
      case OP_LOOKUP:
      case OP_INTERP:
      case OP_FIND_INTERVAL:
        emit_table_call(a, prog, in, false, scalar_off(in.a), scalar_off(in.dst));
        break;
      case OP_STAGE_TIME: {
        emit_par_base(a, in.a, kArg1);
        a.lea(kArg0, kRsp, kTArgOff);
        a.lea(kArg2, kRsp, scalar_off(in.dst));
        emit_call(a, fn_addr(&detail::jit_stage_time_1));
        break;
      }
      case OP_STAGE_SCALAR: {
        emit_par_base(a, in.a, kArg2);
        a.lea(kArg0, kRsp, kTArgOff);
        a.lea(kArg1, kR14, in.b * 8);
        a.lea(kArg3, kRsp, scalar_off(in.dst));
        emit_call(a, fn_addr(&detail::jit_stage_scalar_1));
        break;
      }
      default:
        return false;
    }
  }

  // ---- Scalar-only result(s): broadcast scalar result across out[0..n) ----
  if (!any_vec_out) {
    for (int m = 0; m < n_outs; ++m) {
      a.mov_rr(kR10, kR13);
      a.mov_rr(kR11, kRbx);
      a.vbroadcastsd_m(0, kRsp, scalar_off(prog.result_slots[m]));
      const std::size_t fill4 = a.pos();
      a.cmp_ri8(kR11, 4);
      const std::size_t j_fill_tail = a.jl_rel32();
      a.vmovupd_my(kR10, 0, 0);
      a.add_ri(kR10, 32);
      a.sub_ri(kR11, 4);
      a.patch_rel32(a.jmp_rel32(), fill4);

      const std::size_t fill_tail = a.pos();
      a.patch_rel32(j_fill_tail, fill_tail);
      a.test_rr(kR11, kR11);
      const std::size_t j_fill_done = a.jz_rel32();
      a.vmovsd_mx(kR10, 0, 0);
      a.add_ri(kR10, 8);
      a.sub_ri(kR11, 1);
      a.patch_rel32(a.jmp_rel32(), fill_tail);

      const std::size_t fill_next = a.pos();
      a.patch_rel32(j_fill_done, fill_next);
      if (multi_output && m + 1 < n_outs) {
        a.mov_rm(kRax, kRsp, kOutStrideOff);
        a.add_rr(kR13, kRax);
      }
    }

    const std::size_t ep_scalar = a.pos();
    a.patch_rel32(j_empty, ep_scalar);
    emit_epilogue(a);

    // Emit constant pool and patch fixups.
    return emit_pool_and_patch();
  }

  // ---- Vector loop setup (kR14 now free in prologue -> holds t_vec in points_mode) ----
  if (prog.points_mode) {
    a.mov_rm(kR14, kRsp, kTArgOff);
  }

  // Compute physical-register live bitmask (bits 0..12) after each loop inst
  // so C helper calls save/restore only live YMM registers.
  const int nloop = static_cast<int>(prog.loop.size());
  std::vector<std::uint16_t> live_after(static_cast<std::size_t>(nloop), 0);
  {
    // Build def index per virtual vector slot.
    std::vector<int> def_at(static_cast<std::size_t>(prog.n_vec), -1);
    for (int i = 0; i < nloop; ++i) {
      if (prog.loop[i].dst >= 0)
        def_at[prog.loop[i].dst] = i;
    }
    for (int i = 0; i < nloop; ++i) {
      std::uint16_t mask = 0;
      for (int v = 0; v < prog.n_vec; ++v) {
        const int p = prog.vec_phys[v];
        if (p >= 0 && p < kNumAllocYmm && def_at[v] >= 0 && def_at[v] < i &&
            prog.vec_last_use[v] > i) {
          mask |= static_cast<std::uint16_t>(1u << p);
        }
      }
      live_after[i] = mask;
    }
  }

  // Helpers to load/store virtual vector slots (register-resident if phys < 13, else spilled).
  auto load_vec = [&](int vslot, int scratch_reg) -> int {
    const int p = prog.vec_phys[vslot];
    if (p < kNumAllocYmm)
      return p;
    a.vmovapd_ym(scratch_reg, kRsp, spill_off(p));
    return scratch_reg;
  };
  auto dst_reg_for = [&](int vslot) -> int {
    const int p = prog.vec_phys[vslot];
    return p < kNumAllocYmm ? p : kTmp0;
  };
  auto commit_dst = [&](int vslot, int reg) {
    const int p = prog.vec_phys[vslot];
    if (p >= kNumAllocYmm)
      a.vmovapd_my(kRsp, spill_off(p), reg);
    else if (reg != p)
      a.vmovapd_yy(p, reg);
  };
  auto save_live = [&](std::uint16_t mask) {
    for (int p = 0; p < kNumAllocYmm; ++p) {
      if (mask & (1u << p))
        a.vmovapd_my(kRsp, kCallSaveOff + p * 32, p);
    }
  };
  auto restore_live = [&](std::uint16_t mask) {
    for (int p = 0; p < kNumAllocYmm; ++p) {
      if (mask & (1u << p))
        a.vmovapd_ym(p, kRsp, kCallSaveOff + p * 32);
    }
  };

  // Emit 8-wide dual-vector fast loop (kRbx >= 8) before falling through to
  // the 4-wide remainder and padded tail pass.
  if (use_dual) {
    if (!emit_dual_loop(a, prog, multi_output, dual_base, sub_calls))
      return false;
  }

  // Check if n < 4 right away (go straight to tail setup).
  a.cmp_ri8(kRbx, 4);
  const std::size_t j_initial_tail = a.jl_rel32();

  // ---- Vector body (executed for every full 4-wide pack AND once for padded tail) ----
  const std::size_t vec_body = a.pos();
  for (int i = 0; i < nloop; ++i) {
    const Inst& in = prog.loop[i];
    const int dr = dst_reg_for(in.dst);
    switch (in.op) {
      case OP_D:
        a.vmovupd_ym(dr, kR12, 0);
        commit_dst(in.dst, dr);
        break;
      case OP_T:
        a.vmovupd_ym(dr, kR14, 0);
        commit_dst(in.dst, dr);
        break;
      case OP_DATA:
        a.vmovupd_ym(dr, kR12, in.a * kXBatchTile * 8);
        commit_dst(in.dst, dr);
        break;
      case OP_BROADCAST:
        a.vbroadcastsd_m(dr, kRsp, scalar_off(in.a));
        commit_dst(in.dst, dr);
        break;
      case OP_ADD:
      case OP_SUB:
      case OP_MUL:
      case OP_DIV: {
        const int ra = load_vec(in.a, kTmp0);
        const int rb = load_vec(in.b, kTmp1);
        emit_arith(a, in.op, true, dr, ra, rb);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_FMA:
      case OP_FMS:
      case OP_FNMA: {
        // dr is either an allocated reg 0..12 (disjoint from live inputs) or kTmp0.
        // Load operands into disjoint registers before destructive vfmadd213pd.
        const int ra = load_vec(in.a, kTmp0);
        const int rb = load_vec(in.b, kTmp1);
        const int rc = load_vec(in.c, kTmp2);
        a.vmovapd_yy(dr, ra);
        emit_fma213(a, in.op, true, dr, rb, rc);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_NEG: {
        const int ra = load_vec(in.a, kTmp0);
        a.vbroadcastsd_pool(kTmp1, kPoolSignBit);
        a.vxorpd(dr, ra, kTmp1);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_ABS: {
        const int ra = load_vec(in.a, kTmp0);
        a.vbroadcastsd_pool(kTmp1, kPoolAbsMask);
        a.vandpd(dr, ra, kTmp1);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_SQRT: {
        const int ra = load_vec(in.a, kTmp0);
        a.vsqrtpd(dr, ra);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_FLOOR:
      case OP_CEIL:
      case OP_TRUNC: {
        const int ra = load_vec(in.a, kTmp0);
        a.vroundpd(dr, ra, round_mode(in.op));
        commit_dst(in.dst, dr);
        break;
      }
      case OP_MIN:
      case OP_MAX: {
        const int ra = load_vec(in.a, kTmp0);
        const int rb = load_vec(in.b, kTmp1);
        a.vcmppd(kTmp2, ra, rb, kCmpUnordered);
        emit_arith(a, in.op, true, kTmp0, ra, rb);
        a.vbroadcastsd_pool(kTmp1, kPoolNaN);
        a.vblendvpd(dr, kTmp0, kTmp1, kTmp2);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_LT:
      case OP_LE:
      case OP_GT:
      case OP_GE:
      case OP_EQ:
      case OP_NE: {
        const int ra = load_vec(in.a, kTmp0);
        const int rb = load_vec(in.b, kTmp1);
        a.vcmppd(kTmp2, ra, rb, kCmpUnordered);
        a.vcmppd(kTmp0, ra, rb, cmp_pred(in.op));  // ok mask
        a.vbroadcastsd_pool(kTmp1, kPoolOne);
        a.vandpd(kTmp0, kTmp0, kTmp1);
        a.vbroadcastsd_pool(kTmp1, kPoolNaN);
        a.vblendvpd(dr, kTmp0, kTmp1, kTmp2);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_NOT: {
        const int ra = load_vec(in.a, kTmp0);
        a.vbroadcastsd_pool(kTmp1, kPoolZero);
        a.vcmppd(kTmp2, ra, ra, kCmpUnordered);  // isnan(a)
        a.vcmppd(kTmp0, ra, kTmp1, kCmpEqual);   // a == 0
        a.vbroadcastsd_pool(kTmp1, kPoolOne);
        a.vandpd(kTmp0, kTmp0, kTmp1);
        a.vbroadcastsd_pool(kTmp1, kPoolNaN);
        a.vblendvpd(dr, kTmp0, kTmp1, kTmp2);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_AND:
      case OP_OR: {
        const LogicRule rule = logic_rule(in.op);
        const int pa = prog.vec_phys[in.a];
        const int pb = prog.vec_phys[in.b];
        if (dr < kNumAllocYmm && pa < kNumAllocYmm && pb < kNumAllocYmm) {
          a.vbroadcastsd_pool(kTmp2, kPoolZero);
          a.vcmppd(kTmp0, pa, kTmp2, rule.decides);
          a.vcmppd(kTmp1, pb, kTmp2, rule.decides);
          a.vorpd(kTmp0, kTmp0, kTmp1);            // decided -> kTmp0
          a.vcmppd(kTmp2, pa, pb, kCmpUnordered);  // any_na -> kTmp2
          a.vbroadcastsd_pool(kTmp1, rule.neutral);
          a.vbroadcastsd_pool(dr, kPoolNaN);
          a.vblendvpd(kTmp1, kTmp1, dr, kTmp2);
          a.vbroadcastsd_pool(kTmp2, rule.decided);
          a.vblendvpd(dr, kTmp1, kTmp2, kTmp0);
        } else {
          // A spilled result leaves `dr` at kTmp0, so only its last write may
          // use it: keep the undecided value on the stack while the operands,
          // which may be spilled too, are compared with zero.
          int ra = load_vec(in.a, kTmp0);
          int rb = load_vec(in.b, kTmp1);
          a.vcmppd(kTmp2, ra, rb, kCmpUnordered);
          a.vbroadcastsd_pool(kTmp0, rule.neutral);
          a.vbroadcastsd_pool(kTmp1, kPoolNaN);
          a.vblendvpd(kTmp0, kTmp0, kTmp1, kTmp2);
          a.vmovapd_my(kRsp, kResOff, kTmp0);
          ra = load_vec(in.a, kTmp0);
          rb = load_vec(in.b, kTmp1);
          a.vbroadcastsd_pool(kTmp2, kPoolZero);
          a.vcmppd(kTmp0, ra, kTmp2, rule.decides);
          a.vcmppd(kTmp1, rb, kTmp2, rule.decides);
          a.vorpd(kTmp0, kTmp0, kTmp1);
          a.vmovapd_ym(kTmp1, kRsp, kResOff);
          a.vbroadcastsd_pool(kTmp2, rule.decided);
          a.vblendvpd(dr, kTmp1, kTmp2, kTmp0);
        }
        commit_dst(in.dst, dr);
        break;
      }
      case OP_IFELSE: {
        const int pt = prog.vec_phys[in.a];
        const int py = prog.vec_phys[in.b];
        const int pn = prog.vec_phys[in.c];
        if (dr < kNumAllocYmm && pt < kNumAllocYmm && py < kNumAllocYmm && pn < kNumAllocYmm) {
          a.vbroadcastsd_pool(kTmp0, kPoolZero);
          a.vcmppd(kTmp1, pt, kTmp0, kCmpNotEqual);  // test != 0 (ordered)
          a.vblendvpd(kTmp0, pn, py, kTmp1);
          a.vcmppd(kTmp1, pt, pt, kCmpUnordered);  // isnan(test)
          a.vbroadcastsd_pool(kTmp2, kPoolNaN);
          a.vblendvpd(dr, kTmp0, kTmp2, kTmp1);
        } else {
          const int rt = load_vec(in.a, kTmp0);
          a.vmovapd_my(kRsp, kArg0Off, rt);
          const int ry = load_vec(in.b, kTmp0);
          a.vmovapd_my(kRsp, kArg1Off, ry);
          const int rn = load_vec(in.c, kTmp0);
          a.vmovapd_ym(kTmp1, kRsp, kArg0Off);  // test
          a.vbroadcastsd_pool(kTmp2, kPoolZero);
          a.vcmppd(kTmp2, kTmp1, kTmp2, kCmpNotEqual);  // test != 0 (ordered)
          a.vmovapd_ym(kTmp1, kRsp, kArg1Off);          // yes
          a.vblendvpd(kTmp0, rn, kTmp1, kTmp2);         // select(test != 0, yes, no)
          a.vmovapd_ym(kTmp1, kRsp, kArg0Off);
          a.vcmppd(kTmp2, kTmp1, kTmp1, kCmpUnordered);  // isnan(test)
          a.vbroadcastsd_pool(kTmp1, kPoolNaN);
          a.vblendvpd(dr, kTmp0, kTmp1, kTmp2);
        }
        commit_dst(in.dst, dr);
        break;
      }
      case OP_EXP:
      case OP_TANH:
      case OP_EXPM1:
      case OP_LOG:
      case OP_LOG1P:
      case OP_SIN:
      case OP_COS: {
        const int si = sub_unary_index(in.op);
        const int ra = load_vec(in.a, kTmp0);
        if (ra != kTmp0)
          a.vmovapd_yy(kTmp0, ra);
        if (unary_counts[si] >= 2 || use_dual) {
          sub_calls.sub4[si].push_back(a.call_rel32());
          commit_dst(in.dst, kTmp0);
        } else {
          emit_unary4_body(a, in.op, /*sp_off=*/0, [&]() {
            a.vmovapd_my(kRsp, kArg0Off, kTmp0);
            save_live(live_after[i]);
            a.lea(kArg0, kRsp, kArg0Off);
            a.lea(kArg1, kRsp, kResOff);
            emit_call(a, unary_helper_addr(in.op, true));
            restore_live(live_after[i]);
            a.vmovapd_ym(kTmp0, kRsp, kResOff);
          });
          commit_dst(in.dst, kTmp0);
        }
        break;
      }
      case OP_POW:
      case OP_MOD:
      case OP_IDIV: {
        const int ra = load_vec(in.a, kTmp0);
        const int rb = load_vec(in.b, kTmp1);
        a.vmovapd_my(kRsp, kArg0Off, ra);
        a.vmovapd_my(kRsp, kArg1Off, rb);
        save_live(live_after[i]);
        emit_binary_call(a, in.op, true, kArg0Off, kArg1Off, kResOff);
        restore_live(live_after[i]);
        a.vmovapd_ym(dr, kRsp, kResOff);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_DOT_SPAN: {
        const DotSpan& ds = prog.vec_dots[in.a];
        // Detect up to 4 consecutive OP_DOT_SPAN instructions sharing the same
        // input vector and parameter block, and emit a single tiled FMA loop
        // loading each input element once across all outputs in the tile.
        const int tile_n = dot_tile_size(prog, i);
        if (tile_n >= 2) {
          auto reg_in_args = [&](int reg) {
            for (int aslot : ds.args) {
              if (prog.vec_phys[aslot] == reg)
                return true;
            }
            return false;
          };
          int tile_dr[4] = {-1, -1, -1, -1};
          bool direct_regs = true;
          for (int m = 0; m < tile_n; ++m) {
            const int pm = prog.vec_phys[prog.loop[i + m].dst];
            if (pm >= kNumAllocYmm || reg_in_args(pm)) {
              direct_regs = false;
              break;
            }
            for (int prev = 0; prev < m; ++prev) {
              if (tile_dr[prev] == pm) {
                direct_regs = false;
                break;
              }
            }
            if (!direct_regs)
              break;
            tile_dr[m] = pm;
          }
          emit_par_base(a, ds.par_idx, kRax);
          if (direct_regs) {
            for (int m = 0; m < tile_n; ++m) {
              emit_dot_init(a, prog.vec_dots[prog.loop[i + m].a], tile_dr[m]);
            }
            for (std::size_t j = 0; j < ds.args.size(); ++j) {
              const int rj = load_vec(ds.args[j], kTmp0);
              for (int m = 0; m < tile_n; ++m) {
                const DotSpan& dm = prog.vec_dots[prog.loop[i + m].a];
                a.vbroadcastsd_m(kTmp1, kRax, dm.offsets[j] * 8);
                a.vfmadd231pd(tile_dr[m], rj, kTmp1);
              }
            }
          } else {
            // Spilled or input-colliding outputs (e.g. wide 32x32 layers):
            // temporarily borrow ymm0..ymm(tile_n-1) as 4 independent FMA
            // accumulators so every input vector loads once per 4 outputs.
            for (int r = 0; r < tile_n; ++r)
              a.vmovapd_my(kRsp, kCallSaveOff + r * 32, r);
            for (int m = 0; m < tile_n; ++m) {
              emit_dot_init(a, prog.vec_dots[prog.loop[i + m].a], m);
            }
            for (std::size_t j = 0; j < ds.args.size(); ++j) {
              const int pa = prog.vec_phys[ds.args[j]];
              int rj = kTmp0;
              if (pa < tile_n) {
                a.vmovapd_ym(kTmp0, kRsp, kCallSaveOff + pa * 32);
              } else if (pa < kNumAllocYmm) {
                rj = pa;
              } else {
                a.vmovapd_ym(kTmp0, kRsp, spill_off(pa));
              }
              for (int m = 0; m < tile_n; ++m) {
                const DotSpan& dm = prog.vec_dots[prog.loop[i + m].a];
                a.vbroadcastsd_m(kTmp1, kRax, dm.offsets[j] * 8);
                a.vfmadd231pd(m, rj, kTmp1);
              }
            }
            for (int m = 0; m < tile_n; ++m) {
              const int pm = prog.vec_phys[prog.loop[i + m].dst];
              if (pm >= kNumAllocYmm) {
                a.vmovapd_my(kRsp, spill_off(pm), m);
              } else if (pm >= tile_n) {
                a.vmovapd_yy(pm, m);
              } else {
                a.vmovapd_my(kRsp, kCallSaveOff + (4 + m) * 32, m);
              }
            }
            for (int r = 0; r < tile_n; ++r)
              a.vmovapd_ym(r, kRsp, kCallSaveOff + r * 32);
            for (int m = 0; m < tile_n; ++m) {
              const int pm = prog.vec_phys[prog.loop[i + m].dst];
              if (pm < tile_n)
                a.vmovapd_ym(pm, kRsp, kCallSaveOff + (4 + m) * 32);
            }
          }
          i += tile_n - 1;
          break;
        }
        emit_par_base(a, ds.par_idx, kRax);
        emit_dot_init(a, ds, dr);
        const bool dual = ds.args.size() >= 4 && dr < kNumAllocYmm;
        if (dual)
          a.vbroadcastsd_pool(kTmp0, kPoolZero);
        int base_off = 0;
        for (std::size_t j = 0; j < ds.args.size(); ++j) {
          const int rel = ds.offsets[j] - base_off;
          if (rel < -16 || rel > 15) {
            a.add_ri(kRax, rel * 8);
            base_off = ds.offsets[j];
          }
          const int rv = load_vec(ds.args[j], kTmp1);
          a.vbroadcastsd_m(kTmp2, kRax, (ds.offsets[j] - base_off) * 8);
          a.vfmadd231pd((dual && (j & 1u)) ? kTmp0 : dr, rv, kTmp2);
        }
        if (dual)
          a.vaddpd(dr, dr, kTmp0);
        commit_dst(in.dst, dr);
        break;
      }
      case OP_LOOKUP:
      case OP_INTERP:
      case OP_FIND_INTERVAL: {
        const TableSpan& ts = prog.tables[in.b];
        const bool use_call = (in.op == OP_FIND_INTERVAL) || (in.op == OP_INTERP && ts.len < 0);
        if (use_call) {
          const int ra = load_vec(in.a, kTmp0);
          a.vmovapd_my(kRsp, kArg0Off, ra);
          save_live(live_after[i]);
          emit_table_call(a, prog, in, true, kArg0Off, kResOff);
          restore_live(live_after[i]);
          a.vmovapd_ym(dr, kRsp, kResOff);
          commit_dst(in.dst, dr);
          break;
        }
        if (ts.len != 0) {
          emit_par_base(a, ts.par_idx, kArg1);
          if (ts.par_offset != 0)
            a.add_ri(kArg1, ts.par_offset * 8);
        }
        const int ra = load_vec(in.a, kTmp0);
        emit_inline_table4(a, prog, in, ra);
        commit_dst(in.dst, kTmp2);
        break;
      }
      case OP_STAGE_TIME:
        if (!prog.points_mode)
          return false;
        emit_par_base(a, in.a, kR11);
        a.lea(kArg1, kR11, 8);
        emit_inline_stage_load4(a, kArg1, kR11, 0, kR14, 0);
        commit_dst(in.dst, kTmp2);
        break;
      case OP_STAGE_DUR:
        emit_par_base(a, in.a, kR11);
        a.lea(kArg1, kR11, 8);
        emit_inline_stage_load4(a, kArg1, kR11, 0, kR12, 0);
        commit_dst(in.dst, kTmp2);
        break;
      case OP_STAGE_ROW:
        if (!prog.points_mode) {
          emit_inline_stage_row4(a, in, 0);
          commit_dst(in.dst, kTmp2);
          break;
        }
        if (!emit_stage_inputs(a, prog, in, 0))
          return false;
        save_live(live_after[i]);
        emit_stage_call(a, prog, in, kResOff);
        restore_live(live_after[i]);
        a.vmovapd_ym(dr, kRsp, kResOff);
        commit_dst(in.dst, dr);
        break;
      case OP_STAGE_SCALAR:
        if (!emit_stage_inputs(a, prog, in, 0))
          return false;
        save_live(live_after[i]);
        emit_stage_call(a, prog, in, kResOff);
        restore_live(live_after[i]);
        a.vmovapd_ym(dr, kRsp, kResOff);
        commit_dst(in.dst, dr);
        break;
      default:
        return false;
    }
  }

  // Store 4-wide result(s) to [kR13] (+ m * out_stride_bytes when multi_output).
  if (!multi_output) {
    const int res_r = load_vec(prog.result_slot, kTmp0);
    a.vmovupd_my(kR13, 0, res_r);
  } else {
    a.mov_rr(kR10, kR13);
    a.mov_rm(kR11, kRsp, kOutStrideOff);
    for (int m = 0; m < n_outs; ++m) {
      int r = kTmp0;
      if (prog.result_is_vecs[m]) {
        r = load_vec(prog.result_slots[m], kTmp0);
      } else {
        a.vbroadcastsd_m(kTmp0, kRsp, scalar_off(prog.result_slots[m]));
      }
      a.vmovupd_my(kR10, 0, r);
      if (m + 1 < n_outs)
        a.add_rr(kR10, kR11);
    }
  }

  // If kRbx == 0 we just executed the padded tail pass; jump to tail_copy.
  a.test_rr(kRbx, kRbx);
  const std::size_t j_tail_copy = a.jz_rel32();

  // Advance pointers and remaining count for next full pack.
  a.add_ri(kR12, 32);
  a.add_ri(kR13, 32);
  if (prog.points_mode)
    a.add_ri(kR14, 32);
  a.sub_ri(kRbx, 4);
  a.cmp_ri8(kRbx, 4);
  const std::size_t j_loop_back = a.jcc_rel32(0x8D);  // JGE vec_body
  a.patch_rel32(j_loop_back, vec_body);

  // Copy the kRbx (1 to 3) doubles at [src + src_off] to [dst + dst_off].
  auto copy_tail = [&](int src, std::int32_t src_off, int dst, std::int32_t dst_off, int tmp) {
    std::size_t j_done[2];
    for (int lane = 0; lane < 3; ++lane) {
      a.vmovsd_xm(tmp, src, src_off + lane * 8);
      a.vmovsd_mx(dst, dst_off + lane * 8, tmp);
      if (lane < 2) {
        a.cmp_ri8(kRbx, lane + 1);
        j_done[lane] = a.jle_rel32();
      }
    }
    for (std::size_t j : j_done)
      a.patch_rel32(j, a.pos());
  };

  // ---- Tail setup (0 <= kRbx <= 3 remaining elements) ----
  const std::size_t tail_setup = a.pos();
  a.patch_rel32(j_initial_tail, tail_setup);
  a.test_rr(kRbx, kRbx);
  const std::size_t j_no_tail = a.jz_rel32();

  // Save out_tail = kR13, tail_n = kRbx.
  a.mov_mr(kRsp, kOutTailOff, kR13);
  a.mov_mr(kRsp, kTailNOff, kRbx);

  // Copy the remaining 1 to 3 values at [src] to the 4-wide buffer at
  // [rsp + buffer] and repeat the last one in the other lanes.
  auto pad_tail = [&](int src, std::int32_t buffer) {
    a.lea(kRax, kRbx, -1);
    a.vmovsd_xsib8(kTmp0, src, kRax);
    for (int lane = 0; lane < 4; ++lane)
      a.vmovsd_mx(kRsp, buffer + lane * 8, kTmp0);
    copy_tail(src, 0, kRsp, buffer, kTmp1);
  };
  // A precomputed grid has padding for a full vector, and loads additional
  // columns relative to d. Keep that base even for a partial final vector.
  if (!prog.padded_grid)
    pad_tail(kR12, kDbOff);
  if (prog.points_mode) {
    pad_tail(kR14, kTbOff);
    a.lea(kR14, kRsp, kTbOff);
  }

  // Point kR12 -> db, kR13 -> ob (or ob_base with 32B stride for multi_output),
  // kRbx = 0 (tail sentinel), jump into vec_body.
  if (!prog.padded_grid)
    a.lea(kR12, kRsp, kDbOff);
  if (!multi_output) {
    a.lea(kR13, kRsp, kObOff);
  } else {
    a.lea(kR13, kRsp, ob_base);
    a.mov_imm32(kRax, 32);
    a.mov_mr(kRsp, kOutStrideOff, kRax);
  }
  a.mov_imm32(kRbx, 0);
  a.patch_rel32(a.jmp_rel32(), vec_body);

  // ---- Tail copy: write ob[0..tail_n-1] to out_tail ----
  const std::size_t tail_copy = a.pos();
  a.patch_rel32(j_tail_copy, tail_copy);
  a.mov_rm(kR13, kRsp, kOutTailOff);
  a.mov_rm(kRbx, kRsp, kTailNOff);
  if (multi_output)
    a.mov_rm(kR11, kRsp, kOrigStrideOff);
  for (int m = 0; m < n_outs; ++m) {
    copy_tail(kRsp, multi_output ? ob_base + m * 32 : kObOff, kR13, 0, kTmp0);
    if (m + 1 < n_outs)
      a.add_rr(kR13, kR11);
  }

  // ---- Epilogue ----
  const std::size_t epilogue = a.pos();
  a.patch_rel32(j_empty, epilogue);
  a.patch_rel32(j_no_tail, epilogue);
  emit_epilogue(a);

  // ---- Shared internal math subroutines (emitted once per used op) ----
  static constexpr Op kSubOps[kNumSubUnary] = {OP_EXP,   OP_TANH, OP_EXPM1, OP_LOG,
                                               OP_LOG1P, OP_SIN,  OP_COS};
  for (int si = 0; si < kNumSubUnary; ++si) {
    emit_sub4_unary(a, kSubOps[si], unary_helper_addr(kSubOps[si], true), sub_calls.sub4[si]);
  }
  emit_sub8_exp(a, unary_helper_addr(OP_EXP, true), sub_calls.sub8_exp);
  emit_sub8_tanh(a, unary_helper_addr(OP_TANH, true), sub_calls.sub8_tanh);

  // ---- Constant pool (32-byte aligned, directly after subroutines) ----
  return emit_pool_and_patch();
}

}  // namespace x64
}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_HAVE_X86_64_JIT

#endif  // SMKOV_JIT_X86_64_H
