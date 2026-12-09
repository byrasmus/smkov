// Shared internal math subroutines and 8-wide dual-vector AVX2+FMA JIT emitter.
//
// Separating heavy/spilled programs (neural networks, wide OP_DOT_SPAN layers,
// multi-transcendental graphs) into an 8-wide dual-vector loop with L1 stack
// slots frees all 16 YMM registers for:
//   * 2x4 tiled GEMM micro-kernels with compact hardware loops (1 weight load
//     amortised across 2 4-wide duration vectors = 8 independent FMAs), and
//   * zero-spill interleaved 2-vector internal subroutines for exp/tanh plus
//     shared 4-wide internal subroutines for all inline transcendentals, keeping
//     hot loop bodies inside the L1I / uOp cache.

#ifndef SMKOV_JIT_DETAIL_X86_64_EMIT_DUAL_H
#define SMKOV_JIT_DETAIL_X86_64_EMIT_DUAL_H

#include <smkov/jit/x86_64_emit_ops.h>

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
    } else if (in.op == OP_LOOKUP || in.op == OP_INTERP || in.op == OP_EXPM1 || in.op == OP_LOG ||
               in.op == OP_LOG1P || in.op == OP_SIN || in.op == OP_COS) {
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
      case OP_INTERP: {
        const TableSpan& ts = prog.tables[in.b];
        if (ts.len >= 1) {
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
      case OP_STAGE_DUR:
      case OP_STAGE_SCALAR:
        for (int half = 0; half < 2; ++half) {
          if (!emit_stage_inputs(a, prog, in, half))
            return false;
          emit_stage_call(a, prog, in, dual_off(in.dst, half));
        }
        break;
      case OP_STAGE_ROW:
        for (int half = 0; half < 2; ++half) {
          emit_stage_inputs(a, prog, in, half);
          emit_stage_call(a, prog, in, kResOff);
          a.vmovapd_ym(kTmp0, kRsp, kResOff);
          a.vmovapd_my(kRsp, dual_off(in.dst, half), kTmp0);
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

#endif  // SMKOV_JIT_DETAIL_X86_64_EMIT_DUAL_H
