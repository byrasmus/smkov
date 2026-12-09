// Instruction selection for the AVX2+FMA JIT.

#ifndef SMKOV_JIT_DETAIL_X86_64_EMIT_H
#define SMKOV_JIT_DETAIL_X86_64_EMIT_H

#include <smkov/jit/x86_64_emit_dual.h>
#include <smkov/jit/x86_64_emit_ops.h>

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
      case OP_LOOKUP:
      case OP_INTERP:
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
      case OP_INTERP: {
        const TableSpan& ts = prog.tables[in.b];
        if (ts.len >= 1) {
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
      case OP_STAGE_DUR:
      case OP_STAGE_SCALAR:
      case OP_STAGE_ROW:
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
  pad_tail(kR12, kDbOff);
  if (prog.points_mode) {
    pad_tail(kR14, kTbOff);
    a.lea(kR14, kRsp, kTbOff);
  }

  // Point kR12 -> db, kR13 -> ob (or ob_base with 32B stride for multi_output),
  // kRbx = 0 (tail sentinel), jump into vec_body.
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

#endif  // SMKOV_JIT_DETAIL_X86_64_EMIT_H
