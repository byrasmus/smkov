// Executable memory, ABI metadata, and instruction encoders.

#ifndef SMKOV_JIT_X86_64_ASM_H
#define SMKOV_JIT_X86_64_ASM_H

#include <smkov/cpu/plugin.h>
#include <smkov/jit/eval.h>
#include <smkov/jit/program.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) && defined(SM_JIT_AVX2_ATTR) && !defined(SMKOV_NO_DISPATCH)
#define SMKOV_HAVE_X86_64_JIT 1
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#else
#define SMKOV_HAVE_X86_64_JIT 0
#endif

#if SMKOV_HAVE_X86_64_JIT

namespace smkov {
namespace jit {
namespace x64 {

// RAII owner of a W^X executable memory allocation (RW during emit, RX at run).
class ExecMem {
 public:
  ExecMem() = default;
  ~ExecMem() {
    release();
  }
  ExecMem(const ExecMem&) = delete;
  ExecMem& operator=(const ExecMem&) = delete;
  ExecMem(ExecMem&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
  }
  ExecMem& operator=(ExecMem&& o) noexcept {
    if (this != &o) {
      release();
      ptr_ = o.ptr_;
      size_ = o.size_;
      o.ptr_ = nullptr;
      o.size_ = 0;
    }
    return *this;
  }

  bool commit(const std::uint8_t* code, std::size_t len) {
    release();
    if (!code || len == 0)
      return false;
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const std::size_t page = si.dwPageSize ? static_cast<std::size_t>(si.dwPageSize) : 4096;
    const std::size_t alloc = (len + page - 1) & ~(page - 1);
    void* p = VirtualAlloc(nullptr, alloc, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p)
      return false;
    std::memcpy(p, code, len);
    DWORD old_prot = 0;
    if (!VirtualProtect(p, alloc, PAGE_EXECUTE_READ, &old_prot)) {
      VirtualFree(p, 0, MEM_RELEASE);
      return false;
    }
    FlushInstructionCache(GetCurrentProcess(), p, len);
    ptr_ = p;
    size_ = alloc;
    return true;
#else
    const long ps = sysconf(_SC_PAGESIZE);
    const std::size_t page = ps > 0 ? static_cast<std::size_t>(ps) : 4096;
    const std::size_t alloc = (len + page - 1) & ~(page - 1);
    void* p = mmap(nullptr, alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
      return false;
    std::memcpy(p, code, len);
    if (mprotect(p, alloc, PROT_READ | PROT_EXEC) != 0) {
      munmap(p, alloc);
      return false;
    }
    ptr_ = p;
    size_ = alloc;
    return true;
#endif
  }

  void* data() const {
    return ptr_;
  }
  std::size_t size() const {
    return size_;
  }

  template <class Fn>
  Fn entry(std::size_t offset) const {
    Fn fn = nullptr;
    if (!ptr_ || offset >= size_)
      return fn;
    void* p = static_cast<char*>(ptr_) + offset;
    std::memcpy(&fn, &p, sizeof fn);
    return fn;
  }

 private:
  void release() {
    if (!ptr_)
      return;
#if defined(_WIN32)
    VirtualFree(ptr_, 0, MEM_RELEASE);
#else
    munmap(ptr_, size_);
#endif
    ptr_ = nullptr;
    size_ = 0;
  }

  void* ptr_ = nullptr;
  std::size_t size_ = 0;
};

// Registers (0..15).
enum Gpr : int {
  kRax = 0,
  kRcx = 1,
  kRdx = 2,
  kRbx = 3,
  kRsp = 4,
  kRbp = 5,
  kRsi = 6,
  kRdi = 7,
  kR8 = 8,
  kR9 = 9,
  kR10 = 10,
  kR11 = 11,
  kR12 = 12,
  kR13 = 13,
  kR14 = 14,
  kR15 = 15
};

#if defined(_WIN32)
constexpr bool kWin64 = true;
constexpr int kArg0 = kRcx;
constexpr int kArg1 = kRdx;
constexpr int kArg2 = kR8;
constexpr int kArg3 = kR9;
#else
constexpr bool kWin64 = false;
constexpr int kArg0 = kRdi;
constexpr int kArg1 = kRsi;
constexpr int kArg2 = kRdx;
constexpr int kArg3 = kRcx;
#endif

// Allocatable YMM registers (0..12); 13..15 are reserved scratch registers.
constexpr int kNumAllocYmm = 13;
constexpr int kTmp0 = 13;
constexpr int kTmp1 = 14;
constexpr int kTmp2 = 15;

// Constants every function has in its pool, before prog.consts. Name and value
// stand together, so the index an instruction uses always has its value.
#define SM_JIT_POOL(X)                             \
  X(Zero, 0.0)                                     \
  X(One, 1.0)                                      \
  X(SignBit, fm::kSignMask)                        \
  X(AbsMask, fm::kAbsMask)                         \
  X(NaN, std::numeric_limits<double>::quiet_NaN()) \
  X(ExpLim, 700.0)                                 \
  X(InvLn2, fm::kInvLn2)                           \
  X(Ln2Hi, fm::kLn2Hi)                             \
  X(Ln2Lo, fm::kLn2Lo)                             \
  X(Shift, fm::kShift)                             \
  X(Bias1023, std::uint64_t{1023})                 \
  X(ExpC2, 1.0 / 2.0)                              \
  X(ExpC3, 1.0 / 6.0)                              \
  X(ExpC4, 1.0 / 24.0)                             \
  X(ExpC5, 1.0 / 120.0)                            \
  X(ExpC6, 1.0 / 720.0)                            \
  X(ExpC7, 1.0 / 5040.0)                           \
  X(ExpC8, 1.0 / 40320.0)                          \
  X(ExpC9, 1.0 / 362880.0)                         \
  X(ExpC10, 1.0 / 3628800.0)                       \
  X(ExpC11, 1.0 / 39916800.0)                      \
  X(ExpC12, 1.0 / 479001600.0)                     \
  X(ExpC13, 1.0 / 6227020800.0)                    \
  X(Bias1022, std::uint64_t{1022})                 \
  X(Half, 0.5)                                     \
  X(Two, 2.0)                                      \
  X(NegOne, -1.0)                                  \
  X(NegTwo, -2.0)                                  \
  X(Twenty, 20.0)                                  \
  X(NegForty, -40.0)                               \
  X(MinNormal, fm::kMinNormal)                     \
  X(MaxFinite, fm::kMaxFinite)                     \
  X(LogOff, fm::kLogOffsetBits)                    \
  X(Two52, fm::kTwo52Bits)                         \
  X(Two52Plus1023, fm::kTwo52PlusBias)             \
  X(MantMask, fm::kMantissaMask)                   \
  X(SqrtHalf, fm::kSqrtHalfBits)                   \
  X(Lg1, fm::kLg1)                                 \
  X(Lg2, fm::kLg2)                                 \
  X(Lg3, fm::kLg3)                                 \
  X(Lg4, fm::kLg4)                                 \
  X(Lg5, fm::kLg5)                                 \
  X(Lg6, fm::kLg6)                                 \
  X(Lg7, fm::kLg7)                                 \
  X(Log1pMax, fm::kLog1pMax)                       \
  X(TrigMax, fm::kTrigFastMax)                     \
  X(TwoOverPi, fm::kTwoOverPi)                     \
  X(Pi2Hi, fm::kPi2Hi)                             \
  X(Pi2Mid, fm::kPi2Mid)                           \
  X(Pi2Lo, fm::kPi2Lo)                             \
  X(Sin1, fm::kSin1)                               \
  X(Sin2, fm::kSin2)                               \
  X(Sin3, fm::kSin3)                               \
  X(Sin4, fm::kSin4)                               \
  X(Sin5, fm::kSin5)                               \
  X(Sin6, fm::kSin6)                               \
  X(Cos1, fm::kCos1)                               \
  X(Cos2, fm::kCos2)                               \
  X(Cos3, fm::kCos3)                               \
  X(Cos4, fm::kCos4)                               \
  X(Cos5, fm::kCos5)                               \
  X(Cos6, fm::kCos6)                               \
  X(Ramp0, 0.0)                                    \
  X(Ramp1, 1.0)                                    \
  X(Ramp2, 2.0)                                    \
  X(Ramp3, 3.0)

#define SM_JIT_POOL_INDEX(name, value) kPool##name,
enum PoolIndex : int { SM_JIT_POOL(SM_JIT_POOL_INDEX) kPoolFixed };
#undef SM_JIT_POOL_INDEX

// Eight bytes of the pool, given as a double or as its bits.
struct PoolValue {
  PoolValue(double v) {
    std::memcpy(&bits, &v, sizeof bits);
  }
  PoolValue(std::uint64_t v) : bits(v) {}

  std::uint64_t bits = 0;
};

// Minimal x86-64 / AVX2+FMA assembler writing into a byte buffer.
class Asm {
 public:
  // Hard cap on emitted native code size per module; larger graphs fall back
  // transparently to the portable SIMD bytecode evaluator.
  static constexpr std::size_t kMaxCodeBytes = 4u * 1024u * 1024u;

  std::vector<std::uint8_t> buf;
  bool overflow = false;

  struct Fixup {
    std::size_t disp_pos;  // byte offset of the 4-byte RIP-relative disp32
    std::size_t next_ip;   // byte offset of the next instruction
    int pool_index;        // index in constant pool (8-byte double slot)
  };
  std::vector<Fixup> pool_fixups;

  std::size_t pos() const {
    return buf.size();
  }

  void u8(std::uint8_t v) {
    buf.push_back(v);
  }
  void u32(std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
      buf.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFF));
  }
  void i32(std::int32_t v) {
    u32(static_cast<std::uint32_t>(v));
  }
  void u64(std::uint64_t v) {
    for (int i = 0; i < 8; ++i)
      buf.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFF));
  }
  void patch_i32(std::size_t at, std::int32_t v) {
    const std::uint32_t u = static_cast<std::uint32_t>(v);
    for (int i = 0; i < 4; ++i)
      buf[at + i] = static_cast<std::uint8_t>((u >> (i * 8)) & 0xFF);
  }
  void align(std::size_t a, std::uint8_t pad = 0x90) {
    while (buf.size() % a != 0)
      buf.push_back(pad);
  }

  // ---- REX / ModRM / VEX ----

  void rex(int w, int r, int x, int b) {
    const std::uint8_t v = static_cast<std::uint8_t>(0x40 | ((w & 1) << 3) | (((r >> 3) & 1) << 2) |
                                                     (((x >> 3) & 1) << 1) | ((b >> 3) & 1));
    if (v != 0x40)
      u8(v);
  }

  void modrm_rr(int reg, int rm) {
    u8(static_cast<std::uint8_t>(0xC0 | ((reg & 7) << 3) | (rm & 7)));
  }

  void modrm_disp(int reg, int base, std::int32_t disp) {
    const int b7 = base & 7;
    if (disp == 0 && b7 != 5) {
      u8(static_cast<std::uint8_t>(((reg & 7) << 3) | b7));
      if (b7 == 4)
        u8(0x24);
    } else if (disp >= -128 && disp <= 127) {
      u8(static_cast<std::uint8_t>(0x40 | ((reg & 7) << 3) | b7));
      if (b7 == 4)
        u8(0x24);
      u8(static_cast<std::uint8_t>(static_cast<std::int8_t>(disp)));
    } else {
      u8(static_cast<std::uint8_t>(0x80 | ((reg & 7) << 3) | b7));
      if (b7 == 4)
        u8(0x24);
      i32(disp);
    }
  }

  // [base + idx * 8] (idx must not be kRsp).
  void modrm_sib8(int reg, int base, int idx) {
    const int b7 = base & 7;
    if (b7 == 5) {
      u8(static_cast<std::uint8_t>(0x40 | ((reg & 7) << 3) | 4));
      u8(static_cast<std::uint8_t>(0xC0 | ((idx & 7) << 3) | b7));
      u8(0);
    } else {
      u8(static_cast<std::uint8_t>(((reg & 7) << 3) | 4));
      u8(static_cast<std::uint8_t>(0xC0 | ((idx & 7) << 3) | b7));
    }
  }

  // 3-byte VEX: L (0=128,1=256), pp (0=none,1=0x66,2=0xF3,3=0xF2), m (1=0x0F,2=0x0F38,3=0x0F3A), W (0/1).
  void vex3(int L, int pp, int m, int W, int reg, int vvvv, int rm, int idx = 0) {
    u8(0xC4);
    const std::uint8_t b1 = static_cast<std::uint8_t>(
        (((~reg >> 3) & 1) << 7) | (((~idx >> 3) & 1) << 6) | (((~rm >> 3) & 1) << 5) | (m & 0x1F));
    const std::uint8_t b2 = static_cast<std::uint8_t>(((W & 1) << 7) | (((~vvvv) & 0xF) << 3) |
                                                      ((L & 1) << 2) | (pp & 3));
    u8(b1);
    u8(b2);
  }

  // ---- GPR instructions ----

  void push(int r) {
    if (r >= 8)
      u8(0x41);
    u8(static_cast<std::uint8_t>(0x50 + (r & 7)));
  }
  void pop(int r) {
    if (r >= 8)
      u8(0x41);
    u8(static_cast<std::uint8_t>(0x58 + (r & 7)));
  }
  void mov_rr(int dst, int src) {
    rex(1, src, 0, dst);
    u8(0x89);
    modrm_rr(src, dst);
  }
  void movsxd_rr(int dst, int src) {
    rex(1, dst, 0, src);
    u8(0x63);
    modrm_rr(dst, src);
  }
  void mov_imm64(int dst, std::uint64_t imm) {
    rex(1, 0, 0, dst);
    u8(static_cast<std::uint8_t>(0xB8 + (dst & 7)));
    u64(imm);
  }
  void mov_imm32(int dst, std::int32_t imm) {
    rex(1, 0, 0, dst);
    u8(0xC7);
    modrm_rr(0, dst);
    i32(imm);
  }
  void mov_rm(int dst, int base, std::int32_t disp) {
    rex(1, dst, 0, base);
    u8(0x8B);
    modrm_disp(dst, base, disp);
  }
  void mov_mr(int base, std::int32_t disp, int src) {
    rex(1, src, 0, base);
    u8(0x89);
    modrm_disp(src, base, disp);
  }
  void lea(int dst, int base, std::int32_t disp) {
    rex(1, dst, 0, base);
    u8(0x8D);
    modrm_disp(dst, base, disp);
  }
  void lea_sib8(int dst, int base, int idx) {
    rex(1, dst, idx, base);
    u8(0x8D);
    modrm_sib8(dst, base, idx);
  }
  void add_ri(int dst, std::int32_t imm) {
    rex(1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
      u8(0x83);
      modrm_rr(0, dst);
      u8(static_cast<std::uint8_t>(static_cast<std::int8_t>(imm)));
    } else {
      u8(0x81);
      modrm_rr(0, dst);
      i32(imm);
    }
  }
  void sub_ri(int dst, std::int32_t imm) {
    rex(1, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
      u8(0x83);
      modrm_rr(5, dst);
      u8(static_cast<std::uint8_t>(static_cast<std::int8_t>(imm)));
    } else {
      u8(0x81);
      modrm_rr(5, dst);
      i32(imm);
    }
  }
  void and_ri8(int dst, std::int8_t imm) {
    rex(1, 0, 0, dst);
    u8(0x83);
    modrm_rr(4, dst);
    u8(static_cast<std::uint8_t>(imm));
  }
  void cmp_ri8(int r, std::int8_t imm) {
    rex(1, 0, 0, r);
    u8(0x83);
    modrm_rr(7, r);
    u8(static_cast<std::uint8_t>(imm));
  }
  void cmp_rr(int a, int b) {
    rex(1, b, 0, a);
    u8(0x39);
    modrm_rr(b, a);
  }
  void test_rr(int a, int b) {
    rex(1, b, 0, a);
    u8(0x85);
    modrm_rr(b, a);
  }
  void shl_ri8(int r, std::uint8_t imm) {
    rex(1, 0, 0, r);
    u8(0xC1);
    modrm_rr(4, r);
    u8(imm);
  }
  void add_rr(int dst, int src) {
    rex(1, src, 0, dst);
    u8(0x01);
    modrm_rr(src, dst);
  }
  void dec_r(int r) {
    rex(1, 0, 0, r);
    u8(0xFF);
    modrm_rr(1, r);
  }
  void call_r(int r) {
    if (r >= 8)
      u8(0x41);
    u8(0xFF);
    modrm_rr(2, r);
  }
  std::size_t call_rel32() {
    u8(0xE8);
    std::size_t p = pos();
    i32(0);
    return p;
  }
  void ret() {
    u8(0xC3);
  }

  // Jumps returning patch site (for patch_rel32).
  std::size_t jmp_rel32() {
    u8(0xE9);
    std::size_t p = pos();
    i32(0);
    return p;
  }
  std::size_t jcc_rel32(std::uint8_t cc) {
    u8(0x0F);
    u8(cc);
    std::size_t p = pos();
    i32(0);
    return p;
  }
  std::size_t jl_rel32() {
    return jcc_rel32(0x8C);
  }
  std::size_t jle_rel32() {
    return jcc_rel32(0x8E);
  }
  std::size_t jz_rel32() {
    return jcc_rel32(0x84);
  }
  std::size_t jnz_rel32() {
    return jcc_rel32(0x85);
  }
  void patch_rel32(std::size_t site, std::size_t target) {
    const std::ptrdiff_t rel =
        static_cast<std::ptrdiff_t>(target) - static_cast<std::ptrdiff_t>(site + 4);
    if (rel < std::numeric_limits<std::int32_t>::min() ||
        rel > std::numeric_limits<std::int32_t>::max()) {
      overflow = true;
      return;
    }
    patch_i32(site, static_cast<std::int32_t>(rel));
  }

  // ---- AVX / AVX2 / FMA ----

  void vzeroupper() {
    u8(0xC5);
    u8(0xF8);
    u8(0x77);
  }

  // 128-bit XMM aligned save/restore (for Win64 callee-saved xmm6..xmm15).
  void vmovapd_xm(int xmm, int base, std::int32_t disp) {
    vex3(0, 1, 1, 0, xmm, 0, base);
    u8(0x28);
    modrm_disp(xmm, base, disp);
  }
  void vmovapd_mx(int base, std::int32_t disp, int xmm) {
    vex3(0, 1, 1, 0, xmm, 0, base);
    u8(0x29);
    modrm_disp(xmm, base, disp);
  }

  // Scalar double load/store/move/convert.
  void vmovsd_xm(int xmm, int base, std::int32_t disp) {
    vex3(0, 3, 1, 0, xmm, 0, base);
    u8(0x10);
    modrm_disp(xmm, base, disp);
  }
  void vmovsd_mx(int base, std::int32_t disp, int xmm) {
    vex3(0, 3, 1, 0, xmm, 0, base);
    u8(0x11);
    modrm_disp(xmm, base, disp);
  }
  void vmovsd_xsib8(int xmm, int base, int idx) {
    vex3(0, 3, 1, 0, xmm, 0, base, idx);
    u8(0x10);
    modrm_sib8(xmm, base, idx);
  }
  void vmovsd_pool(int xmm, int pool_idx) {
    vex3(0, 3, 1, 0, xmm, 0, 0);
    u8(0x10);
    u8(static_cast<std::uint8_t>(((xmm & 7) << 3) | 5));
    const std::size_t dp = pos();
    i32(0);
    pool_fixups.push_back(Fixup{dp, pos(), pool_idx});
  }
  void vcvttsd2si(int r64, int xmm) {
    vex3(0, 3, 1, 1, r64, 0, xmm);
    u8(0x2C);
    modrm_rr(r64, xmm);
  }
  // Scalar double arithmetic.
  void vaddsd(int d, int a, int b) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0x58);
    modrm_rr(d, b);
  }
  void vsubsd(int d, int a, int b) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0x5C);
    modrm_rr(d, b);
  }
  void vmulsd(int d, int a, int b) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0x59);
    modrm_rr(d, b);
  }
  void vdivsd(int d, int a, int b) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0x5E);
    modrm_rr(d, b);
  }
  void vsqrtsd(int d, int a) {
    vex3(0, 3, 1, 0, d, a, a);
    u8(0x51);
    modrm_rr(d, a);
  }
  void vminsd(int d, int a, int b) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0x5D);
    modrm_rr(d, b);
  }
  void vmaxsd(int d, int a, int b) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0x5F);
    modrm_rr(d, b);
  }
  void vroundsd(int d, int a, std::uint8_t mode) {
    vex3(0, 1, 3, 0, d, a, a);
    u8(0x0B);
    modrm_rr(d, a);
    u8(mode);
  }
  void vcmpsd(int d, int a, int b, std::uint8_t pred) {
    vex3(0, 3, 1, 0, d, a, b);
    u8(0xC2);
    modrm_rr(d, b);
    u8(pred);
  }
  void vxorpd_x(int d, int a, int b) {
    vex3(0, 1, 1, 0, d, a, b);
    u8(0x57);
    modrm_rr(d, b);
  }
  void vandpd_x(int d, int a, int b) {
    vex3(0, 1, 1, 0, d, a, b);
    u8(0x54);
    modrm_rr(d, b);
  }
  void vorpd_x(int d, int a, int b) {
    vex3(0, 1, 1, 0, d, a, b);
    u8(0x56);
    modrm_rr(d, b);
  }
  void vblendvpd_x(int d, int a, int b, int mask) {
    vex3(0, 1, 3, 0, d, a, b);
    u8(0x4B);
    modrm_rr(d, b);
    u8(static_cast<std::uint8_t>(mask << 4));
  }
  void vfmadd213sd(int d, int a, int b) {
    vex3(0, 1, 2, 1, d, a, b);
    u8(0xA9);
    modrm_rr(d, b);
  }
  void vfmsub213sd(int d, int a, int b) {
    vex3(0, 1, 2, 1, d, a, b);
    u8(0xAB);
    modrm_rr(d, b);
  }
  void vfnmadd213sd(int d, int a, int b) {
    vex3(0, 1, 2, 1, d, a, b);
    u8(0xAD);
    modrm_rr(d, b);
  }
  void vfmadd231sd(int d, int a, int b) {
    vex3(0, 1, 2, 1, d, a, b);
    u8(0xB9);
    modrm_rr(d, b);
  }

  // 256-bit YMM load/store/broadcast/move.
  void vmovupd_ym(int ymm, int base, std::int32_t disp) {
    vex3(1, 1, 1, 0, ymm, 0, base);
    u8(0x10);
    modrm_disp(ymm, base, disp);
  }
  void vmovupd_my(int base, std::int32_t disp, int ymm) {
    vex3(1, 1, 1, 0, ymm, 0, base);
    u8(0x11);
    modrm_disp(ymm, base, disp);
  }
  void vmovapd_ym(int ymm, int base, std::int32_t disp) {
    vex3(1, 1, 1, 0, ymm, 0, base);
    u8(0x28);
    modrm_disp(ymm, base, disp);
  }
  void vmovapd_my(int base, std::int32_t disp, int ymm) {
    vex3(1, 1, 1, 0, ymm, 0, base);
    u8(0x29);
    modrm_disp(ymm, base, disp);
  }
  void vmovapd_yy(int dst, int src) {
    if (dst == src)
      return;
    vex3(1, 1, 1, 0, dst, 0, src);
    u8(0x28);
    modrm_rr(dst, src);
  }
  void vbroadcastsd_m(int ymm, int base, std::int32_t disp) {
    vex3(1, 1, 2, 0, ymm, 0, base);
    u8(0x19);
    modrm_disp(ymm, base, disp);
  }
  void vbroadcastsd_pool(int ymm, int pool_idx) {
    vex3(1, 1, 2, 0, ymm, 0, 0);
    u8(0x19);
    u8(static_cast<std::uint8_t>(((ymm & 7) << 3) | 5));
    const std::size_t dp = pos();
    i32(0);
    pool_fixups.push_back(Fixup{dp, pos(), pool_idx});
  }
  void vbroadcastsd_x(int ymm_dst, int xmm_src) {
    vex3(1, 1, 2, 0, ymm_dst, 0, xmm_src);
    u8(0x19);
    modrm_rr(ymm_dst, xmm_src);
  }
  void vcvtsi2sd(int xmm_dst, int gpr_src) {
    vex3(0, 3, 1, 1, xmm_dst, xmm_dst, gpr_src);
    u8(0x2A);
    modrm_rr(xmm_dst, gpr_src);
  }
  void vmovupd_pool(int ymm, int pool_idx) {
    vex3(1, 1, 1, 0, ymm, 0, 0);
    u8(0x10);
    u8(static_cast<std::uint8_t>(((ymm & 7) << 3) | 5));
    const std::size_t dp = pos();
    i32(0);
    pool_fixups.push_back(Fixup{dp, pos(), pool_idx});
  }

  // 256-bit YMM arithmetic.
  void vaddpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x58);
    modrm_rr(d, b);
  }
  void vsubpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x5C);
    modrm_rr(d, b);
  }
  void vmulpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x59);
    modrm_rr(d, b);
  }
  void vdivpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x5E);
    modrm_rr(d, b);
  }
  void vsqrtpd(int d, int a) {
    vex3(1, 1, 1, 0, d, 0, a);
    u8(0x51);
    modrm_rr(d, a);
  }
  void vminpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x5D);
    modrm_rr(d, b);
  }
  void vmaxpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x5F);
    modrm_rr(d, b);
  }
  void vxorpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x57);
    modrm_rr(d, b);
  }
  void vandpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x54);
    modrm_rr(d, b);
  }
  void vorpd(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0x56);
    modrm_rr(d, b);
  }
  void vroundpd(int d, int a, std::uint8_t mode) {
    vex3(1, 1, 3, 0, d, 0, a);
    u8(0x09);
    modrm_rr(d, a);
    u8(mode);
  }
  void vcmppd(int d, int a, int b, std::uint8_t pred) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0xC2);
    modrm_rr(d, b);
    u8(pred);
  }
  void vblendvpd(int d, int a, int b, int mask) {
    vex3(1, 1, 3, 0, d, a, b);
    u8(0x4B);
    modrm_rr(d, b);
    u8(static_cast<std::uint8_t>(mask << 4));
  }
  void vfmadd213pd(int d, int a, int b) {
    vex3(1, 1, 2, 1, d, a, b);
    u8(0xA8);
    modrm_rr(d, b);
  }
  void vfmsub213pd(int d, int a, int b) {
    vex3(1, 1, 2, 1, d, a, b);
    u8(0xAA);
    modrm_rr(d, b);
  }
  void vfnmadd213pd(int d, int a, int b) {
    vex3(1, 1, 2, 1, d, a, b);
    u8(0xAC);
    modrm_rr(d, b);
  }
  void vfmadd231pd(int d, int a, int b) {
    vex3(1, 1, 2, 1, d, a, b);
    u8(0xB8);
    modrm_rr(d, b);
  }
  void vfnmadd231pd(int d, int a, int b) {
    vex3(1, 1, 2, 1, d, a, b);
    u8(0xBC);
    modrm_rr(d, b);
  }
  void vmovmskpd(int gpr, int ymm) {
    vex3(1, 1, 1, 0, gpr, 0, ymm);
    u8(0x50);
    modrm_rr(gpr, ymm);
  }
  void vpaddq(int d, int a, int b) {
    vex3(1, 1, 1, 0, d, a, b);
    u8(0xD4);
    modrm_rr(d, b);
  }
  void vpsllq_imm(int d, int src, std::uint8_t imm8) {
    vex3(1, 1, 1, 0, 6, d, src);
    u8(0x73);
    modrm_rr(6, src);
    u8(imm8);
  }
  void vpsrlq_imm(int d, int src, std::uint8_t imm8) {
    vex3(1, 1, 1, 0, 2, d, src);
    u8(0x73);
    modrm_rr(2, src);
    u8(imm8);
  }
  // Convert 4 packed doubles in ymm to 4 signed 32-bit ints in xmm (truncating).
  void vcvttpd2dq(int xmm_dst, int ymm_src) {
    vex3(1, 1, 1, 0, xmm_dst, 0, ymm_src);
    u8(0xE6);
    modrm_rr(xmm_dst, ymm_src);
  }
  // Convert 4 signed 32-bit ints in xmm to 4 packed doubles in ymm.
  void vcvtdq2pd(int ymm_dst, int xmm_src) {
    vex3(1, 2, 1, 0, ymm_dst, 0, xmm_src);
    u8(0xE6);
    modrm_rr(ymm_dst, xmm_src);
  }
  // Gather 4 doubles from [base + xmm_idx * 8] under ymm_mask (zeroes ymm_mask).
  // Caller must ensure ymm_dst, xmm_idx, and ymm_mask are three distinct registers.
  void vgatherdpd(int ymm_dst, int base, int xmm_idx, int ymm_mask) {
    vex3(1, 1, 2, 1, ymm_dst, ymm_mask, base, xmm_idx);
    u8(0x92);
    modrm_sib8(ymm_dst, base, xmm_idx);
  }
};

}  // namespace x64
}  // namespace jit
}  // namespace smkov

#endif  // SMKOV_HAVE_X86_64_JIT

#endif  // SMKOV_JIT_X86_64_ASM_H
