// Column-major extraction of probabilities and cashflows.

#ifndef SMKOV_DETAIL_SOLVER_RESULTS_H
#define SMKOV_DETAIL_SOLVER_RESULTS_H

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

#include <smkov/base/parallel.h>
#include <smkov/cpu/solver_run.h>

namespace smkov {

// ---- results, in column-major layout (R, Fortran, NumPy order "F") -----------

// Recorded probabilities of a whole-horizon solve, type as in probability():
// a (time, individual, state[, cell]) array of (R + 1) x B x S [x Kr] values.
inline const std::vector<double>& recorded(const Solver& s, int type) {
  if (type < 0 || type > 4 || !s.whole || !(s.rec_mask & (1 << type)))
    fail("internal: probability output was not recorded");
  return s.rec[type];
}

// Streamed cashflows of leaf j of a whole-horizon solve: an R x B matrix
// (recording interval x individual) written to out.
inline void stream_leaf(const Solver& s, int j, double* out) {
  if (!s.whole)
    fail("internal: solver is not in whole-horizon mode");
  const int R = s.R;
  const int B = s.B;
  const int J = s.n_stream;
  if (j < 0 || j >= J)
    fail("internal: stream leaf out of range");
  if (J == 1) {
    std::memcpy(out, s.stream_rec.data(), static_cast<std::size_t>(B) * R * sizeof(double));
    return;
  }
  for (int b = 0; b < B; ++b)
    for (int r = 0; r < R; ++r)
      out[r + static_cast<std::size_t>(R) * b] =
          s.stream_rec[(static_cast<size_t>(b) * R + r) * J + j];
}

// All streamed cashflow leaves in one sequential pass over s.stream_rec:
// outs[j] receives leaf j as an R x B column-major matrix.
// Individuals are split across `threads` workers when the leaves are large, so
// the page faults of freshly allocated output matrices are taken in parallel.
inline void stream_all(const Solver& s, double* const* outs, int threads = 1) {
  if (!s.whole)
    fail("internal: solver is not in whole-horizon mode");
  const int R = s.R;
  const int B = s.B;
  const int J = s.n_stream;
  if (J == 0 || B == 0 || R == 0)
    return;
  const std::size_t col_len = static_cast<std::size_t>(R);
  const int team = threading::memory_team(threads, col_len * B * J);
  threading::for_static(team, B, [&](int, int b_begin, int b_end) {
    if (J == 1) {
      std::memcpy(outs[0] + col_len * b_begin, s.stream_rec.data() + col_len * b_begin,
                  col_len * (b_end - b_begin) * sizeof(double));
      return;
    }
    for (int b = b_begin; b < b_end; ++b) {
      const double* src = s.stream_rec.data() + static_cast<std::size_t>(b) * R * J;
      const std::size_t col = col_len * b;
      for (int r = 0; r < R; ++r) {
        const double* row = src + static_cast<std::size_t>(r) * J;
        for (int j = 0; j < J; ++j)
          outs[j][col + r] = row[j];
      }
    }
  });
}

// All terminal cashflow leaves in one sequential pass over s.terminal:
// outs[j] receives leaf j as a length-B vector.
inline void terminal_all(const Solver& s, double* const* outs) {
  const int B = s.B;
  const int J = s.n_terminal;
  if (J == 0 || B == 0)
    return;
  if (J == 1) {
    std::memcpy(outs[0], s.terminal.data(), static_cast<std::size_t>(B) * sizeof(double));
    return;
  }
  for (int b = 0; b < B; ++b) {
    const double* row = s.terminal.data() + static_cast<std::size_t>(b) * J;
    for (int j = 0; j < J; ++j)
      outs[j][b] = row[j];
  }
}

namespace detail {

// Whether data[0..n) is all finite: NaN and +-Inf are the only doubles whose
// exponent bits are all set, so the largest exponent field seen tells. The
// scan reads bits only: floating-point arithmetic on subnormal values, which
// probabilities of unlikely states often are, costs a slow microcode assist
// per value on x86-64. It has no branch per value and cannot overflow; four
// independent maxima keep it limited by memory.
inline bool all_finite_serial(const double* data, std::size_t n) {
  constexpr std::uint64_t kExponent = 0x7FF0000000000000ULL;
  const auto exponent = [&](std::size_t i) {
    std::uint64_t bits;
    std::memcpy(&bits, data + i, sizeof bits);
    return bits & kExponent;
  };
  std::uint64_t max0 = 0;
  std::uint64_t max1 = 0;
  std::uint64_t max2 = 0;
  std::uint64_t max3 = 0;
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    max0 = std::max(max0, exponent(i));
    max1 = std::max(max1, exponent(i + 1));
    max2 = std::max(max2, exponent(i + 2));
    max3 = std::max(max3, exponent(i + 3));
  }
  for (; i < n; ++i)
    max0 = std::max(max0, exponent(i));
  return std::max(std::max(max0, max1), std::max(max2, max3)) != kExponent;
}

}  // namespace detail

// Whether every value in data[0..n) is finite, scanned by up to `threads`
// workers when n is large.
inline bool all_finite(const double* data, std::size_t n, int threads = 1) {
  const int team = threading::memory_team(threads, n);
  if (team <= 1)
    return detail::all_finite_serial(data, n);
  std::atomic<bool> finite{true};
  threading::for_static(team, n, [&](int, std::size_t begin, std::size_t end) {
    if (!detail::all_finite_serial(data + begin, end - begin))
      finite.store(false, std::memory_order_relaxed);
  });
  return finite.load(std::memory_order_relaxed);
}

// Step-major mode, current step. type: 0 state occupancy, 1 density marginal
// (incl. tail), 2 point values, 3 tail mass (each a B x S matrix), 4 regular
// density (a B x S x Kr array).
inline void probability(const Solver& s, int type, double* out) {
  if (s.whole)
    fail("internal: use the recorded probabilities in whole-horizon mode");
  const int B = s.B;
  const int S = s.S;
  const int Wt = s.Wt;
  const int Kreg = s.has_tail ? Wt - 1 : Wt;
  if (type == 4) {
    for (int b = 0; b < B; ++b)
      for (int st = 0; st < S; ++st)
        for (int k = 0; k < Kreg; ++k)
          out[b + static_cast<std::size_t>(B) * (st + static_cast<std::size_t>(S) * k)] =
              s.dens[(static_cast<size_t>(b) * S + st) * Wt + k];
    return;
  }
  for (int b = 0; b < B; ++b) {
    for (int st = 0; st < S; ++st) {
      const double* Ds = &s.dens[(static_cast<size_t>(b) * S + st) * Wt];
      double v = 0.0;
      if (type == 0 || type == 1) {
        for (int k = 0; k < Wt; ++k)
          v += Ds[k];
        if (type == 0 && s.st[st].has_point)
          v += s.pval[static_cast<size_t>(b) * S + st];
      } else if (type == 2) {
        v = s.pval[static_cast<size_t>(b) * S + st];
      } else if (type == 3) {
        v = s.has_tail ? Ds[Wt - 1] : 0.0;
      }
      out[b + static_cast<std::size_t>(B) * st] = v;
    }
  }
}

// The cashflows: streamed (B x n_stream, step-major mode only; none in
// whole-horizon mode) and terminal (B x n_terminal). reset_stream restarts
// the streamed sums for the next recording interval.
inline void cashflows(Solver& s, double* stream, double* terminal, bool reset_stream) {
  const int n_st = s.whole ? 0 : s.n_stream;
  for (int b = 0; b < s.B; ++b) {
    for (int j = 0; j < n_st; ++j)
      stream[b + static_cast<std::size_t>(s.B) * j] =
          s.stream[static_cast<size_t>(b) * s.n_stream + j];
    for (int j = 0; j < s.n_terminal; ++j)
      terminal[b + static_cast<std::size_t>(s.B) * j] =
          s.terminal[static_cast<size_t>(b) * s.n_terminal + j];
  }
  if (reset_stream)
    std::fill(s.stream.begin(), s.stream.end(), 0.0);
}

inline int openmp_procs() {
  return smkov::threading::num_procs();
}

inline int openmp_threads() {
  return smkov::threading::max_threads();
}

}  // namespace smkov

#endif  // SMKOV_DETAIL_SOLVER_RESULTS_H
