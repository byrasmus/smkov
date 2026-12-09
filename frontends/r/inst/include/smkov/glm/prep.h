// Multi-threaded exact feature preparation helpers for smkov::glm:
//   - Exact R type-7 order-statistic quantiles via parallel histogram filtering
//   - Exact De Boor B-spline and projected natural cubic spline basis evaluation
//   - Multi-threaded SIMD integer powers and logarithms

#ifndef SMKOV_GLM_DETAIL_GLM_PREP_H
#define SMKOV_GLM_DETAIL_GLM_PREP_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/base/simd.h>

namespace smkov {
namespace glm {

// Compute exact range (min, max) and R type-7 quantiles for finite vector x[0..n).
// Uses a 2-pass parallel histogram filter so typical continuous data only sorts
// a tiny fraction (~0.05%) of elements while returning bit-exact order statistics.
inline void exact_range_and_quantiles(const double* x, std::size_t n, const double* probs,
                                      int n_probs, int threads, double& min_out, double& max_out,
                                      double* q_out) {
  if (x == nullptr || n == 0) {
    fail("internal: empty input to exact_range_and_quantiles().");
  }
  const int team = std::max(1, std::min(threads, n < 32768 ? 1 : static_cast<int>(n / 16384)));

  std::vector<double> t_min(static_cast<std::size_t>(team),
                            std::numeric_limits<double>::infinity());
  std::vector<double> t_max(static_cast<std::size_t>(team),
                            -std::numeric_limits<double>::infinity());

  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double lo = x[beg];
    double hi = lo;
    for (std::size_t i = beg + 1; i < end; ++i) {
      const double v = x[i];
      if (v < lo) {
        lo = v;
      }
      if (v > hi) {
        hi = v;
      }
    }
    t_min[static_cast<std::size_t>(tid)] = lo;
    t_max[static_cast<std::size_t>(tid)] = hi;
  });

  double lo = t_min[0];
  double hi = t_max[0];
  for (int t = 1; t < team; ++t) {
    lo = std::min(lo, t_min[static_cast<std::size_t>(t)]);
    hi = std::max(hi, t_max[static_cast<std::size_t>(t)]);
  }
  min_out = lo;
  max_out = hi;

  if (n_probs <= 0 || probs == nullptr || q_out == nullptr) {
    return;
  }
  if (!(hi > lo)) {
    for (int k = 0; k < n_probs; ++k) {
      q_out[k] = lo;
    }
    return;
  }

  // Required 0-based order statistics for R quantile(..., type = 7):
  //   index = (n - 1) * p; lo_idx = floor(index), hi_idx = ceil(index), frac = index - lo_idx.
  std::vector<std::size_t> req_lo(static_cast<std::size_t>(n_probs));
  std::vector<std::size_t> req_hi(static_cast<std::size_t>(n_probs));
  std::vector<double> req_frac(static_cast<std::size_t>(n_probs));
  std::vector<std::size_t> all_ranks;
  all_ranks.reserve(static_cast<std::size_t>(n_probs) * 2);
  for (int k = 0; k < n_probs; ++k) {
    const double p = std::min(1.0, std::max(0.0, probs[k]));
    const double idx = static_cast<double>(n - 1) * p;
    const auto r_lo = static_cast<std::size_t>(std::floor(idx));
    const auto r_hi = static_cast<std::size_t>(std::ceil(idx));
    req_lo[static_cast<std::size_t>(k)] = r_lo;
    req_hi[static_cast<std::size_t>(k)] = r_hi;
    req_frac[static_cast<std::size_t>(k)] = idx - static_cast<double>(r_lo);
    all_ranks.push_back(r_lo);
    if (r_hi != r_lo) {
      all_ranks.push_back(r_hi);
    }
  }
  std::sort(all_ranks.begin(), all_ranks.end());
  all_ranks.erase(std::unique(all_ranks.begin(), all_ranks.end()), all_ranks.end());

  // Parallel 4096-bin histogram to isolate only the narrow buckets holding target ranks.
  constexpr int kBins = 4096;
  const double inv_span = static_cast<double>(kBins) / (hi - lo);
  std::vector<std::vector<std::uint32_t>> t_hist(static_cast<std::size_t>(team),
                                                 std::vector<std::uint32_t>(kBins, 0u));

  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    std::uint32_t* h = t_hist[static_cast<std::size_t>(tid)].data();
    for (std::size_t i = beg; i < end; ++i) {
      int b = static_cast<int>((x[i] - lo) * inv_span);
      if (b < 0) {
        b = 0;
      } else if (b >= kBins) {
        b = kBins - 1;
      }
      ++h[b];
    }
  });

  std::vector<std::size_t> bin_prefix(kBins + 1, 0);
  for (int b = 0; b < kBins; ++b) {
    std::size_t cnt = 0;
    for (int t = 0; t < team; ++t) {
      cnt += t_hist[static_cast<std::size_t>(t)][static_cast<std::size_t>(b)];
    }
    bin_prefix[static_cast<std::size_t>(b + 1)] = bin_prefix[static_cast<std::size_t>(b)] + cnt;
  }

  // Mark only bins that contain at least one requested order statistic.
  std::vector<int> bin_slot(kBins, -1);
  std::vector<int> active_bins;
  active_bins.reserve(all_ranks.size());
  for (std::size_t r : all_ranks) {
    const auto it = std::upper_bound(bin_prefix.begin() + 1, bin_prefix.end(), r);
    const int b = static_cast<int>((it - bin_prefix.begin()) - 1);
    if (bin_slot[static_cast<std::size_t>(b)] < 0) {
      bin_slot[static_cast<std::size_t>(b)] = static_cast<int>(active_bins.size());
      active_bins.push_back(b);
    }
  }

  const std::size_t n_active = active_bins.size();
  // Collect elements in active bins in parallel, then select exact order statistics.
  std::vector<std::vector<std::vector<double>>> t_buckets(
      static_cast<std::size_t>(team), std::vector<std::vector<double>>(n_active));
  for (int t = 0; t < team; ++t) {
    for (std::size_t s = 0; s < n_active; ++s) {
      const int b = active_bins[s];
      t_buckets[static_cast<std::size_t>(t)][s].reserve(
          t_hist[static_cast<std::size_t>(t)][static_cast<std::size_t>(b)]);
    }
  }

  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    auto& my_b = t_buckets[static_cast<std::size_t>(tid)];
    for (std::size_t i = beg; i < end; ++i) {
      const double v = x[i];
      int b = static_cast<int>((v - lo) * inv_span);
      if (b < 0) {
        b = 0;
      } else if (b >= kBins) {
        b = kBins - 1;
      }
      const int s = bin_slot[static_cast<std::size_t>(b)];
      if (s >= 0) {
        my_b[static_cast<std::size_t>(s)].push_back(v);
      }
    }
  });

  // Merge each active bucket and resolve every requested rank inside it.
  std::vector<double> rank_vals(all_ranks.size(), 0.0);
  for (std::size_t s = 0; s < n_active; ++s) {
    const int b = active_bins[s];
    const std::size_t b_start = bin_prefix[static_cast<std::size_t>(b)];
    const std::size_t b_end = bin_prefix[static_cast<std::size_t>(b + 1)];
    std::vector<double> vals;
    vals.reserve(b_end - b_start);
    for (int t = 0; t < team; ++t) {
      const auto& part = t_buckets[static_cast<std::size_t>(t)][s];
      vals.insert(vals.end(), part.begin(), part.end());
    }
    // Use partial nth_element when bucket is large (e.g. tied/discrete data), else sort.
    if (vals.size() <= 8192) {
      std::sort(vals.begin(), vals.end());
      for (std::size_t ri = 0; ri < all_ranks.size(); ++ri) {
        if (all_ranks[ri] >= b_start && all_ranks[ri] < b_end) {
          rank_vals[ri] = vals[all_ranks[ri] - b_start];
        }
      }
    } else {
      for (std::size_t ri = 0; ri < all_ranks.size(); ++ri) {
        if (all_ranks[ri] >= b_start && all_ranks[ri] < b_end) {
          const std::size_t local_r = all_ranks[ri] - b_start;
          std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(local_r),
                           vals.end());
          rank_vals[ri] = vals[local_r];
        }
      }
    }
  }

  auto lookup_rank = [&](std::size_t r) -> double {
    const auto it = std::lower_bound(all_ranks.begin(), all_ranks.end(), r);
    return rank_vals[static_cast<std::size_t>(it - all_ranks.begin())];
  };

  for (int k = 0; k < n_probs; ++k) {
    const double v_lo = lookup_rank(req_lo[static_cast<std::size_t>(k)]);
    const double v_hi = lookup_rank(req_hi[static_cast<std::size_t>(k)]);
    const double f = req_frac[static_cast<std::size_t>(k)];
    q_out[k] = (1.0 - f) * v_lo + f * v_hi;
  }
}

namespace detail {

constexpr int kMaxSplineOrd = 12;

// Evaluate the `ord` non-zero B-spline basis values at x in [aknots[ord-1], aknots[m-ord]].
// Returns starting raw basis column index `col0 = curs - (ord - 1)`.
SM_INLINE int eval_deboor(const double* __restrict__ aknots, int m, int ord, double x,
                          double* __restrict__ b) {
  const int hi_idx = m - ord;
  int curs = ord - 1;
  if (x >= aknots[hi_idx]) {
    curs = hi_idx - 1;
  } else {
    const int n_int = hi_idx - (ord - 1);
    if (n_int <= 16) {
      while (curs + 1 < hi_idx && x >= aknots[curs + 1]) {
        ++curs;
      }
    } else {
      const double* it = std::upper_bound(aknots + ord, aknots + hi_idx, x);
      curs = static_cast<int>((it - aknots) - 1);
    }
  }

  double left[kMaxSplineOrd];
  double right[kMaxSplineOrd];
  b[0] = 1.0;
  for (int r = 1; r < ord; ++r) {
    left[r] = x - aknots[curs + 1 - r];
    right[r] = aknots[curs + r] - x;
    double saved = 0.0;
    for (int j = 0; j < r; ++j) {
      const double denom = right[j + 1] + left[r - j];
      const double term = denom > 0.0 ? (b[j] / denom) : 0.0;
      b[j] = saved + right[j + 1] * term;
      saved = left[r - j] * term;
    }
    b[r] = saved;
  }
  return curs - (ord - 1);
}

}  // namespace detail

// Multi-threaded exact B-spline basis evaluation matching splines::bs().
// Writes an n x ncol_out column-major matrix directly into `out`.
// Supports optional outside-boundary Taylor extrapolation via (piv_l, poly_l) and
// (piv_r, poly_r), each row-major ord x ncol_out.
inline void eval_bs_basis(const double* x, std::size_t n, const double* aknots, int m, int ord,
                          bool include_intercept, double b_lo, double b_hi, double piv_l,
                          const double* poly_l, double piv_r, const double* poly_r, int ncol_out,
                          int threads, double* out) {
  if (ord < 2 || ord > detail::kMaxSplineOrd || m < 2 * ord) {
    fail("internal: invalid spline order or knot vector in eval_bs_basis().");
  }
  const int team = std::max(1, std::min(threads, n < 8192 ? 1 : static_cast<int>(n / 4096)));

  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
    const std::size_t cnt = end - beg;
    for (int c = 0; c < ncol_out; ++c) {
      std::fill_n(out + static_cast<std::size_t>(c) * n + beg, cnt, 0.0);
    }
    double b[detail::kMaxSplineOrd];
    for (std::size_t i = beg; i < end; ++i) {
      const double xi = x[i];
      if (xi < b_lo && poly_l != nullptr) {
        const double dx = xi - piv_l;
        for (int c = 0; c < ncol_out; ++c) {
          double acc = poly_l[static_cast<std::size_t>(ord - 1) * ncol_out + c];
          for (int d = ord - 2; d >= 0; --d) {
            acc = acc * dx + poly_l[static_cast<std::size_t>(d) * ncol_out + c];
          }
          out[static_cast<std::size_t>(c) * n + i] = acc;
        }
      } else if (xi > b_hi && poly_r != nullptr) {
        const double dx = xi - piv_r;
        for (int c = 0; c < ncol_out; ++c) {
          double acc = poly_r[static_cast<std::size_t>(ord - 1) * ncol_out + c];
          for (int d = ord - 2; d >= 0; --d) {
            acc = acc * dx + poly_r[static_cast<std::size_t>(d) * ncol_out + c];
          }
          out[static_cast<std::size_t>(c) * n + i] = acc;
        }
      } else {
        const int col0 = detail::eval_deboor(aknots, m, ord, xi, b);
        const int shift = include_intercept ? 0 : 1;
        for (int j = 0; j < ord; ++j) {
          const int c = col0 + j - shift;
          if (c >= 0 && c < ncol_out) {
            out[static_cast<std::size_t>(c) * n + i] = b[j];
          }
        }
      }
    }
  });
}

// Multi-threaded exact Natural Cubic Spline basis evaluation matching splines::ns().
// `proj` is a row-major (m - 4) x ncol_out matrix projecting the raw cubic B-spline
// basis onto the natural boundary QR null space (row 0 is zeroed when !intercept).
// Outside-boundary linear extrapolation uses `ext_l0/l1` and `ext_r0/r1` (length ncol_out).
inline void eval_ns_basis(const double* x, std::size_t n, const double* aknots, int m, double b_lo,
                          double b_hi, const double* proj, const double* ext_l0,
                          const double* ext_l1, const double* ext_r0, const double* ext_r1,
                          int ncol_out, int threads, double* out) {
  if (m < 8 || proj == nullptr || ncol_out < 1) {
    fail("internal: invalid natural spline specification in eval_ns_basis().");
  }
  const int team = std::max(1, std::min(threads, n < 8192 ? 1 : static_cast<int>(n / 4096)));

  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
    double b[4];
    for (std::size_t i = beg; i < end; ++i) {
      const double xi = x[i];
      if (xi < b_lo && ext_l0 != nullptr && ext_l1 != nullptr) {
        const double dx = xi - b_lo;
        for (int c = 0; c < ncol_out; ++c) {
          out[static_cast<std::size_t>(c) * n + i] = ext_l0[c] + dx * ext_l1[c];
        }
      } else if (xi > b_hi && ext_r0 != nullptr && ext_r1 != nullptr) {
        const double dx = xi - b_hi;
        for (int c = 0; c < ncol_out; ++c) {
          out[static_cast<std::size_t>(c) * n + i] = ext_r0[c] + dx * ext_r1[c];
        }
      } else {
        const int col0 = detail::eval_deboor(aknots, m, 4, xi, b);
        const double* p0 = proj + static_cast<std::size_t>(col0) * ncol_out;
        const double* p1 = p0 + ncol_out;
        const double* p2 = p1 + ncol_out;
        const double* p3 = p2 + ncol_out;
        const double b0 = b[0];
        const double b1 = b[1];
        const double b2 = b[2];
        const double b3 = b[3];
        for (int c = 0; c < ncol_out; ++c) {
          out[static_cast<std::size_t>(c) * n + i] =
              b0 * p0[c] + b1 * p1[c] + b2 * p2[c] + b3 * p3[c];
        }
      }
    }
  });
}

// Multi-threaded exact integer power x[i]^exp (exp >= 2) using binary squaring.
inline void eval_int_power(const double* x, std::size_t n, int exp, int threads, double* out) {
  const int team = std::max(1, std::min(threads, n < 32768 ? 1 : static_cast<int>(n / 16384)));
  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
    switch (exp) {
      case 2:
        for (std::size_t i = beg; i < end; ++i) {
          const double v = x[i];
          out[i] = v * v;
        }
        break;
      case 3:
        for (std::size_t i = beg; i < end; ++i) {
          const double v = x[i];
          out[i] = v * v * v;
        }
        break;
      case 4:
        for (std::size_t i = beg; i < end; ++i) {
          const double v2 = x[i] * x[i];
          out[i] = v2 * v2;
        }
        break;
      case 5:
        for (std::size_t i = beg; i < end; ++i) {
          const double v = x[i];
          const double v2 = v * v;
          out[i] = v2 * v2 * v;
        }
        break;
      case 6:
        for (std::size_t i = beg; i < end; ++i) {
          const double v = x[i];
          const double v3 = v * v * v;
          out[i] = v3 * v3;
        }
        break;
      default:
        for (std::size_t i = beg; i < end; ++i) {
          double base = x[i];
          double acc = 1.0;
          int e = exp;
          while (e > 0) {
            if (e & 1) {
              acc *= base;
            }
            e >>= 1;
            if (e > 0) {
              base *= base;
            }
          }
          out[i] = acc;
        }
        break;
    }
  });
}

// Multi-threaded SIMD natural logarithm (matches std::log for non-positive / non-finite).
namespace detail {

template <int W>
SM_INLINE void eval_log_range(const double* __restrict__ x, std::size_t beg, std::size_t end,
                              double* __restrict__ out) {
  std::size_t i = beg;
#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    const P zero(0.0);
    const P big(1e300);
    for (; i + static_cast<std::size_t>(W) <= end; i += static_cast<std::size_t>(W)) {
      const P v = P::load(x + i);
      if (smkov::simd::all((v > zero) & (v < big))) {
        smkov::math::log(v).store(out + i);
      } else {
        for (int lane = 0; lane < W; ++lane) {
          out[i + static_cast<std::size_t>(lane)] = std::log(x[i + static_cast<std::size_t>(lane)]);
        }
      }
    }
  }
#endif
  for (; i < end; ++i) {
    const double v = x[i];
    out[i] = (v > 0.0 && v < 1e300) ? smkov::math::log(v) : std::log(v);
  }
}

#if SM_HAVE_SIMD
SM_FLATTEN inline void eval_log_base(const double* x, std::size_t beg, std::size_t end,
                                     double* out) {
  eval_log_range<SM_NATIVE_WIDTH>(x, beg, end, out);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void eval_log_avx2(const double* x,
                                                                       std::size_t beg,
                                                                       std::size_t end,
                                                                       double* out) {
  eval_log_range<4>(x, beg, end, out);
}
#endif
#else
inline void eval_log_base(const double* x, std::size_t beg, std::size_t end, double* out) {
  eval_log_range<1>(x, beg, end, out);
}
#endif

}  // namespace detail

inline void eval_log_vec(const double* x, std::size_t n, int threads, double* out) {
  const int team = std::max(1, std::min(threads, n < 32768 ? 1 : static_cast<int>(n / 16384)));
  const bool avx2 = detail::use_avx2_dispatch();
  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
    if (avx2) {
      detail::eval_log_avx2(x, beg, end, out);
      return;
    }
#else
    (void)avx2;
#endif
    detail::eval_log_base(x, beg, end, out);
  });
}

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_PREP_H
