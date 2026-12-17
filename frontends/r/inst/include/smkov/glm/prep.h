// Multi-threaded exact feature preparation helpers for smkov::glm:
//   - Exact R type-7 order-statistic quantiles via parallel histogram filtering
//   - Exact De Boor B-spline and projected natural cubic spline basis evaluation
//   - Multi-threaded SIMD integer powers and logarithms

#ifndef SMKOV_GLM_PREP_H
#define SMKOV_GLM_PREP_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace smkov {
namespace glm {
namespace detail {

inline bool use_avx2_dispatch() {
#if SM_HAVE_SIMD && SM_X86_DISPATCH
  return smkov::detail::cpu_has_avx2_fma();
#else
  return false;
#endif
}

// Define runtime AVX2+FMA / native SIMD dispatch wrapper `name` forwarding to `impl<W>`.
#if SM_HAVE_SIMD && SM_X86_DISPATCH
#define SM_GLM_DISPATCH_FN(ret, name, impl, params, args)                        \
  SM_FLATTEN inline ret name##_base params {                                     \
    return impl<SM_NATIVE_WIDTH> args;                                           \
  }                                                                              \
  __attribute__((target("avx2,fma"), flatten)) inline ret name##_avx2 params {   \
    return impl<4> args;                                                         \
  }                                                                              \
  inline ret name params {                                                       \
    return use_avx2_dispatch() ? name##_avx2 args : name##_base args;            \
  }
#elif SM_HAVE_SIMD
#define SM_GLM_DISPATCH_FN(ret, name, impl, params, args) \
  SM_FLATTEN inline ret name params {                     \
    return impl<SM_NATIVE_WIDTH> args;                    \
  }
#else
#define SM_GLM_DISPATCH_FN(ret, name, impl, params, args) \
  inline ret name params {                                \
    return impl<1> args;                                  \
  }
#endif

}  // namespace detail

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
      auto eval_extrap = [&](double dx, const double* poly) {
        for (int c = 0; c < ncol_out; ++c) {
          double acc = poly[static_cast<std::size_t>(ord - 1) * ncol_out + c];
          for (int d = ord - 2; d >= 0; --d)
            acc = acc * dx + poly[static_cast<std::size_t>(d) * ncol_out + c];
          out[static_cast<std::size_t>(c) * n + i] = acc;
        }
      };
      if (xi < b_lo && poly_l != nullptr) {
        eval_extrap(xi - piv_l, poly_l);
      } else if (xi > b_hi && poly_r != nullptr) {
        eval_extrap(xi - piv_r, poly_r);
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

SM_GLM_DISPATCH_FN(void, eval_log_dispatch, eval_log_range,
                   (const double* x, std::size_t beg, std::size_t end, double* out),
                   (x, beg, end, out))

}  // namespace detail

inline void eval_log_vec(const double* x, std::size_t n, int threads, double* out) {
  const int team = std::max(1, std::min(threads, n < 32768 ? 1 : static_cast<int>(n / 16384)));
  smkov::threading::for_static(team, n, [&](int, std::size_t beg, std::size_t end) {
    detail::eval_log_dispatch(x, beg, end, out);
  });
}

}  // namespace glm
}  // namespace smkov

namespace smkov {
namespace glm {

namespace detail {

// Evaluate the `ord` non-zero B-spline derivatives of order `deriv` (0 <= deriv < ord)
// at scalar `x` on knot vector `aknots[0..m-1]`. Returns starting column index `col0`.
inline int eval_deboor_deriv_scratch(const double* aknots, int m, int ord, int deriv, double x,
                                     double* out, double* scratch) {
  int curs = ord;
  if (x >= aknots[m - ord]) {
    curs = m - ord;
  } else {
    int lo = ord;
    int hi = m - ord;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (aknots[mid] <= x) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    curs = lo;
  }

  const int r0 = ord - deriv;
  double* b = scratch;
  double* deltal = b + ord;
  double* deltar = deltal + ord;
  double* next_b = deltar + ord;
  b[0] = 1.0;
  for (int r = 1; r < r0; ++r) {
    deltar[r - 1] = aknots[curs + r - 1] - x;
    deltal[r - 1] = x - aknots[curs - r];
    double saved = 0.0;
    for (int j = 0; j < r; ++j) {
      const double denom = deltar[j] + deltal[r - 1 - j];
      const double term = denom != 0.0 ? b[j] / denom : 0.0;
      b[j] = saved + deltar[j] * term;
      saved = deltal[r - 1 - j] * term;
    }
    b[r] = saved;
  }

  for (int k = r0 + 1; k <= ord; ++k) {
    const double scale = static_cast<double>(k - 1);
    for (int j = 0; j < k; ++j) {
      double val = 0.0;
      if (j > 0) {
        const double denom = aknots[curs + j - 1] - aknots[curs - k + j];
        if (denom != 0.0) {
          val += b[j - 1] / denom;
        }
      }
      if (j < k - 1) {
        const double denom = aknots[curs + j] - aknots[curs - k + j + 1];
        if (denom != 0.0) {
          val -= b[j] / denom;
        }
      }
      next_b[j] = scale * val;
    }
    for (int j = 0; j < k; ++j) {
      b[j] = next_b[j];
    }
  }

  for (int j = 0; j < ord; ++j) {
    out[j] = b[j];
  }
  return curs - ord;
}

inline int eval_deboor_deriv(const double* aknots, int m, int ord, int deriv, double x,
                             double* out) {
  if (ord < 1 || deriv < 0 || deriv >= ord || ord > m / 2) {
    fail("internal: invalid arguments to eval_deboor_deriv().");
  }
  if (ord <= kMaxSplineOrd) {
    double scratch[4 * kMaxSplineOrd];
    return eval_deboor_deriv_scratch(aknots, m, ord, deriv, x, out, scratch);
  }
  std::vector<double> scratch(4 * static_cast<std::size_t>(ord));
  return eval_deboor_deriv_scratch(aknots, m, ord, deriv, x, out, scratch.data());
}

inline std::vector<double> make_augmented_knots(const double* iknots, int n_iknots, double b_lo,
                                                double b_hi, int ord) {
  std::vector<double> aknots;
  aknots.reserve(static_cast<std::size_t>(2 * ord + n_iknots));
  for (int i = 0; i < ord; ++i) {
    aknots.push_back(b_lo);
    aknots.push_back(b_hi);
  }
  for (int i = 0; i < n_iknots; ++i) {
    aknots.push_back(iknots[i]);
  }
  std::sort(aknots.begin(), aknots.end());
  return aknots;
}

// Compute the K x (K - 2) natural-spline QR nullspace projection matching R's
// `t(qr.qty(qr(t(const)), diag(K)))[, -(1:2)]` using LINPACK dqrdc2 Householder
// reflection signs so basis columns and coefficients agree with splines::ns().
inline void natural_spline_qr_projection(const double* c0, const double* c1, int k,
                                         std::vector<double>& proj_row_major) {
  if (k < 3) {
    fail("internal: natural spline requires at least 3 raw basis columns.");
  }
  // Column 0 of A = c0, column 1 of A = c1 (both length k).
  std::vector<double> v0(c0, c0 + k);
  std::vector<double> a1(c1, c1 + k);

  double nrm0 = 0.0;
  for (int i = 0; i < k; ++i) {
    nrm0 += v0[static_cast<std::size_t>(i)] * v0[static_cast<std::size_t>(i)];
  }
  nrm0 = std::sqrt(nrm0);
  if (!(nrm0 > 0.0)) {
    fail("internal: degenerate natural spline boundary constraint.");
  }
  const double alpha0 = (v0[0] < 0.0) ? -nrm0 : nrm0;
  for (int i = 0; i < k; ++i) {
    v0[static_cast<std::size_t>(i)] /= alpha0;
  }
  v0[0] += 1.0;
  const double tau0 = v0[0];

  // Apply H0 to a1.
  double dot01 = 0.0;
  for (int i = 0; i < k; ++i) {
    dot01 += v0[static_cast<std::size_t>(i)] * a1[static_cast<std::size_t>(i)];
  }
  const double s01 = -dot01 / tau0;
  for (int i = 0; i < k; ++i) {
    a1[static_cast<std::size_t>(i)] += s01 * v0[static_cast<std::size_t>(i)];
  }

  // Householder vector v1 on rows 1..k-1 of a1.
  std::vector<double> v1(static_cast<std::size_t>(k - 1));
  double nrm1 = 0.0;
  for (int i = 1; i < k; ++i) {
    const double val = a1[static_cast<std::size_t>(i)];
    v1[static_cast<std::size_t>(i - 1)] = val;
    nrm1 += val * val;
  }
  nrm1 = std::sqrt(nrm1);
  if (!(nrm1 > 0.0)) {
    fail("internal: rank-deficient natural spline boundary constraints.");
  }
  const double alpha1 = (v1[0] < 0.0) ? -nrm1 : nrm1;
  for (int i = 0; i < k - 1; ++i) {
    v1[static_cast<std::size_t>(i)] /= alpha1;
  }
  v1[0] += 1.0;
  const double tau1 = v1[0];

  // Column c of Q[:, 2..k-1] is H0 * H1 * e_{c + 2}.
  const int ncol_out = k - 2;
  proj_row_major.assign(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncol_out), 0.0);
  std::vector<double> col(static_cast<std::size_t>(k), 0.0);
  for (int c = 0; c < ncol_out; ++c) {
    std::fill(col.begin(), col.end(), 0.0);
    col[static_cast<std::size_t>(c + 2)] = 1.0;
    // Apply H1 on rows 1..k-1:
    const double s1 = -v1[static_cast<std::size_t>(c + 1)] / tau1;
    for (int i = 1; i < k; ++i) {
      col[static_cast<std::size_t>(i)] += s1 * v1[static_cast<std::size_t>(i - 1)];
    }
    // Apply H0 on rows 0..k-1:
    double d0 = 0.0;
    for (int i = 0; i < k; ++i) {
      d0 += v0[static_cast<std::size_t>(i)] * col[static_cast<std::size_t>(i)];
    }
    const double s0 = -d0 / tau0;
    for (int i = 0; i < k; ++i) {
      col[static_cast<std::size_t>(i)] += s0 * v0[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < k; ++i) {
      proj_row_major[static_cast<std::size_t>(i) * ncol_out + c] = col[static_cast<std::size_t>(i)];
    }
  }
}

inline std::vector<double> natural_spline_projection(const std::vector<double>& aknots, double b_lo,
                                                     double b_hi, int shift) {
  const int m = static_cast<int>(aknots.size());
  const int n_raw = m - 4;
  const int k = n_raw - shift;
  const int ncol_out = k - 2;
  if (ncol_out < 1) {
    fail("internal: natural spline basis has zero columns.");
  }

  // Second derivatives at b_lo and b_hi.
  std::vector<double> c_lo(static_cast<std::size_t>(k), 0.0);
  std::vector<double> c_hi(static_cast<std::size_t>(k), 0.0);
  double b[4];
  const int col_lo = detail::eval_deboor_deriv(aknots.data(), m, 4, 2, b_lo, b);
  for (int j = 0; j < 4; ++j) {
    const int idx = col_lo + j - shift;
    if (idx >= 0 && idx < k) {
      c_lo[static_cast<std::size_t>(idx)] = b[j];
    }
  }
  const int col_hi = detail::eval_deboor_deriv(aknots.data(), m, 4, 2, b_hi, b);
  for (int j = 0; j < 4; ++j) {
    const int idx = col_hi + j - shift;
    if (idx >= 0 && idx < k) {
      c_hi[static_cast<std::size_t>(idx)] = b[j];
    }
  }

  std::vector<double> proj_eff;
  detail::natural_spline_qr_projection(c_lo.data(), c_hi.data(), k, proj_eff);

  std::vector<double> proj(static_cast<std::size_t>(n_raw) * static_cast<std::size_t>(ncol_out),
                           0.0);
  for (int r = 0; r < k; ++r) {
    std::copy_n(proj_eff.data() + static_cast<std::size_t>(r) * ncol_out, ncol_out,
                proj.data() + static_cast<std::size_t>(r + shift) * ncol_out);
  }
  return proj;
}

inline void projected_spline_derivative(const std::vector<double>& aknots,
                                        const std::vector<double>& projection, int columns,
                                        double pivot, int derivative, double* output) {
  double values[4];
  const int first = eval_deboor_deriv(aknots.data(), static_cast<int>(aknots.size()), 4, derivative,
                                      pivot, values);
  for (int j = 0; j < 4; ++j) {
    const double* row = projection.data() + static_cast<std::size_t>(first + j) * columns;
    for (int col = 0; col < columns; ++col) {
      output[col] += values[j] * row[col];
    }
  }
}

inline std::vector<double> bspline_taylor(const std::vector<double>& knots, int order, int shift,
                                          double pivot) {
  const int knot_count = static_cast<int>(knots.size());
  const int columns = knot_count - order - shift;
  std::vector<double> coefficients(static_cast<std::size_t>(order) * columns, 0.0);
  std::vector<double> values(static_cast<std::size_t>(order));
  double inverse_factorial = 1.0;
  for (int derivative = 0; derivative < order; ++derivative) {
    if (derivative > 1) {
      inverse_factorial /= static_cast<double>(derivative);
    }
    const int first =
        eval_deboor_deriv(knots.data(), knot_count, order, derivative, pivot, values.data()) -
        shift;
    for (int j = std::max(0, -first); j < order; ++j) {
      coefficients[static_cast<std::size_t>(derivative) * columns + first + j] =
          values[j] * inverse_factorial;
    }
  }
  return coefficients;
}

}  // namespace detail

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_PREP_H
