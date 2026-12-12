// GLM families, link functions, variance, deviance, and AIC for smkov.
//
// Pure header-only C++17 with no language runtime dependencies. Provides both
// scalar and SIMD-vectorised evaluation of inverse links, link derivatives,
// variance functions, IRLS working weights/scores, and unit deviances with
// strict domain guards matching R's stats::family() conventions.

#ifndef SMKOV_DETAIL_GLM_FAMILY_H
#define SMKOV_DETAIL_GLM_FAMILY_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/base/simd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace smkov {
namespace glm {

enum class FamilyKind : int {
  kGaussian = 0,
  kBinomial = 1,
  kPoisson = 2,
  kGamma = 3,
  kInverseGaussian = 4,
  kTweedie = 5,
  kNegBinomial = 6,
  kQuasi = 7,
  kQuasiBinomial = 8,
  kQuasiPoisson = 9
};

enum class LinkKind : int {
  kIdentity = 0,
  kLog = 1,
  kLogit = 2,
  kProbit = 3,
  kCauchit = 4,
  kCloglog = 5,
  kInverse = 6,
  kSqrt = 7,
  kInvMuSq = 8,
  kPower = 9
};

struct FamilySpec {
  FamilyKind family = FamilyKind::kGaussian;
  LinkKind link = LinkKind::kIdentity;
  double var_power = 0.0;   // Tweedie / quasi power p in V(mu) = mu^p
  double link_power = 1.0;  // Power link lambda in g(mu) = mu^lambda (0 => log)
  double theta = 1.0;       // Negative binomial dispersion parameter (> 0)
  bool estimate_theta = false;
  int quasi_var_kind = 0;  // 0=constant, 1=mu(1-mu), 2=mu, 3=mu^2, 4=mu^3, 5=mu^p
};

namespace detail {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kInvSqrtTwoPi = 0.39894228040143267794;
constexpr double kInvSqrtTwo = 0.70710678118654752440;
constexpr double kMachEps = 2.2204460492503131e-16;
constexpr double kProbEps = 2.2204460492503131e-16;
constexpr double kLogitBound = 30.0;
constexpr double kProbitBound = 8.2;
constexpr double kCloglogMin = -37.0;
constexpr double kCloglogMax = 3.6;
constexpr double kExpMax = 700.0;
constexpr double kExpMin = -700.0;
constexpr double kMinWeight = 1e-30;
constexpr double kMinVar = 1e-30;

inline bool is_canonical_link(const FamilySpec& spec) {
  switch (spec.family) {
    case FamilyKind::kGaussian:
      return spec.link == LinkKind::kIdentity;
    case FamilyKind::kBinomial:
    case FamilyKind::kQuasiBinomial:
      return spec.link == LinkKind::kLogit;
    case FamilyKind::kPoisson:
    case FamilyKind::kQuasiPoisson:
      return spec.link == LinkKind::kLog;
    case FamilyKind::kGamma:
      return spec.link == LinkKind::kInverse;
    case FamilyKind::kInverseGaussian:
      return spec.link == LinkKind::kInvMuSq;
    default:
      return false;
  }
}

inline bool is_unit_dispersion_family(FamilyKind family) {
  return family == FamilyKind::kBinomial || family == FamilyKind::kPoisson ||
         family == FamilyKind::kNegBinomial;
}

inline void validate_family(const FamilySpec& spec) {
  if (spec.family == FamilyKind::kTweedie) {
    if (!std::isfinite(spec.var_power) || (spec.var_power > 0.0 && spec.var_power < 1.0) ||
        spec.var_power < 0.0) {
      fail("Tweedie `var_power` must be 0 or >= 1 (got %g).", spec.var_power);
    }
  }
  if (spec.family == FamilyKind::kNegBinomial && !spec.estimate_theta) {
    if (!std::isfinite(spec.theta) || spec.theta <= 0.0) {
      fail("Negative binomial `theta` must be a positive finite number (got %g).", spec.theta);
    }
  }
  if (spec.link == LinkKind::kPower && !std::isfinite(spec.link_power)) {
    fail("Power link exponent must be finite.");
  }
}

// High-accuracy normal CDF Phi(x) and inverse normal CDF Phi^{-1}(p).
SM_INLINE double normal_cdf(double x) {
  return 0.5 * std::erfc(-x * kInvSqrtTwo);
}

SM_INLINE double normal_pdf(double x) {
  return kInvSqrtTwoPi * std::exp(-0.5 * x * x);
}

// Acklam's rational approximation refined by one Halley step (~1e-16 accuracy).
inline double normal_quantile(double p) {
  if (p <= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  if (p >= 1.0) {
    return std::numeric_limits<double>::infinity();
  }
  constexpr double kA1 = -3.969683028665376e+01;
  constexpr double kA2 = 2.209460984245205e+02;
  constexpr double kA3 = -2.759285104469687e+02;
  constexpr double kA4 = 1.383577518672690e+02;
  constexpr double kA5 = -3.066479806614716e+01;
  constexpr double kA6 = 2.506628277459239e+00;

  constexpr double kB1 = -5.447609879822406e+01;
  constexpr double kB2 = 1.615858368580409e+02;
  constexpr double kB3 = -1.556989798598866e+02;
  constexpr double kB4 = 6.680131188771972e+01;
  constexpr double kB5 = -1.328068155288572e+01;

  constexpr double kC1 = -7.784894002430293e-03;
  constexpr double kC2 = -3.223964580411365e-01;
  constexpr double kC3 = -2.400758277161838e+00;
  constexpr double kC4 = -2.549732539343734e+00;
  constexpr double kC5 = 4.374664141464968e+00;
  constexpr double kC6 = 2.938163982698783e+00;

  constexpr double kD1 = 7.784695709041462e-03;
  constexpr double kD2 = 3.224671290700398e-01;
  constexpr double kD3 = 2.445134137142996e+00;
  constexpr double kD4 = 3.754408661907416e+00;

  constexpr double kPLow = 0.02425;
  constexpr double kPHigh = 1.0 - kPLow;

  double x = 0.0;
  if (p < kPLow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((kC1 * q + kC2) * q + kC3) * q + kC4) * q + kC5) * q + kC6) /
        ((((kD1 * q + kD2) * q + kD3) * q + kD4) * q + 1.0);
  } else if (p <= kPHigh) {
    const double q = p - 0.5;
    const double r = q * q;
    x = (((((kA1 * r + kA2) * r + kA3) * r + kA4) * r + kA5) * r + kA6) * q /
        (((((kB1 * r + kB2) * r + kB3) * r + kB4) * r + kB5) * r + 1.0);
  } else {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((kC1 * q + kC2) * q + kC3) * q + kC4) * q + kC5) * q + kC6) /
        ((((kD1 * q + kD2) * q + kD3) * q + kD4) * q + 1.0);
  }

  const double err = normal_cdf(x) - p;
  const double pdf = normal_pdf(x);
  if (pdf > 0.0) {
    const double u = err / pdf;
    x -= u / (1.0 + 0.5 * x * u);
  }
  return x;
}

// ---- link functions ---------------------------------------------------------

SM_INLINE double link_fun(const FamilySpec& spec, double mu) {
  switch (spec.link) {
    case LinkKind::kIdentity:
      return mu;
    case LinkKind::kLog:
      return std::log(std::max(mu, kMachEps));
    case LinkKind::kLogit: {
      const double m = std::min(1.0 - kProbEps, std::max(kProbEps, mu));
      return std::log(m / (1.0 - m));
    }
    case LinkKind::kProbit: {
      const double m = std::min(1.0 - kProbEps, std::max(kProbEps, mu));
      return normal_quantile(m);
    }
    case LinkKind::kCauchit: {
      const double m = std::min(1.0 - kProbEps, std::max(kProbEps, mu));
      return std::tan(kPi * (m - 0.5));
    }
    case LinkKind::kCloglog: {
      const double m = std::min(1.0 - kProbEps, std::max(kProbEps, mu));
      return std::log(-std::log1p(-m));
    }
    case LinkKind::kInverse:
      return 1.0 / mu;
    case LinkKind::kSqrt:
      return std::sqrt(std::max(mu, 0.0));
    case LinkKind::kInvMuSq:
      return 1.0 / (mu * mu);
    case LinkKind::kPower:
      if (spec.link_power == 0.0) {
        return std::log(std::max(mu, kMachEps));
      }
      return std::pow(mu, spec.link_power);
  }
  return mu;
}

SM_INLINE double link_inv(const FamilySpec& spec, double eta) {
  switch (spec.link) {
    case LinkKind::kIdentity:
      return eta;
    case LinkKind::kLog: {
      const double e = std::min(kExpMax, std::max(kExpMin, eta));
      return std::max(smkov::math::exp(e), kMachEps);
    }
    case LinkKind::kLogit: {
      const double e = std::min(kLogitBound, std::max(-kLogitBound, eta));
      const double m = smkov::math::sigmoid(e);
      return std::min(1.0 - kProbEps, std::max(kProbEps, m));
    }
    case LinkKind::kProbit: {
      const double e = std::min(kProbitBound, std::max(-kProbitBound, eta));
      const double m = normal_cdf(e);
      return std::min(1.0 - kProbEps, std::max(kProbEps, m));
    }
    case LinkKind::kCauchit: {
      const double m = 0.5 + std::atan(eta) / kPi;
      return std::min(1.0 - kProbEps, std::max(kProbEps, m));
    }
    case LinkKind::kCloglog: {
      const double e = std::min(kCloglogMax, std::max(kCloglogMin, eta));
      const double m = -smkov::math::expm1(-smkov::math::exp(e));
      return std::min(1.0 - kProbEps, std::max(kProbEps, m));
    }
    case LinkKind::kInverse:
      return 1.0 / eta;
    case LinkKind::kSqrt:
      return eta * eta;
    case LinkKind::kInvMuSq:
      return 1.0 / std::sqrt(eta);
    case LinkKind::kPower:
      if (spec.link_power == 0.0) {
        const double e = std::min(kExpMax, std::max(kExpMin, eta));
        return std::max(smkov::math::exp(e), kMachEps);
      }
      return std::pow(eta, 1.0 / spec.link_power);
  }
  return eta;
}

SM_INLINE double mu_eta(const FamilySpec& spec, double eta, double mu) {
  switch (spec.link) {
    case LinkKind::kIdentity:
      return 1.0;
    case LinkKind::kLog:
      return std::max(mu, kMachEps);
    case LinkKind::kLogit: {
      if (std::fabs(eta) > kLogitBound) {
        return kMachEps;
      }
      return std::max(mu * (1.0 - mu), kMachEps);
    }
    case LinkKind::kProbit:
      return std::max(normal_pdf(eta), kMachEps);
    case LinkKind::kCauchit:
      return std::max(1.0 / (kPi * (1.0 + eta * eta)), kMachEps);
    case LinkKind::kCloglog: {
      const double e = std::min(kCloglogMax, std::max(kCloglogMin, eta));
      const double ex = smkov::math::exp(e);
      return std::max(ex * smkov::math::exp(-ex), kMachEps);
    }
    case LinkKind::kInverse:
      return -1.0 / (eta * eta);
    case LinkKind::kSqrt:
      return 2.0 * eta;
    case LinkKind::kInvMuSq:
      return -1.0 / (2.0 * eta * std::sqrt(eta));
    case LinkKind::kPower:
      if (spec.link_power == 0.0) {
        return std::max(mu, kMachEps);
      }
      return (1.0 / spec.link_power) * std::pow(eta, (1.0 / spec.link_power) - 1.0);
  }
  return 1.0;
}

SM_INLINE bool valid_eta(const FamilySpec& spec, double eta) {
  if (!std::isfinite(eta)) {
    return false;
  }
  switch (spec.link) {
    case LinkKind::kInverse:
      return eta != 0.0;
    case LinkKind::kInvMuSq:
      return eta > 0.0;
    case LinkKind::kPower:
      if (spec.link_power == 0.0) {
        return true;
      }
      return eta > 0.0;
    default:
      return true;
  }
}

SM_INLINE bool valid_mu(const FamilySpec& spec, double mu) {
  if (!std::isfinite(mu)) {
    return false;
  }
  switch (spec.family) {
    case FamilyKind::kGaussian:
      return true;
    case FamilyKind::kBinomial:
    case FamilyKind::kQuasiBinomial:
      return mu > 0.0 && mu < 1.0;
    case FamilyKind::kPoisson:
    case FamilyKind::kQuasiPoisson:
    case FamilyKind::kGamma:
    case FamilyKind::kInverseGaussian:
    case FamilyKind::kNegBinomial:
      return mu > 0.0;
    case FamilyKind::kTweedie:
      return spec.var_power == 0.0 ? true : (mu > 0.0);
    case FamilyKind::kQuasi:
      if (spec.quasi_var_kind == 0) {
        return true;
      }
      if (spec.quasi_var_kind == 1) {
        return mu > 0.0 && mu < 1.0;
      }
      return mu > 0.0;
  }
  return true;
}

// ---- variance and unit deviance ---------------------------------------------

SM_INLINE double variance(const FamilySpec& spec, double mu) {
  switch (spec.family) {
    case FamilyKind::kGaussian:
      return 1.0;
    case FamilyKind::kBinomial:
    case FamilyKind::kQuasiBinomial:
      return std::max(mu * (1.0 - mu), kMinVar);
    case FamilyKind::kPoisson:
    case FamilyKind::kQuasiPoisson:
      return std::max(mu, kMinVar);
    case FamilyKind::kGamma:
      return std::max(mu * mu, kMinVar);
    case FamilyKind::kInverseGaussian:
      return std::max(mu * mu * mu, kMinVar);
    case FamilyKind::kTweedie:
      if (spec.var_power == 0.0) {
        return 1.0;
      }
      if (spec.var_power == 1.0) {
        return std::max(mu, kMinVar);
      }
      if (spec.var_power == 2.0) {
        return std::max(mu * mu, kMinVar);
      }
      return std::max(std::pow(mu, spec.var_power), kMinVar);
    case FamilyKind::kNegBinomial:
      return std::max(mu + (mu * mu) / spec.theta, kMinVar);
    case FamilyKind::kQuasi:
      switch (spec.quasi_var_kind) {
        case 0:
          return 1.0;
        case 1:
          return std::max(mu * (1.0 - mu), kMinVar);
        case 2:
          return std::max(mu, kMinVar);
        case 3:
          return std::max(mu * mu, kMinVar);
        case 4:
          return std::max(mu * mu * mu, kMinVar);
        default:
          return std::max(std::pow(mu, spec.var_power), kMinVar);
      }
  }
  return 1.0;
}

SM_INLINE FamilyKind effective_family(const FamilySpec& spec) noexcept {
  if (spec.family != FamilyKind::kQuasi) {
    return spec.family;
  }
  switch (spec.quasi_var_kind) {
    case 0:
      return FamilyKind::kGaussian;
    case 1:
      return FamilyKind::kBinomial;
    case 2:
      return FamilyKind::kPoisson;
    case 3:
      return FamilyKind::kGamma;
    case 4:
      return FamilyKind::kInverseGaussian;
    default:
      return FamilyKind::kTweedie;
  }
}

SM_INLINE double unit_deviance(const FamilySpec& spec, double y, double mu) {
  const FamilyKind eff = effective_family(spec);
  switch (eff) {
    case FamilyKind::kGaussian: {
      const double diff = y - mu;
      return diff * diff;
    }
    case FamilyKind::kBinomial:
    case FamilyKind::kQuasiBinomial: {
      const double m = std::min(1.0 - kProbEps, std::max(kProbEps, mu));
      double d = 0.0;
      if (y > 0.0) {
        d += y * smkov::math::log(y / m);
      }
      if (y < 1.0) {
        d += (1.0 - y) * smkov::math::log((1.0 - y) / (1.0 - m));
      }
      return 2.0 * d;
    }
    case FamilyKind::kPoisson:
    case FamilyKind::kQuasiPoisson: {
      const double m = std::max(mu, kMachEps);
      if (y > 0.0) {
        return 2.0 * (y * smkov::math::log(y / m) - (y - m));
      }
      return 2.0 * m;
    }
    case FamilyKind::kGamma: {
      const double m = std::max(mu, kMachEps);
      const double ratio = (y > 0.0 ? y : kMachEps) / m;
      return -2.0 * (smkov::math::log(ratio) - (y - m) / m);
    }
    case FamilyKind::kInverseGaussian: {
      const double m = std::max(mu, kMachEps);
      const double diff = y - m;
      return (diff * diff) / (y * m * m);
    }
    case FamilyKind::kTweedie: {
      const double p = spec.var_power;
      if (p == 0.0) {
        const double diff = y - mu;
        return diff * diff;
      }
      if (p == 1.0) {
        const double m = std::max(mu, kMachEps);
        return y > 0.0 ? 2.0 * (y * smkov::math::log(y / m) - (y - m)) : 2.0 * m;
      }
      if (p == 2.0) {
        const double m = std::max(mu, kMachEps);
        const double ratio = (y > 0.0 ? y : kMachEps) / m;
        return -2.0 * (smkov::math::log(ratio) - (y - m) / m);
      }
      const double m = std::max(mu, kMachEps);
      const double one_m_p = 1.0 - p;
      const double two_m_p = 2.0 - p;
      const double term1 = y > 0.0 ? std::pow(y, two_m_p) / (one_m_p * two_m_p) : 0.0;
      const double term2 = y * std::pow(m, one_m_p) / one_m_p;
      const double term3 = std::pow(m, two_m_p) / two_m_p;
      return std::max(0.0, 2.0 * (term1 - term2 + term3));
    }
    case FamilyKind::kNegBinomial: {
      const double m = std::max(mu, kMachEps);
      const double th = spec.theta;
      double d = 0.0;
      if (y > 0.0) {
        d += y * smkov::math::log(y / m);
      }
      d -= (y + th) * smkov::math::log((y + th) / (m + th));
      return std::max(0.0, 2.0 * d);
    }
    case FamilyKind::kQuasi:
      break;
  }
  return 0.0;
}

// Validate response and prior weights before IRLS starts (parallel for large N),
// simultaneously computing sum_w_out and n_pos_out in one pass.
inline void validate_response(const FamilySpec& spec, const double* y, const double* prior_w,
                              std::size_t n, int threads = 1, double* sum_w_out = nullptr,
                              std::size_t* n_pos_out = nullptr) {
  const FamilyKind eff = effective_family(spec);
  auto check_range = [&](std::size_t beg, std::size_t end, double& sw,
                         std::size_t& np) -> std::size_t {
    sw = 0.0;
    np = 0;
    for (std::size_t i = beg; i < end; ++i) {
      const double yi = y[i];
      const double wi = prior_w != nullptr ? prior_w[i] : 1.0;
      if (!std::isfinite(yi) || !std::isfinite(wi) || wi < 0.0) {
        return i;
      }
      if (wi == 0.0) {
        continue;
      }
      sw += wi;
      ++np;
      switch (eff) {
        case FamilyKind::kBinomial:
        case FamilyKind::kQuasiBinomial:
          if (yi < 0.0 || yi > 1.0) {
            return i;
          }
          break;
        case FamilyKind::kPoisson:
        case FamilyKind::kQuasiPoisson:
        case FamilyKind::kNegBinomial:
          if (yi < 0.0) {
            return i;
          }
          break;
        case FamilyKind::kGamma:
        case FamilyKind::kInverseGaussian:
          if (yi <= 0.0) {
            return i;
          }
          break;
        case FamilyKind::kTweedie:
          if ((spec.var_power >= 2.0 && yi <= 0.0) || (spec.var_power >= 1.0 && yi < 0.0)) {
            return i;
          }
          break;
        default:
          break;
      }
    }
    return n;
  };

  auto report_bad = [&](std::size_t i) {
    const double yi = y[i];
    const double wi = prior_w != nullptr ? prior_w[i] : 1.0;
    if (!std::isfinite(yi)) {
      fail("Response `y` contains non-finite value at observation %.0f.",
           static_cast<double>(i + 1));
    }
    if (!std::isfinite(wi) || wi < 0.0) {
      fail("Prior `weights` must be finite and non-negative (observation %.0f).",
           static_cast<double>(i + 1));
    }
    switch (eff) {
      case FamilyKind::kBinomial:
      case FamilyKind::kQuasiBinomial:
        fail("Binomial response `y` must lie in [0, 1] (got %g at observation %.0f).", yi,
             static_cast<double>(i + 1));
      case FamilyKind::kPoisson:
      case FamilyKind::kQuasiPoisson:
      case FamilyKind::kNegBinomial:
        fail("Count family response `y` must be >= 0 (got %g at observation %.0f).", yi,
             static_cast<double>(i + 1));
      case FamilyKind::kGamma:
      case FamilyKind::kInverseGaussian:
        fail("Positive continuous family response `y` must be > 0 (got %g at observation %.0f).",
             yi, static_cast<double>(i + 1));
      case FamilyKind::kTweedie:
        if (spec.var_power >= 2.0) {
          fail("Tweedie response `y` must be > 0 for var_power >= 2 (got %g at observation %.0f).",
               yi, static_cast<double>(i + 1));
        }
        fail("Tweedie response `y` must be >= 0 for var_power >= 1 (got %g at observation %.0f).",
             yi, static_cast<double>(i + 1));
      default:
        break;
    }
  };

  const int team = std::max(1, std::min(threads, n < 65536 ? 1 : static_cast<int>(n / 32768)));
  // for_static() runs a team of one in the calling thread.
  std::vector<std::size_t> t_bad(static_cast<std::size_t>(team), n);
  std::vector<double> t_sw(static_cast<std::size_t>(team), 0.0);
  std::vector<std::size_t> t_np(static_cast<std::size_t>(team), 0);
  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double sw = 0.0;
    std::size_t np = 0;
    t_bad[static_cast<std::size_t>(tid)] = check_range(beg, end, sw, np);
    t_sw[static_cast<std::size_t>(tid)] = sw;
    t_np[static_cast<std::size_t>(tid)] = np;
  });

  std::size_t best_bad = n;
  double sw_tot = 0.0;
  std::size_t np_tot = 0;
  for (int t = 0; t < team; ++t) {
    best_bad = std::min(best_bad, t_bad[static_cast<std::size_t>(t)]);
    sw_tot += t_sw[static_cast<std::size_t>(t)];
    np_tot += t_np[static_cast<std::size_t>(t)];
  }
  if (best_bad != n) {
    report_bad(best_bad);
  }
  if (sum_w_out != nullptr) {
    *sum_w_out = sw_tot;
  }
  if (n_pos_out != nullptr) {
    *n_pos_out = np_tot;
  }
}

// Initial fitted value mustart matching stats::family()$initialize conventions.
SM_INLINE double default_mustart(const FamilySpec& spec, double y, double pw) {
  switch (spec.family) {
    case FamilyKind::kGaussian:
      if ((spec.link == LinkKind::kLog || spec.link == LinkKind::kInverse) && y <= 0.0) {
        return 0.1;
      }
      return y;
    case FamilyKind::kBinomial:
    case FamilyKind::kQuasiBinomial: {
      const double denom = pw > 0.0 ? pw : 1.0;
      return (denom * y + 0.5) / (denom + 1.0);
    }
    case FamilyKind::kPoisson:
    case FamilyKind::kQuasiPoisson:
    case FamilyKind::kNegBinomial:
      return y + 0.1;
    case FamilyKind::kGamma:
    case FamilyKind::kInverseGaussian:
      return std::max(y, 1e-4);
    case FamilyKind::kTweedie:
      if (spec.var_power == 0.0) {
        return y;
      }
      return y > 0.0 ? y : 0.1;
    case FamilyKind::kQuasi:
      if (spec.quasi_var_kind == 1) {
        const double denom = pw > 0.0 ? pw : 1.0;
        return (denom * y + 0.5) / (denom + 1.0);
      }
      if (spec.quasi_var_kind >= 2) {
        return y > 0.0 ? y : 0.1;
      }
      return y;
  }
  return y;
}

// Deviance contribution of one block of rows and, when kWork is true, the IRLS
// working weight w and score g = w * (z - eta) of each row. SIMD fast paths
// handle Gaussian+identity, Poisson+log, Binomial+logit and Gamma+log; every
// other family/link pair uses the exact generic path. A row with an invalid
// eta or mu clears all_valid: the IRLS sweep gives it zero weight and
// continues, while the deviance-only evaluation returns +Inf at once.
template <int W, bool kWork>
SM_INLINE double eval_family_block(const FamilySpec& spec, const double* __restrict__ eta,
                                   const double* __restrict__ y, const double* __restrict__ pw,
                                   int count, double* __restrict__ w_out,
                                   double* __restrict__ g_out, bool& all_valid) {
  double block_dev = 0.0;
  all_valid = true;

#if SM_HAVE_SIMD
  if constexpr (W >= 2) {
    using P = smkov::simd::pack<W>;
    if (spec.family == FamilyKind::kGaussian && spec.link == LinkKind::kIdentity) {
      int i = 0;
      P dev_acc(0.0);
      for (; i + W <= count; i += W) {
        const P e = P::load(eta + i);
        const P yv = P::load(y + i);
        const P pv = pw != nullptr ? P::load(pw + i) : P(1.0);
        const P diff = yv - e;
        if constexpr (kWork) {
          pv.store(w_out + i);
          (pv * diff).store(g_out + i);
        }
        dev_acc += pv * diff * diff;
      }
      for (int lane = 0; lane < W; ++lane) {
        block_dev += dev_acc[lane];
      }
      for (; i < count; ++i) {
        const double pv = pw != nullptr ? pw[i] : 1.0;
        const double diff = y[i] - eta[i];
        if constexpr (kWork) {
          w_out[i] = pv;
          g_out[i] = pv * diff;
        }
        block_dev += pv * diff * diff;
      }
      return block_dev;
    }

    if ((spec.family == FamilyKind::kPoisson || spec.family == FamilyKind::kQuasiPoisson) &&
        spec.link == LinkKind::kLog) {
      int i = 0;
      P dev_acc(0.0);
      const P emax(kExpMax);
      const P emin(kExpMin);
      const P eps(kMachEps);
      const P zero(0.0);
      const P one(1.0);
      const P two(2.0);
      for (; i + W <= count; i += W) {
        const P e_raw = P::load(eta + i);
        const P e = smkov::math::fmin(emax, smkov::math::fmax(emin, e_raw));
        const P mu = smkov::math::fmax(smkov::math::exp(e), eps);
        const P yv = P::load(y + i);
        const P pv = pw != nullptr ? P::load(pw + i) : P(1.0);
        if constexpr (kWork) {
          (pv * mu).store(w_out + i);
          (pv * (yv - mu)).store(g_out + i);
        }
        // For y in {0, 1} and e in (-35, 700), mu = exp(e) > kMachEps and
        // y * log(y / mu) - (y - mu) == mu - y * (1 + e) exactly without log/div.
        const bool fast_01 =
            smkov::simd::all(((yv == 0.0) | (yv == 1.0)) & (e_raw > -35.0) & (e_raw < kExpMax));
        if (fast_01) {
          dev_acc += two * pv * (mu - yv * (one + e));
        } else {
          const P safe_y = smkov::simd::select(yv > zero, yv, one);
          const P log_term =
              smkov::simd::select(yv > zero, yv * smkov::math::log(safe_y / mu), zero);
          dev_acc += two * pv * (log_term - (yv - mu));
        }
      }
      for (int lane = 0; lane < W; ++lane) {
        block_dev += dev_acc[lane];
      }
      for (; i < count; ++i) {
        const double e = std::min(kExpMax, std::max(kExpMin, eta[i]));
        const double mu = std::max(smkov::math::exp(e), kMachEps);
        const double pv = pw != nullptr ? pw[i] : 1.0;
        if constexpr (kWork) {
          w_out[i] = pv * mu;
          g_out[i] = pv * (y[i] - mu);
        }
        block_dev += pv * unit_deviance(spec, y[i], mu);
      }
      return block_dev;
    }

    if ((spec.family == FamilyKind::kBinomial || spec.family == FamilyKind::kQuasiBinomial) &&
        spec.link == LinkKind::kLogit) {
      int i = 0;
      P dev_acc(0.0);
      const P bnd(kLogitBound);
      const P neg_bnd(-kLogitBound);
      const P eps(kProbEps);
      const P one_m_eps(1.0 - kProbEps);
      const P zero(0.0);
      const P one(1.0);
      const P two(2.0);
      for (; i + W <= count; i += W) {
        const P e_raw = P::load(eta + i);
        const P e = smkov::math::fmin(bnd, smkov::math::fmax(neg_bnd, e_raw));
        const P mu = smkov::math::fmin(one_m_eps, smkov::math::fmax(eps, smkov::math::sigmoid(e)));
        const P yv = P::load(y + i);
        const P pv = pw != nullptr ? P::load(pw + i) : P(1.0);
        if constexpr (kWork) {
          const P wt = smkov::math::fmax(mu * (one - mu), eps);
          (pv * wt).store(w_out + i);
          (pv * (yv - mu)).store(g_out + i);
        }
        const bool fast_01 = smkov::simd::all(((yv == 0.0) | (yv == 1.0)) & (e_raw > -kLogitBound) &
                                              (e_raw < kLogitBound));
        if (fast_01) {
          // Exact for y in {0, 1}: -log(mu) when y=1, -log(1-mu) when y=0.
          const P p_obs = smkov::simd::select(yv > zero, mu, one - mu);
          dev_acc += (-two) * pv * smkov::math::log(p_obs);
        } else {
          const P sy = smkov::simd::select(yv > zero, yv, one);
          const P s1y = smkov::simd::select(yv < one, one - yv, one);
          const P t1 = smkov::simd::select(yv > zero, yv * smkov::math::log(sy / mu), zero);
          const P t2 =
              smkov::simd::select(yv < one, (one - yv) * smkov::math::log(s1y / (one - mu)), zero);
          dev_acc += two * pv * (t1 + t2);
        }
      }
      for (int lane = 0; lane < W; ++lane) {
        block_dev += dev_acc[lane];
      }
      for (; i < count; ++i) {
        const double e = std::min(kLogitBound, std::max(-kLogitBound, eta[i]));
        const double mu = std::min(1.0 - kProbEps, std::max(kProbEps, smkov::math::sigmoid(e)));
        const double pv = pw != nullptr ? pw[i] : 1.0;
        if constexpr (kWork) {
          w_out[i] = pv * std::max(mu * (1.0 - mu), kProbEps);
          g_out[i] = pv * (y[i] - mu);
        }
        block_dev += pv * unit_deviance(spec, y[i], mu);
      }
      return block_dev;
    }

    if (spec.family == FamilyKind::kGamma && spec.link == LinkKind::kLog) {
      int i = 0;
      P dev_acc(0.0);
      const P emax(kExpMax);
      const P emin(kExpMin);
      const P eps(kMachEps);
      const P neg_two(-2.0);
      for (; i + W <= count; i += W) {
        const P e = smkov::math::fmin(emax, smkov::math::fmax(emin, P::load(eta + i)));
        const P mu = smkov::math::fmax(smkov::math::exp(e), eps);
        const P yv = P::load(y + i);
        const P pv = pw != nullptr ? P::load(pw + i) : P(1.0);
        if constexpr (kWork) {
          // For Gamma + log link: mu' = mu, V(mu) = mu^2 => w = pw, g = pw * (y - mu) / mu.
          pv.store(w_out + i);
          (pv * (yv - mu) / mu).store(g_out + i);
        }
        const P ratio = smkov::math::fmax(yv, eps) / mu;
        dev_acc += neg_two * pv * (smkov::math::log(ratio) - (yv - mu) / mu);
      }
      for (int lane = 0; lane < W; ++lane) {
        block_dev += dev_acc[lane];
      }
      for (; i < count; ++i) {
        const double e = std::min(kExpMax, std::max(kExpMin, eta[i]));
        const double mu = std::max(smkov::math::exp(e), kMachEps);
        const double pv = pw != nullptr ? pw[i] : 1.0;
        if constexpr (kWork) {
          w_out[i] = pv;
          g_out[i] = pv * (y[i] - mu) / mu;
        }
        block_dev += pv * unit_deviance(spec, y[i], mu);
      }
      return block_dev;
    }
  }
#endif

  const bool canonical = is_canonical_link(spec);
  for (int i = 0; i < count; ++i) {
    const double e = eta[i];
    const double pv = pw != nullptr ? pw[i] : 1.0;
    // An excluded row, or for the IRLS sweep an invalid one, has zero weight.
    auto skip_row = [&]() {
      if constexpr (kWork) {
        w_out[i] = 0.0;
        g_out[i] = 0.0;
      }
    };
    if (pv <= 0.0) {
      skip_row();
      continue;
    }
    if (!valid_eta(spec, e)) {
      all_valid = false;
      if constexpr (!kWork)
        return std::numeric_limits<double>::infinity();
      skip_row();
      continue;
    }
    const double mu = link_inv(spec, e);
    if (!valid_mu(spec, mu)) {
      all_valid = false;
      if constexpr (!kWork)
        return std::numeric_limits<double>::infinity();
      skip_row();
      continue;
    }
    if constexpr (kWork) {
      const double me = mu_eta(spec, e, mu);
      const double v = variance(spec, mu);
      if (canonical) {
        // Canonical links simplify mu' / V(mu) = 1 (or -1 for Gamma/IG where sign
        // is absorbed by mu'). Compute w = pw * me^2 / v, g = pw * me / v * (y - mu).
        if (spec.family == FamilyKind::kGamma || spec.family == FamilyKind::kInverseGaussian) {
          w_out[i] = pv * (me * me) / v;
          g_out[i] = pv * (me / v) * (y[i] - mu);
        } else {
          w_out[i] = pv * std::max(me, kMinWeight);
          g_out[i] = pv * (y[i] - mu);
        }
      } else {
        w_out[i] = pv * (me * me) / v;
        g_out[i] = pv * (me / v) * (y[i] - mu);
      }
    }
    block_dev += pv * unit_deviance(spec, y[i], mu);
  }
  return block_dev;
}

// The IRLS sweep's weights, scores and deviance for one block of rows.
template <int W>
SM_INLINE double eval_irls_block(const FamilySpec& spec, const double* __restrict__ eta,
                                 const double* __restrict__ y, const double* __restrict__ pw,
                                 int count, double* __restrict__ w_out, double* __restrict__ g_out,
                                 bool& all_valid) {
  return eval_family_block<W, true>(spec, eta, y, pw, count, w_out, g_out, all_valid);
}

// Deviance only, for the backtracking line search: +Inf once a row is invalid.
template <int W>
SM_INLINE double eval_deviance_block(const FamilySpec& spec, const double* __restrict__ eta,
                                     const double* __restrict__ y, const double* __restrict__ pw,
                                     int count, bool& all_valid) {
  return eval_family_block<W, false>(spec, eta, y, pw, count, nullptr, nullptr, all_valid);
}

// Use the caller's log implementation to preserve the fixed-fit and profile paths.
template <class Log>
SM_INLINE double nb_log_likelihood(double y, double mu, double theta, double lgamma_theta,
                                   Log log_fn) {
  const double m = std::max(mu, kMachEps);
  return std::lgamma(y + theta) - lgamma_theta - std::lgamma(y + 1.0) +
         theta * log_fn(theta / (theta + m)) + y * log_fn(m / (theta + m));
}

// AIC at the final profiled theta, counting theta as an estimated parameter.
inline double compute_nb_profile_aic(double theta, const double* y, const double* mu,
                                     const double* pw, std::size_t n, int rank) {
  const double lgamma_theta = std::lgamma(theta);
  double ll = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double w = pw != nullptr ? pw[i] : 1.0;
    if (w <= 0.0) {
      continue;
    }
    ll += w *
          nb_log_likelihood(y[i], mu[i], theta, lgamma_theta, [](double x) { return std::log(x); });
  }
  return -2.0 * ll + 2.0 * static_cast<double>(rank + 1);
}

// Digamma and trigamma for negative binomial profile MLE of theta.
inline double digamma_approx(double x) {
  double result = 0.0;
  while (x < 7.0) {
    result -= 1.0 / x;
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  result +=
      std::log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0)));
  return result;
}

inline double trigamma_approx(double x) {
  double result = 0.0;
  while (x < 7.0) {
    result += 1.0 / (x * x);
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  result += inv + 0.5 * inv2 + inv * inv2 * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0)));
  return result;
}

struct NbThetaEstimate {
  double theta = 1.0;
  bool converged = false;
};

// Profile MLE for negative binomial theta given fixed mu (safeguarded Newton
// with bounded 1D log-grid + golden-section fallback on non-concave steps).
inline NbThetaEstimate estimate_nb_theta(const double* y, const double* mu, const double* pw,
                                         std::size_t n, double init_theta) {
  constexpr double kMinTheta = 1e-6;
  constexpr double kMaxTheta = 1e6;

  double sum_w = 0.0;
  double sum_mom = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double w = pw != nullptr ? pw[i] : 1.0;
    if (w <= 0.0) {
      continue;
    }
    const double m = std::max(mu[i], kMachEps);
    const double diff = y[i] - m;
    sum_w += w;
    sum_mom += w * ((diff * diff) / m - 1.0) / m;
  }
  double theta = init_theta > 0.0 ? init_theta : (sum_mom > 0.0 ? sum_w / sum_mom : 10.0);
  theta = std::min(kMaxTheta, std::max(1e-4, theta));

  auto profile_ll = [&](double th) -> double {
    const double log_th = std::log(th);
    const double lg_th = std::lgamma(th);
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double w = pw != nullptr ? pw[i] : 1.0;
      if (w <= 0.0) {
        continue;
      }
      const double m = std::max(mu[i], kMachEps);
      const double yi = y[i];
      total += w * (std::lgamma(yi + th) - lg_th + th * log_th - (yi + th) * std::log(m + th));
    }
    return total;
  };

  auto score_and_info = [&](double th, double& score, double& info) {
    score = 0.0;
    info = 0.0;
    const double dg_th = digamma_approx(th);
    const double tg_th = trigamma_approx(th);
    const double log_th = std::log(th);
    for (std::size_t i = 0; i < n; ++i) {
      const double w = pw != nullptr ? pw[i] : 1.0;
      if (w <= 0.0) {
        continue;
      }
      const double m = std::max(mu[i], kMachEps);
      const double yi = y[i];
      const double m_th = m + th;
      score +=
          w * (digamma_approx(yi + th) - dg_th + log_th + 1.0 - std::log(m_th) - (yi + th) / m_th);
      info += w * (tg_th - trigamma_approx(yi + th) - 1.0 / th + 2.0 / m_th -
                   (yi + th) / (m_th * m_th));
    }
  };

  double cur_ll = profile_ll(theta);
  bool need_fallback = true;
  for (int iter = 0; iter < 25; ++iter) {
    double score = 0.0;
    double info = 0.0;
    score_and_info(theta, score, info);
    if (!std::isfinite(score) || !std::isfinite(info) || info <= 1e-16) {
      break;
    }
    double delta = score / info;
    if (std::fabs(delta) > 0.5 * theta) {
      delta = (delta > 0.0 ? 0.5 : -0.5) * theta;
    }
    const double next_theta = std::min(kMaxTheta, std::max(kMinTheta, theta + delta));
    const double next_ll = profile_ll(next_theta);
    if (!std::isfinite(next_ll) || next_ll < cur_ll - 1e-10 * (1.0 + std::fabs(cur_ll))) {
      break;
    }
    const double rel = std::fabs(next_theta - theta) / std::max(1.0, theta);
    theta = next_theta;
    cur_ll = next_ll;
    if (rel < 1e-8) {
      if (theta > kMinTheta * 1.01 && theta < kMaxTheta * 0.99) {
        need_fallback = false;
      }
      break;
    }
  }

  if (!need_fallback) {
    return {theta, true};
  }

  // Bounded 1D search on log(theta) in [log(kMinTheta), log(kMaxTheta)].
  const double u_lo = std::log(kMinTheta);
  const double u_hi = std::log(kMaxTheta);
  constexpr int kGrid = 25;
  double grid_u[kGrid + 1];
  double grid_ll[kGrid + 1];
  for (int k = 0; k < kGrid; ++k) {
    grid_u[k] = u_lo + (u_hi - u_lo) * static_cast<double>(k) / static_cast<double>(kGrid - 1);
    grid_ll[k] = profile_ll(std::exp(grid_u[k]));
  }
  int best_k = 0;
  double best_ll = grid_ll[0];
  for (int k = 1; k < kGrid; ++k) {
    if (std::isfinite(grid_ll[k]) && (!std::isfinite(best_ll) || grid_ll[k] > best_ll)) {
      best_ll = grid_ll[k];
      best_k = k;
    }
  }
  double a = grid_u[std::max(0, best_k - 1)];
  double b = grid_u[std::min(kGrid - 1, best_k + 1)];
  constexpr double kPhi = 0.6180339887498948482;
  double c = b - kPhi * (b - a);
  double d = a + kPhi * (b - a);
  double fc = profile_ll(std::exp(c));
  double fd = profile_ll(std::exp(d));
  for (int iter = 0; iter < 64 && (b - a) > 1e-9; ++iter) {
    if (fc < fd) {
      a = c;
      c = d;
      fc = fd;
      d = a + kPhi * (b - a);
      fd = profile_ll(std::exp(d));
    } else {
      b = d;
      d = c;
      fd = fc;
      c = b - kPhi * (b - a);
      fc = profile_ll(std::exp(c));
    }
  }
  const double u_best = 0.5 * (a + b);
  double th_best = std::min(kMaxTheta, std::max(kMinTheta, std::exp(u_best)));
  const double ll_best = profile_ll(th_best);
  if (std::isfinite(cur_ll) && (!std::isfinite(ll_best) || cur_ll > ll_best)) {
    th_best = theta;
  }
  const bool interior = th_best > kMinTheta * 1.01 && th_best < kMaxTheta * 0.99;
  return {th_best, interior && std::isfinite(profile_ll(th_best))};
}

}  // namespace detail

// Trim and lower-case a family or link name.
inline std::string normalized_name(std::string_view raw) {
  std::size_t lo = 0;
  std::size_t hi = raw.size();
  while (lo < hi && std::isspace(static_cast<unsigned char>(raw[lo]))) {
    ++lo;
  }
  while (hi > lo && std::isspace(static_cast<unsigned char>(raw[hi - 1u]))) {
    --hi;
  }
  std::string out(hi - lo, '\0');
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[lo + i])));
  }
  return out;
}

// The name of a link, for bindings that write its inverse in their own language.
inline const char* link_kind_name(LinkKind link) {
  switch (link) {
    case LinkKind::kIdentity:
      return "identity";
    case LinkKind::kLog:
      return "log";
    case LinkKind::kLogit:
      return "logit";
    case LinkKind::kProbit:
      return "probit";
    case LinkKind::kCauchit:
      return "cauchit";
    case LinkKind::kCloglog:
      return "cloglog";
    case LinkKind::kInverse:
      return "inverse";
    case LinkKind::kSqrt:
      return "sqrt";
    case LinkKind::kInvMuSq:
      return "1/mu^2";
    case LinkKind::kPower:
      return "power";
  }
  return "";
}

// Parse a canonical GLM link name ("identity", "log", "logit", "probit",
// "cauchit", "cloglog", "inverse"/"mu^-1", "sqrt"/"mu^0.5", "1/mu^2"/"mu^-2",
// or "mu^<finite-power>") into `out_link` and `out_power`.
inline void parse_link_name(std::string_view raw, LinkKind& out_link, double& out_power) {
  const std::string lname = normalized_name(raw);
  if (lname == "identity") {
    out_link = LinkKind::kIdentity;
    out_power = 1.0;
    return;
  }
  if (lname == "log") {
    out_link = LinkKind::kLog;
    out_power = 0.0;
    return;
  }
  if (lname == "logit") {
    out_link = LinkKind::kLogit;
    out_power = 1.0;
    return;
  }
  if (lname == "probit") {
    out_link = LinkKind::kProbit;
    out_power = 1.0;
    return;
  }
  if (lname == "cauchit") {
    out_link = LinkKind::kCauchit;
    out_power = 1.0;
    return;
  }
  if (lname == "cloglog") {
    out_link = LinkKind::kCloglog;
    out_power = 1.0;
    return;
  }
  if (lname == "inverse" || lname == "mu^-1") {
    out_link = LinkKind::kInverse;
    out_power = -1.0;
    return;
  }
  if (lname == "sqrt" || lname == "mu^0.5") {
    out_link = LinkKind::kSqrt;
    out_power = 0.5;
    return;
  }
  if (lname == "1/mu^2" || lname == "mu^-2") {
    out_link = LinkKind::kInvMuSq;
    out_power = -2.0;
    return;
  }
  if (lname.size() > 3u && lname.compare(0, 3, "mu^") == 0) {
    char* end = nullptr;
    const double pw = std::strtod(lname.c_str() + 3, &end);
    if (end != lname.c_str() + 3 && *end == '\0' && std::isfinite(pw)) {
      out_link = LinkKind::kPower;
      out_power = pw;
      return;
    }
  }
  fail(
      "Unsupported link function '%s'. Supported: identity, log, logit, probit, cauchit, "
      "cloglog, inverse, sqrt, 1/mu^2, power().",
      lname.c_str());
}

// Parse canonical GLM family, link, and optional quasi/Tweedie/NegBin parameters
// into a validated `FamilySpec`.
inline FamilySpec parse_family_spec(std::string_view raw_family, std::string_view raw_link,
                                    std::string_view raw_quasi_var = "constant",
                                    bool has_var_power = false, double var_power_in = 0.0,
                                    bool has_theta = false, double theta_in = 1.0,
                                    bool estimate_theta = false) {
  auto extract_first_number = [](const std::string& s, double fallback) {
    for (std::size_t i = 0; i < s.size(); ++i) {
      if (std::isdigit(static_cast<unsigned char>(s[i]))) {
        // Keep the sign, so that the checks of the parameter see a negative value.
        const char* begin = s.c_str() + (i > 0 && s[i - 1] == '-' ? i - 1 : i);
        char* end = nullptr;
        const double v = std::strtod(begin, &end);
        if (end != begin && std::isfinite(v)) {
          return v;
        }
      }
    }
    return fallback;
  };

  const std::string fname = normalized_name(raw_family);
  FamilySpec spec;
  if (fname == "gaussian") {
    spec.family = FamilyKind::kGaussian;
  } else if (fname == "binomial") {
    spec.family = FamilyKind::kBinomial;
  } else if (fname == "poisson") {
    spec.family = FamilyKind::kPoisson;
  } else if (fname == "gamma") {
    spec.family = FamilyKind::kGamma;
  } else if (fname == "inverse.gaussian") {
    spec.family = FamilyKind::kInverseGaussian;
  } else if (fname.compare(0, 7, "tweedie") == 0) {
    spec.family = FamilyKind::kTweedie;
    spec.var_power = has_var_power ? var_power_in : extract_first_number(fname, 1.5);
  } else if (fname.compare(0, 17, "negative binomial") == 0 || fname.compare(0, 6, "negbin") == 0) {
    spec.family = FamilyKind::kNegBinomial;
    if (estimate_theta) {
      spec.estimate_theta = true;
      spec.theta = 1.0;
    } else if (has_theta) {
      spec.theta = theta_in;
    } else {
      spec.theta = extract_first_number(fname, 1.0);
    }
  } else if (fname == "quasi") {
    spec.family = FamilyKind::kQuasi;
    const std::string vname = normalized_name(raw_quasi_var.empty() ? "constant" : raw_quasi_var);
    if (vname == "constant") {
      spec.quasi_var_kind = 0;
    } else if (vname == "mu(1-mu)") {
      spec.quasi_var_kind = 1;
    } else if (vname == "mu") {
      spec.quasi_var_kind = 2;
    } else if (vname == "mu^2") {
      spec.quasi_var_kind = 3;
    } else if (vname == "mu^3") {
      spec.quasi_var_kind = 4;
    } else {
      fail("Unsupported quasi variance function '%s'.", vname.c_str());
    }
  } else if (fname == "quasibinomial") {
    spec.family = FamilyKind::kQuasiBinomial;
  } else if (fname == "quasipoisson") {
    spec.family = FamilyKind::kQuasiPoisson;
  } else {
    const std::string orig(raw_family);
    fail(
        "Unsupported GLM family '%s'. Supported: gaussian, binomial, poisson, Gamma, "
        "inverse.gaussian, quasi, quasibinomial, quasipoisson, sm_tweedie(), sm_negbin().",
        orig.c_str());
  }
  parse_link_name(raw_link, spec.link, spec.link_power);
  return spec;
}

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_DETAIL_GLM_FAMILY_H
