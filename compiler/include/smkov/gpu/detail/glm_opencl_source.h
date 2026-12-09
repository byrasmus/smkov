// OpenCL C kernel source for strict IEEE-754 FP64 GLM IRLS and prediction.

#ifndef SMKOV_GPU_DETAIL_GLM_OPENCL_SOURCE_H
#define SMKOV_GPU_DETAIL_GLM_OPENCL_SOURCE_H

#include <smkov/glm/detail/glm_family.h>

#include <cstdio>
#include <string>

namespace smkov {
namespace gpu {
namespace detail {

inline std::string build_glm_opencl_source() {
  namespace gd = smkov::glm::detail;
  using FK = smkov::glm::FamilyKind;
  using LK = smkov::glm::LinkKind;
  char defs[2048];
  const int n = std::snprintf(
      defs, sizeof(defs),
      "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
      "#define GLM_K_MACH_EPS   %.17e\n"
      "#define GLM_K_PROB_EPS   %.17e\n"
      "#define GLM_K_LOGIT_BND  %.17e\n"
      "#define GLM_K_PROBIT_BND %.17e\n"
      "#define GLM_K_CLOG_MIN   %.17e\n"
      "#define GLM_K_CLOG_MAX   %.17e\n"
      "#define GLM_K_EXP_MAX    %.17e\n"
      "#define GLM_K_EXP_MIN    %.17e\n"
      "#define GLM_K_MIN_VAR    %.17e\n"
      "#define GLM_K_MIN_WT     %.17e\n"
      "#define GLM_K_PI         %.17e\n"
      "#define GLM_K_INV_SQRT2  %.17e\n"
      "#define GLM_K_INV_SQRT2P %.17e\n"
      "#define GLM_FAM_GAUSSIAN     %d\n"
      "#define GLM_FAM_BINOMIAL     %d\n"
      "#define GLM_FAM_POISSON      %d\n"
      "#define GLM_FAM_GAMMA        %d\n"
      "#define GLM_FAM_INV_GAUSSIAN %d\n"
      "#define GLM_FAM_TWEEDIE      %d\n"
      "#define GLM_FAM_NEGBINOMIAL  %d\n"
      "#define GLM_FAM_QUASI        %d\n"
      "#define GLM_FAM_QUASIBIN     %d\n"
      "#define GLM_FAM_QUASIPOIS    %d\n"
      "#define GLM_LINK_IDENTITY    %d\n"
      "#define GLM_LINK_LOG         %d\n"
      "#define GLM_LINK_LOGIT       %d\n"
      "#define GLM_LINK_PROBIT      %d\n"
      "#define GLM_LINK_CAUCHIT     %d\n"
      "#define GLM_LINK_CLOGLOG     %d\n"
      "#define GLM_LINK_INVERSE     %d\n"
      "#define GLM_LINK_SQRT        %d\n"
      "#define GLM_LINK_INVMUSQ     %d\n"
      "#define GLM_LINK_POWER       %d\n",
      gd::kMachEps, gd::kProbEps, gd::kLogitBound, gd::kProbitBound, gd::kCloglogMin,
      gd::kCloglogMax, gd::kExpMax, gd::kExpMin, gd::kMinVar, gd::kMinWeight, gd::kPi,
      gd::kInvSqrtTwo, gd::kInvSqrtTwoPi, static_cast<int>(FK::kGaussian),
      static_cast<int>(FK::kBinomial), static_cast<int>(FK::kPoisson), static_cast<int>(FK::kGamma),
      static_cast<int>(FK::kInverseGaussian), static_cast<int>(FK::kTweedie),
      static_cast<int>(FK::kNegBinomial), static_cast<int>(FK::kQuasi),
      static_cast<int>(FK::kQuasiBinomial), static_cast<int>(FK::kQuasiPoisson),
      static_cast<int>(LK::kIdentity), static_cast<int>(LK::kLog), static_cast<int>(LK::kLogit),
      static_cast<int>(LK::kProbit), static_cast<int>(LK::kCauchit), static_cast<int>(LK::kCloglog),
      static_cast<int>(LK::kInverse), static_cast<int>(LK::kSqrt), static_cast<int>(LK::kInvMuSq),
      static_cast<int>(LK::kPower));
  std::string out(defs, n > 0 ? static_cast<std::size_t>(n) : 0u);
  out += R"SMCL(

inline double glm_sigmoid(double x) {
  if (x >= 0.0) {
    double e = exp(-x);
    return 1.0 / (1.0 + e);
  }
  double e = exp(x);
  return e / (1.0 + e);
}

inline int glm_valid_eta(int link_id, double link_power, double eta) {
  if (!isfinite(eta)) return 0;
  if (link_id == GLM_LINK_INVERSE) return eta != 0.0;
  if (link_id == GLM_LINK_INVMUSQ) return eta > 0.0;
  if (link_id == GLM_LINK_POWER && link_power != 0.0) return eta > 0.0;
  return 1;
}

inline double glm_link_inv(int link_id, double link_power, double eta) {
  switch (link_id) {
    case GLM_LINK_IDENTITY: return eta;
    case GLM_LINK_LOG: {
      double e = fmin(GLM_K_EXP_MAX, fmax(GLM_K_EXP_MIN, eta));
      return fmax(exp(e), GLM_K_MACH_EPS);
    }
    case GLM_LINK_LOGIT: {
      double e = fmin(GLM_K_LOGIT_BND, fmax(-GLM_K_LOGIT_BND, eta));
      return fmin(1.0 - GLM_K_PROB_EPS, fmax(GLM_K_PROB_EPS, glm_sigmoid(e)));
    }
    case GLM_LINK_PROBIT: {
      double e = fmin(GLM_K_PROBIT_BND, fmax(-GLM_K_PROBIT_BND, eta));
      double m = 0.5 * erfc(-e * GLM_K_INV_SQRT2);
      return fmin(1.0 - GLM_K_PROB_EPS, fmax(GLM_K_PROB_EPS, m));
    }
    case GLM_LINK_CAUCHIT: {
      double m = 0.5 + atan(eta) / GLM_K_PI;
      return fmin(1.0 - GLM_K_PROB_EPS, fmax(GLM_K_PROB_EPS, m));
    }
    case GLM_LINK_CLOGLOG: {
      double e = fmin(GLM_K_CLOG_MAX, fmax(GLM_K_CLOG_MIN, eta));
      double m = -expm1(-exp(e));
      return fmin(1.0 - GLM_K_PROB_EPS, fmax(GLM_K_PROB_EPS, m));
    }
    case GLM_LINK_INVERSE: return 1.0 / eta;
    case GLM_LINK_SQRT: return eta * eta;
    case GLM_LINK_INVMUSQ: return 1.0 / sqrt(eta);
    case GLM_LINK_POWER:
      if (link_power == 0.0) {
        double e = fmin(GLM_K_EXP_MAX, fmax(GLM_K_EXP_MIN, eta));
        return fmax(exp(e), GLM_K_MACH_EPS);
      }
      return pow(eta, 1.0 / link_power);
    default: return eta;
  }
}

inline double glm_mu_eta(int link_id, double link_power, double eta, double mu) {
  switch (link_id) {
    case GLM_LINK_IDENTITY: return 1.0;
    case GLM_LINK_LOG: return fmax(mu, GLM_K_MACH_EPS);
    case GLM_LINK_LOGIT:
      if (fabs(eta) > GLM_K_LOGIT_BND) return GLM_K_MACH_EPS;
      return fmax(mu * (1.0 - mu), GLM_K_MACH_EPS);
    case GLM_LINK_PROBIT: return fmax(GLM_K_INV_SQRT2P * exp(-0.5 * eta * eta), GLM_K_MACH_EPS);
    case GLM_LINK_CAUCHIT: return fmax(1.0 / (GLM_K_PI * (1.0 + eta * eta)), GLM_K_MACH_EPS);
    case GLM_LINK_CLOGLOG: {
      double e = fmin(GLM_K_CLOG_MAX, fmax(GLM_K_CLOG_MIN, eta));
      double ex = exp(e);
      return fmax(ex * exp(-ex), GLM_K_MACH_EPS);
    }
    case GLM_LINK_INVERSE: return -1.0 / (eta * eta);
    case GLM_LINK_SQRT: return 2.0 * eta;
    case GLM_LINK_INVMUSQ: return -1.0 / (2.0 * eta * sqrt(eta));
    case GLM_LINK_POWER:
      if (link_power == 0.0) return fmax(mu, GLM_K_MACH_EPS);
      return (1.0 / link_power) * pow(eta, (1.0 / link_power) - 1.0);
    default: return 1.0;
  }
}

inline int glm_valid_mu(int fam_id, double var_power, int quasi_vk, double mu) {
  if (!isfinite(mu)) return 0;
  if (fam_id == GLM_FAM_GAUSSIAN) return 1;
  if (fam_id == GLM_FAM_BINOMIAL || fam_id == GLM_FAM_QUASIBIN) return (mu > 0.0 && mu < 1.0);
  if (fam_id == GLM_FAM_TWEEDIE) return (var_power == 0.0) ? 1 : (mu > 0.0);
  if (fam_id == GLM_FAM_QUASI) {
    if (quasi_vk == 0) return 1;
    if (quasi_vk == 1) return (mu > 0.0 && mu < 1.0);
    return mu > 0.0;
  }
  return mu > 0.0;
}

// A quasi family (GLM_FAM_QUASI) has the variance and deviance of the family
// its variance kind names (0-4), or of the power family (GLM_FAM_TWEEDIE).
inline int glm_effective_family(int fam_id, int quasi_vk) {
  if (fam_id != GLM_FAM_QUASI) return fam_id;
  return (quasi_vk >= 0 && quasi_vk <= 4) ? quasi_vk : GLM_FAM_TWEEDIE;
}

inline double glm_variance(int fam_id, double var_power, double theta, int quasi_vk, double mu) {
  const int eff = glm_effective_family(fam_id, quasi_vk);
  switch (eff) {
    case GLM_FAM_GAUSSIAN: return 1.0;
    case GLM_FAM_BINOMIAL:
    case GLM_FAM_QUASIBIN: return fmax(mu * (1.0 - mu), GLM_K_MIN_VAR);
    case GLM_FAM_POISSON:
    case GLM_FAM_QUASIPOIS: return fmax(mu, GLM_K_MIN_VAR);
    case GLM_FAM_GAMMA: return fmax(mu * mu, GLM_K_MIN_VAR);
    case GLM_FAM_INV_GAUSSIAN: return fmax(mu * mu * mu, GLM_K_MIN_VAR);
    case GLM_FAM_TWEEDIE:
      if (var_power == 0.0) return 1.0;
      if (var_power == 1.0) return fmax(mu, GLM_K_MIN_VAR);
      if (var_power == 2.0) return fmax(mu * mu, GLM_K_MIN_VAR);
      return fmax(pow(mu, var_power), GLM_K_MIN_VAR);
    case GLM_FAM_NEGBINOMIAL: return fmax(mu + (mu * mu) / theta, GLM_K_MIN_VAR);
    default: return 1.0;
  }
}

inline double glm_unit_dev(int fam_id, double var_power, double theta, int quasi_vk,
                           double y, double mu) {
  const int eff = glm_effective_family(fam_id, quasi_vk);
  switch (eff) {
    case GLM_FAM_GAUSSIAN: {
      double d = y - mu;
      return d * d;
    }
    case GLM_FAM_BINOMIAL:
    case GLM_FAM_QUASIBIN: {
      double m = fmin(1.0 - GLM_K_PROB_EPS, fmax(GLM_K_PROB_EPS, mu));
      double d = 0.0;
      if (y > 0.0) d += y * log(y / m);
      if (y < 1.0) d += (1.0 - y) * log((1.0 - y) / (1.0 - m));
      return 2.0 * d;
    }
    case GLM_FAM_POISSON:
    case GLM_FAM_QUASIPOIS: {
      double m = fmax(mu, GLM_K_MACH_EPS);
      return y > 0.0 ? 2.0 * (y * log(y / m) - (y - m)) : 2.0 * m;
    }
    case GLM_FAM_GAMMA: {
      double m = fmax(mu, GLM_K_MACH_EPS);
      double r = (y > 0.0 ? y : GLM_K_MACH_EPS) / m;
      return -2.0 * (log(r) - (y - m) / m);
    }
    case GLM_FAM_INV_GAUSSIAN: {
      double m = fmax(mu, GLM_K_MACH_EPS);
      double d = y - m;
      return (d * d) / (y * m * m);
    }
    case GLM_FAM_TWEEDIE: {
      if (var_power == 0.0) { double d = y - mu; return d * d; }
      if (var_power == 1.0) {
        double m = fmax(mu, GLM_K_MACH_EPS);
        return y > 0.0 ? 2.0 * (y * log(y / m) - (y - m)) : 2.0 * m;
      }
      if (var_power == 2.0) {
        double m = fmax(mu, GLM_K_MACH_EPS);
        double r = (y > 0.0 ? y : GLM_K_MACH_EPS) / m;
        return -2.0 * (log(r) - (y - m) / m);
      }
      double m = fmax(mu, GLM_K_MACH_EPS);
      double omp = 1.0 - var_power;
      double tmp = 2.0 - var_power;
      double t1 = y > 0.0 ? pow(y, tmp) / (omp * tmp) : 0.0;
      double t2 = y * pow(m, omp) / omp;
      double t3 = pow(m, tmp) / tmp;
      return fmax(0.0, 2.0 * (t1 - t2 + t3));
    }
    case GLM_FAM_NEGBINOMIAL: {
      double m = fmax(mu, GLM_K_MACH_EPS);
      double d = 0.0;
      if (y > 0.0) d += y * log(y / m);
      d -= (y + theta) * log((y + theta) / (m + theta));
      return fmax(0.0, 2.0 * d);
    }
    default: return 0.0;
  }
}

// Kernel 1: Compute eta, working weight w, working score g, and block-reduced deviance.
// d_X is column-major (n x p). When use_init_eta != 0, reads d_init_eta directly
// and produces rhs score for iteration 1 (w * (eta - offset) + g).
__kernel void glm_row_eval_kernel(
    __global const double* d_X,
    __global const double* d_beta,
    __global const double* d_y,
    __global const double* d_pw,
    __global const double* d_offset,
    __global const double* d_init_eta,
    __global double* d_w,
    __global double* d_g,
    __global double* d_dev_wg,
    __global int* d_valid_wg,
    const long n,
    const int p,
    const int has_pw,
    const int has_offset,
    const int use_init_eta,
    const int fam_id,
    const int link_id,
    const int canonical,
    const int quasi_vk,
    const double var_power,
    const double link_power,
    const double theta) {
  __local double s_dev[256];
  __local int s_ok[256];
  const int lid = get_local_id(0);
  const int lsz = get_local_size(0);
  const long gid = get_global_id(0);
  const long gsz = get_global_size(0);

  double local_dev = 0.0;
  int local_ok = 1;

  for (long i = gid; i < n; i += gsz) {
    double off_i = has_offset ? d_offset[i] : 0.0;
    double e = 0.0;
    if (use_init_eta) {
      e = d_init_eta[i];
    } else {
      e = off_i;
      for (int j = 0; j < p; ++j) {
        e += d_X[(long)j * n + i] * d_beta[j];
      }
    }
    double pv = has_pw ? d_pw[i] : 1.0;
    if (pv <= 0.0) {
      d_w[i] = 0.0;
      d_g[i] = 0.0;
      continue;
    }
    if (!glm_valid_eta(link_id, link_power, e)) {
      local_ok = 0;
      d_w[i] = 0.0;
      d_g[i] = 0.0;
      continue;
    }
    double mu = glm_link_inv(link_id, link_power, e);
    if (!glm_valid_mu(fam_id, var_power, quasi_vk, mu)) {
      local_ok = 0;
      d_w[i] = 0.0;
      d_g[i] = 0.0;
      continue;
    }
    double me = glm_mu_eta(link_id, link_power, e, mu);
    double v = glm_variance(fam_id, var_power, theta, quasi_vk, mu);
    double yi = d_y[i];
    double wi = 0.0;
    double gi = 0.0;
    if (canonical && fam_id != GLM_FAM_GAMMA && fam_id != GLM_FAM_INV_GAUSSIAN) {
      wi = pv * fmax(me, GLM_K_MIN_WT);
      gi = pv * (yi - mu);
    } else {
      wi = pv * (me * me) / v;
      gi = pv * (me / v) * (yi - mu);
    }
    if (use_init_eta) {
      gi += wi * (e - off_i);
    }
    d_w[i] = wi;
    d_g[i] = gi;
    local_dev += pv * glm_unit_dev(fam_id, var_power, theta, quasi_vk, yi, mu);
  }

  s_dev[lid] = local_dev;
  s_ok[lid] = local_ok;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
    if (lid < stride) {
      s_dev[lid] += s_dev[lid + stride];
      s_ok[lid] = s_ok[lid] & s_ok[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) {
    d_dev_wg[get_group_id(0)] = s_dev[0];
    d_valid_wg[get_group_id(0)] = s_ok[0];
  }
}

// Kernel 2: Deviance-only evaluation for backtracking step-halving.
__kernel void glm_dev_only_kernel(
    __global const double* d_X,
    __global const double* d_beta,
    __global const double* d_y,
    __global const double* d_pw,
    __global const double* d_offset,
    __global double* d_dev_wg,
    __global int* d_valid_wg,
    const long n,
    const int p,
    const int has_pw,
    const int has_offset,
    const int fam_id,
    const int link_id,
    const int quasi_vk,
    const double var_power,
    const double link_power,
    const double theta) {
  __local double s_dev[256];
  __local int s_ok[256];
  const int lid = get_local_id(0);
  const int lsz = get_local_size(0);
  const long gid = get_global_id(0);
  const long gsz = get_global_size(0);

  double local_dev = 0.0;
  int local_ok = 1;

  for (long i = gid; i < n; i += gsz) {
    double pv = has_pw ? d_pw[i] : 1.0;
    if (pv <= 0.0) continue;
    double e = has_offset ? d_offset[i] : 0.0;
    for (int j = 0; j < p; ++j) {
      e += d_X[(long)j * n + i] * d_beta[j];
    }
    if (!glm_valid_eta(link_id, link_power, e)) {
      local_ok = 0;
      break;
    }
    double mu = glm_link_inv(link_id, link_power, e);
    if (!glm_valid_mu(fam_id, var_power, quasi_vk, mu)) {
      local_ok = 0;
      break;
    }
    local_dev += pv * glm_unit_dev(fam_id, var_power, theta, quasi_vk, d_y[i], mu);
  }

  s_dev[lid] = local_dev;
  s_ok[lid] = local_ok;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
    if (lid < stride) {
      s_dev[lid] += s_dev[lid + stride];
      s_ok[lid] = s_ok[lid] & s_ok[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) {
    d_dev_wg[get_group_id(0)] = s_dev[0];
    d_valid_wg[get_group_id(0)] = s_ok[0];
  }
}

// Kernel 3: Register-tiled FP64 SYRK (32x32 output tiles, 2x2 per thread, padded
// shared tiles to eliminate bank conflicts) for upper triangle of H = X^T W X
// and gradient r = X^T g. Launched as 2D grid: group_id(0) = packed upper-triangle
// tile index u in [0, n_tiles*(n_tiles+1)/2), group_id(1) = row_split in [0, n_splits),
// with local size (16, 16).
__kernel void glm_gram_syrk_kernel(
    __global const double* d_X,
    __global const double* d_w,
    __global const double* d_g,
    __global double* d_H_parts,
    __global double* d_g_parts,
    const long n,
    const int p,
    const int n_splits) {
  const int lx = get_local_id(0);  // [0..15]
  const int ly = get_local_id(1);  // [0..15]
  const int u = get_group_id(0);
  const int sp = get_group_id(1);
  const int n_tiles = (p + 31) >> 5;

  // Map packed upper-triangle tile index u -> (ti, tj) with 0 <= ti <= tj < n_tiles.
  const double b_f = (double)(2 * n_tiles + 1);
  int ti = (int)((b_f - sqrt(fmax(0.0, b_f * b_f - 8.0 * (double)u))) * 0.5);
  if (ti >= n_tiles) ti = n_tiles - 1;
  while (ti > 0 && ti * (2 * n_tiles - ti + 1) / 2 > u) --ti;
  while ((ti + 1) < n_tiles && (ti + 1) * (2 * n_tiles - ti) / 2 <= u) ++ti;
  const int tj = ti + (u - ti * (2 * n_tiles - ti + 1) / 2);

  const int row0 = ti * 32 + lx;
  const int row1 = row0 + 16;
  const int col0 = tj * 32 + ly;
  const int col1 = col0 + 16;

  const long rows_per_split = (n + n_splits - 1) / n_splits;
  const long r_beg = (long)sp * rows_per_split;
  const long r_end = r_beg + rows_per_split < n ? (r_beg + rows_per_split) : n;

  // Padded [16][33] avoids 32-bank shared-memory conflicts on FP64 loads/stores.
  __local double s_wa[16][33];
  __local double s_xb[16][33];
  __local double s_g[16];

  double acc00 = 0.0;
  double acc01 = 0.0;
  double acc10 = 0.0;
  double acc11 = 0.0;
  double g_acc0 = 0.0;
  double g_acc1 = 0.0;
  const int is_diag = (ti == tj);
  const int do_grad = (is_diag && ly == 0);
  // Load column-major d_X along warp-contiguous lx = get_local_id(0) so adjacent
  // lanes read contiguous rows of the same column (100% coalesced).
  const int col_load_a0 = ti * 32 + ly;
  const int col_load_a1 = col_load_a0 + 16;
  const int col_load_b0 = tj * 32 + ly;
  const int col_load_b1 = col_load_b0 + 16;

  for (long base = r_beg; base < r_end; base += 16) {
    const long row_load = base + lx;
    const int valid_row = (row_load < r_end);
    const double wi = valid_row ? d_w[row_load] : 0.0;
    const double xa0 = (valid_row && col_load_a0 < p) ? d_X[(long)col_load_a0 * n + row_load] : 0.0;
    const double xa1 = (valid_row && col_load_a1 < p) ? d_X[(long)col_load_a1 * n + row_load] : 0.0;
    s_wa[lx][ly] = xa0 * wi;
    s_wa[lx][ly + 16] = xa1 * wi;
    if (is_diag) {
      s_xb[lx][ly] = xa0;
      s_xb[lx][ly + 16] = xa1;
      if (ly == 0) {
        s_g[lx] = valid_row ? d_g[row_load] : 0.0;
      }
    } else {
      s_xb[lx][ly] = (valid_row && col_load_b0 < p) ? d_X[(long)col_load_b0 * n + row_load] : 0.0;
      s_xb[lx][ly + 16] =
          (valid_row && col_load_b1 < p) ? d_X[(long)col_load_b1 * n + row_load] : 0.0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const double a0 = s_wa[k][lx];
      const double a1 = s_wa[k][lx + 16];
      const double b0 = s_xb[k][ly];
      const double b1 = s_xb[k][ly + 16];
      acc00 = fma(a0, b0, acc00);
      acc01 = fma(a0, b1, acc01);
      acc10 = fma(a1, b0, acc10);
      acc11 = fma(a1, b1, acc11);
    }
    if (do_grad) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        const double gk = s_g[k];
        g_acc0 = fma(s_xb[k][lx], gk, g_acc0);
        g_acc1 = fma(s_xb[k][lx + 16], gk, g_acc1);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const long h_base = (long)sp * (long)p * (long)p;
  if (row0 < p && col0 < p && row0 <= col0) {
    d_H_parts[h_base + (long)row0 * p + col0] = acc00;
  }
  if (row0 < p && col1 < p && row0 <= col1) {
    d_H_parts[h_base + (long)row0 * p + col1] = acc01;
  }
  if (row1 < p && col0 < p && row1 <= col0) {
    d_H_parts[h_base + (long)row1 * p + col0] = acc10;
  }
  if (row1 < p && col1 < p && row1 <= col1) {
    d_H_parts[h_base + (long)row1 * p + col1] = acc11;
  }
  if (do_grad) {
    if (row0 < p) d_g_parts[(long)sp * p + row0] = g_acc0;
    if (row1 < p) d_g_parts[(long)sp * p + row1] = g_acc1;
  }
}

// Kernel 4: Reduce partial Gram matrices and gradients across row splits on-GPU
// so host D2H transfers only P*P + P doubles instead of n_splits*(P*P + P).
__kernel void glm_gram_reduce_kernel(
    __global const double* d_H_parts,
    __global const double* d_g_parts,
    __global double* d_H_out,
    __global double* d_g_out,
    const int p,
    const int n_splits) {
  const long idx = get_global_id(0);
  const long pp = (long)p * (long)p;
  if (idx < pp) {
    const int r = (int)(idx / p);
    const int c = (int)(idx - (long)r * p);
    if (r <= c) {
      double acc = 0.0;
      for (int sp = 0; sp < n_splits; ++sp) {
        acc += d_H_parts[(long)sp * pp + idx];
      }
      d_H_out[idx] = acc;
    } else {
      d_H_out[idx] = 0.0;
    }
  }
  if (idx < p) {
    double gacc = 0.0;
    for (int sp = 0; sp < n_splits; ++sp) {
      gacc += d_g_parts[(long)sp * p + idx];
    }
    d_g_out[idx] = gacc;
  }
}
)SMCL";
  return out;
}

// OpenCL C source for strict IEEE-754 FP64 GLM IRLS & prediction kernels.
// Built once from smkov::glm constants/enums and cached in memory.
inline const char* glm_opencl_source() {
  static const std::string src = build_glm_opencl_source();
  return src.c_str();
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_GLM_OPENCL_SOURCE_H
