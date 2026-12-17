// IRLS outer loop, Elastic Net proximal Newton coordinate descent
// and NegBin theta profile MLE.

#ifndef SMKOV_GLM_DETAIL_GLM_IRLS_SOLVER_H
#define SMKOV_GLM_DETAIL_GLM_IRLS_SOLVER_H

#include <smkov/glm/factor_gram.h>
#include <smkov/glm/irls_sweep.h>

namespace smkov {
namespace glm {
namespace detail {

inline double compute_penalty_value(const double* beta, const std::vector<double>& l1,
                                    const std::vector<double>& l2, int p) {
  double pen = 0.0;
  for (int j = 0; j < p; ++j) {
    const double bj = beta[j];
    pen += 0.5 * l2[static_cast<std::size_t>(j)] * bj * bj +
           l1[static_cast<std::size_t>(j)] * std::fabs(bj);
  }
  return pen;
}

// Sum of summand(i, wi) over the rows with positive prior weight wi: partial
// sums over a static partition of the rows, added in thread order, so the
// result depends on the team size only.
template <class Summand>
inline double positive_weight_sum(int team, std::size_t n, const double* pw, Summand&& summand) {
  std::vector<double> part(static_cast<std::size_t>(team), 0.0);
  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double s = 0.0;
    for (std::size_t i = beg; i < end; ++i) {
      const double wi = pw != nullptr ? pw[i] : 1.0;
      if (wi > 0.0)
        s += summand(i, wi);
    }
    part[static_cast<std::size_t>(tid)] = s;
  });
  double total = 0.0;
  for (double s : part)
    total += s;
  return total;
}

// Compute exact null deviance (intercept-only or offset-only model), parallelised.
inline double compute_null_deviance(const FamilySpec& spec, bool has_intercept, const double* y,
                                    const double* pw, const double* offset, std::size_t n,
                                    int threads = 1) {
  const int team = std::max(1, std::min(threads, n < 32768 ? 1 : static_cast<int>(n / 16384)));
  std::vector<double> t_sum_w(static_cast<std::size_t>(team), 0.0);
  std::vector<double> t_sum_wy(static_cast<std::size_t>(team), 0.0);
  std::vector<int> t_vary(static_cast<std::size_t>(team), 0);
  const double first_off = offset != nullptr ? offset[0] : 0.0;

  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double sw = 0.0;
    double swy = 0.0;
    int vary = 0;
    for (std::size_t i = beg; i < end; ++i) {
      const double wi = pw != nullptr ? pw[i] : 1.0;
      sw += wi;
      swy += wi * y[i];
      if (offset != nullptr && offset[i] != first_off) {
        vary = 1;
      }
    }
    t_sum_w[static_cast<std::size_t>(tid)] = sw;
    t_sum_wy[static_cast<std::size_t>(tid)] = swy;
    t_vary[static_cast<std::size_t>(tid)] = vary;
  });

  double sum_w = 0.0;
  double sum_wy = 0.0;
  bool varying_offset = false;
  for (int t = 0; t < team; ++t) {
    sum_w += t_sum_w[static_cast<std::size_t>(t)];
    sum_wy += t_sum_wy[static_cast<std::size_t>(t)];
    if (t_vary[static_cast<std::size_t>(t)]) {
      varying_offset = true;
    }
  }
  if (sum_w <= 0.0) {
    return 0.0;
  }
  // Prior weights are finite and non-negative (validate_response()), so the
  // rows with positive weight are the rows that count.
  auto deviance_at = [&](auto&& mu_of) {
    return positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
      return wi * unit_deviance(spec, y[i], mu_of(i));
    });
  };

  if (!has_intercept) {
    return deviance_at(
        [&](std::size_t i) { return link_inv(spec, offset != nullptr ? offset[i] : 0.0); });
  }

  if (!varying_offset) {
    const double ybar = sum_wy / sum_w;
    return deviance_at([&](std::size_t) { return ybar; });
  }

  // Exact closed-form null MLE for log-link Poisson/QuasiPoisson with varying offset:
  //   sum_i w_i (y_i - exp(b0 + offset_i)) = 0  =>  b0 = log(sum(w*y) / sum(w*exp(offset))).
  if ((spec.family == FamilyKind::kPoisson || spec.family == FamilyKind::kQuasiPoisson) &&
      spec.link == LinkKind::kLog && sum_wy > 0.0) {
    const double sum_wexp = positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
      return wi * smkov::math::exp(std::min(kExpMax, std::max(kExpMin, offset[i])));
    });
    if (sum_wexp > 0.0 && std::isfinite(sum_wexp)) {
      const double b0 = std::log(sum_wy / sum_wexp);
      if (std::isfinite(b0)) {
        return positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
          const double e = std::min(kExpMax, std::max(kExpMin, b0 + offset[i]));
          const double mu = std::max(smkov::math::exp(e), kMachEps);
          const double yi = y[i];
          if ((yi == 0.0 || yi == 1.0) && e > -35.0 && e < kExpMax)
            return 2.0 * wi * (mu - yi * (1.0 + e));
          return wi * unit_deviance(spec, yi, mu);
        });
      }
    }
  }

  // Exact closed-form null MLE for log-link Gamma with varying offset:
  //   sum_i w_i (y_i / exp(b0 + offset_i) - 1) = 0 => b0 = log(sum(w*y*exp(-offset)) / sum(w)).
  if (spec.family == FamilyKind::kGamma && spec.link == LinkKind::kLog) {
    const double sum_num = positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
      return wi * y[i] * smkov::math::exp(std::min(kExpMax, std::max(kExpMin, -offset[i])));
    });
    if (sum_num > 0.0 && std::isfinite(sum_num)) {
      const double b0 = std::log(sum_num / sum_w);
      if (std::isfinite(b0))
        return deviance_at([&](std::size_t i) { return link_inv(spec, b0 + offset[i]); });
    }
  }

  // Exact closed-form null MLE for Gaussian(identity) with varying offset.
  if (spec.family == FamilyKind::kGaussian && spec.link == LinkKind::kIdentity) {
    const double sum_num = positive_weight_sum(
        team, n, pw, [&](std::size_t i, double wi) { return wi * (y[i] - offset[i]); });
    const double b0 = sum_num / sum_w;
    return positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
      const double diff = y[i] - (b0 + offset[i]);
      return wi * diff * diff;
    });
  }

  // Exact closed-form null MLE for Tweedie(log) with varying offset:
  //   sum_i w_i (y_i - mu_i) mu_i^(1-p) = 0 => b0 = log(sum(w*y*exp((1-p)*o)) / sum(w*exp((2-p)*o))).
  if (spec.family == FamilyKind::kTweedie && spec.link == LinkKind::kLog && sum_wy > 0.0) {
    const double p1 = 1.0 - spec.var_power;
    const double p2 = 2.0 - spec.var_power;
    const double num = positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
      return wi * y[i] * smkov::math::exp(std::min(kExpMax, std::max(kExpMin, p1 * offset[i])));
    });
    const double den = positive_weight_sum(team, n, pw, [&](std::size_t i, double wi) {
      return wi * smkov::math::exp(std::min(kExpMax, std::max(kExpMin, p2 * offset[i])));
    });
    if (num > 0.0 && den > 0.0 && std::isfinite(num) && std::isfinite(den)) {
      const double b0 = std::log(num / den);
      if (std::isfinite(b0))
        return deviance_at([&](std::size_t i) { return link_inv(spec, b0 + offset[i]); });
    }
  }

  // Varying offset with intercept: parallel 1D Newton on eta_i = b0 + offset_i.
  double b0 = link_fun(spec, default_mustart(spec, sum_wy / sum_w, 1.0)) - first_off;
  if (!std::isfinite(b0)) {
    b0 = 0.0;
  }
  double cur_dev = std::numeric_limits<double>::infinity();
  std::vector<double> t_h(static_cast<std::size_t>(team), 0.0);
  std::vector<double> t_g(static_cast<std::size_t>(team), 0.0);
  std::vector<double> t_d(static_cast<std::size_t>(team), 0.0);
  double last_dev = cur_dev;
  for (int it = 0; it < 25; ++it) {
    smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
      double lh = 0.0;
      double lg = 0.0;
      double ld = 0.0;
      for (std::size_t i = beg; i < end; ++i) {
        const double wi = pw != nullptr ? pw[i] : 1.0;
        if (wi <= 0.0) {
          continue;
        }
        const double e = b0 + offset[i];
        const double mu = link_inv(spec, e);
        const double me = mu_eta(spec, e, mu);
        const double v = variance(spec, mu);
        lh += wi * (me * me) / v;
        lg += wi * (me / v) * (y[i] - mu);
        ld += wi * unit_deviance(spec, y[i], mu);
      }
      t_h[static_cast<std::size_t>(tid)] = lh;
      t_g[static_cast<std::size_t>(tid)] = lg;
      t_d[static_cast<std::size_t>(tid)] = ld;
    });
    double h = 0.0;
    double g = 0.0;
    double dev = 0.0;
    for (int t = 0; t < team; ++t) {
      h += t_h[static_cast<std::size_t>(t)];
      g += t_g[static_cast<std::size_t>(t)];
      dev += t_d[static_cast<std::size_t>(t)];
    }
    if (it > 0 && std::fabs(dev - cur_dev) / (0.1 + std::fabs(dev)) < 1e-10) {
      return dev;
    }
    cur_dev = dev;
    last_dev = dev;
    if (h <= 1e-30 || !std::isfinite(g)) {
      break;
    }
    double step = g / h;
    for (int sh = 0; sh < 15; ++sh) {
      const double cand = b0 + step;
      std::vector<int> t_ok(static_cast<std::size_t>(team), 1);
      smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
        double ld = 0.0;
        int ok = 1;
        for (std::size_t i = beg; i < end; ++i) {
          const double wi = pw != nullptr ? pw[i] : 1.0;
          if (wi <= 0.0) {
            continue;
          }
          const double e = cand + offset[i];
          if (!valid_eta(spec, e)) {
            ok = 0;
            break;
          }
          const double mu = link_inv(spec, e);
          if (!valid_mu(spec, mu)) {
            ok = 0;
            break;
          }
          ld += wi * unit_deviance(spec, y[i], mu);
        }
        t_d[static_cast<std::size_t>(tid)] = ld;
        t_ok[static_cast<std::size_t>(tid)] = ok;
      });
      double cdev = 0.0;
      bool ok = true;
      for (int t = 0; t < team; ++t) {
        if (!t_ok[static_cast<std::size_t>(t)]) {
          ok = false;
        }
        cdev += t_d[static_cast<std::size_t>(t)];
      }
      if (ok && cdev <= cur_dev + 1e-10 * (1.0 + std::fabs(cur_dev))) {
        b0 = cand;
        last_dev = cdev;
        break;
      }
      step *= 0.5;
    }
  }
  // After the last allowed step, the deviance is that of the intercept it accepted.
  return last_dev;
}

// Training column means (length p) for centred type = "terms". Prior weights do
// not enter, as in stats::predict.lm(), and rows with zero weight count.
inline std::vector<double> compute_col_means(const DesignMatrix& dm, int team) {
  const int p = dm.n_cols;
  std::vector<double> means(static_cast<std::size_t>(p), 0.0);
  const std::size_t n = dm.n_rows;

  std::vector<std::vector<double>> t_acc(static_cast<std::size_t>(team),
                                         std::vector<double>(static_cast<std::size_t>(p), 0.0));

  smkov::threading::for_static(team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double* acc = t_acc[static_cast<std::size_t>(tid)].data();
    std::vector<double> lbuf;

    for (const DesignBlock& blk : dm.blocks) {
      switch (blk.kind) {
        case BlockKind::kIntercept:
          acc[blk.col_offset] += static_cast<double>(end - beg);
          break;
        case BlockKind::kDense:
          for (int j = 0; j < blk.n_cols; ++j) {
            const double* __restrict__ col = blk.num_cols[static_cast<std::size_t>(j)];
            double s = 0.0;
            for (std::size_t i = beg; i < end; ++i) {
              s += col[i];
            }
            acc[blk.col_offset + j] += s;
          }
          break;
        case BlockKind::kCategorical: {
          const std::int32_t* __restrict__ codes = blk.cat_codes;
          lbuf.assign(static_cast<std::size_t>(blk.n_levels), 0.0);
          for (std::size_t i = beg; i < end; ++i) {
            lbuf[static_cast<std::size_t>(codes[i] - 1)] += 1.0;
          }
          if (blk.is_fast_onehot()) {
            for (int lv = 0; lv < blk.n_levels; ++lv) {
              const int c = blk.code_to_col(lv + 1);
              if (c >= 0) {
                acc[blk.col_offset + c] += lbuf[static_cast<std::size_t>(lv)];
              }
            }
          } else {
            for (int lv = 0; lv < blk.n_levels; ++lv) {
              const double wv = lbuf[static_cast<std::size_t>(lv)];
              const double* row =
                  blk.contrasts.data() + static_cast<std::size_t>(lv) * blk.cat_ncols;
              for (int k = 0; k < blk.cat_ncols; ++k) {
                acc[blk.col_offset + k] += wv * row[k];
              }
            }
          }
          break;
        }
        case BlockKind::kCatNum: {
          const int cw = blk.cat_width();
          const int n_num = static_cast<int>(blk.num_cols.size());
          const std::int32_t* __restrict__ codes = blk.cat_codes;
          for (int nj = 0; nj < n_num; ++nj) {
            const double* __restrict__ col = blk.num_cols[static_cast<std::size_t>(nj)];
            lbuf.assign(static_cast<std::size_t>(blk.n_levels), 0.0);
            for (std::size_t i = beg; i < end; ++i) {
              lbuf[static_cast<std::size_t>(codes[i] - 1)] += col[i];
            }
            if (blk.is_fast_onehot()) {
              for (int lv = 0; lv < blk.n_levels; ++lv) {
                const int c = blk.code_to_col(lv + 1);
                if (c >= 0) {
                  acc[blk.col_offset + blk.catnum_local_col(nj, c, cw, n_num)] +=
                      lbuf[static_cast<std::size_t>(lv)];
                }
              }
            } else {
              for (int lv = 0; lv < blk.n_levels; ++lv) {
                const double wv = lbuf[static_cast<std::size_t>(lv)];
                const double* row = blk.contrasts.data() + static_cast<std::size_t>(lv) * cw;
                for (int k = 0; k < cw; ++k) {
                  acc[blk.col_offset + blk.catnum_local_col(nj, k, cw, n_num)] += wv * row[k];
                }
              }
            }
          }
          break;
        }
        case BlockKind::kCatCat: {
          const int wa = blk.cat_width();
          const int wb = blk.cat_width_b();
          const std::size_t cells =
              static_cast<std::size_t>(blk.n_levels) * static_cast<std::size_t>(blk.n_levels_b);
          const std::int32_t* __restrict__ ca = blk.cat_codes;
          const std::int32_t* __restrict__ cb = blk.cat_codes_b;
          if (cells <= 4096) {
            lbuf.assign(cells, 0.0);
            const int na = blk.n_levels;
            for (std::size_t i = beg; i < end; ++i) {
              lbuf[static_cast<std::size_t>((cb[i] - 1) * na + (ca[i] - 1))] += 1.0;
            }
            for (int lb = 0; lb < blk.n_levels_b; ++lb) {
              for (int la = 0; la < blk.n_levels; ++la) {
                const double wv = lbuf[static_cast<std::size_t>(lb * na + la)];
                if (wv == 0.0) {
                  continue;
                }
                if (blk.is_fast_onehot() && blk.is_fast_onehot_b()) {
                  const int ia = blk.code_to_col(la + 1);
                  const int ib = blk.code_to_col_b(lb + 1);
                  if (ia >= 0 && ib >= 0) {
                    acc[blk.col_offset + ib * wa + ia] += wv;
                  }
                } else {
                  for (int kb = 0; kb < wb; ++kb) {
                    const double vb = blk.is_fast_onehot_b()
                                          ? (blk.code_to_col_b(lb + 1) == kb ? 1.0 : 0.0)
                                          : blk.contrasts_b[static_cast<std::size_t>(lb) * wb + kb];
                    if (vb == 0.0) {
                      continue;
                    }
                    for (int ka = 0; ka < wa; ++ka) {
                      const double va = blk.is_fast_onehot()
                                            ? (blk.code_to_col(la + 1) == ka ? 1.0 : 0.0)
                                            : blk.contrasts[static_cast<std::size_t>(la) * wa + ka];
                      acc[blk.col_offset + kb * wa + ka] += wv * va * vb;
                    }
                  }
                }
              }
            }
          } else {
            for (std::size_t i = beg; i < end; ++i) {
              if (blk.is_fast_onehot() && blk.is_fast_onehot_b()) {
                const int ia = blk.code_to_col(ca[i]);
                const int ib = blk.code_to_col_b(cb[i]);
                if (ia >= 0 && ib >= 0) {
                  acc[blk.col_offset + ib * wa + ia] += 1.0;
                }
              } else {
                for (int kb = 0; kb < wb; ++kb) {
                  const double vb =
                      blk.is_fast_onehot_b()
                          ? (blk.code_to_col_b(cb[i]) == kb ? 1.0 : 0.0)
                          : blk.contrasts_b[static_cast<std::size_t>(cb[i] - 1) * wb + kb];
                  if (vb == 0.0) {
                    continue;
                  }
                  for (int ka = 0; ka < wa; ++ka) {
                    const double va =
                        blk.is_fast_onehot()
                            ? (blk.code_to_col(ca[i]) == ka ? 1.0 : 0.0)
                            : blk.contrasts[static_cast<std::size_t>(ca[i] - 1) * wa + ka];
                    acc[blk.col_offset + kb * wa + ka] += va * vb;
                  }
                }
              }
            }
          }
          break;
        }
        case BlockKind::kNumNum:
          for (int j = 0; j < blk.n_cols; ++j) {
            const double* __restrict__ ca = blk.num_cols[static_cast<std::size_t>(j)];
            const double* __restrict__ cb = blk.num_cols_b[static_cast<std::size_t>(j)];
            double s = 0.0;
            for (std::size_t i = beg; i < end; ++i) {
              s += ca[i] * cb[i];
            }
            acc[blk.col_offset + j] += s;
          }
          break;
        case BlockKind::kInteraction:
          fail("internal: interaction blocks must be expanded before fitting.");
      }
    }
  });

  const double inv_n = 1.0 / static_cast<double>(n);
  for (int j = 0; j < p; ++j) {
    double tot = 0.0;
    for (int t = 0; t < team; ++t) {
      tot += t_acc[static_cast<std::size_t>(t)][static_cast<std::size_t>(j)];
    }
    means[static_cast<std::size_t>(j)] = tot * inv_n;
  }
  return means;
}

// Shared IRLS / proximal-Newton driver used by both CPU and OpenCL GPU backends.
// Guarantees identical step recovery, convergence criteria, SVD rank fallback,
// rank-deficiency polishing, and conditional centring back-transformation.
struct IrlsDriverState {
  std::vector<double> beta;
  PivotedCholResult chol;
  double dev = 0.0;
  int iter_done = 0;
  bool converged = false;
  bool boundary = false;
  bool used_tsqr = false;
  bool used_dqrdc2_chol = false;
  bool used_iter_refinement = false;
  bool used_full_scale_retry = false;
  bool needs_full_scale_retry = false;
};

inline bool is_intercept_penalised(const DesignMatrix& dm, const FitOptions& opt) {
  if (!dm.has_intercept || dm.intercept_col < 0 || opt.lambda <= 0.0) {
    return false;
  }
  if (opt.penalty_factor.empty()) {
    return false;
  }
  return opt.penalty_factor[static_cast<std::size_t>(dm.intercept_col)] > 0.0;
}

inline void init_beta_and_eta(const DesignMatrix& dm_solve, const double* y_act,
                              const double* pw_act, const FamilySpec& spec, const FitOptions& opt,
                              bool was_compressed, bool centred_active,
                              const std::vector<double>* col_shifts,
                              const std::vector<double>* col_scales, std::vector<double>& beta_out,
                              std::vector<double>& init_eta_out, bool& use_init_eta_first,
                              bool materialise_default_eta = true) {
  const int p = dm_solve.n_cols;
  const std::size_t n_act = dm_solve.n_rows;
  beta_out.assign(static_cast<std::size_t>(p), 0.0);
  init_eta_out.clear();
  use_init_eta_first = false;

  if (!opt.start_beta.empty()) {
    beta_out = opt.start_beta;
    if (centred_active && col_shifts != nullptr && dm_solve.has_intercept &&
        dm_solve.intercept_col >= 0) {
      const int ic = dm_solve.intercept_col;
      for (int j = 0; j < p; ++j) {
        const double sj = (*col_shifts)[static_cast<std::size_t>(j)];
        if (j != ic && sj != 0.0) {
          beta_out[static_cast<std::size_t>(ic)] += sj * beta_out[static_cast<std::size_t>(j)];
        }
      }
    }
    if (col_scales != nullptr) {
      for (int j = 0; j < p; ++j) {
        const double sc = (*col_scales)[static_cast<std::size_t>(j)];
        if (sc != 1.0) {
          beta_out[static_cast<std::size_t>(j)] /= sc;
        }
      }
    }
  } else if (opt.etastart != nullptr && !was_compressed) {
    init_eta_out.assign(opt.etastart, opt.etastart + n_act);
    use_init_eta_first = true;
  } else if (opt.mustart != nullptr && !was_compressed) {
    init_eta_out.resize(n_act);
    const int team = std::max(
        1, std::min(std::max(1, opt.threads), n_act < 32768 ? 1 : static_cast<int>(n_act / 16384)));
    smkov::threading::for_static(team, n_act, [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t i = beg; i < end; ++i) {
        init_eta_out[i] = link_fun(spec, opt.mustart[i]);
      }
    });
    use_init_eta_first = true;
  } else {
    use_init_eta_first = true;
    if (materialise_default_eta) {
      init_eta_out.resize(n_act);
      const int team = std::max(1, std::min(std::max(1, opt.threads),
                                            n_act < 32768 ? 1 : static_cast<int>(n_act / 16384)));
      smkov::threading::for_static(team, n_act, [&](int, std::size_t beg, std::size_t end) {
        fill_default_init_eta(spec, y_act + beg, pw_act != nullptr ? (pw_act + beg) : nullptr,
                              static_cast<int>(end - beg), init_eta_out.data() + beg);
      });
    }
  }
}

// Verify whether all nonzero rejected columns (pivot[rank .. n_nonzero_cols - 1])
// in dq are genuine row-wise linear combinations of dq.pivot[0 .. rank - 1] (true
// collinearity) rather than Gram-space cancellation from kappa(X) >= 1e6.
inline bool verify_exact_collinearity(const DesignMatrix& dm, const PivotedCholResult& dq,
                                      const double* pw, int threads, double tol) {
  const int p = dq.p;
  const int r = dq.rank;
  const int nz = dq.n_nonzero_cols;
  if (r <= 0 || r >= nz || (nz - r) > 16 || dm.n_rows == 0) {
    return false;
  }
  const int m = nz - r;
  std::vector<std::vector<double>> c_vecs(static_cast<std::size_t>(m),
                                          std::vector<double>(static_cast<std::size_t>(p), 0.0));
  std::vector<std::vector<double>> u_vecs(static_cast<std::size_t>(m),
                                          std::vector<double>(static_cast<std::size_t>(p), 0.0));
  std::vector<EtaPlan> ep_r(static_cast<std::size_t>(m));
  std::vector<EtaPlan> ep_u(static_cast<std::size_t>(m));
  std::vector<double> a(static_cast<std::size_t>(r), 0.0);

  for (int col = 0; col < m; ++col) {
    const int k = r + col;
    for (int i = r - 1; i >= 0; --i) {
      double s = dq.r_mat[static_cast<std::size_t>(i) * p + k];
      for (int j = i + 1; j < r; ++j) {
        s -= dq.r_mat[static_cast<std::size_t>(i) * p + j] * a[static_cast<std::size_t>(j)];
      }
      const double diag = dq.r_mat[static_cast<std::size_t>(i) * p + i];
      if (!std::isfinite(diag) || std::fabs(diag) <= 1e-30) {
        return false;
      }
      a[static_cast<std::size_t>(i)] = s / diag;
    }
    for (int i = 0; i < r; ++i) {
      c_vecs[static_cast<std::size_t>(col)]
            [static_cast<std::size_t>(dq.pivot[static_cast<std::size_t>(i)])] =
                -a[static_cast<std::size_t>(i)];
    }
    const int vk = dq.pivot[static_cast<std::size_t>(k)];
    c_vecs[static_cast<std::size_t>(col)][static_cast<std::size_t>(vk)] = 1.0;
    u_vecs[static_cast<std::size_t>(col)][static_cast<std::size_t>(vk)] = 1.0;
    ep_r[static_cast<std::size_t>(col)] =
        build_eta_plan(dm, c_vecs[static_cast<std::size_t>(col)].data());
    ep_u[static_cast<std::size_t>(col)] =
        build_eta_plan(dm, u_vecs[static_cast<std::size_t>(col)].data());
  }

  const std::size_t n = dm.n_rows;
  const double tol2 = tol * tol;

  // Phase 1: fast O(1) strided check on up to 256 rows to reject kappa(X) >= 1e8 immediately.
  {
    const std::size_t n_probe = std::min<std::size_t>(n, 256);
    const std::size_t stride = std::max<std::size_t>(1, n / n_probe);
    for (int col = 0; col < m; ++col) {
      double s_res = 0.0;
      double s_col = 0.0;
      for (std::size_t row = 0; row < n; row += stride) {
        if (pw != nullptr && pw[row] <= 0.0) {
          continue;
        }
        double vr = 0.0;
        double vu = 0.0;
        compute_eta_planned<1>(dm, ep_r[static_cast<std::size_t>(col)],
                               c_vecs[static_cast<std::size_t>(col)].data(), nullptr, row, 1, &vr);
        compute_eta_planned<1>(dm, ep_u[static_cast<std::size_t>(col)],
                               u_vecs[static_cast<std::size_t>(col)].data(), nullptr, row, 1, &vu);
        s_res += vr * vr;
        s_col += vu * vu;
      }
      if (!std::isfinite(s_res) || !std::isfinite(s_col) || s_res > tol2 * std::max(1e-30, s_col)) {
        return false;
      }
    }
  }

  // Phase 2: full parallel SIMD check across all rows.
  const int team = std::max(1, std::min(threads, n < 32768 ? 1 : static_cast<int>(n / 16384)));
  std::vector<double> t_res(static_cast<std::size_t>(team) * static_cast<std::size_t>(m), 0.0);
  std::vector<double> t_col(static_cast<std::size_t>(team) * static_cast<std::size_t>(m), 0.0);

  auto eval_eta_blk = [&](const EtaPlan& ep, const double* cv, std::size_t pos, int cnt,
                          double* dst) {
    compute_eta_dispatch(dm, ep, cv, nullptr, pos, cnt, dst);
  };

#if defined(_OPENMP)
#pragma omp parallel num_threads(team) if (team > 1)
#endif
  {
#if defined(_OPENMP)
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
#else
    const int tid = 0;
    const int nthr = 1;
#endif
    const std::size_t beg = (n * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nthr);
    const std::size_t end =
        (n * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nthr);
    constexpr std::size_t kBlk = 4096;
    std::vector<double> r_buf(kBlk);
    std::vector<double> u_buf(kBlk);
    double* tr = t_res.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(m);
    double* tc = t_col.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(m);
    for (std::size_t pos = beg; pos < end; pos += kBlk) {
      const int cnt = static_cast<int>(std::min<std::size_t>(kBlk, end - pos));
      for (int col = 0; col < m; ++col) {
        eval_eta_blk(ep_r[static_cast<std::size_t>(col)],
                     c_vecs[static_cast<std::size_t>(col)].data(), pos, cnt, r_buf.data());
        eval_eta_blk(ep_u[static_cast<std::size_t>(col)],
                     u_vecs[static_cast<std::size_t>(col)].data(), pos, cnt, u_buf.data());
        double sr = 0.0;
        double sc = 0.0;
        for (int i = 0; i < cnt; ++i) {
          if (pw != nullptr && pw[pos + static_cast<std::size_t>(i)] <= 0.0) {
            continue;
          }
          const double vr = r_buf[static_cast<std::size_t>(i)];
          const double vu = u_buf[static_cast<std::size_t>(i)];
          sr += vr * vr;
          sc += vu * vu;
        }
        tr[col] += sr;
        tc[col] += sc;
      }
    }
  }

  for (int col = 0; col < m; ++col) {
    double sr = 0.0;
    double sc = 0.0;
    for (int t = 0; t < team; ++t) {
      sr += t_res[static_cast<std::size_t>(t) * static_cast<std::size_t>(m) + col];
      sc += t_col[static_cast<std::size_t>(t) * static_cast<std::size_t>(m) + col];
    }
    if (!std::isfinite(sr) || !std::isfinite(sc) || sr > tol2 * std::max(1e-30, sc)) {
      return false;
    }
  }
  return true;
}

template <class IrlsPassFn, class DevPassFn>
inline bool run_irls_driver(const DesignMatrix& dm_solve, const double* y_act, const double* pw_act,
                            const double* off_act, const FamilySpec& spec, const FitOptions& opt,
                            double dev_const, double sum_w_orig, bool centred_active,
                            const std::vector<double>* col_shifts,
                            const std::vector<double>* col_scales,
                            const std::vector<double>& init_beta, const double* init_eta_ptr,
                            bool use_init_eta_first, IrlsPassFn&& irls_pass, DevPassFn&& dev_pass,
                            IrlsDriverState& out, bool allow_full_scale_retry = false) {
  const int p = dm_solve.n_cols;
  const std::size_t n_act = dm_solve.n_rows;

  // Penalty vectors (L1 and L2), mapped into scaled solve coordinates when active.
  std::vector<double> l1_pen(static_cast<std::size_t>(p), 0.0);
  std::vector<double> l2_pen(static_cast<std::size_t>(p), 0.0);
  const bool has_penalty = opt.lambda > 0.0;
  const bool has_l1 = has_penalty && opt.alpha > 0.0;
  if (has_penalty) {
    const double pen_scale = opt.scale_penalty_by_n ? sum_w_orig : 1.0;
    for (int j = 0; j < p; ++j) {
      double pf = (dm_solve.has_intercept && j == dm_solve.intercept_col) ? 0.0 : 1.0;
      if (!opt.penalty_factor.empty()) {
        pf = opt.penalty_factor[static_cast<std::size_t>(j)];
      }
      const double sc = (col_scales != nullptr) ? (*col_scales)[static_cast<std::size_t>(j)] : 1.0;
      l1_pen[static_cast<std::size_t>(j)] = pen_scale * opt.lambda * opt.alpha * pf * sc;
      l2_pen[static_cast<std::size_t>(j)] =
          pen_scale * opt.lambda * (1.0 - opt.alpha) * pf * sc * sc;
    }
  }

  std::vector<double> beta = init_beta;
  std::vector<double> beta_try(static_cast<std::size_t>(p), 0.0);
  std::vector<double> delta(static_cast<std::size_t>(p), 0.0);
  std::vector<double> h_mat(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  std::vector<double> g_vec(static_cast<std::size_t>(p), 0.0);
  ElasticNetCdScratch cd_scratch;

  double dev = std::numeric_limits<double>::infinity();
  double obj = std::numeric_limits<double>::infinity();
  PivotedCholResult chol;
  bool converged = false;
  bool boundary = false;
  bool used_dqrdc2_chol = false;
  bool used_iter_refinement = false;
  int iter_done = 0;
  out.needs_full_scale_retry = false;
  std::vector<uint8_t> verified_exact_rej;
  bool verified_exact_rej_valid = false;
  auto is_dq_exact_collinear = [&](const PivotedCholResult& dq) -> bool {
    if (has_penalty) {
      return false;
    }
    if (verified_exact_rej_valid && static_cast<int>(verified_exact_rej.size()) == p) {
      std::vector<uint8_t> cur(static_cast<std::size_t>(p), 0);
      for (int k = dq.rank; k < dq.n_nonzero_cols; ++k) {
        cur[static_cast<std::size_t>(dq.pivot[static_cast<std::size_t>(k)])] = 1;
      }
      if (cur == verified_exact_rej) {
        return true;
      }
    }
    const double col_tol =
        std::max(1e-11, std::min(5e-10, 1e-14 / std::max(1e-10, dq.min_eq_pivot)));
    if (!verify_exact_collinearity(dm_solve, dq, pw_act, std::max(1, opt.threads), col_tol)) {
      return false;
    }
    verified_exact_rej.assign(static_cast<std::size_t>(p), 0);
    for (int k = dq.rank; k < dq.n_nonzero_cols; ++k) {
      verified_exact_rej[static_cast<std::size_t>(dq.pivot[static_cast<std::size_t>(k)])] = 1;
    }
    verified_exact_rej_valid = true;
    return true;
  };

  auto try_dqrdc2_exact = [&](PivotedCholResult& cur_chol) -> bool {
    if (cur_chol.had_nonfinite || cur_chol.rank >= cur_chol.n_nonzero_cols ||
        cur_chol.min_eq_pivot < 1e-10 || cur_chol.max_rejected_eq_pivot > 1e-14 ||
        (centred_active && dm_solve.intercept_col != 0)) {
      return false;
    }
    PivotedCholResult dq = dqrdc2_cholesky(h_mat.data(), p, opt.rank_tol);
    if (dq.had_nonfinite || dq.rank != cur_chol.rank || dq.min_eq_pivot < 1e-10 ||
        dq.max_rejected_eq_pivot > 1e-14 || !is_dq_exact_collinear(dq)) {
      return false;
    }
    cur_chol = std::move(dq);
    used_dqrdc2_chol = true;
    return true;
  };
  auto eval_candidate_obj = [&](const double* cand, double& dev_out, double& obj_out,
                                bool& valid_out) -> bool {
    double try_raw_dev = 0.0;
    valid_out = true;
    if (!dev_pass(cand, try_raw_dev, valid_out)) {
      return false;
    }
    if (valid_out && std::isfinite(try_raw_dev)) {
      dev_out = try_raw_dev + dev_const;
      const double try_pen = has_penalty ? compute_penalty_value(cand, l1_pen, l2_pen, p) : 0.0;
      obj_out = 0.5 * dev_out + try_pen;
    } else {
      valid_out = false;
    }
    return true;
  };
  auto backtrack_step = [&](const std::vector<int>* fixed_zero, double cur_obj, bool track_boundary,
                            double& step_scale_out, double& next_dev_out, double& next_obj_out,
                            bool& accepted_out) -> bool {
    step_scale_out = 1.0;
    accepted_out = false;
    for (int sh = 0; sh < 25; ++sh) {
      for (int j = 0; j < p; ++j) {
        const auto ju = static_cast<std::size_t>(j);
        beta_try[ju] = (fixed_zero != nullptr && (*fixed_zero)[ju])
                           ? 0.0
                           : (beta[ju] + step_scale_out * delta[ju]);
      }
      double try_dev = 0.0;
      double try_obj = 0.0;
      bool try_valid = true;
      if (!eval_candidate_obj(beta_try.data(), try_dev, try_obj, try_valid)) {
        return false;
      }
      if (try_valid &&
          (!std::isfinite(cur_obj) || try_obj <= cur_obj + 1e-10 * (1.0 + std::fabs(cur_obj)))) {
        next_dev_out = try_dev;
        next_obj_out = try_obj;
        accepted_out = true;
        break;
      }
      if (!try_valid && track_boundary) {
        boundary = true;
      }
      step_scale_out *= 0.5;
    }
    return true;
  };

  // Special exact 1-step shortcut for unpenalised Gaussian + identity link.
  const bool linear_gaussian =
      (spec.family == FamilyKind::kGaussian && spec.link == LinkKind::kIdentity && !has_l1);

  const double dev_tol = opt.epsilon;
  const double param_tol = std::max(std::sqrt(opt.epsilon), 1e-11);
  const double score_tol = std::max(10.0 * std::sqrt(opt.epsilon), 1e-10);
  const double ndec_tol = std::max(10.0 * opt.epsilon, 1e-15);

  // Adaptive streaming TSQR mode: stays false (0 ns overhead) on all well-conditioned
  // designs, switching permanently to kappa(X) Householder TSQR if normal equations
  // lose excessive digits or report numerical rank deficiency.
  const bool tsqr_eligible = !has_l1 && p >= 2 && p <= 2048;
  bool use_tsqr = false;
  std::vector<double> h_diag(static_cast<std::size_t>(p), 0.0);

  auto run_tsqr_step = [&](const double* cur_beta, bool use_init,
                           const std::vector<int>* fixed_zero, double& raw_dev_out,
                           bool& valid_out) {
    const double* eta_ov = (use_init && init_eta_ptr != nullptr) ? init_eta_ptr : nullptr;
    const bool use_def = use_init && (init_eta_ptr == nullptr);
    run_tsqr_irls_pass(dm_solve, spec, cur_beta, eta_ov, use_def, y_act, pw_act, off_act,
                       has_penalty ? l2_pen.data() : nullptr, has_penalty, opt.rank_tol,
                       std::max(1, opt.threads), fixed_zero, chol, delta.data(), g_vec.data(),
                       h_diag.data(), raw_dev_out, valid_out);
    for (int j = 0; j < p; ++j) {
      h_mat[static_cast<std::size_t>(j) * p + j] = h_diag[static_cast<std::size_t>(j)];
    }
    if (use_init) {
      for (int j = 0; j < p; ++j) {
        delta[static_cast<std::size_t>(j)] -= cur_beta[j];
      }
    }
  };

  for (int it = 1; it <= opt.maxit; ++it) {
    if (opt.check_interrupt) {
      opt.check_interrupt();
    }
    iter_done = it;

    const bool use_init = (it == 1 && use_init_eta_first);
    double raw_dev = 0.0;
    bool pass_valid = true;
    bool used_damped_step = false;
    double max_scaled_score = 0.0;

    if (use_tsqr) {
      run_tsqr_step(beta.data(), use_init, nullptr, raw_dev, pass_valid);
      const double cur_dev = raw_dev + dev_const;
      const double cur_pen =
          has_penalty ? compute_penalty_value(beta.data(), l1_pen, l2_pen, p) : 0.0;
      const double cur_obj = 0.5 * cur_dev + cur_pen;
      if (it == 1 && !use_init_eta_first) {
        dev = cur_dev;
        obj = cur_obj;
      }
    } else {
      if (!irls_pass(beta.data(), use_init, h_mat.data(), g_vec.data(), raw_dev, pass_valid)) {
        return false;
      }

      const double cur_dev = raw_dev + dev_const;
      const double cur_pen =
          has_penalty ? compute_penalty_value(beta.data(), l1_pen, l2_pen, p) : 0.0;
      const double cur_obj = 0.5 * cur_dev + cur_pen;
      if (it == 1 && !use_init_eta_first) {
        dev = cur_dev;
        obj = cur_obj;
      }

      // Add L2 ridge penalty directly to H diagonal (and -l2 * beta to g for delta solve).
      if (has_penalty && !has_l1) {
        for (int j = 0; j < p; ++j) {
          h_mat[static_cast<std::size_t>(j) * p + j] += l2_pen[static_cast<std::size_t>(j)];
          if (!use_init) {
            g_vec[static_cast<std::size_t>(j)] -=
                l2_pen[static_cast<std::size_t>(j)] * beta[static_cast<std::size_t>(j)];
          }
        }
      }

      // Save raw score-based KKT metric at current beta before solving.
      if (it > 1 && !use_init && has_l1) {
        for (int j = 0; j < p; ++j) {
          const double bj = beta[static_cast<std::size_t>(j)];
          const double gj = g_vec[static_cast<std::size_t>(j)];
          const double l1j = l1_pen[static_cast<std::size_t>(j)];
          const double l2j = l2_pen[static_cast<std::size_t>(j)];
          double kkt = 0.0;
          if (bj > 0.0) {
            kkt = gj - l2j * bj - l1j;
          } else if (bj < 0.0) {
            kkt = gj - l2j * bj + l1j;
          } else {
            kkt = soft_threshold(gj, l1j);
          }
          const double denom = h_mat[static_cast<std::size_t>(j) * p + j] + l2j;
          if (denom > 1e-30) {
            max_scaled_score = std::max(max_scaled_score, std::fabs(kkt) / std::sqrt(denom));
          }
        }
      }

      if (has_l1) {
        if (use_init) {
          // On iteration 1 from mustart, g_vec holds X^T (w * (eta - off) + g);
          // solve around beta = 0 so delta = beta_1.
          std::fill(beta.begin(), beta.end(), 0.0);
        }
        solve_elastic_net_cd_inplace(h_mat.data(), g_vec.data(), beta.data(), l1_pen.data(),
                                     l2_pen.data(), p, delta.data(), cd_scratch);
      } else {
        chol = pivoted_cholesky(h_mat.data(), p, opt.rank_tol);
        if (it == 1 && chol.had_nonfinite && allow_full_scale_retry) {
          out.needs_full_scale_retry = true;
          return true;
        }
        bool skip_tsqr = try_dqrdc2_exact(chol);
        bool iter_refined = false;
        if (!skip_tsqr && !linear_gaussian && !chol.had_nonfinite && tsqr_eligible &&
            should_trigger_tsqr(chol, p)) {
          PivotedCholResult ref_chol;
          bool can_refine = false;
          if (chol.rank == chol.n_nonzero_cols && chol.min_eq_pivot >= 1e-14 &&
              chol.max_rejected_eq_pivot <= 1e-14) {
            ref_chol = chol;
            can_refine = true;
          } else {
            const double ref_gram_tol = std::min(opt.rank_tol, 1e-14);
            PivotedCholResult dq = dqrdc2_cholesky(h_mat.data(), p, ref_gram_tol);
            if (!dq.had_nonfinite && dq.min_eq_pivot >= 1e-14 &&
                dq.max_rejected_eq_pivot <= 1e-14 &&
                (dq.rank == chol.n_nonzero_cols ||
                 ((!centred_active || dm_solve.intercept_col == 0) && is_dq_exact_collinear(dq)))) {
              ref_chol = std::move(dq);
              can_refine = true;
            }
          }
          if (can_refine) {
            const int refine_team = std::max(
                1,
                std::min(
                    std::max(1, opt.threads),
                    n_act < 4096 ? 1 : static_cast<int>(std::max<std::size_t>(1, n_act / 2048))));
            const double* eta_ov = (use_init && init_eta_ptr != nullptr) ? init_eta_ptr : nullptr;
            const bool use_def = use_init && (init_eta_ptr == nullptr);
            std::vector<double> x_try(static_cast<std::size_t>(p), 0.0);
            std::vector<double> r_grad(static_cast<std::size_t>(p), 0.0);
            std::vector<double> corr(static_cast<std::size_t>(p), 0.0);
            solve_pivoted_chol(ref_chol, g_vec.data(), x_try.data());

            bool step_finite = true;
            for (int j = 0; j < p; ++j) {
              if (!std::isfinite(x_try[static_cast<std::size_t>(j)])) {
                step_finite = false;
                break;
              }
            }
            if (step_finite) {
              bool refined_ok = false;
              double prev_rel = std::numeric_limits<double>::infinity();
              for (int r_it = 0; r_it < 4; ++r_it) {
                run_irls_residual_grad_pass(dm_solve, spec, beta.data(), x_try.data(), eta_ov,
                                            use_def, y_act, pw_act, off_act, refine_team,
                                            r_grad.data());
                if (has_penalty && !has_l1) {
                  for (int j = 0; j < p; ++j) {
                    const double x_pen = use_init ? x_try[static_cast<std::size_t>(j)]
                                                  : (beta[static_cast<std::size_t>(j)] +
                                                     x_try[static_cast<std::size_t>(j)]);
                    r_grad[static_cast<std::size_t>(j)] -=
                        l2_pen[static_cast<std::size_t>(j)] * x_pen;
                  }
                }
                solve_pivoted_chol(ref_chol, r_grad.data(), corr.data());
                double max_num = 0.0;
                double max_den = 0.0;
                double max_unw = 0.0;
                bool corr_ok = true;
                for (int j = 0; j < p; ++j) {
                  const double cj = corr[static_cast<std::size_t>(j)];
                  if (!std::isfinite(cj)) {
                    corr_ok = false;
                    break;
                  }
                  const double xj_next = x_try[static_cast<std::size_t>(j)] + cj;
                  x_try[static_cast<std::size_t>(j)] = xj_next;
                  const double xj_full =
                      use_init ? xj_next : (beta[static_cast<std::size_t>(j)] + xj_next);
                  const double xj_scale = std::max(std::fabs(xj_next), std::fabs(xj_full));
                  const double shj =
                      std::sqrt(std::max(0.0, h_mat[static_cast<std::size_t>(j) * p + j]));
                  max_num = std::max(max_num, shj * std::fabs(cj));
                  max_den = std::max(max_den, shj * xj_scale);
                  max_unw = std::max(max_unw, std::fabs(cj) / (1.0 + xj_scale));
                }
                if (!corr_ok) {
                  refined_ok = false;
                  break;
                }
                const double den_scale = std::max(std::sqrt(std::max(1.0, sum_w_orig)), max_den);
                const double last_rel = (den_scale > 0.0) ? (max_num / den_scale) : max_unw;
                if (last_rel <= 1e-10) {
                  refined_ok = true;
                  break;
                }
                if (r_it > 0 && last_rel > 0.35 * prev_rel) {
                  refined_ok = (last_rel <= 1e-8);
                  break;
                }
                prev_rel = last_rel;
                if (r_it == 3 && last_rel <= 1e-8) {
                  refined_ok = true;
                }
              }
              if (refined_ok) {
                chol = std::move(ref_chol);
                delta = std::move(x_try);
                if (use_init) {
                  for (int j = 0; j < p; ++j) {
                    delta[static_cast<std::size_t>(j)] -= beta[static_cast<std::size_t>(j)];
                  }
                }
                used_iter_refinement = true;
                iter_refined = true;
                if (chol.rank < chol.n_nonzero_cols) {
                  used_dqrdc2_chol = true;
                }
                skip_tsqr = true;
              }
            }
          }
        }
        if (!skip_tsqr && tsqr_eligible && should_trigger_tsqr(chol, p)) {
          // Switch permanently to streaming Householder TSQR for kappa(X) stability.
          use_tsqr = true;
          run_tsqr_step(beta.data(), use_init, nullptr, raw_dev, pass_valid);
        } else if (!iter_refined) {
          if (chol.used_svd_fallback) {
            solve_cached_svd(chol, g_vec.data(), opt.rank_tol, delta.data());
          } else {
            solve_pivoted_chol(chol, g_vec.data(), delta.data());
          }
          if (use_init) {
            for (int j = 0; j < p; ++j) {
              delta[static_cast<std::size_t>(j)] -= beta[static_cast<std::size_t>(j)];
            }
          }
        }
      }
    }

    // Check finiteness of step; try TSQR, SVD, then damped Cholesky if non-finite.
    auto check_finite_step = [&]() {
      for (int j = 0; j < p; ++j) {
        if (!std::isfinite(delta[static_cast<std::size_t>(j)])) {
          return false;
        }
      }
      return true;
    };
    if (!check_finite_step() && !has_l1) {
      if (tsqr_eligible && !use_tsqr) {
        use_tsqr = true;
        run_tsqr_step(beta.data(), use_init, nullptr, raw_dev, pass_valid);
      }
      if (!check_finite_step() && !use_tsqr && !chol.used_svd_fallback) {
        solve_symmetric_svd(h_mat.data(), g_vec.data(), p, opt.rank_tol, delta.data());
        if (use_init) {
          for (int j = 0; j < p; ++j) {
            delta[static_cast<std::size_t>(j)] -= beta[static_cast<std::size_t>(j)];
          }
        }
      }
      if (!check_finite_step()) {
        if (use_tsqr) {
          reconstruct_gram(chol, h_mat.data());
        }
        double diag_max = 0.0;
        for (int j = 0; j < p; ++j) {
          diag_max = std::max(diag_max, h_mat[static_cast<std::size_t>(j) * p + j]);
        }
        chol = pivoted_cholesky(h_mat.data(), p, opt.rank_tol, std::max(1e-6, diag_max * 1e-4));
        solve_pivoted_chol(chol, g_vec.data(), delta.data());
        if (use_init) {
          for (int j = 0; j < p; ++j) {
            delta[static_cast<std::size_t>(j)] -= beta[static_cast<std::size_t>(j)];
          }
        }
        used_damped_step = true;
      }
    }

    double max_delta = 0.0;
    for (int j = 0; j < p; ++j) {
      if (std::isfinite(delta[static_cast<std::size_t>(j)])) {
        max_delta = std::max(max_delta, std::fabs(delta[static_cast<std::size_t>(j)]));
      }
    }

    // Smooth-model scale-invariant score & Newton decrement over active subspace.
    double newton_dec = 0.0;
    if (it > 1 && !use_init && !has_l1) {
      for (int k = 0; k < chol.rank; ++k) {
        const int j = chol.pivot[static_cast<std::size_t>(k)];
        const double gj = g_vec[static_cast<std::size_t>(j)];
        const double dj = delta[static_cast<std::size_t>(j)];
        if (std::isfinite(gj) && std::isfinite(dj)) {
          newton_dec += gj * dj;
        }
        const double h_jj = h_mat[static_cast<std::size_t>(j) * p + j];
        if (h_jj > 1e-30 && std::isfinite(gj)) {
          max_scaled_score = std::max(max_scaled_score, std::fabs(gj) / std::sqrt(h_jj));
        }
      }
    }

    // Backtracking step-halving on penalised deviance objective.
    double step_scale = 1.0;
    double next_dev = std::numeric_limits<double>::infinity();
    double next_obj = std::numeric_limits<double>::infinity();
    bool accepted = false;
    bool used_fallback_step = used_damped_step;
    if (!backtrack_step(nullptr, obj, /*track_boundary=*/true, step_scale, next_dev, next_obj,
                        accepted)) {
      return false;
    }

    // If iteration 1 from mustart failed to produce a valid iterate (common on
    // restricted-domain non-canonical links like poisson(identity) or binomial(log)),
    // recover cleanly from a guaranteed-valid intercept-only starting point beta0 = g(ybar).
    if (!accepted && it == 1 && dm_solve.has_intercept && dm_solve.intercept_col >= 0) {
      double sw_y = 0.0;
      double sw_tot = 0.0;
      double off_mean = 0.0;
      for (std::size_t i = 0; i < n_act; ++i) {
        const double wi = pw_act != nullptr ? pw_act[i] : 1.0;
        sw_tot += wi;
        sw_y += wi * y_act[i];
        if (off_act != nullptr) {
          off_mean += wi * off_act[i];
        }
      }
      if (sw_tot > 0.0) {
        const double ybar = sw_y / sw_tot;
        const double mu0 = default_mustart(spec, ybar, 1.0);
        const double b0 = link_fun(spec, mu0) - off_mean / sw_tot;
        if (std::isfinite(b0)) {
          std::fill(beta_try.begin(), beta_try.end(), 0.0);
          beta_try[static_cast<std::size_t>(dm_solve.intercept_col)] = b0;
          double try_raw_dev = 0.0;
          bool try_valid = true;
          if (!dev_pass(beta_try.data(), try_raw_dev, try_valid)) {
            return false;
          }
          if (try_valid && std::isfinite(try_raw_dev)) {
            next_dev = try_raw_dev + dev_const;
            next_obj =
                0.5 * next_dev +
                (has_penalty ? compute_penalty_value(beta_try.data(), l1_pen, l2_pen, p) : 0.0);
            accepted = true;
            used_fallback_step = true;
          }
        }
      }
    }

    // If pure step-halving could not descend (e.g., ill-conditioned non-canonical step),
    // retry with Levenberg-Marquardt diagonal damping before giving up.
    if (!accepted && !has_l1) {
      if (use_tsqr) {
        reconstruct_gram(chol, h_mat.data());
      }
      double diag_max = 1.0;
      for (int j = 0; j < p; ++j) {
        diag_max = std::max(diag_max, h_mat[static_cast<std::size_t>(j) * p + j]);
      }
      for (double damp : {1e-4, 1e-2, 1e-1, 1.0, 10.0}) {
        const PivotedCholResult dchol =
            pivoted_cholesky(h_mat.data(), p, opt.rank_tol, damp * diag_max);
        solve_pivoted_chol(dchol, g_vec.data(), delta.data());
        if (use_init) {
          for (int j = 0; j < p; ++j) {
            delta[static_cast<std::size_t>(j)] -= beta[static_cast<std::size_t>(j)];
          }
        }
        for (int j = 0; j < p; ++j) {
          beta_try[static_cast<std::size_t>(j)] =
              beta[static_cast<std::size_t>(j)] + delta[static_cast<std::size_t>(j)];
        }
        double try_raw_dev = 0.0;
        bool try_valid = true;
        if (!dev_pass(beta_try.data(), try_raw_dev, try_valid)) {
          return false;
        }
        if (try_valid && std::isfinite(try_raw_dev)) {
          const double try_dev = try_raw_dev + dev_const;
          const double try_pen =
              has_penalty ? compute_penalty_value(beta_try.data(), l1_pen, l2_pen, p) : 0.0;
          const double try_obj = 0.5 * try_dev + try_pen;
          if (!std::isfinite(obj) || try_obj <= obj + 1e-10 * (1.0 + std::fabs(obj))) {
            next_dev = try_dev;
            next_obj = try_obj;
            accepted = true;
            used_fallback_step = true;
            break;
          }
        }
      }
    }

    if (accepted) {
      const double obj_scale = 0.1 + std::fabs(next_obj);
      const double rel_obj = std::isfinite(obj) ? std::fabs(next_obj - obj) / obj_scale : 1.0;
      const double raw_obj_sqrt = std::sqrt(std::max(1e-30, std::fabs(next_obj)));
      double max_rel_step = 0.0;
      double max_param_err = 0.0;
      double max_full_param_err = 0.0;
      for (int j = 0; j < p; ++j) {
        const double actual_step =
            std::fabs(beta_try[static_cast<std::size_t>(j)] - beta[static_cast<std::size_t>(j)]);
        const double full_step = std::isfinite(delta[static_cast<std::size_t>(j)])
                                     ? std::fabs(delta[static_cast<std::size_t>(j)])
                                     : std::numeric_limits<double>::infinity();
        const double denom = 1.0 + std::fabs(beta_try[static_cast<std::size_t>(j)]);
        const double rel_step_j = actual_step / denom;
        const double full_rel_j = full_step / denom;
        max_rel_step = std::max(max_rel_step, rel_step_j);
        double param_err_j = rel_step_j;
        double full_param_j = full_rel_j;
        if (!has_l1) {
          const double h_jj = h_mat[static_cast<std::size_t>(j) * p + j];
          if (h_jj >= 0.0 && std::isfinite(h_jj)) {
            const double info_scale = std::sqrt(h_jj) / raw_obj_sqrt;
            param_err_j = std::min(param_err_j, info_scale * actual_step);
            full_param_j = std::min(full_param_j, info_scale * full_step);
          }
        }
        max_param_err = std::max(max_param_err, param_err_j);
        max_full_param_err = std::max(max_full_param_err, full_param_j);
      }
      beta.swap(beta_try);
      dev = next_dev;
      obj = next_obj;
      if (opt.report_iteration) {
        opt.report_iteration(it, dev);
      }

      const bool full_newton_step = (step_scale == 1.0) && !used_fallback_step;
      const double rel_newton_dec = 0.5 * std::max(0.0, newton_dec) / obj_scale;
      const double rel_score = max_scaled_score / std::sqrt(obj_scale);
      const bool dev_ok = (it > 1 && rel_obj < dev_tol);
      const bool param_ok = (max_param_err < param_tol);
      const bool score_ok =
          (it > 1) && (rel_score < score_tol) && (has_l1 || rel_newton_dec < ndec_tol);
      // At severe ill-conditioning (TSQR active, kappa(X) ~ 1e8), float64 cancellation
      // in eta can trigger a halving step right at the MLE; allow convergence only when
      // the unhalved Newton decrement and scaled score are already at the noise floor.
      const bool stationary_halved =
          (use_tsqr && !used_fallback_step && dev_ok && max_full_param_err < param_tol &&
           rel_score < std::min(score_tol, 1e-6) && (has_l1 || rel_newton_dec < 1e-12));
      const bool tiny_step_conv =
          (it > 1 && full_newton_step && max_rel_step < 1e-13 && rel_obj < 1e-10);
      if (linear_gaussian || (full_newton_step && dev_ok && param_ok && score_ok) ||
          stationary_halved || tiny_step_conv) {
        converged = true;
        break;
      }
    } else {
      // Cannot improve further; declare converged only if already at a stationary point.
      if (std::isfinite(obj)) {
        const double obj_scale = 0.1 + std::fabs(obj);
        const double rel_score = max_scaled_score / std::sqrt(obj_scale);
        converged = (max_delta < 1e-6) && (it == 1 || rel_score < score_tol);
      }
      break;
    }
  }

  // Refresh final Hessian & R factor at the converged beta so vcov/se.fit match
  // stats::glm's final QR factor exactly (skip for Gaussian+identity where H is constant).
  if (!linear_gaussian) {
    double final_raw_dev = 0.0;
    bool final_valid = true;
    if (use_tsqr) {
      run_tsqr_step(beta.data(), false, nullptr, final_raw_dev, final_valid);
      dev = final_raw_dev + dev_const;
    } else {
      if (!irls_pass(beta.data(), false, h_mat.data(), g_vec.data(), final_raw_dev, final_valid)) {
        return false;
      }
      if (has_penalty) {
        for (int j = 0; j < p; ++j) {
          h_mat[static_cast<std::size_t>(j) * p + j] += l2_pen[static_cast<std::size_t>(j)];
        }
      }
      chol = pivoted_cholesky(h_mat.data(), p, opt.rank_tol);
      const bool final_skip_tsqr = try_dqrdc2_exact(chol);
      if (!final_skip_tsqr && tsqr_eligible &&
          (used_iter_refinement || should_trigger_tsqr(chol, p))) {
        run_tsqr_step(beta.data(), false, nullptr, final_raw_dev, final_valid);
        if (!used_iter_refinement) {
          use_tsqr = true;
        }
      }
      dev = final_raw_dev + dev_const;
    }
  }

  // If the design is rank-deficient and any aliased column (pivot[rank..p-1])
  // holds a non-zero coefficient from an earlier iteration before pivoting chose
  // it as redundant, project its effect onto the active basis via R_11^-1 R_12
  // (preserving X * beta identically on exact collinearity) and polish with
  // monotonic backtracking step-halving so deviance never jumps or diverges.
  if (chol.rank < p && !has_l1) {
    bool aliased_nonzero = false;
    for (int k = chol.rank; k < p; ++k) {
      const int pk = chol.pivot[static_cast<std::size_t>(k)];
      if (beta[static_cast<std::size_t>(pk)] != 0.0) {
        aliased_nonzero = true;
        break;
      }
    }
    if (aliased_nonzero) {
      const int r = chol.rank;
      std::vector<int> fixed_zero(static_cast<std::size_t>(p), 0);
      for (int k = r; k < p; ++k) {
        fixed_zero[static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(k)])] = 1;
      }

      std::vector<double> beta_pol = beta;
      for (int k = r; k < p; ++k) {
        beta_pol[static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(k)])] = 0.0;
      }
      double pol_raw_dev = 0.0;
      bool pol_valid = true;
      bool have_pol_dev = false;
      if (r > 0) {
        std::vector<double> rhs_proj(static_cast<std::size_t>(r), 0.0);
        for (int i = 0; i < r; ++i) {
          double acc = 0.0;
          const double* r_row = chol.r_mat.data() + static_cast<std::size_t>(i) * p;
          for (int k = r; k < p; ++k) {
            const int pk = chol.pivot[static_cast<std::size_t>(k)];
            const double bk = beta[static_cast<std::size_t>(pk)];
            if (bk != 0.0) {
              acc += r_row[k] * bk;
            }
          }
          rhs_proj[static_cast<std::size_t>(i)] = acc;
        }
        std::vector<double> u_proj(static_cast<std::size_t>(r), 0.0);
        bool proj_ok = true;
        for (int i = r - 1; i >= 0; --i) {
          double sum = rhs_proj[static_cast<std::size_t>(i)];
          const double* r_row = chol.r_mat.data() + static_cast<std::size_t>(i) * p;
          for (int j = i + 1; j < r; ++j) {
            sum -= r_row[j] * u_proj[static_cast<std::size_t>(j)];
          }
          const double diag = r_row[i];
          if (!(diag > 0.0) || !std::isfinite(sum)) {
            proj_ok = false;
            break;
          }
          u_proj[static_cast<std::size_t>(i)] = sum / diag;
          if (!std::isfinite(u_proj[static_cast<std::size_t>(i)])) {
            proj_ok = false;
            break;
          }
        }
        if (proj_ok) {
          std::vector<double> cand = beta_pol;
          for (int i = 0; i < r; ++i) {
            cand[static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(i)])] +=
                u_proj[static_cast<std::size_t>(i)];
          }
          double proj_raw_dev = 0.0;
          bool proj_valid = true;
          if (!dev_pass(cand.data(), proj_raw_dev, proj_valid)) {
            return false;
          }
          if (proj_valid && std::isfinite(proj_raw_dev)) {
            beta_pol.swap(cand);
            pol_raw_dev = proj_raw_dev;
            pol_valid = true;
            have_pol_dev = true;
          }
        }
      }
      beta.swap(beta_pol);

      if (!have_pol_dev) {
        if (!dev_pass(beta.data(), pol_raw_dev, pol_valid)) {
          return false;
        }
      }
      double pol_dev = (pol_valid && std::isfinite(pol_raw_dev))
                           ? (pol_raw_dev + dev_const)
                           : std::numeric_limits<double>::infinity();
      double pol_obj =
          std::isfinite(pol_dev)
              ? (0.5 * pol_dev +
                 (has_penalty ? compute_penalty_value(beta.data(), l1_pen, l2_pen, p) : 0.0))
              : std::numeric_limits<double>::infinity();
      if (std::isfinite(pol_dev)) {
        dev = pol_dev;
      }

      const bool pol_use_tsqr =
          use_tsqr || (used_iter_refinement && tsqr_eligible && should_trigger_tsqr(chol, p));
      bool chol_fresh_at_beta = false;
      for (int pol = 0; pol < 15; ++pol) {
        double p_raw_dev = 0.0;
        bool p_valid = true;
        if (pol_use_tsqr) {
          run_tsqr_step(beta.data(), false, &fixed_zero, p_raw_dev, p_valid);
        } else {
          if (!irls_pass(beta.data(), false, h_mat.data(), g_vec.data(), p_raw_dev, p_valid)) {
            return false;
          }
          for (int j = 0; j < p; ++j) {
            if (has_penalty) {
              h_mat[static_cast<std::size_t>(j) * p + j] += l2_pen[static_cast<std::size_t>(j)];
              g_vec[static_cast<std::size_t>(j)] -=
                  l2_pen[static_cast<std::size_t>(j)] * beta[static_cast<std::size_t>(j)];
            }
            if (fixed_zero[static_cast<std::size_t>(j)]) {
              g_vec[static_cast<std::size_t>(j)] = 0.0;
              for (int c = 0; c < p; ++c) {
                h_mat[static_cast<std::size_t>(j) * p + c] = 0.0;
                h_mat[static_cast<std::size_t>(c) * p + j] = 0.0;
              }
            }
          }
          chol = pivoted_cholesky(h_mat.data(), p, opt.rank_tol);
          solve_pivoted_chol(chol, g_vec.data(), delta.data());
        }
        double pol_newton_dec = 0.0;
        double pol_max_scaled_score = 0.0;
        double pol_max_full_d = 0.0;
        const double pol_obj_sqrt = std::sqrt(std::max(1e-30, std::fabs(pol_obj)));
        for (int j = 0; j < p; ++j) {
          if (fixed_zero[static_cast<std::size_t>(j)] ||
              !std::isfinite(delta[static_cast<std::size_t>(j)])) {
            delta[static_cast<std::size_t>(j)] = 0.0;
            continue;
          }
          const double gj = g_vec[static_cast<std::size_t>(j)];
          const double dj = delta[static_cast<std::size_t>(j)];
          if (std::isfinite(gj)) {
            pol_newton_dec += gj * dj;
          }
          const double h_jj = h_mat[static_cast<std::size_t>(j) * p + j];
          if (h_jj > 1e-30 && std::isfinite(gj)) {
            pol_max_scaled_score = std::max(pol_max_scaled_score, std::fabs(gj) / std::sqrt(h_jj));
          }
          double full_err_j = std::fabs(dj) / (1.0 + std::fabs(beta[static_cast<std::size_t>(j)]));
          if (h_jj >= 0.0 && std::isfinite(h_jj)) {
            full_err_j = std::min(full_err_j, std::sqrt(h_jj) * std::fabs(dj) / pol_obj_sqrt);
          }
          pol_max_full_d = std::max(pol_max_full_d, full_err_j);
        }
        const double pol_obj_scale = 0.1 + std::fabs(pol_obj);
        const double pol_rel_ndec = 0.5 * std::max(0.0, pol_newton_dec) / pol_obj_scale;
        const double pol_rel_score = pol_max_scaled_score / std::sqrt(pol_obj_scale);
        if (pol == 0 && !linear_gaussian && std::isfinite(pol_obj) &&
            pol_max_full_d < std::min(param_tol, 1e-10) &&
            pol_rel_score < std::min(score_tol, 1e-9) && pol_rel_ndec < std::min(ndec_tol, 1e-13)) {
          chol_fresh_at_beta = true;
          break;
        }

        double p_scale = 1.0;
        bool p_accepted = false;
        double p_next_dev = pol_dev;
        double p_next_obj = pol_obj;
        if (!backtrack_step(&fixed_zero, pol_obj, /*track_boundary=*/false, p_scale, p_next_dev,
                            p_next_obj, p_accepted)) {
          return false;
        }
        if (!p_accepted) {
          break;
        }
        const double next_obj_scale = 0.1 + std::fabs(p_next_obj);
        const double next_obj_sqrt = std::sqrt(std::max(1e-30, std::fabs(p_next_obj)));
        const double pol_rel_obj =
            std::isfinite(pol_obj) ? std::fabs(p_next_obj - pol_obj) / next_obj_scale : 1.0;
        double max_d = 0.0;
        double pol_param_err = 0.0;
        for (int j = 0; j < p; ++j) {
          if (!fixed_zero[static_cast<std::size_t>(j)]) {
            const double step_j = std::fabs(beta_try[static_cast<std::size_t>(j)] -
                                            beta[static_cast<std::size_t>(j)]);
            const double rel_j = step_j / (1.0 + std::fabs(beta_try[static_cast<std::size_t>(j)]));
            max_d = std::max(max_d, rel_j);
            double err_j = rel_j;
            const double h_jj = h_mat[static_cast<std::size_t>(j) * p + j];
            if (h_jj >= 0.0 && std::isfinite(h_jj)) {
              err_j = std::min(err_j, std::sqrt(h_jj) * step_j / next_obj_sqrt);
            }
            pol_param_err = std::max(pol_param_err, err_j);
          }
        }
        beta.swap(beta_try);
        pol_dev = p_next_dev;
        pol_obj = p_next_obj;
        dev = pol_dev;
        const bool pol_dev_ok = (pol_rel_obj < dev_tol);
        const bool pol_param_ok = (pol_param_err < param_tol);
        const bool pol_score_ok = (pol_rel_score < score_tol) && (pol_rel_ndec < ndec_tol);
        const bool pol_stat_halved =
            (pol_use_tsqr && pol_dev_ok && pol_max_full_d < param_tol &&
             pol_rel_score < std::min(score_tol, 1e-6) && pol_rel_ndec < 1e-12);
        if (linear_gaussian || max_d < 1e-11 ||
            (p_scale == 1.0 && pol_dev_ok && pol_param_ok && pol_score_ok) || pol_stat_halved) {
          break;
        }
      }
      if (!chol_fresh_at_beta) {
        double f_raw_dev = 0.0;
        bool f_valid = true;
        if (pol_use_tsqr) {
          run_tsqr_step(beta.data(), false, &fixed_zero, f_raw_dev, f_valid);
          if (f_valid && std::isfinite(f_raw_dev)) {
            dev = f_raw_dev + dev_const;
          }
        } else {
          if (!irls_pass(beta.data(), false, h_mat.data(), g_vec.data(), f_raw_dev, f_valid)) {
            return false;
          }
          for (int j = 0; j < p; ++j) {
            if (has_penalty) {
              h_mat[static_cast<std::size_t>(j) * p + j] += l2_pen[static_cast<std::size_t>(j)];
            }
            if (fixed_zero[static_cast<std::size_t>(j)]) {
              for (int c = 0; c < p; ++c) {
                h_mat[static_cast<std::size_t>(j) * p + c] = 0.0;
                h_mat[static_cast<std::size_t>(c) * p + j] = 0.0;
              }
            }
          }
          chol = pivoted_cholesky(h_mat.data(), p, opt.rank_tol);
          if (f_valid && std::isfinite(f_raw_dev)) {
            dev = f_raw_dev + dev_const;
          }
        }
      }
    }
  }

  // Transform power-of-2 scaled coefficients and R factor back before uncentring.
  if (col_scales != nullptr) {
    for (int j = 0; j < p; ++j) {
      const double sc = (*col_scales)[static_cast<std::size_t>(j)];
      if (sc != 1.0) {
        beta[static_cast<std::size_t>(j)] *= sc;
      }
    }
    for (int k = 0; k < p; ++k) {
      const double sc =
          (*col_scales)[static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(k)])];
      if (sc != 1.0) {
        const int i_end = std::min(chol.rank, k + 1);
        for (int i = 0; i < i_end; ++i) {
          chol.r_mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(p) + k] /= sc;
        }
      }
    }
  }

  // Transform centred coefficients and R factor back to original coordinates.
  if (centred_active && col_shifts != nullptr && dm_solve.has_intercept &&
      dm_solve.intercept_col >= 0) {
    const int ic = dm_solve.intercept_col;
    std::vector<int> is_aliased(static_cast<std::size_t>(p), 0);
    for (int k = chol.rank; k < p; ++k) {
      is_aliased[static_cast<std::size_t>(chol.pivot[static_cast<std::size_t>(k)])] = 1;
    }
    if (!is_aliased[static_cast<std::size_t>(ic)]) {
      for (int j = 0; j < p; ++j) {
        const double sj = (*col_shifts)[static_cast<std::size_t>(j)];
        if (j != ic && sj != 0.0 && !is_aliased[static_cast<std::size_t>(j)]) {
          beta[static_cast<std::size_t>(ic)] -= sj * beta[static_cast<std::size_t>(j)];
        }
      }
    }
    uncentre_r_factor(chol, ic, *col_shifts);
  }

  out.beta = std::move(beta);
  out.chol = std::move(chol);
  out.dev = dev;
  out.iter_done = iter_done;
  out.converged = converged;
  out.boundary = boundary;
  out.used_tsqr = use_tsqr;
  out.used_dqrdc2_chol = used_dqrdc2_chol;
  out.used_iter_refinement = used_iter_refinement;
  return true;
}

SM_INLINE bool is_non_integer_count(double y) {
  return std::fabs(y - std::round(y)) > 1e-7 * std::max(1.0, std::fabs(y));
}

// Shared post-fit dispersion, AIC, and optional O(N) fitted/residual pass for CPU and GPU.
// Uses exact deviance-to-AIC identities when keep_fitted == false for Poisson, Binomial,
// and Gaussian so no redundant O(N * P) eta sweep is required.
inline void compute_post_fit_stats(const DesignMatrix& dm_orig, const double* y_orig,
                                   const double* pw_orig, const double* off_orig,
                                   const FamilySpec& spec, const FitOptions& opt, double sum_w_orig,
                                   int post_team, FitResult& res) {
  const std::size_t n = dm_orig.n_rows;
  const int p = dm_orig.n_cols;
  const bool keep_f = opt.keep_fitted;
  const bool want_aic = opt.compute_aic;

  // Fast exact path without eta sweep when keep_fitted == false.
  if (!keep_f && spec.family == FamilyKind::kPoisson) {
    res.dispersion = 1.0;
    if (want_aic) {
      // Exact identity: -2 * LL = deviance + 2 * sum_{w>0} w * (y - y*log(y) + lgamma(y+1)).
      // Matches stats::poisson()$aic (dpois returns -Inf for non-integer counts => AIC = +Inf).
      const double c_tot =
          positive_weight_sum(post_team, n, pw_orig, [&](std::size_t i, double pw_i) {
            const double yi = y_orig[i];
            if (yi == 0.0) {
              return 0.0;
            }
            if (is_non_integer_count(yi)) {
              return std::numeric_limits<double>::infinity();
            }
            if (yi == 1.0) {
              return pw_i;
            }
            return pw_i * (yi - yi * smkov::math::log(yi) + std::lgamma(yi + 1.0));
          });
      res.aic = res.deviance + 2.0 * c_tot + 2.0 * static_cast<double>(res.rank);
    }
    return;
  }

  if (!keep_f && spec.family == FamilyKind::kGaussian) {
    res.dispersion = res.df_residual > 0.0 ? (res.deviance / res.df_residual)
                                           : std::numeric_limits<double>::quiet_NaN();
    if (want_aic && res.n_obs_positive > 0) {
      double total_lw = 0.0;
      if (pw_orig != nullptr) {
        total_lw = positive_weight_sum(post_team, n, pw_orig,
                                       [](std::size_t, double pw_i) { return std::log(pw_i); });
      }
      const double npos = static_cast<double>(res.n_obs_positive);
      const double dev_use = std::max(res.deviance, 0.0);
      res.aic = npos * (std::log(dev_use / npos * kTwoPi) + 1.0) + 2.0 - total_lw +
                2.0 * static_cast<double>(res.rank);
    }
    return;
  }

  if (!keep_f && spec.family == FamilyKind::kBinomial) {
    res.dispersion = 1.0;
    if (want_aic) {
      // Exact identity: -2 * LL = deviance - 2 * sum_{w>0} (log_comb + w*(y*log(y) + (1-y)*log(1-y))).
      const double adj_tot =
          positive_weight_sum(post_team, n, pw_orig, [&](std::size_t i, double pw_i) {
            const double yi = y_orig[i];
            if (pw_i == 1.0 && (yi == 0.0 || yi == 1.0))
              return 0.0;
            const double k = std::round(pw_i * yi);
            const double nw = std::round(pw_i);
            double log_c = 0.0;
            if (std::fabs(pw_i - nw) < 1e-6 && std::fabs(pw_i * yi - k) < 1e-6 && nw > 1.0) {
              log_c = std::lgamma(nw + 1.0) - std::lgamma(k + 1.0) - std::lgamma(nw - k + 1.0);
            }
            double ent = 0.0;
            if (yi > 0.0) {
              ent += yi * smkov::math::log(yi);
            }
            if (yi < 1.0) {
              ent += (1.0 - yi) * smkov::math::log(1.0 - yi);
            }
            return log_c + pw_i * ent;
          });
      res.aic = res.deviance - 2.0 * adj_tot + 2.0 * static_cast<double>(res.rank);
    }
    return;
  }

  const bool need_full_pass = keep_f || want_aic || !is_unit_dispersion_family(spec.family);
  if (!need_full_pass) {
    res.dispersion = 1.0;
    return;
  }

  std::vector<double> beta_clean(static_cast<std::size_t>(p), 0.0);
  for (int j = 0; j < p; ++j) {
    beta_clean[static_cast<std::size_t>(j)] =
        std::isfinite(res.coefficients[static_cast<std::size_t>(j)])
            ? res.coefficients[static_cast<std::size_t>(j)]
            : 0.0;
  }
  const EtaPlan ep = build_eta_plan(dm_orig, beta_clean.data());
  if (keep_f) {
    res.linear_predictors.resize(n);
    res.fitted_values.resize(n);
    res.working_weights.resize(n);
    res.working_residuals.resize(n);
  }

  std::vector<double> t_pearson(static_cast<std::size_t>(post_team), 0.0);
  std::vector<double> t_ll(static_cast<std::size_t>(post_team), 0.0);
  std::vector<double> t_sum_w(static_cast<std::size_t>(post_team), 0.0);
  std::vector<double> t_log_w(static_cast<std::size_t>(post_team), 0.0);
  std::vector<double> t_npos(static_cast<std::size_t>(post_team), 0.0);
  std::vector<double> t_log_y3(static_cast<std::size_t>(post_team), 0.0);
  const double gamma_inv_disp =
      (spec.family == FamilyKind::kGamma && res.deviance > 0.0 && sum_w_orig > 0.0)
          ? (sum_w_orig / res.deviance)
          : 0.0;
  const double gamma_lgamma = gamma_inv_disp > 0.0 ? std::lgamma(gamma_inv_disp) : 0.0;
  const double nb_lgamma_th =
      spec.family == FamilyKind::kNegBinomial ? std::lgamma(spec.theta) : 0.0;

  smkov::threading::for_static(post_team, n, [&](int tid, std::size_t beg, std::size_t end) {
    double l_pearson = 0.0;
    double l_ll = 0.0;
    double l_sw = 0.0;
    double l_lw = 0.0;
    double l_npos = 0.0;
    double l_ly3 = 0.0;
    std::vector<double> eta_blk(kBlockRows);
    for (std::size_t pos = beg; pos < end; pos += kBlockRows) {
      const int cnt = static_cast<int>(std::min<std::size_t>(kBlockRows, end - pos));
      compute_eta_dispatch(dm_orig, ep, beta_clean.data(), off_orig, pos, cnt, eta_blk.data());
      for (int i = 0; i < cnt; ++i) {
        const std::size_t row = pos + static_cast<std::size_t>(i);
        const double e = eta_blk[static_cast<std::size_t>(i)];
        const double mu = link_inv(spec, e);
        const double pw_i = pw_orig != nullptr ? pw_orig[row] : 1.0;
        const double yi = y_orig[row];
        if (pw_i > 0.0) {
          if (!is_unit_dispersion_family(spec.family)) {
            const double v = variance(spec, mu);
            const double diff = yi - mu;
            l_pearson += pw_i * (diff * diff) / v;
          }
          if (want_aic) {
            if (spec.family == FamilyKind::kGaussian) {
              l_npos += 1.0;
              l_lw += std::log(pw_i);
            } else if (spec.family == FamilyKind::kBinomial) {
              const double m = std::min(1.0 - kProbEps, std::max(kProbEps, mu));
              const double k = std::round(pw_i * yi);
              const double nw = std::round(pw_i);
              if (std::fabs(pw_i - nw) < 1e-6 && std::fabs(pw_i * yi - k) < 1e-6) {
                if (nw == 1.0) {
                  l_ll += (k > 0.0 ? smkov::math::log(m) : smkov::math::log(1.0 - m));
                } else {
                  l_ll += std::lgamma(nw + 1.0) - std::lgamma(k + 1.0) - std::lgamma(nw - k + 1.0) +
                          (k > 0.0 ? k * smkov::math::log(m) : 0.0) +
                          (nw - k > 0.0 ? (nw - k) * smkov::math::log(1.0 - m) : 0.0);
                }
              } else {
                l_ll += pw_i * ((yi > 0.0 ? yi * smkov::math::log(m) : 0.0) +
                                (yi < 1.0 ? (1.0 - yi) * smkov::math::log(1.0 - m) : 0.0));
              }
            } else if (spec.family == FamilyKind::kPoisson) {
              if (is_non_integer_count(yi)) {
                l_ll = -std::numeric_limits<double>::infinity();
              } else {
                const double m = std::max(mu, kMachEps);
                const double lg = (yi <= 1.0) ? 0.0 : std::lgamma(yi + 1.0);
                l_ll += pw_i * (yi * smkov::math::log(m) - m - lg);
              }
            } else if (spec.family == FamilyKind::kGamma && gamma_inv_disp > 0.0) {
              const double m = std::max(mu, kMachEps);
              l_ll +=
                  pw_i * (gamma_inv_disp * smkov::math::log(gamma_inv_disp / m) - gamma_lgamma +
                          (gamma_inv_disp - 1.0) * smkov::math::log(yi) - gamma_inv_disp * yi / m);
            } else if (spec.family == FamilyKind::kInverseGaussian) {
              l_sw += pw_i;
              l_ly3 += pw_i * smkov::math::log(yi * yi * yi);
            } else if (spec.family == FamilyKind::kNegBinomial) {
              l_ll += pw_i * nb_log_likelihood(yi, mu, spec.theta, nb_lgamma_th,
                                               [](double x) { return smkov::math::log(x); });
            }
          }
        }
        if (keep_f) {
          const double me = mu_eta(spec, e, mu);
          const double v = variance(spec, mu);
          res.linear_predictors[row] = e;
          res.fitted_values[row] = mu;
          res.working_weights[row] = pw_i * (me * me) / v;
          res.working_residuals[row] = (yi - mu) / me;
        }
      }
    }
    t_pearson[static_cast<std::size_t>(tid)] = l_pearson;
    t_ll[static_cast<std::size_t>(tid)] = l_ll;
    t_sum_w[static_cast<std::size_t>(tid)] = l_sw;
    t_log_w[static_cast<std::size_t>(tid)] = l_lw;
    t_npos[static_cast<std::size_t>(tid)] = l_npos;
    t_log_y3[static_cast<std::size_t>(tid)] = l_ly3;
  });

  double pearson_chi2 = 0.0;
  double total_ll = 0.0;
  double total_sw = 0.0;
  double total_lw = 0.0;
  double total_npos = 0.0;
  double total_ly3 = 0.0;
  for (int t = 0; t < post_team; ++t) {
    pearson_chi2 += t_pearson[static_cast<std::size_t>(t)];
    total_ll += t_ll[static_cast<std::size_t>(t)];
    total_sw += t_sum_w[static_cast<std::size_t>(t)];
    total_lw += t_log_w[static_cast<std::size_t>(t)];
    total_npos += t_npos[static_cast<std::size_t>(t)];
    total_ly3 += t_log_y3[static_cast<std::size_t>(t)];
  }

  if (is_unit_dispersion_family(spec.family)) {
    res.dispersion = 1.0;
  } else if (res.df_residual > 0.0) {
    res.dispersion = pearson_chi2 / res.df_residual;
  } else {
    res.dispersion = std::numeric_limits<double>::quiet_NaN();
  }

  if (want_aic) {
    if (spec.family == FamilyKind::kGaussian && total_npos > 0.0) {
      const double dev_use = std::max(res.deviance, 0.0);
      res.aic = total_npos * (std::log(dev_use / total_npos * kTwoPi) + 1.0) + 2.0 - total_lw +
                2.0 * static_cast<double>(res.rank);
    } else if (spec.family == FamilyKind::kBinomial || spec.family == FamilyKind::kPoisson) {
      res.aic = -2.0 * total_ll + 2.0 * static_cast<double>(res.rank);
    } else if (spec.family == FamilyKind::kGamma && gamma_inv_disp > 0.0) {
      res.aic = -2.0 * total_ll + 2.0 * static_cast<double>(res.rank + 1);
    } else if (spec.family == FamilyKind::kInverseGaussian && total_sw > 0.0 &&
               res.deviance > 0.0) {
      const double disp = res.deviance / total_sw;
      res.aic = total_sw * (std::log(kTwoPi * disp) + 1.0) + total_ly3 +
                2.0 * static_cast<double>(res.rank + 1);
    } else if (spec.family == FamilyKind::kNegBinomial) {
      const int extra = spec.estimate_theta ? 1 : 0;
      res.aic = -2.0 * total_ll + 2.0 * static_cast<double>(res.rank + extra);
    } else {
      res.aic = std::numeric_limits<double>::quiet_NaN();
    }
  }
}

struct FitRowsView {
  const DesignMatrix& design;
  const double* response;
  const double* weights;
  const double* offset;
};

struct PreparedFitRows {
  FitRowsView original;
  FitRowsView active;
  double weight_sum;
  std::size_t positive_rows;
  double compression_deviance;
  bool compressed;
};

// Both backends report statistics on the original rows, including zero-weight rows.
inline FitResult finish_fit(IrlsDriverState&& state, const PreparedFitRows& rows,
                            const FamilySpec& spec, const FitOptions& opt) {
  const auto& original = rows.original;
  const auto& design = original.design;
  FitResult res;
  res.coefficients = std::move(state.beta);
  // Mark aliased columns (pivot[rank..p-1]) as NaN (R maps NaN/NA_real_ for aliased coefs).
  for (int k = state.chol.rank; k < design.n_cols; ++k) {
    res.coefficients[static_cast<std::size_t>(state.chol.pivot[static_cast<std::size_t>(k)])] =
        std::numeric_limits<double>::quiet_NaN();
  }
  res.r_mat = std::move(state.chol.r_mat);
  res.pivot = std::move(state.chol.pivot);
  res.rank = state.chol.rank;
  res.n_obs = design.n_rows;
  res.n_obs_positive = rows.positive_rows;
  res.n_effective_rows = rows.active.design.n_rows;
  res.was_compressed = rows.compressed;
  res.deviance = std::max(0.0, state.dev);
  const int post_team =
      std::max(1, std::min(std::max(1, opt.threads),
                           design.n_rows < 32768 ? 1 : static_cast<int>(design.n_rows / 16384)));
  res.null_deviance =
      compute_null_deviance(spec, design.has_intercept, original.response, original.weights,
                            original.offset, design.n_rows, post_team);
  res.df_residual = static_cast<double>(rows.positive_rows) - static_cast<double>(res.rank);
  res.df_null = static_cast<double>(rows.positive_rows) - (design.has_intercept ? 1.0 : 0.0);
  res.theta = spec.theta;
  res.iter = state.iter_done;
  res.converged = state.converged;
  res.boundary = state.boundary;
  res.used_tsqr = state.used_tsqr;
  res.used_dqrdc2_chol = state.used_dqrdc2_chol;
  res.used_iter_refinement = state.used_iter_refinement;
  res.used_full_scale_retry = state.used_full_scale_retry;

  compute_post_fit_stats(design, original.response, original.weights, original.offset, spec, opt,
                         rows.weight_sum, post_team, res);
  res.col_means = compute_col_means(design, post_team);
  return res;
}

// Shared centring, full-scale retry, IRLS driver invocation, and post-fit summary
// used by both CPU (fit_glm_fixed_family) and OpenCL GPU (run_glm_opencl).
template <class AttemptFn>
inline bool run_centred_irls_fit(const PreparedFitRows& rows, const FamilySpec& spec,
                                 const FitOptions& opt, double dev_const,
                                 bool allow_default_init_eta, AttemptFn&& attempt_fn,
                                 FitResult& res_out) {
  const auto& active = rows.active;
  const auto& dm_active = active.design;
  const bool intercept_penalised = is_intercept_penalised(dm_active, opt);

  CentredDesignData centred;
  bool centred_active = maybe_centre_dense_columns(dm_active, active.weights, intercept_penalised,
                                                   centred, false, opt.threads);

  IrlsDriverState state;
  bool used_full_scale_retry = false;
  bool design_changed = true;

  for (int attempt = 0; attempt < 2; ++attempt) {
    const DesignMatrix& dm_solve = centred_active ? centred.design : dm_active;
    std::vector<double> init_beta;
    std::vector<double> init_eta;
    bool use_init_eta_first = false;
    init_beta_and_eta(dm_solve, active.response, active.weights, spec, opt, rows.compressed,
                      centred.has_shifts, centred.has_shifts ? &centred.col_shifts : nullptr,
                      centred.has_scales ? &centred.col_scales : nullptr, init_beta, init_eta,
                      use_init_eta_first, allow_default_init_eta);

    state = IrlsDriverState{};
    auto invoke_driver = [&](auto&& irls_pass, auto&& dev_pass) -> bool {
      return run_irls_driver(dm_solve, active.response, active.weights, active.offset, spec, opt,
                             dev_const, rows.weight_sum, centred.has_shifts,
                             centred.has_shifts ? &centred.col_shifts : nullptr,
                             centred.has_scales ? &centred.col_scales : nullptr, init_beta,
                             init_eta.empty() ? nullptr : init_eta.data(), use_init_eta_first,
                             irls_pass, dev_pass, state, /*allow_full_scale_retry=*/(attempt == 0));
    };
    if (!attempt_fn(dm_solve, init_eta, use_init_eta_first, design_changed, invoke_driver)) {
      return false;
    }
    if (!state.needs_full_scale_retry || attempt > 0) {
      break;
    }
    CentredDesignData centred_full;
    const bool active_full = maybe_centre_dense_columns(
        dm_active, active.weights, intercept_penalised, centred_full, true, opt.threads);
    design_changed = centred_full.has_scales;
    if (centred_full.has_scales) {
      centred = std::move(centred_full);
      centred_active = active_full;
      used_full_scale_retry = true;
    }
  }
  state.used_full_scale_retry = used_full_scale_retry;
  res_out = finish_fit(std::move(state), rows, spec, opt);
  return true;
}

// Core IRLS loop for a fixed FamilySpec (called once for standard GLMs, or
// repeated in an outer loop when negative binomial theta is estimated).
inline FitResult fit_glm_fixed_family(const PreparedFitRows& rows, const FamilySpec& spec,
                                      const FitOptions& opt, double dev_const) {
  const auto& active = rows.active;
  const double* y_act = active.response;
  const double* pw_act = active.weights;
  const double* off_act = active.offset;
  FitResult res;
  run_centred_irls_fit(
      rows, spec, opt, dev_const, /*allow_default_init_eta=*/false,
      [&](const DesignMatrix& dm_solve, const std::vector<double>& init_eta, bool, bool,
          auto&& invoke_driver) -> bool {
        const ContrastOneHotBridge bridge = ContrastOneHotBridge::build(dm_solve);
        const DesignMatrix& dm_sweep = bridge.active ? bridge.dm_oh : dm_solve;
        const int p_sweep = dm_sweep.n_cols;
        const std::size_t n_act = dm_solve.n_rows;
        const BlockPlan plan = build_block_plan(dm_sweep);

        const int req_threads = std::max(1, opt.threads);
        const int max_useful =
            n_act < 4096 ? 1 : static_cast<int>(std::max<std::size_t>(1, n_act / 2048));
        const int team = std::max(1, std::min(req_threads, max_useful));

        std::vector<ThreadWorkspace> workspaces(static_cast<std::size_t>(team));
        for (int t = 0; t < team; ++t) {
          workspaces[static_cast<std::size_t>(t)].init(p_sweep, plan);
        }
        std::vector<double> beta_oh_buf;
        std::vector<double> h_oh_buf;
        std::vector<double> g_oh_buf;
        std::vector<double> bridge_tmp;
        if (bridge.active) {
          beta_oh_buf.resize(static_cast<std::size_t>(p_sweep));
          h_oh_buf.resize(static_cast<std::size_t>(p_sweep) * static_cast<std::size_t>(p_sweep));
          g_oh_buf.resize(static_cast<std::size_t>(p_sweep));
        }

        auto cpu_irls_pass = [&](const double* cur_beta, bool use_init, double* h_out,
                                 double* g_out, double& raw_dev_out, bool& valid_out) -> bool {
          const double* eta_override = (use_init && !init_eta.empty()) ? init_eta.data() : nullptr;
          const bool use_default_init = use_init && init_eta.empty();
          if (bridge.active) {
            bridge.forward_vec(cur_beta, beta_oh_buf.data());
            run_irls_pass(dm_sweep, plan, spec, beta_oh_buf.data(), eta_override, use_default_init,
                          y_act, pw_act, off_act, team, workspaces, h_oh_buf.data(),
                          g_oh_buf.data(), raw_dev_out, valid_out);
            bridge.adjoint_vec(g_oh_buf.data(), g_out);
            bridge.transform_gram(h_oh_buf.data(), h_out, bridge_tmp);
          } else {
            run_irls_pass(dm_solve, plan, spec, cur_beta, eta_override, use_default_init, y_act,
                          pw_act, off_act, team, workspaces, h_out, g_out, raw_dev_out, valid_out);
          }
          return true;
        };
        auto cpu_dev_pass = [&](const double* try_beta, double& raw_dev_out,
                                bool& valid_out) -> bool {
          if (bridge.active) {
            bridge.forward_vec(try_beta, beta_oh_buf.data());
            raw_dev_out = run_deviance_pass(dm_sweep, spec, beta_oh_buf.data(), y_act, pw_act,
                                            off_act, team, workspaces, valid_out);
          } else {
            raw_dev_out = run_deviance_pass(dm_solve, spec, try_beta, y_act, pw_act, off_act, team,
                                            workspaces, valid_out);
          }
          return true;
        };
        return invoke_driver(cpu_irls_pass, cpu_dev_pass);
      },
      res);
  return res;
}

// Both backends index coefficient and penalty vectors by design column.
inline void validate_fit_inputs(const DesignMatrix& dm, const double* y,
                                const double* prior_weights, const double* offset,
                                const FamilySpec& spec, const FitOptions& opt,
                                double* sum_w_out = nullptr, std::size_t* n_pos_out = nullptr) {
  if (opt.maxit < 1) {
    fail("`maxit` must be at least 1.");
  }
  if (!std::isfinite(opt.epsilon) || opt.epsilon <= 0.0) {
    fail("`epsilon` must be a positive finite number.");
  }
  if (!std::isfinite(opt.rank_tol) || opt.rank_tol < 0.0) {
    fail("`rank_tol` must be finite and non-negative.");
  }
  if (opt.lambda < 0.0 || !std::isfinite(opt.lambda)) {
    fail("`lambda` must be finite and non-negative.");
  }
  if (opt.alpha < 0.0 || opt.alpha > 1.0 || !std::isfinite(opt.alpha)) {
    fail("`alpha` must lie in [0, 1].");
  }
  const int val_threads = std::max(1, opt.threads);
  validate_family(spec);
  validate_design(dm, val_threads);
  const auto column_count = static_cast<std::size_t>(dm.n_cols);
  if (!opt.start_beta.empty() && opt.start_beta.size() != column_count) {
    fail("`start` must have one value per design column (%d).", dm.n_cols);
  }
  if (!opt.penalty_factor.empty() && opt.penalty_factor.size() != column_count) {
    fail("`penalty_factor` must have one value per design column (%d).", dm.n_cols);
  }
  for (double value : opt.start_beta) {
    if (!std::isfinite(value)) {
      fail("`start` must contain finite coefficients.");
    }
  }
  for (double value : opt.penalty_factor) {
    if (!std::isfinite(value) || value < 0.0) {
      fail("`penalty_factor` must contain finite, non-negative weights.");
    }
  }

  if (y == nullptr) {
    fail("Response vector `y` cannot be null.");
  }
  validate_response(spec, y, prior_weights, dm.n_rows, val_threads, sum_w_out, n_pos_out);
  validate_glm_vector(offset, dm.n_rows, "offset", val_threads);
  validate_glm_vector(opt.etastart, dm.n_rows, "etastart", val_threads);
  validate_glm_vector(opt.mustart, dm.n_rows, "mustart", val_threads);
}

inline bool can_compress_fit_rows(const FitOptions& options) {
  // Compression groups and sufficient statistics omit observation starts.
  // An explicit coefficient start takes precedence over observation starts.
  return options.compress != CompressMode::kOff &&
         (!options.start_beta.empty() ||
          (options.etastart == nullptr && options.mustart == nullptr));
}

// The active view borrows either the original inputs or the caller's compression storage.
inline PreparedFitRows prepare_fit_rows(FitRowsView original, const FamilySpec& spec,
                                        const FitOptions& opt, OwnedDesignData& storage) {
  double weight_sum = 0.0;
  std::size_t positive_rows = 0;
  validate_fit_inputs(original.design, original.response, original.weights, original.offset, spec,
                      opt, &weight_sum, &positive_rows);
  if (positive_rows == 0) {
    fail("No observations with positive prior weights.");
  }
  if (can_compress_fit_rows(opt) &&
      try_compress_rows(original.design, original.response, original.weights, original.offset, spec,
                        opt.compress == CompressMode::kOn, storage)) {
    return {original,
            {storage.design, storage.y.data(), storage.prior_w.data(),
             storage.has_offset ? storage.offset.data() : nullptr},
            weight_sum,
            positive_rows,
            storage.deviance_const,
            true};
  }
  return {original, original, weight_sum, positive_rows, 0.0, false};
}

}  // namespace detail

// ---- public core GLM entry points -------------------------------------------

inline FitResult fit_glm(const DesignMatrix& dm, const double* y, const double* prior_weights,
                         const double* offset, const FamilySpec& spec, const FitOptions& opt) {
  // Exact sufficient-statistics row compression.
  detail::OwnedDesignData comp_data;
  const auto rows = detail::prepare_fit_rows({dm, y, prior_weights, offset}, spec, opt, comp_data);

  // Negative binomial with unknown theta: alternating IRLS + theta profile MLE.
  if (spec.family == FamilyKind::kNegBinomial && spec.estimate_theta) {
    FamilySpec pois_spec = spec;
    pois_spec.family = FamilyKind::kPoisson;
    FitOptions init_opt = opt;
    init_opt.keep_fitted = true;
    init_opt.compute_aic = false;
    FitResult cur =
        detail::fit_glm_fixed_family(rows, pois_spec, init_opt, rows.compression_deviance);

    FamilySpec nb_spec = spec;
    detail::NbThetaEstimate th_est =
        detail::estimate_nb_theta(y, cur.fitted_values.data(), prior_weights, dm.n_rows, 0.0);
    nb_spec.theta = th_est.theta;
    double prev_theta = nb_spec.theta;
    bool outer_converged = false;
    bool theta_converged = th_est.converged;

    auto fit_at_theta = [&](const FamilySpec& fam_spec) {
      FitOptions nb_opt = opt;
      nb_opt.keep_fitted = true;
      nb_opt.compute_aic = false;
      nb_opt.start_beta.resize(static_cast<std::size_t>(dm.n_cols), 0.0);
      for (int j = 0; j < dm.n_cols; ++j) {
        nb_opt.start_beta[static_cast<std::size_t>(j)] =
            std::isfinite(cur.coefficients[static_cast<std::size_t>(j)])
                ? cur.coefficients[static_cast<std::size_t>(j)]
                : 0.0;
      }
      return detail::fit_glm_fixed_family(rows, fam_spec, nb_opt, 0.0);
    };

    for (int outer = 0; outer < 10; ++outer) {
      cur = fit_at_theta(nb_spec);
      th_est = detail::estimate_nb_theta(y, cur.fitted_values.data(), prior_weights, dm.n_rows,
                                         nb_spec.theta);
      theta_converged = th_est.converged;
      const double next_theta = th_est.theta;
      const double rel = std::fabs(next_theta - prev_theta) / std::max(1.0, prev_theta);
      if (rel < 1e-6) {
        outer_converged = true;
        if (next_theta != nb_spec.theta) {
          nb_spec.theta = next_theta;
          cur = fit_at_theta(nb_spec);
        }
        break;
      }
      nb_spec.theta = next_theta;
      prev_theta = next_theta;
    }
    if (!outer_converged) {
      cur = fit_at_theta(nb_spec);
    }
    cur.theta = nb_spec.theta;
    cur.converged = cur.converged && outer_converged && theta_converged;
    if (opt.compute_aic) {
      cur.aic = detail::compute_nb_profile_aic(nb_spec.theta, y, cur.fitted_values.data(),
                                               prior_weights, dm.n_rows, cur.rank);
    }
    if (!opt.keep_fitted) {
      cur.linear_predictors.clear();
      cur.fitted_values.clear();
      cur.working_weights.clear();
      cur.working_residuals.clear();
    }
    return cur;
  }

  return detail::fit_glm_fixed_family(rows, spec, opt, rows.compression_deviance);
}

}  // namespace glm
}  // namespace smkov

#endif  // SMKOV_GLM_DETAIL_GLM_IRLS_SOLVER_H
