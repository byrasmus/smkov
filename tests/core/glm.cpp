// Standalone C++17 verification of smkov::glm (zero R dependency).
// Checks closed-form OLS, Poisson+log (with offset compression parity),
// Binomial+logit (including separation stability), Gamma+log, Tweedie,
// Negative Binomial (fixed & estimated theta), rank-deficiency aliasing,
// L2/L1 Elastic Net, and low-memory predict with standard errors.

#include <smkov/glm/glm.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool near(double a, double b, double tol) {
  return std::isfinite(a) && std::isfinite(b) &&
         std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

void test_fit_rejects_invalid_options() {
  using namespace smkov::glm;
  const double predictor[] = {1.0, 2.0, 3.0};
  const double response[] = {2.0, 4.0, 6.0};
  DesignBlock block;
  block.n_cols = 1;
  block.num_cols = {predictor};
  DesignMatrix design;
  design.n_rows = 3;
  design.n_cols = 1;
  design.blocks.push_back(block);

  const auto expect_invalid = [&](const FitOptions& options, const char* argument) {
    try {
      fit_glm(design, response, nullptr, nullptr, FamilySpec{}, options);
    } catch (const smkov::error& error) {
      check(std::string(error.what()).find(argument) != std::string::npos, argument);
      return;
    }
    check(false, argument);
  };
  FitOptions options;
  options.start_beta = {0.0, 0.0};
  expect_invalid(options, "`start`");
  options.start_beta = {std::numeric_limits<double>::infinity()};
  expect_invalid(options, "`start`");
  options.start_beta.clear();
  options.penalty_factor = {-1.0};
  expect_invalid(options, "`penalty_factor`");
  options.penalty_factor.clear();
  options.rank_tol = std::numeric_limits<double>::quiet_NaN();
  expect_invalid(options, "`rank_tol`");
}

void test_prediction_rejects_invalid_term_and_qr_indices() {
  using namespace smkov::glm;
  const double predictor[] = {1.0, 2.0};
  DesignBlock block;
  block.n_cols = 1;
  block.term_index = 1;
  block.num_cols = {predictor};
  DesignMatrix design;
  design.n_rows = 2;
  design.n_cols = 1;
  design.n_terms = 1;
  design.blocks.push_back(block);

  const double beta[] = {2.0};
  const double qr[] = {1.0, 1.0, 1.0};
  const int valid_term[] = {1};
  const int bad_term[] = {2};
  // Extra storage keeps the baseline checks defined even with invalid indices.
  const int out_of_rank_pivot[] = {0, 0};
  const int out_of_bounds_pivot[] = {1};
  double fit[2] = {-1.0, -1.0};
  double se[2] = {-1.0, -1.0};
  const auto expect_invalid = [&](auto predict, const char* message) {
    try {
      predict();
    } catch (const smkov::error& error) {
      check(std::string(error.what()).find(message) != std::string::npos, message);
      check(fit[0] == -1.0 && se[0] == -1.0, "prediction validates before writing");
      return;
    }
    check(false, message);
  };
  expect_invalid(
      [&] {
        predict_terms_glm(design, beta, nullptr, bad_term, 1, nullptr, nullptr, 0, 1.0, 1, fit,
                          nullptr);
      },
      "term index");
  expect_invalid(
      [&] {
        predict_glm(design, beta, nullptr, FamilySpec{}, false, qr, out_of_rank_pivot, 2, 1.0, 1,
                    fit, se);
      },
      "rank");
  // Rank validation must also run for selected terms.
  expect_invalid(
      [&] {
        predict_terms_glm(design, beta, nullptr, valid_term, 1, qr, out_of_rank_pivot, -1, 1.0, 1,
                          fit, se);
      },
      "rank");
  expect_invalid(
      [&] {
        predict_terms_glm(design, beta, nullptr, valid_term, 1, qr, out_of_bounds_pivot, 1, 1.0, 1,
                          fit, se);
      },
      "pivot");
}

void test_prediction_rejects_invalid_design_before_writing() {
  using namespace smkov::glm;
  const double values[] = {1.0, 2.0};
  const double nonfinite[] = {1.0, std::numeric_limits<double>::infinity()};
  const std::int32_t invalid_codes[] = {1, 0};
  const std::int32_t codes[] = {1, 2};
  const double beta[] = {0.0};
  double fit[] = {-1.0, -1.0};

  DesignMatrix design;
  design.n_rows = 2;
  design.n_cols = 1;
  design.n_terms = 1;
  design.blocks.resize(1);
  DesignBlock& block = design.blocks.front();
  block.n_cols = 1;
  block.term_index = 1;

  const auto expect_invalid = [&](const double* offset, const char* message) {
    try {
      predict_glm(design, beta, offset, FamilySpec{}, false, nullptr, nullptr, 0, 1.0, 1, fit,
                  nullptr);
    } catch (const smkov::error& error) {
      check(std::string(error.what()).find(message) != std::string::npos, error.what());
      check(fit[0] == -1.0 && fit[1] == -1.0, "invalid design leaves predictions untouched");
      return;
    }
    check(false, message);
  };

  block.num_cols = {nonfinite};
  expect_invalid(nullptr, "non-finite value at row 2");
  block.num_cols = {values};
  expect_invalid(nonfinite, "offset");
  block.kind = BlockKind::kNumNum;
  block.num_cols_b = {nullptr};
  expect_invalid(nullptr, "null numeric pointer");
  block.num_cols_b.clear();
  block.kind = BlockKind::kCatNum;
  block.cat_codes = invalid_codes;
  block.n_levels = 2;
  expect_invalid(nullptr, "Factor code");
  block.cat_codes = codes;
  block.ref_level = -1;
  expect_invalid(nullptr, "reference level");
  block.ref_level = 1;
  block.cat_ncols = 1;
  block.contrasts = {0.0, 1.0, 2.0};
  expect_invalid(nullptr, "contrast matrix size");
}

void test_interaction_expansion() {
  using namespace smkov::glm;
  // x:f:z with x numeric, f a 3-level factor (level 1 dropped) and z two
  // numeric columns: 1 x 2 x 2 columns, x fastest, then f, then z.
  const double x[] = {2.0, 3.0, 5.0};
  const std::int32_t f[] = {1, 2, 3};
  const double z1[] = {7.0, 11.0, 13.0};
  const double z2[] = {17.0, 19.0, 23.0};
  InteractionPart px;
  px.columns = {x};
  InteractionPart pf;
  pf.codes = f;
  pf.n_levels = 3;
  pf.ref_level = 1;
  InteractionPart pz;
  pz.columns = {z1, z2};
  std::vector<InteractionPart> parts = {px, pf, pz};
  check(interaction_width(parts) == 4, "interaction width is the product of part widths");

  double out[12] = {0.0};
  expand_interaction(parts, 3, nullptr, 3, out, 1);
  // Column (f level 2, z1), (f level 3, z1), (f level 2, z2), (f level 3, z2).
  const double want[12] = {0.0, 33.0, 0.0, 0.0, 0.0, 65.0, 0.0, 57.0, 0.0, 0.0, 0.0, 115.0};
  for (int i = 0; i < 12; ++i) {
    check(out[i] == want[i], "interaction columns match R's model.matrix() order");
  }

  // Selected rows, two threads and a contrast matrix for f (rows = levels).
  pf.contrasts = {-1.0, -1.0, 1.0, 0.0, 0.0, 1.0};
  pf.n_contrast_cols = 2;
  parts = {px, pf, pz};
  const std::int64_t rows[] = {2, 0};
  double picked[8] = {0.0};
  expand_interaction(parts, 3, rows, 2, picked, 2);
  // Row 3 (x 5, f level 3 = (0, 1)) then row 1 (x 2, f level 1 = (-1, -1)).
  const double want_picked[8] = {0.0, -14.0, 65.0, -14.0, 0.0, -34.0, 115.0, -34.0};
  for (int i = 0; i < 8; ++i) {
    check(picked[i] == want_picked[i], "interaction reads selected rows and contrasts");
  }

  const std::int32_t bad[] = {1, 4, 2};
  pf.codes = bad;
  parts = {px, pf, pz};
  try {
    expand_interaction(parts, 3, nullptr, 3, out, 1);
    check(false, "interaction rejects an unseen factor code");
  } catch (const smkov::error& error) {
    check(std::string(error.what()).find("Factor code out of range [1, 3] at row 2") !=
              std::string::npos,
          error.what());
  }
}

// Deterministic LCG for portable tests.
struct Rng {
  std::uint64_t state = 123456789ULL;
  double uniform() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
  }
  double normal() {
    const double u1 = std::max(1e-12, uniform());
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }
};

void test_gaussian_exact_and_aliasing() {
  using namespace smkov::glm;
  const std::size_t n = 400;
  std::vector<double> x1(n);
  std::vector<double> x2(n);
  std::vector<double> x_dup(n);
  std::vector<double> y(n);
  Rng rng;
  for (std::size_t i = 0; i < n; ++i) {
    x1[i] = rng.normal();
    x2[i] = rng.normal();
    x_dup[i] = 2.0 * x1[i] - 0.5 * x2[i];
    y[i] = 1.5 - 0.8 * x1[i] + 2.2 * x2[i];
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 4;
  dm.n_terms = 3;
  dm.has_intercept = true;
  dm.intercept_col = 0;

  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  b0.term_index = 0;
  dm.blocks.push_back(b0);

  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 3;
  b1.term_index = 1;
  b1.num_cols = {x1.data(), x2.data(), x_dup.data()};
  dm.blocks.push_back(b1);

  FamilySpec fam;
  fam.family = FamilyKind::kGaussian;
  fam.link = LinkKind::kIdentity;

  FitOptions opt;
  opt.threads = 2;
  opt.compress = CompressMode::kOff;
  const FitResult res = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);

  check(res.converged, "gaussian converged");
  check(res.rank == 3, "collinear design detected rank 3");
  check(std::count_if(res.coefficients.begin(), res.coefficients.end(),
                      [](double coefficient) { return std::isnan(coefficient); }) == 1,
        "gaussian result marks the aliased coefficient as missing");
  check(res.deviance < 1e-22, "noiseless gaussian zero deviance");

  // Verify exact prediction invariant despite collinear column aliasing.
  std::vector<double> pred(n);
  std::vector<double> se(n);
  predict_glm(dm, res.coefficients.data(), nullptr, fam, true, res.r_mat.data(), res.pivot.data(),
              res.rank, res.dispersion, 2, pred.data(), se.data());
  for (std::size_t i = 0; i < n; ++i) {
    check(near(pred[i], y[i], 1e-11), "gaussian aliased prediction exact");
    check(std::isfinite(se[i]) && se[i] >= 0.0, "gaussian se finite");
  }
}

// The standard error of a fitted mean against the textbook formula for one covariate:
// s * sqrt(1 / n + (x - mean)^2 / Sxx), with s^2 the residual sum of squares over n - 2.
void test_gaussian_standard_errors() {
  using namespace smkov::glm;
  const std::size_t n = 60;
  std::vector<double> x(n);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = 0.1 * static_cast<double>(i);
    y[i] = 1.0 + 2.0 * x[i] + std::sin(7.0 * static_cast<double>(i));
  }
  double mean_x = 0.0;
  double mean_y = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    mean_x += x[i] / n;
    mean_y += y[i] / n;
  }
  double sxx = 0.0;
  double sxy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sxx += (x[i] - mean_x) * (x[i] - mean_x);
    sxy += (x[i] - mean_x) * (y[i] - mean_y);
  }
  const double slope = sxy / sxx;
  double residual = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double left = y[i] - mean_y - slope * (x[i] - mean_x);
    residual += left * left;
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 2;
  dm.n_terms = 2;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock intercept;
  intercept.kind = BlockKind::kIntercept;
  intercept.col_offset = 0;
  intercept.n_cols = 1;
  dm.blocks.push_back(intercept);
  DesignBlock line;
  line.kind = BlockKind::kDense;
  line.col_offset = 1;
  line.n_cols = 1;
  line.term_index = 1;
  line.num_cols = {x.data()};
  dm.blocks.push_back(line);
  FamilySpec fam;
  fam.family = FamilyKind::kGaussian;
  fam.link = LinkKind::kIdentity;
  FitOptions opt;
  opt.threads = 1;
  const FitResult res = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);
  check(near(res.dispersion, residual / (n - 2), 1e-10), "gaussian dispersion");
  std::vector<double> pred(n);
  std::vector<double> se(n);
  predict_glm(dm, res.coefficients.data(), nullptr, fam, true, res.r_mat.data(), res.pivot.data(),
              res.rank, res.dispersion, 1, pred.data(), se.data());
  for (std::size_t i = 0; i < n; ++i) {
    const double from_mean = x[i] - mean_x;
    const double want = std::sqrt(residual / (n - 2) * (1.0 / n + from_mean * from_mean / sxx));
    check(near(pred[i], mean_y + slope * from_mean, 1e-10), "gaussian prediction");
    check(near(se[i], want, 1e-10), "gaussian standard error");
  }
}

void test_poisson_compression_and_threads() {
  using namespace smkov::glm;
  // Repeated discrete grid with varying arbitrary offsets: exact compression
  // must match uncompressed fit to machine precision!
  const std::size_t n = 4000;
  std::vector<std::int32_t> f1(n);
  std::vector<std::int32_t> f2(n);
  std::vector<double> age(n);
  std::vector<double> offset(n);
  std::vector<double> y(n);
  Rng rng;
  for (std::size_t i = 0; i < n; ++i) {
    f1[i] = static_cast<std::int32_t>((i % 4) + 1);
    f2[i] = static_cast<std::int32_t>(((i / 4) % 3) + 1);
    age[i] = static_cast<double>(30 + ((i / 12) % 10) * 4);
    offset[i] = std::log(0.2 + 1.8 * rng.uniform());
    const double eta = -4.0 + 0.04 * age[i] +
                       (f1[i] == 2   ? 0.3
                        : f1[i] == 3 ? -0.2
                                     : 0.1) +
                       (f2[i] == 2   ? -0.4
                        : f2[i] == 3 ? 0.25
                                     : 0.0) +
                       offset[i];
    const double mu = std::exp(eta);
    // Deterministic positive pseudo-count around mu.
    y[i] = std::floor(mu * (0.5 + rng.uniform()) + 0.5);
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 1 + 1 + 3 + 2 + 3;
  dm.n_terms = 4;
  dm.has_intercept = true;
  dm.intercept_col = 0;

  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  dm.blocks.push_back(b0);

  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 1;
  b1.term_index = 1;
  b1.num_cols = {age.data()};
  dm.blocks.push_back(b1);

  DesignBlock b2;
  b2.kind = BlockKind::kCategorical;
  b2.col_offset = 2;
  b2.n_cols = 3;
  b2.term_index = 2;
  b2.cat_codes = f1.data();
  b2.n_levels = 4;
  b2.ref_level = 1;
  dm.blocks.push_back(b2);

  DesignBlock b3;
  b3.kind = BlockKind::kCategorical;
  b3.col_offset = 5;
  b3.n_cols = 2;
  b3.term_index = 3;
  b3.cat_codes = f2.data();
  b3.n_levels = 3;
  b3.ref_level = 1;
  dm.blocks.push_back(b3);

  DesignBlock b4;
  b4.kind = BlockKind::kCatNum;
  b4.col_offset = 7;
  b4.n_cols = 3;
  b4.term_index = 4;
  b4.cat_codes = f1.data();
  b4.n_levels = 4;
  b4.ref_level = 1;
  b4.num_cols = {age.data()};
  dm.blocks.push_back(b4);

  FamilySpec fam;
  fam.family = FamilyKind::kPoisson;
  fam.link = LinkKind::kLog;

  FitOptions opt_full;
  opt_full.threads = 1;
  opt_full.compress = CompressMode::kOff;
  const FitResult r_full = fit_glm(dm, y.data(), nullptr, offset.data(), fam, opt_full);

  FitOptions opt_comp;
  opt_comp.threads = 4;
  opt_comp.compress = CompressMode::kOn;
  const FitResult r_comp = fit_glm(dm, y.data(), nullptr, offset.data(), fam, opt_comp);

  check(r_full.converged && r_comp.converged, "poisson converged");
  check(r_comp.was_compressed && r_comp.n_effective_rows < n, "poisson compressed");
  check(near(r_full.deviance, r_comp.deviance, 1e-10), "poisson compressed deviance matches full");
  check(near(r_full.aic, r_comp.aic, 1e-10), "poisson compressed AIC matches full");
  check(near(r_full.null_deviance, r_comp.null_deviance, 1e-10), "poisson null deviance matches");
  for (int j = 0; j < dm.n_cols; ++j) {
    check(near(r_full.coefficients[static_cast<std::size_t>(j)],
               r_comp.coefficients[static_cast<std::size_t>(j)], 1e-10),
          "poisson compressed coef matches full");
  }
}

void test_observation_starts_survive_compression_request() {
  using namespace smkov::glm;
  constexpr std::size_t kRowCount = 256;
  std::vector<double> predictor(kRowCount);
  std::vector<double> response(kRowCount);
  std::vector<double> eta(kRowCount);
  for (std::size_t row = 0; row < kRowCount; ++row) {
    predictor[row] = 1.0 + static_cast<double>(row % 2);
    response[row] = 2.0 + static_cast<double>(row % 3);
    eta[row] = 0.1 * static_cast<double>(row % 7);
  }
  DesignBlock block;
  block.n_cols = 1;
  block.num_cols = {predictor.data()};
  DesignMatrix design;
  design.n_rows = kRowCount;
  design.n_cols = 1;
  design.blocks.push_back(block);
  FamilySpec family;
  family.family = FamilyKind::kPoisson;
  family.link = LinkKind::kLog;

  FitOptions options;
  options.maxit = 1;
  options.etastart = eta.data();
  options.compress = CompressMode::kOff;
  const auto full = fit_glm(design, response.data(), nullptr, nullptr, family, options);
  options.compress = CompressMode::kOn;
  const auto requested = fit_glm(design, response.data(), nullptr, nullptr, family, options);
  check(!requested.was_compressed, "observation starts prevent row compression");
  check(near(requested.coefficients[0], full.coefficients[0], 1e-12),
        "compression request preserves first iteration from observation starts");
}

void test_binomial_separation_and_regularisation() {
  using namespace smkov::glm;
  const std::size_t n = 200;
  std::vector<double> x(n);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = -2.0 + 4.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    y[i] = x[i] > 0.0 ? 1.0 : 0.0;  // Complete separation!
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 2;
  dm.n_terms = 1;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  dm.blocks.push_back(b0);
  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 1;
  b1.term_index = 1;
  b1.num_cols = {x.data()};
  dm.blocks.push_back(b1);

  FamilySpec fam;
  fam.family = FamilyKind::kBinomial;
  fam.link = LinkKind::kLogit;

  // Unpenalised separation must remain finite, not crash, and not claim false convergence.
  FitOptions opt;
  opt.compress = CompressMode::kOff;
  const FitResult r_sep = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);
  check(std::isfinite(r_sep.deviance) && r_sep.deviance < 1e-3, "binomial separation stable");
  check(!r_sep.converged, "binomial separation does not report false convergence");

  // L2 and L1 penalties shrink slope cleanly and converge.
  FitOptions opt_l2 = opt;
  opt_l2.lambda = 0.05;
  opt_l2.alpha = 0.0;
  const FitResult r_l2 = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt_l2);
  check(r_l2.converged && r_l2.coefficients[1] > 0.5 && r_l2.coefficients[1] < 10.0,
        "binomial ridge converged and shrunk");

  // Exact KKT threshold here is lambda_max = sum(|x_i| * 0.5) / n = 100.5025 / 200 ~= 0.5025.
  // Just below lambda_max the true KKT solution has beta_1 > 0; above it beta_1 == 0.
  FitOptions opt_l1_below = opt;
  opt_l1_below.lambda = 0.5;
  opt_l1_below.alpha = 1.0;
  const FitResult r_l1_below = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt_l1_below);
  check(r_l1_below.converged && r_l1_below.coefficients[1] > 1e-3,
        "binomial lasso below lambda_max finds non-zero KKT solution");

  FitOptions opt_l1 = opt;
  opt_l1.lambda = 0.6;
  opt_l1.alpha = 1.0;
  const FitResult r_l1 = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt_l1);
  check(r_l1.converged && std::fabs(r_l1.coefficients[1]) < 1e-6, "binomial strong lasso zeroes x");
}

void test_shifted_predictors_and_qr_uncentre() {
  using namespace smkov::glm;
  const std::size_t n = 1000;
  std::vector<double> u(n);
  std::vector<double> x_shift(n);
  std::vector<double> y_g(n);
  std::vector<double> y_p(n);
  Rng rng;
  const double shift = 1e6;
  for (std::size_t i = 0; i < n; ++i) {
    u[i] = rng.normal();
    x_shift[i] = shift + u[i];
    y_g[i] = 2.5 + 0.7 * u[i] + 0.3 * rng.normal();
    const double mu = std::exp(0.4 + 0.35 * u[i]);
    y_p[i] = std::floor(mu * (0.5 + rng.uniform()) + 0.5);
  }

  auto make_dm = [&](const double* x_ptr) {
    DesignMatrix dm;
    dm.n_rows = n;
    dm.n_cols = 2;
    dm.n_terms = 1;
    dm.has_intercept = true;
    dm.intercept_col = 0;
    DesignBlock b0;
    b0.kind = BlockKind::kIntercept;
    b0.col_offset = 0;
    b0.n_cols = 1;
    dm.blocks.push_back(b0);
    DesignBlock b1;
    b1.kind = BlockKind::kDense;
    b1.col_offset = 1;
    b1.n_cols = 1;
    b1.term_index = 1;
    b1.num_cols = {x_ptr};
    dm.blocks.push_back(b1);
    return dm;
  };

  const DesignMatrix dm_u = make_dm(u.data());
  const DesignMatrix dm_s = make_dm(x_shift.data());
  FitOptions opt;
  opt.compress = CompressMode::kOff;
  opt.threads = 2;

  // Gaussian: slope, intercept, deviance, and se.fit must match the centred reference.
  FamilySpec fam_g;
  fam_g.family = FamilyKind::kGaussian;
  fam_g.link = LinkKind::kIdentity;
  const FitResult ref_g = fit_glm(dm_u, y_g.data(), nullptr, nullptr, fam_g, opt);
  const FitResult got_g = fit_glm(dm_s, y_g.data(), nullptr, nullptr, fam_g, opt);
  check(got_g.converged && got_g.rank == 2, "shifted gaussian full rank and converged");
  check(near(got_g.coefficients[1], ref_g.coefficients[1], 1e-8), "shifted gaussian slope exact");
  check(near(got_g.coefficients[0], ref_g.coefficients[0] - shift * ref_g.coefficients[1], 1e-8),
        "shifted gaussian intercept exact");
  check(near(got_g.deviance, ref_g.deviance, 1e-10), "shifted gaussian deviance exact");

  std::vector<double> pred_ref(n);
  std::vector<double> se_ref(n);
  std::vector<double> pred_got(n);
  std::vector<double> se_got(n);
  predict_glm(dm_u, ref_g.coefficients.data(), nullptr, fam_g, true, ref_g.r_mat.data(),
              ref_g.pivot.data(), ref_g.rank, ref_g.dispersion, 1, pred_ref.data(), se_ref.data());
  predict_glm(dm_s, got_g.coefficients.data(), nullptr, fam_g, true, got_g.r_mat.data(),
              got_g.pivot.data(), got_g.rank, got_g.dispersion, 1, pred_got.data(), se_got.data());
  for (std::size_t i = 0; i < 20; ++i) {
    check(near(pred_got[i], pred_ref[i], 1e-8), "shifted gaussian prediction matches");
    check(near(se_got[i], se_ref[i], 1e-7), "shifted gaussian se.fit matches via QR uncentre");
  }

  // Poisson: shifted predictor must converge cleanly and match centred reference.
  FamilySpec fam_p;
  fam_p.family = FamilyKind::kPoisson;
  fam_p.link = LinkKind::kLog;
  const FitResult ref_p = fit_glm(dm_u, y_p.data(), nullptr, nullptr, fam_p, opt);
  const FitResult got_p = fit_glm(dm_s, y_p.data(), nullptr, nullptr, fam_p, opt);
  check(got_p.converged && got_p.rank == 2, "shifted poisson full rank and converged");
  check(near(got_p.coefficients[1], ref_p.coefficients[1], 1e-7), "shifted poisson slope exact");
  check(near(got_p.deviance, ref_p.deviance, 1e-8), "shifted poisson deviance exact");
}

void test_borderline_rank_svd_fallback() {
  using namespace smkov::glm::detail;
  // Well-conditioned matrix must not trigger SVD fallback.
  const double h_good[9] = {
      4.0, 0.5, 0.2, 0.5, 3.0, -0.3, 0.2, -0.3, 2.5,
  };
  const PivotedCholResult c_good = pivoted_cholesky(h_good, 3, 1e-11);
  check(c_good.rank == 3 && !c_good.used_svd_fallback,
        "well-conditioned Hessian skips SVD fallback");

  // Borderline rank-deficient matrix: 3rd eigenvalue = 2e-12 < tol = 1e-11, while
  // pivots land inside the borderline band around tol.
  const double eps = 2e-12;
  const double v1[3] = {1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)};
  const double v2[3] = {1.0 / std::sqrt(2.0), -1.0 / std::sqrt(2.0), 0.0};
  const double v3[3] = {1.0 / std::sqrt(6.0), 1.0 / std::sqrt(6.0), -2.0 / std::sqrt(6.0)};
  double h_bad[9] = {};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      h_bad[i * 3 + j] = 2.0 * v1[i] * v1[j] + 1.0 * v2[i] * v2[j] + eps * v3[i] * v3[j];
    }
  }
  const PivotedCholResult c_bad = pivoted_cholesky(h_bad, 3, 1e-11);
  check(c_bad.used_svd_fallback && c_bad.rank == 2,
        "borderline Hessian triggers Jacobi SVD fallback and detects rank 2");

  // Truncated SVD solver returns exact minimum-norm solution on the active subspace.
  double rhs[3] = {};
  const double x_true[3] = {
      0.7 * v1[0] - 0.4 * v2[0],
      0.7 * v1[1] - 0.4 * v2[1],
      0.7 * v1[2] - 0.4 * v2[2],
  };
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      rhs[i] += h_bad[i * 3 + j] * x_true[j];
    }
  }
  double x_svd[3] = {};
  const int r_svd = solve_symmetric_svd(h_bad, rhs, 3, 1e-11, x_svd);
  check(r_svd == 2, "solve_symmetric_svd reports rank 2");
  double norm_svd_eq2 = 0.0;
  double norm_true_eq2 = 0.0;
  for (int i = 0; i < 3; ++i) {
    double ax = 0.0;
    for (int j = 0; j < 3; ++j) {
      ax += h_bad[i * 3 + j] * x_svd[j];
    }
    check(near(ax, rhs[i], 1e-10), "solve_symmetric_svd solves H * x = rhs on active subspace");
    norm_svd_eq2 += h_bad[i * 3 + i] * x_svd[i] * x_svd[i];
    norm_true_eq2 += h_bad[i * 3 + i] * x_true[i] * x_true[i];
  }
  check(norm_svd_eq2 <= norm_true_eq2 + 1e-12,
        "solve_symmetric_svd achieves minimum equilibrated norm");
}

void test_tweedie_and_negbin() {
  using namespace smkov::glm;
  const std::size_t n = 500;
  std::vector<double> x(n);
  std::vector<double> y_tw(n);
  std::vector<double> y_nb(n);
  Rng rng;
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * rng.uniform();
    const double mu = std::exp(0.5 + 0.6 * x[i]);
    y_tw[i] = (i % 5 == 0) ? 0.0 : mu * (0.5 + rng.uniform());
    const double over = (rng.uniform() < 0.4) ? 0.0 : (1.0 + 3.0 * rng.uniform());
    y_nb[i] = std::floor(mu * over + 0.5);
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 2;
  dm.n_terms = 1;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  dm.blocks.push_back(b0);
  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 1;
  b1.term_index = 1;
  b1.num_cols = {x.data()};
  dm.blocks.push_back(b1);

  FamilySpec tw;
  tw.family = FamilyKind::kTweedie;
  tw.link = LinkKind::kLog;
  tw.var_power = 1.5;
  FitOptions opt;
  const FitResult r_tw = fit_glm(dm, y_tw.data(), nullptr, nullptr, tw, opt);
  check(r_tw.converged && std::isfinite(r_tw.deviance) && r_tw.coefficients[1] > 0.2,
        "tweedie converged");

  FamilySpec nb;
  nb.family = FamilyKind::kNegBinomial;
  nb.link = LinkKind::kLog;
  nb.estimate_theta = true;
  const FitResult r_nb = fit_glm(dm, y_nb.data(), nullptr, nullptr, nb, opt);
  check(r_nb.converged && r_nb.theta > 0.1 && std::isfinite(r_nb.aic),
        "negbin estimated theta converged");
}

void test_family_parser_and_contrast_classifier() {
  using namespace smkov::glm;
  const FamilySpec tw = parse_family_spec("Tweedie(1.4)", "log");
  check(tw.family == FamilyKind::kTweedie && tw.link == LinkKind::kLog &&
            near(tw.var_power, 1.4, 1e-12),
        "parse_family_spec tweedie");
  // A negative parameter keeps its sign, so that the validation refuses it.
  for (const char* family : {"tweedie(-1.5)", "negbin(-2)"}) {
    bool refused = false;
    try {
      smkov::glm::detail::validate_family(parse_family_spec(family, "log"));
    } catch (const smkov::error&) {
      refused = true;
    }
    check(refused, "a negative family parameter is refused");
  }
  const FamilySpec pw = parse_family_spec("quasi", "mu^0.25", "mu^2");
  check(pw.family == FamilyKind::kQuasi && pw.link == LinkKind::kPower &&
            near(pw.link_power, 0.25, 1e-12) && pw.quasi_var_kind == 3,
        "parse_family_spec quasi power link");
  // Column-major 3x2 treatment contrast with ref_level = 1 (row 1 is all zeros).
  const double treat[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  check(classify_treatment_contrast(treat, 3, 2) == 1, "classify_treatment_contrast ref=1");
  // Sum contrast is not 1-hot treatment coding.
  const double sumc[6] = {1.0, 0.0, -1.0, 0.0, 1.0, -1.0};
  check(classify_treatment_contrast(sumc, 3, 2) == -1, "classify_treatment_contrast rejects sum");
}

void test_prep_and_structured_predict() {
  using namespace smkov::glm;
  // 1. Exact order-statistic quantiles, integer powers, log, and B-/natural splines.
  const std::size_t n_q = 5000;
  std::vector<double> vals(n_q);
  Rng rng;
  for (std::size_t i = 0; i < n_q; ++i) {
    vals[i] = -2.0 + 4.0 * rng.uniform();
  }
  const double probs[3] = {0.25, 0.5, 0.75};
  double min_out = 0.0;
  double max_out = 0.0;
  double q_out[3] = {0.0, 0.0, 0.0};
  exact_range_and_quantiles(vals.data(), n_q, probs, 3, 2, min_out, max_out, q_out);
  std::vector<double> sorted = vals;
  std::sort(sorted.begin(), sorted.end());
  check(near(min_out, sorted.front(), 1e-15), "quantiles min exact");
  check(near(max_out, sorted.back(), 1e-15), "quantiles max exact");
  for (int q = 0; q < 3; ++q) {
    const double h = probs[q] * static_cast<double>(n_q - 1);
    const auto lo = static_cast<std::size_t>(std::floor(h));
    const auto hi = static_cast<std::size_t>(std::ceil(h));
    const double want = sorted[lo] + (h - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
    check(near(q_out[q], want, 1e-14), "type-7 quantile exact");
  }

  std::vector<double> p3(n_q);
  eval_int_power(vals.data(), n_q, 3, 2, p3.data());
  std::vector<double> pos_x(n_q);
  std::vector<double> lx(n_q);
  for (std::size_t i = 0; i < n_q; ++i) {
    pos_x[i] = std::exp(vals[i]);
  }
  eval_log_vec(pos_x.data(), n_q, 2, lx.data());
  for (std::size_t i = 0; i < 64; ++i) {
    check(near(p3[i], vals[i] * vals[i] * vals[i], 1e-13), "eval_int_power exact");
    check(near(lx[i], vals[i], 1e-12), "eval_log_vec exact");
  }

  // Partition of unity for cubic B-spline with intercept = true.
  const double aknots[10] = {-2.0, -2.0, -2.0, -2.0, -0.5, 0.5, 2.0, 2.0, 2.0, 2.0};
  std::vector<double> bs_out(n_q * 6, 0.0);
  eval_bs_basis(vals.data(), n_q, aknots, 10, 4, true, -2.0, 2.0, 0.0, nullptr, 0.0, nullptr, 6, 2,
                bs_out.data());
  for (std::size_t i = 0; i < 64; ++i) {
    double row_sum = 0.0;
    for (int c = 0; c < 6; ++c) {
      row_sum += bs_out[static_cast<std::size_t>(c) * n_q + i];
    }
    check(near(row_sum, 1.0, 1e-13), "eval_bs_basis partition of unity");
  }

  // 2. Verify cat_fastest = false (num_first) CatNum fit + structured predict_glm /
  //    predict_terms_glm SE against direct quadform_inv_r reference.
  const std::size_t n = 600;
  std::vector<double> x1(n);
  std::vector<double> x2a(n);
  std::vector<double> x2b(n);
  std::vector<std::int32_t> fa(n);
  std::vector<std::int32_t> fb(n);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x1[i] = rng.normal();
    x2a[i] = rng.normal();
    x2b[i] = rng.normal();
    fa[i] = static_cast<std::int32_t>((i % 4) + 1);
    fb[i] = static_cast<std::int32_t>(((i / 4) % 3) + 1);
    const double eta = -0.5 + 0.3 * x1[i] + 0.2 * x2a[i] - 0.15 * x2b[i] +
                       (fa[i] == 2 ? 0.25 : 0.0) + (fb[i] == 3 ? -0.2 : 0.0) +
                       (fa[i] == 3 ? 0.15 * x2a[i] : 0.0);
    y[i] = std::floor(std::exp(eta) * (0.5 + rng.uniform()) + 0.5);
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 1 + 1 + 2 + 3 + 2 + 6 + 6;
  dm.n_terms = 6;
  dm.has_intercept = true;
  dm.intercept_col = 0;

  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  b0.term_index = 0;
  dm.blocks.push_back(b0);

  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 1;
  b1.term_index = 1;
  b1.num_cols = {x1.data()};
  dm.blocks.push_back(b1);

  DesignBlock b2;
  b2.kind = BlockKind::kDense;
  b2.col_offset = 2;
  b2.n_cols = 2;
  b2.term_index = 2;
  b2.num_cols = {x2a.data(), x2b.data()};
  dm.blocks.push_back(b2);

  DesignBlock b3;
  b3.kind = BlockKind::kCategorical;
  b3.col_offset = 4;
  b3.n_cols = 3;
  b3.term_index = 3;
  b3.cat_codes = fa.data();
  b3.n_levels = 4;
  b3.ref_level = 1;
  dm.blocks.push_back(b3);

  DesignBlock b4;
  b4.kind = BlockKind::kCategorical;
  b4.col_offset = 7;
  b4.n_cols = 2;
  b4.term_index = 4;
  b4.cat_codes = fb.data();
  b4.n_levels = 3;
  b4.ref_level = 1;
  dm.blocks.push_back(b4);

  DesignBlock b5;
  b5.kind = BlockKind::kCatCat;
  b5.col_offset = 9;
  b5.n_cols = 6;
  b5.term_index = 5;
  b5.cat_codes = fa.data();
  b5.n_levels = 4;
  b5.ref_level = 1;
  b5.cat_codes_b = fb.data();
  b5.n_levels_b = 3;
  b5.ref_level_b = 1;
  dm.blocks.push_back(b5);

  DesignBlock b6;
  b6.kind = BlockKind::kCatNum;
  b6.col_offset = 15;
  b6.n_cols = 6;
  b6.term_index = 6;
  b6.cat_codes = fa.data();
  b6.n_levels = 4;
  b6.ref_level = 1;
  b6.cat_fastest = false;
  b6.num_cols = {x2a.data(), x2b.data()};
  dm.blocks.push_back(b6);

  FamilySpec fam;
  fam.family = FamilyKind::kPoisson;
  fam.link = LinkKind::kLog;
  FitOptions opt;
  opt.threads = 2;
  opt.compress = CompressMode::kOff;
  const FitResult res = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);
  check(res.converged, "structured cat_fastest=false poisson converged");

  std::vector<double> pred_fit(n);
  std::vector<double> pred_se(n);
  predict_glm(dm, res.coefficients.data(), nullptr, fam, false, res.r_mat.data(), res.pivot.data(),
              res.rank, res.dispersion, 2, pred_fit.data(), pred_se.data());

  const int sel_terms[6] = {1, 2, 3, 4, 5, 6};
  std::vector<double> terms_fit(n * 6);
  std::vector<double> terms_se(n * 6);
  predict_terms_glm(dm, res.coefficients.data(), res.col_means.data(), sel_terms, 6,
                    res.r_mat.data(), res.pivot.data(), res.rank, res.dispersion, 2,
                    terms_fit.data(), terms_se.data());

  // Cross-check SEs directly against reference quadform_inv_r.
  std::vector<double> x_row(static_cast<std::size_t>(dm.n_cols), 0.0);
  std::vector<double> x_sub(static_cast<std::size_t>(dm.n_cols), 0.0);
  std::vector<double> u_tmp(static_cast<std::size_t>(dm.n_cols), 0.0);
  for (std::size_t row = 0; row < 40; ++row) {
    detail::extract_design_row(dm, row, x_row.data());
    const double qf = detail::quadform_inv_r(res.r_mat.data(), res.pivot.data(), dm.n_cols,
                                             res.rank, x_row.data(), u_tmp.data());
    check(near(pred_se[row], std::sqrt(std::max(0.0, qf * res.dispersion)), 1e-13),
          "InvRMatrix predict_glm se matches quadform_inv_r");
    for (int ti = 0; ti < 6; ++ti) {
      std::fill(x_sub.begin(), x_sub.end(), 0.0);
      const DesignBlock& blk = dm.blocks[static_cast<std::size_t>(ti + 1)];
      for (int j = 0; j < blk.n_cols; ++j) {
        const int c = blk.col_offset + j;
        x_sub[static_cast<std::size_t>(c)] =
            x_row[static_cast<std::size_t>(c)] - res.col_means[static_cast<std::size_t>(c)];
      }
      const double qft = detail::quadform_inv_r(res.r_mat.data(), res.pivot.data(), dm.n_cols,
                                                res.rank, x_sub.data(), u_tmp.data());
      check(near(terms_se[static_cast<std::size_t>(ti) * n + row],
                 std::sqrt(std::max(0.0, qft * res.dispersion)), 1e-13),
            "TermPlan predict_terms_glm se matches quadform_inv_r");
    }
  }
}

}  // namespace

// A factor that replaces the intercept (ref_level = 0) has one column per
// level. In y ~ f - 1 and y ~ f:g - 1 with a Gaussian response, each
// coefficient is a cell mean and its standard error is sqrt(dispersion / n_cell).
void test_full_indicator_factor_prediction() {
  using namespace smkov::glm;
  const std::size_t n = 120;
  const int n_a = 3;
  const int n_b = 2;
  std::vector<std::int32_t> code_a(n);
  std::vector<std::int32_t> code_b(n);
  std::vector<double> y(n);
  Rng rng;
  for (std::size_t i = 0; i < n; ++i) {
    code_a[i] = static_cast<std::int32_t>(1 + i % n_a);
    code_b[i] = static_cast<std::int32_t>(1 + (i / n_a) % n_b);
    y[i] = 0.5 * code_a[i] - 0.3 * code_b[i] + rng.normal();
  }
  FamilySpec fam;
  fam.family = FamilyKind::kGaussian;
  fam.link = LinkKind::kIdentity;
  FitOptions opt;
  opt.threads = 1;
  opt.compress = CompressMode::kOff;

  for (const bool both : {false, true}) {
    const int cells = both ? n_a * n_b : n_a;
    DesignMatrix dm;
    dm.n_rows = n;
    dm.n_cols = cells;
    dm.n_terms = 1;
    DesignBlock blk;
    blk.kind = both ? BlockKind::kCatCat : BlockKind::kCategorical;
    blk.n_cols = cells;
    blk.term_index = 1;
    blk.cat_codes = code_a.data();
    blk.n_levels = n_a;
    blk.ref_level = 0;
    if (both) {
      blk.cat_codes_b = code_b.data();
      blk.n_levels_b = n_b;
      blk.ref_level_b = 0;
    }
    dm.blocks.push_back(blk);
    const FitResult res = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);
    check(res.converged && res.rank == cells, "full-indicator factor fit has full rank");

    std::vector<double> sum(static_cast<std::size_t>(cells), 0.0);
    std::vector<double> count(static_cast<std::size_t>(cells), 0.0);
    std::vector<int> cell(n);
    for (std::size_t i = 0; i < n; ++i) {
      cell[i] = (code_a[i] - 1) + (both ? (code_b[i] - 1) * n_a : 0);
      sum[static_cast<std::size_t>(cell[i])] += y[i];
      count[static_cast<std::size_t>(cell[i])] += 1.0;
    }
    std::vector<double> fit(n);
    std::vector<double> se(n);
    std::vector<double> term_fit(n);
    std::vector<double> term_se(n);
    const int term = 1;
    predict_glm(dm, res.coefficients.data(), nullptr, fam, false, res.r_mat.data(),
                res.pivot.data(), res.rank, res.dispersion, 1, fit.data(), se.data());
    predict_terms_glm(dm, res.coefficients.data(), nullptr, &term, 1, res.r_mat.data(),
                      res.pivot.data(), res.rank, res.dispersion, 1, term_fit.data(),
                      term_se.data());
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t c = static_cast<std::size_t>(cell[i]);
      const double mean = sum[c] / count[c];
      const double want_se = std::sqrt(res.dispersion / count[c]);
      check(near(fit[i], mean, 1e-12) && near(term_fit[i], mean, 1e-12),
            "full-indicator factor predicts the cell mean");
      check(near(se[i], want_se, 1e-10) && near(term_se[i], want_se, 1e-10),
            "full-indicator factor standard error is sqrt(dispersion / n_cell)");
    }
  }
}

// The centring constants of type = "terms" are plain column means of the training
// rows, and a saturated fit reports unknown standard errors.
void test_prediction_of_weighted_and_saturated_fits() {
  using namespace smkov::glm;
  const std::vector<double> x = {0.0, 1.0, 2.0, 7.0};
  const std::vector<double> y = {1.0, 3.0, 2.0, 5.0};
  const std::vector<double> weights = {0.0, 1.0, 5.0, 2.0};
  DesignMatrix dm;
  dm.n_rows = 4;
  dm.n_cols = 2;
  dm.n_terms = 1;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock intercept;
  intercept.kind = BlockKind::kIntercept;
  intercept.n_cols = 1;
  dm.blocks.push_back(intercept);
  DesignBlock slope;
  slope.kind = BlockKind::kDense;
  slope.col_offset = 1;
  slope.n_cols = 1;
  slope.term_index = 1;
  slope.num_cols = {x.data()};
  dm.blocks.push_back(slope);
  FamilySpec fam;
  fam.family = FamilyKind::kGaussian;
  fam.link = LinkKind::kIdentity;
  FitOptions opt;
  opt.threads = 1;
  const FitResult weighted = fit_glm(dm, y.data(), weights.data(), nullptr, fam, opt);
  check(near(weighted.col_means[0], 1.0, 1e-15) && near(weighted.col_means[1], 2.5, 1e-15),
        "column means ignore prior weights");

  dm.n_rows = 2;
  const FitResult exact = fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);
  check(std::isnan(exact.dispersion), "saturated gaussian fit has no dispersion");
  double fit[2];
  double se[2];
  predict_glm(dm, exact.coefficients.data(), nullptr, fam, false, exact.r_mat.data(),
              exact.pivot.data(), exact.rank, exact.dispersion, 1, fit, se);
  check(near(fit[1], 3.0, 1e-12) && std::isnan(se[0]) && std::isnan(se[1]),
        "unknown dispersion gives unknown standard errors");
  const int term = 1;
  predict_terms_glm(dm, exact.coefficients.data(), exact.col_means.data(), &term, 1,
                    exact.r_mat.data(), exact.pivot.data(), exact.rank, exact.dispersion, 1, fit,
                    se);
  check(near(fit[1], 1.0, 1e-12) && std::isnan(se[0]) && std::isnan(se[1]),
        "unknown dispersion gives unknown term errors");
}

// Without fitted values the AIC comes from the deviance and not from a pass over
// the rows. The reference is the sum of the log densities, written out here.
void test_weighted_binomial_aic() {
  using namespace smkov::glm;
  constexpr std::size_t n = 400;
  Rng rng;
  std::vector<double> x(n);
  std::vector<double> share(n);
  std::vector<double> weights(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * rng.uniform();
    weights[i] = static_cast<double>(i % 5);  // the first of five is left out
    const double p = 1.0 / (1.0 + std::exp(0.3 - 0.8 * x[i]));
    double events = 0.0;
    for (int trial = 0; trial < static_cast<int>(weights[i]); ++trial)
      events += rng.uniform() < p ? 1.0 : 0.0;
    share[i] = weights[i] > 0.0 ? events / weights[i] : 0.0;
  }
  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 2;
  dm.n_terms = 1;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock intercept;
  intercept.kind = BlockKind::kIntercept;
  intercept.n_cols = 1;
  dm.blocks.push_back(intercept);
  DesignBlock slope;
  slope.kind = BlockKind::kDense;
  slope.col_offset = 1;
  slope.n_cols = 1;
  slope.term_index = 1;
  slope.num_cols = {x.data()};
  dm.blocks.push_back(slope);
  FamilySpec family;
  family.family = FamilyKind::kBinomial;
  family.link = LinkKind::kLogit;
  for (const bool keep_fitted : {false, true}) {
    FitOptions opt;
    opt.threads = 1;
    opt.compute_aic = true;
    opt.keep_fitted = keep_fitted;
    const FitResult fit = fit_glm(dm, share.data(), weights.data(), nullptr, family, opt);
    double log_likelihood = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double p = 1.0 / (1.0 + std::exp(-fit.coefficients[0] - fit.coefficients[1] * x[i]));
      const double events = weights[i] * share[i];
      const double rest = weights[i] - events;
      log_likelihood += std::lgamma(weights[i] + 1.0) - std::lgamma(events + 1.0) -
                        std::lgamma(rest + 1.0) + events * std::log(p) + rest * std::log(1.0 - p);
    }
    const double want = 4.0 - 2.0 * log_likelihood;
    check(near(fit.aic, want, 1e-9 * want), keep_fitted
                                                ? "weighted binomial AIC with fitted values"
                                                : "weighted binomial AIC without fitted values");
  }
}

void test_tsqr_reconstructs_gram_in_original_column_order() {
  using namespace smkov::glm::detail;
  PivotedCholResult chol;
  chol.p = 3;
  chol.rank = 2;
  chol.pivot = {2, 0, 1};
  chol.r_mat = {2.0, 3.0, -1.0, 0.0, 4.0, 5.0, 0.0, 0.0, 9.0};
  std::vector<double> gram(9, std::numeric_limits<double>::quiet_NaN());
  reconstruct_gram(chol, gram.data());
  const std::vector<double> expected{25.0, 17.0, 6.0, 17.0, 26.0, -2.0, 6.0, -2.0, 4.0};
  check(gram == expected, "rank-deficient TSQR Gram uses the active rows and original order");
}

void test_tsqr_ill_conditioned_designs() {
  using namespace smkov::glm;
  const std::size_t n = 1200;
  Rng rng;

  // 1. Near-collinear perturbation x2 = x1 + 1e-8 * u: kappa(X) ~ 1e8, kappa(X^T X) ~ 1e16.
  // Normal equations collapse to rank 2; adaptive streaming TSQR must detect rank loss in H
  // and recover full rank 3 with accurate coefficients on both Gaussian and Poisson(log).
  std::vector<double> x1(n);
  std::vector<double> x2(n);
  std::vector<double> y_g(n);
  std::vector<double> y_p(n);
  const double eps = 1e-8;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = rng.normal();
    const double u = rng.normal();
    x1[i] = a;
    x2[i] = a + eps * u;
    y_g[i] = 1.2 + 0.5 * a + 0.1 * u;
    const double eta_p = -0.3 + 0.4 * a + 0.25 * u;
    y_p[i] = std::floor(std::exp(eta_p) * (0.6 + 0.8 * rng.uniform()) + 0.5);
  }

  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 3;
  dm.n_terms = 2;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  dm.blocks.push_back(b0);
  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 2;
  b1.term_index = 1;
  b1.num_cols = {x1.data(), x2.data()};
  dm.blocks.push_back(b1);

  FamilySpec fam_g;
  fam_g.family = FamilyKind::kGaussian;
  fam_g.link = LinkKind::kIdentity;
  FitOptions opt;
  opt.threads = 2;
  opt.compress = CompressMode::kOff;
  const FitResult res_g = fit_glm(dm, y_g.data(), nullptr, nullptr, fam_g, opt);
  check(res_g.converged && res_g.rank == 3, "TSQR recovers full rank 3 at kappa(X) ~ 1e8");
  check(res_g.deviance < 1e-12, "TSQR achieves near-zero residual on noiseless kappa(X) ~ 1e8");
  check(near(res_g.coefficients[0], 1.2, 1e-6), "TSQR intercept accurate at kappa(X) ~ 1e8");
  check(near(res_g.coefficients[1] + res_g.coefficients[2], 0.5, 1e-6),
        "TSQR sum beta1+beta2 accurate");
  check(near(res_g.coefficients[2] * eps, 0.1, 1e-5), "TSQR perturbation slope accurate");

  FamilySpec fam_p;
  fam_p.family = FamilyKind::kPoisson;
  fam_p.link = LinkKind::kLog;
  const FitResult res_p = fit_glm(dm, y_p.data(), nullptr, nullptr, fam_p, opt);
  check(res_p.converged && res_p.rank == 3, "TSQR Poisson(log) recovers full rank 3");
  check(std::isfinite(res_p.deviance) && res_p.deviance > 0.0, "TSQR Poisson deviance finite");

  // 2. Raw degree-10 Vandermonde matrix [1, x, x^2, ..., x^10] on x in [0, 1]:
  // kappa(X) ~ 1e7, kappa(X^T X) ~ 1e14.
  constexpr int kDeg = 10;
  std::vector<std::vector<double>> powers(kDeg, std::vector<double>(n));
  std::vector<double> y_v(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double xv = rng.uniform();
    double pk = xv;
    for (int d = 0; d < kDeg; ++d) {
      powers[static_cast<std::size_t>(d)][i] = pk;
      pk *= xv;
    }
    y_v[i] = 0.5 + 1.0 * xv - 2.0 * xv * xv + 0.3 * powers[4][i] - 0.1 * powers[9][i];
  }
  DesignMatrix dm_v;
  dm_v.n_rows = n;
  dm_v.n_cols = 1 + kDeg;
  dm_v.n_terms = 1;
  dm_v.has_intercept = true;
  dm_v.intercept_col = 0;
  dm_v.blocks.push_back(b0);
  DesignBlock bv;
  bv.kind = BlockKind::kDense;
  bv.col_offset = 1;
  bv.n_cols = kDeg;
  bv.term_index = 1;
  for (int d = 0; d < kDeg; ++d) {
    bv.num_cols.push_back(powers[static_cast<std::size_t>(d)].data());
  }
  dm_v.blocks.push_back(bv);

  const FitResult res_v = fit_glm(dm_v, y_v.data(), nullptr, nullptr, fam_g, opt);
  check(res_v.converged && res_v.rank == 1 + kDeg, "TSQR degree-10 Vandermonde keeps full rank 11");
  check(res_v.deviance < 1e-16, "TSQR degree-10 Vandermonde exact fit");
  check(near(res_v.coefficients[0], 0.5, 1e-6), "TSQR Vandermonde intercept exact");
  check(near(res_v.coefficients[10], -0.1, 1e-4), "TSQR Vandermonde x^10 coef exact");
}

void test_spline_polynomial() {
  const auto spline = smkov::glm::spline_polynomial({}, 0.0, 1.0, 3, false, false);
  check(spline.breaks == std::vector<double>{0.0, 1.0} && spline.columns == 3 &&
            spline.pieces.size() == 3,
        "cubic spline has one interior piece and two exterior pieces");
  const double points[] = {-0.25, 0.4, 1.25};
  const auto basis = smkov::glm::prepare_spline_basis({}, 0.0, 1.0, 3, false, false);
  double evaluated[9];
  smkov::glm::evaluate_spline_basis(basis, points, 3, true, 1, evaluated);
  for (std::size_t i = 0; i < spline.pieces.size(); ++i) {
    const auto& piece = spline.pieces[i];
    const double x = points[i];
    const double offset = x - piece.pivot;
    const double expected[] = {3.0 * x * (1.0 - x) * (1.0 - x), 3.0 * x * x * (1.0 - x), x * x * x};
    for (int col = 0; col < spline.columns; ++col) {
      double value = 0.0;
      for (int power = 3; power >= 0; --power) {
        value = value * offset + piece.coefficients[power * spline.columns + col];
      }
      check(near(value, expected[col], 1e-13),
            "spline pieces agree with the cubic Bernstein basis");
      check(near(evaluated[3 * col + i], expected[col], 1e-13),
            "basis evaluation preserves the Bernstein columns beyond the grid");
    }
  }
}

void test_quasi_response_validation() {
  using namespace smkov::glm;
  const std::size_t n = 100;
  std::vector<double> x(n);
  std::vector<double> y_ok(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    y_ok[i] = 0.2 + 0.6 / (1.0 + std::exp(-x[i]));
  }
  DesignMatrix dm;
  dm.n_rows = n;
  dm.n_cols = 2;
  dm.n_terms = 1;
  dm.has_intercept = true;
  dm.intercept_col = 0;
  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  b0.term_index = 0;
  DesignBlock b1;
  b1.kind = BlockKind::kDense;
  b1.col_offset = 1;
  b1.n_cols = 1;
  b1.term_index = 1;
  b1.num_cols.push_back(x.data());
  dm.blocks.push_back(b0);
  dm.blocks.push_back(b1);

  FitOptions opt;
  opt.threads = 1;

  auto expect_throws = [&](const FamilySpec& fam, const std::vector<double>& y, const char* msg) {
    bool threw = false;
    try {
      (void)fit_glm(dm, y.data(), nullptr, nullptr, fam, opt);
    } catch (const smkov::error& err) {
      threw = std::string(err.what()).find("observation 1") != std::string::npos;
    }
    check(threw, msg);
  };

  // kind 0: constant variance allows any finite y.
  {
    FamilySpec f;
    f.family = FamilyKind::kQuasi;
    f.link = LinkKind::kIdentity;
    f.quasi_var_kind = 0;
    std::vector<double> y = y_ok;
    y[0] = -1.0;
    const FitResult r = fit_glm(dm, y.data(), nullptr, nullptr, f, opt);
    check(r.converged && std::isfinite(r.deviance), "quasi constant accepts negative y");
  }

  // kind 1: mu(1-mu) requires 0 <= y <= 1.
  {
    FamilySpec f;
    f.family = FamilyKind::kQuasi;
    f.link = LinkKind::kLogit;
    f.quasi_var_kind = 1;
    std::vector<double> y = y_ok;
    y[0] = 0.0;
    y[1] = 1.0;
    check(fit_glm(dm, y.data(), nullptr, nullptr, f, opt).converged,
          "quasi mu(1-mu) accepts 0 and 1");
    y[0] = 2.0;
    expect_throws(f, y, "quasi mu(1-mu) rejects y > 1");
    y[0] = -0.1;
    expect_throws(f, y, "quasi mu(1-mu) rejects y < 0");
  }

  // kind 2: mu requires y >= 0.
  {
    FamilySpec f;
    f.family = FamilyKind::kQuasi;
    f.link = LinkKind::kLog;
    f.quasi_var_kind = 2;
    std::vector<double> y = y_ok;
    y[0] = 0.0;
    check(fit_glm(dm, y.data(), nullptr, nullptr, f, opt).converged, "quasi mu accepts y == 0");
    y[0] = -1.0;
    expect_throws(f, y, "quasi mu rejects y < 0");
  }

  // kind 3: mu^2 requires y > 0.
  {
    FamilySpec f;
    f.family = FamilyKind::kQuasi;
    f.link = LinkKind::kLog;
    f.quasi_var_kind = 3;
    check(fit_glm(dm, y_ok.data(), nullptr, nullptr, f, opt).converged, "quasi mu^2 accepts y > 0");
    std::vector<double> y = y_ok;
    y[0] = 0.0;
    expect_throws(f, y, "quasi mu^2 rejects y == 0");
    y[0] = -1.0;
    expect_throws(f, y, "quasi mu^2 rejects y < 0");
  }

  // kind 4: mu^3 requires y > 0.
  {
    FamilySpec f;
    f.family = FamilyKind::kQuasi;
    f.link = LinkKind::kLog;
    f.quasi_var_kind = 4;
    check(fit_glm(dm, y_ok.data(), nullptr, nullptr, f, opt).converged, "quasi mu^3 accepts y > 0");
    std::vector<double> y = y_ok;
    y[0] = 0.0;
    expect_throws(f, y, "quasi mu^3 rejects y == 0");
    y[0] = -1.0;
    expect_throws(f, y, "quasi mu^3 rejects y < 0");
  }

  // kind 5: mu^p follows Tweedie domain rules.
  {
    FamilySpec f;
    f.family = FamilyKind::kQuasi;
    f.link = LinkKind::kLog;
    f.quasi_var_kind = 5;
    f.var_power = 1.5;
    std::vector<double> y = y_ok;
    y[0] = 0.0;
    check(fit_glm(dm, y.data(), nullptr, nullptr, f, opt).converged, "quasi mu^1.5 accepts y == 0");
    y[0] = -1.0;
    expect_throws(f, y, "quasi mu^1.5 rejects y < 0");

    f.var_power = 2.5;
    y[0] = 0.0;
    expect_throws(f, y, "quasi mu^2.5 rejects y == 0");
    y[0] = -1.0;
    expect_throws(f, y, "quasi mu^2.5 rejects y < 0");
  }
}

void test_spline_knot_bounds() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::vector<double>> bad_knots{{-0.5}, {0.0}, {1.0}, {1.5}, {0.3, 1.0}, {nan}};
  for (bool natural : {false, true}) {
    for (const auto& knots : bad_knots) {
      bool basis_threw = false;
      try {
        (void)smkov::glm::prepare_spline_basis(knots, 0.0, 1.0, 3, natural, false);
      } catch (const smkov::error&) {
        basis_threw = true;
      }
      check(basis_threw, "prepare_spline_basis rejects out-of-bounds or boundary-equal knots");

      bool poly_threw = false;
      try {
        (void)smkov::glm::spline_polynomial(knots, 0.0, 1.0, 3, natural, false);
      } catch (const smkov::error&) {
        poly_threw = true;
      }
      check(poly_threw, "spline_polynomial rejects out-of-bounds or boundary-equal knots");
    }

    // Valid interior knots (sorted and unsorted) produce identical bases.
    const auto b_sorted = smkov::glm::prepare_spline_basis({0.3, 0.6}, 0.0, 1.0, 3, natural, false);
    const auto b_unsorted =
        smkov::glm::prepare_spline_basis({0.6, 0.3}, 0.0, 1.0, 3, natural, false);
    const double pts[] = {-0.2, 0.0, 0.15, 0.3, 0.45, 0.6, 0.85, 1.0, 1.2};
    std::vector<double> out_s(9u * static_cast<std::size_t>(b_sorted.columns), 0.0);
    std::vector<double> out_u(9u * static_cast<std::size_t>(b_unsorted.columns), 0.0);
    smkov::glm::evaluate_spline_basis(b_sorted, pts, 9, true, 1, out_s.data());
    smkov::glm::evaluate_spline_basis(b_unsorted, pts, 9, true, 1, out_u.data());
    for (std::size_t i = 0; i < out_s.size(); ++i) {
      check(out_s[i] == out_u[i], "unsorted valid interior knots match sorted basis bit-for-bit");
    }
  }
}

void test_boundary_flag_and_lasso_zero_curvature_and_nb() {
  using namespace smkov::glm;
  const std::size_t n = 200;
  std::vector<double> x(n);
  std::vector<double> zeros(n, 0.0);
  std::vector<double> y_pois(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    const double mu = std::exp(0.3 + 0.5 * x[i]);
    y_pois[i] = std::floor(mu + ((i % 3 == 0) ? 1.0 : 0.0));
  }

  auto make_2col = [&]() {
    DesignMatrix dm;
    dm.n_rows = n;
    dm.n_cols = 2;
    dm.n_terms = 1;
    dm.has_intercept = true;
    dm.intercept_col = 0;
    DesignBlock b0;
    b0.kind = BlockKind::kIntercept;
    b0.col_offset = 0;
    b0.n_cols = 1;
    b0.term_index = 0;
    DesignBlock b1;
    b1.kind = BlockKind::kDense;
    b1.col_offset = 1;
    b1.n_cols = 1;
    b1.term_index = 1;
    b1.num_cols.push_back(x.data());
    dm.blocks.push_back(b0);
    dm.blocks.push_back(b1);
    return dm;
  };

  // (1) Finite deviance overshoot does NOT set boundary; domain violation DOES.
  {
    const DesignMatrix dm = make_2col();
    FamilySpec pois_log;
    pois_log.family = FamilyKind::kPoisson;
    pois_log.link = LinkKind::kLog;
    FitOptions opt;
    opt.threads = 1;
    // Negative start_beta yields tiny mu -> huge finite working step -> finite deviance overshoot.
    opt.start_beta = {-3.5, 0.0};
    const FitResult r_fin = fit_glm(dm, y_pois.data(), nullptr, nullptr, pois_log, opt);
    check(r_fin.converged && !r_fin.boundary, "finite deviance overshoot keeps boundary == false");

    FamilySpec pois_id;
    pois_id.family = FamilyKind::kPoisson;
    pois_id.link = LinkKind::kIdentity;
    std::vector<double> y_convex(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double u = 0.5 * (x[i] + 1.0);
      y_convex[i] = 2.0 + 25.0 * u * u * u * u;
    }
    // Valid constant start (mu = 10 > 0 everywhere), but first linear step overshoots below 0.
    opt.start_beta = {10.0, 0.0};
    const FitResult r_bnd = fit_glm(dm, y_convex.data(), nullptr, nullptr, pois_id, opt);
    check(r_bnd.converged && r_bnd.boundary, "genuine domain violation sets boundary == true");
  }

  // (2) Pure lasso zeroes zero-curvature column even with nonzero start_beta.
  {
    // Direct CD subproblem check: zero-curvature coordinate must zero on sweep 1.
    const double h_cd[9] = {
        4.0, 0.5, 0.0, 0.5, 3.0, 0.0, 0.0, 0.0, 0.0,
    };
    const double g_cd[3] = {1.0, -0.5, 0.0};
    const double b0_cd[3] = {0.0, 0.0, 10.0};
    const double l1_cd[3] = {0.0, 0.2, 0.2};
    const double l2_cd[3] = {0.0, 0.0, 0.0};
    double delta_cd[3] = {0.0, 0.0, 0.0};
    detail::solve_elastic_net_cd(h_cd, g_cd, b0_cd, l1_cd, l2_cd, 3, delta_cd);
    check(b0_cd[2] + delta_cd[2] == 0.0,
          "solve_elastic_net_cd zeroes zero-curvature coordinate under pure L1");

    DesignMatrix dm3 = make_2col();
    dm3.n_cols = 3;
    dm3.n_terms = 2;
    DesignBlock b2;
    b2.kind = BlockKind::kDense;
    b2.col_offset = 2;
    b2.n_cols = 1;
    b2.term_index = 2;
    b2.num_cols.push_back(zeros.data());
    dm3.blocks.push_back(b2);

    const DesignMatrix dm2 = make_2col();
    FamilySpec pois_log;
    pois_log.family = FamilyKind::kPoisson;
    pois_log.link = LinkKind::kLog;

    FitOptions opt2;
    opt2.threads = 1;
    opt2.alpha = 1.0;
    opt2.lambda = 0.05;
    opt2.maxit = 60;
    opt2.start_beta = {0.0, 0.0};
    const FitResult ref = fit_glm(dm2, y_pois.data(), nullptr, nullptr, pois_log, opt2);

    FitOptions opt3 = opt2;
    opt3.start_beta = {0.0, 0.0, 1e6};
    const FitResult got = fit_glm(dm3, y_pois.data(), nullptr, nullptr, pois_log, opt3);
    check(got.converged, "pure lasso with zero-curvature column converges");
    check(near(got.coefficients[0], ref.coefficients[0], 1e-10) &&
              near(got.coefficients[1], ref.coefficients[1], 1e-10) &&
              near(got.deviance, ref.deviance, 1e-10),
          "pure lasso with zero-curvature column matches reduced design");
  }

  // (3) NB underdispersed fit reports converged == false, and deviance/AIC are
  // self-consistent with reported (fitted_values, theta).
  {
    const DesignMatrix dm = make_2col();
    std::vector<double> y_under(n, 5.0);  // zero variance < mean 5 -> theta -> +Inf
    FamilySpec nb;
    nb.family = FamilyKind::kNegBinomial;
    nb.link = LinkKind::kLog;
    nb.estimate_theta = true;
    FitOptions opt;
    opt.threads = 1;
    opt.keep_fitted = true;
    opt.compute_aic = true;
    const FitResult r_under = fit_glm(dm, y_under.data(), nullptr, nullptr, nb, opt);
    check(!r_under.converged, "underdispersed NB hitting theta cap reports converged == false");

    // Extreme overdispersion: check deviance & AIC self-consistency at reported theta.
    std::vector<double> y_over(n);
    for (std::size_t i = 0; i < n; ++i) {
      y_over[i] = (i % 10 == 0) ? (40.0 + 15.0 * (x[i] + 1.0)) : 0.0;
    }
    const FitResult r_over = fit_glm(dm, y_over.data(), nullptr, nullptr, nb, opt);
    FamilySpec check_spec = nb;
    check_spec.theta = r_over.theta;
    double dev_recomp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      dev_recomp += detail::unit_deviance(check_spec, y_over[i], r_over.fitted_values[i]);
    }
    const double aic_recomp = detail::compute_nb_profile_aic(
        r_over.theta, y_over.data(), r_over.fitted_values.data(), nullptr, n, r_over.rank);
    check(near(r_over.deviance, dev_recomp, 1e-10),
          "NB reported deviance matches recomputed deviance at reported theta");
    check(near(r_over.aic, aic_recomp, 1e-10),
          "NB reported AIC matches recomputed AIC at reported theta");

    // Verify profile MLE optimality at reported interior theta (no stalled info <= 0).
    auto nb_ll = [&](double th) {
      double s = 0.0;
      const double lt = std::log(th);
      const double lgt = std::lgamma(th);
      for (std::size_t i = 0; i < n; ++i) {
        const double m = std::max(r_over.fitted_values[i], detail::kMachEps);
        s += std::lgamma(y_over[i] + th) - lgt + th * lt - (y_over[i] + th) * std::log(m + th);
      }
      return s;
    };
    const double ll_opt = nb_ll(r_over.theta);
    check(ll_opt >= nb_ll(r_over.theta * 0.999) - 1e-9 &&
              ll_opt >= nb_ll(r_over.theta * 1.001) - 1e-9,
          "NB interior theta maximizes profile log-likelihood");

    // Direct call from a non-concave initial theta (info <= 0) must still find the MLE.
    const auto est_hi =
        detail::estimate_nb_theta(y_over.data(), r_over.fitted_values.data(), nullptr, n, 1e4);
    check(est_hi.converged && near(est_hi.theta, r_over.theta, 1e-5),
          "estimate_nb_theta recovers MLE from non-concave high init_theta");
  }
}

void test_parallel_predict_validation_deterministic() {
  using namespace smkov::glm;
  const std::size_t n = 100000;
  std::vector<double> x(n, 0.25);
  std::vector<std::int32_t> f(n, 1);
  std::vector<double> off(n, 0.0);
  std::vector<double> out(n, 0.0);
  const double beta[3] = {0.1, 0.2, 0.3};
  FamilySpec spec;
  spec.family = FamilyKind::kPoisson;
  spec.link = LinkKind::kLog;

  auto make_dm = [&]() {
    DesignMatrix dm;
    dm.n_rows = n;
    dm.n_cols = 3;
    dm.n_terms = 2;
    dm.has_intercept = true;
    dm.intercept_col = 0;
    DesignBlock b0;
    b0.kind = BlockKind::kIntercept;
    b0.col_offset = 0;
    b0.n_cols = 1;
    b0.term_index = 0;
    DesignBlock b1;
    b1.kind = BlockKind::kDense;
    b1.col_offset = 1;
    b1.n_cols = 1;
    b1.term_index = 1;
    b1.num_cols.push_back(x.data());
    DesignBlock b2;
    b2.kind = BlockKind::kCategorical;
    b2.col_offset = 2;
    b2.n_cols = 1;
    b2.term_index = 2;
    b2.cat_codes = f.data();
    b2.n_levels = 2;
    b2.ref_level = 1;
    dm.blocks = {b0, b1, b2};
    return dm;
  };

  auto capture_err = [&](const DesignMatrix& dm, const double* off_ptr, int threads) {
    try {
      predict_glm(dm, beta, off_ptr, spec, true, nullptr, nullptr, 3, 1.0, threads, out.data(),
                  nullptr);
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };

  // (1) Injected NaN in numeric column at two positions -> always reports first row.
  x[71234] = std::numeric_limits<double>::quiet_NaN();
  x[89999] = std::numeric_limits<double>::quiet_NaN();
  const DesignMatrix dm_nan = make_dm();
  const std::string e1_nan = capture_err(dm_nan, off.data(), 1);
  const std::string e4_nan = capture_err(dm_nan, off.data(), 4);
  check(e1_nan.find("71235") != std::string::npos && e1_nan == e4_nan,
        "parallel predict_glm validation reports deterministic first NaN row");
  x[71234] = 0.25;
  x[89999] = 0.25;

  // (2) Injected invalid factor code -> identical message across 1 and 4 threads.
  f[68000] = 9;
  f[95000] = 0;
  const std::string e1_cat = capture_err(dm_nan, off.data(), 1);
  const std::string e4_cat = capture_err(dm_nan, off.data(), 4);
  check(e1_cat.find("68001") != std::string::npos && e1_cat == e4_cat,
        "parallel predict_glm validation reports deterministic first invalid factor code");
  f[68000] = 1;
  f[95000] = 1;

  // (3) Injected NaN in offset -> identical message across 1 and 4 threads.
  off[75000] = std::numeric_limits<double>::quiet_NaN();
  off[99000] = std::numeric_limits<double>::infinity();
  const std::string e1_off = capture_err(dm_nan, off.data(), 1);
  const std::string e4_off = capture_err(dm_nan, off.data(), 4);
  check(e1_off.find("75001") != std::string::npos && e1_off == e4_off,
        "parallel predict_glm offset validation reports deterministic first bad row");
}

void test_streaming_interaction_prediction() {
  using namespace smkov::glm;
  const std::size_t n = 240;
  std::vector<std::int32_t> fa(n);
  std::vector<std::int32_t> fb(n);
  std::vector<std::int32_t> fc(n);
  std::vector<double> x1(n);
  std::vector<double> x2(n);
  for (std::size_t i = 0; i < n; ++i) {
    fa[i] = static_cast<std::int32_t>((i * 5 + 1) % 4) + 1;
    fb[i] = static_cast<std::int32_t>((i * 7 + 2) % 3) + 1;
    fc[i] = static_cast<std::int32_t>((i * 11 + 3) % 3) + 1;
    x1[i] = -0.8 + 0.01 * static_cast<double>(i % 161);
    x2[i] = 0.25 * std::cos(0.1 * static_cast<double>(i));
  }

  // (1) 3-way one-hot A:B:x + 3-way one-hot A:B:C.
  InteractionPart p_fa;
  p_fa.codes = fa.data();
  p_fa.n_levels = 4;
  p_fa.ref_level = 1;
  InteractionPart p_fb;
  p_fb.codes = fb.data();
  p_fb.n_levels = 3;
  p_fb.ref_level = 1;
  InteractionPart p_fc;
  p_fc.codes = fc.data();
  p_fc.n_levels = 3;
  p_fc.ref_level = 1;
  InteractionPart p_x1;
  p_x1.columns = {x1.data()};

  // (2) General contrast (sum-to-zero) factor x 2-column numeric block.
  InteractionPart p_fb_sum;
  p_fb_sum.codes = fb.data();
  p_fb_sum.n_levels = 3;
  p_fb_sum.ref_level = 0;
  // Column-major 3 x 2 contr.sum(3): col0 = [1, 0, -1], col1 = [0, 1, -1].
  p_fb_sum.contrasts = {1.0, 0.0, -1.0, 0.0, 1.0, -1.0};
  p_fb_sum.n_contrast_cols = 2;
  InteractionPart p_x12;
  p_x12.columns = {x1.data(), x2.data()};

  const std::vector<InteractionPart> parts1 = {p_fa, p_fb, p_x1};
  const std::vector<InteractionPart> parts2 = {p_fa, p_fb, p_fc};
  const std::vector<InteractionPart> parts3 = {p_fb_sum, p_x12};
  const int w1 = interaction_width(parts1);
  const int w2 = interaction_width(parts2);
  const int w3 = interaction_width(parts3);
  const int p = 1 + w1 + w2 + w3;

  std::vector<double> exp1(n * static_cast<std::size_t>(w1));
  std::vector<double> exp2(n * static_cast<std::size_t>(w2));
  std::vector<double> exp3(n * static_cast<std::size_t>(w3));
  expand_interaction(parts1, n, nullptr, n, exp1.data(), 2);
  expand_interaction(parts2, n, nullptr, n, exp2.data(), 2);
  expand_interaction(parts3, n, nullptr, n, exp3.data(), 2);

  auto make_dense_block = [&](int offset, int width, int term_id, const std::vector<double>& buf) {
    DesignBlock b;
    b.kind = BlockKind::kDense;
    b.col_offset = offset;
    b.n_cols = width;
    b.term_index = term_id;
    b.num_cols.resize(static_cast<std::size_t>(width));
    for (int j = 0; j < width; ++j) {
      b.num_cols[static_cast<std::size_t>(j)] = buf.data() + static_cast<std::size_t>(j) * n;
    }
    return b;
  };
  auto make_stream_block = [&](int offset, int width, int term_id,
                               const std::vector<InteractionPart>& parts) {
    DesignBlock b;
    b.kind = BlockKind::kInteraction;
    b.col_offset = offset;
    b.n_cols = width;
    b.term_index = term_id;
    b.interaction_parts = parts;
    return b;
  };

  DesignBlock b0;
  b0.kind = BlockKind::kIntercept;
  b0.col_offset = 0;
  b0.n_cols = 1;
  b0.term_index = 0;

  DesignMatrix dm_dense;
  dm_dense.n_rows = n;
  dm_dense.n_cols = p;
  dm_dense.n_terms = 3;
  dm_dense.has_intercept = true;
  dm_dense.intercept_col = 0;
  dm_dense.blocks = {b0, make_dense_block(1, w1, 1, exp1), make_dense_block(1 + w1, w2, 2, exp2),
                     make_dense_block(1 + w1 + w2, w3, 3, exp3)};

  DesignMatrix dm_stream = dm_dense;
  dm_stream.blocks = {b0, make_stream_block(1, w1, 1, parts1),
                      make_stream_block(1 + w1, w2, 2, parts2),
                      make_stream_block(1 + w1 + w2, w3, 3, parts3)};

  std::vector<double> beta(static_cast<std::size_t>(p));
  std::vector<double> means(static_cast<std::size_t>(p));
  std::vector<double> r_mat(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0);
  std::vector<int> pivot(static_cast<std::size_t>(p));
  for (int j = 0; j < p; ++j) {
    beta[static_cast<std::size_t>(j)] = 0.12 * std::sin(0.37 * static_cast<double>(j + 1));
    means[static_cast<std::size_t>(j)] = 0.05 * std::cos(0.21 * static_cast<double>(j + 1));
    pivot[static_cast<std::size_t>(j)] = j;
    r_mat[static_cast<std::size_t>(j) * static_cast<std::size_t>(p) + static_cast<std::size_t>(j)] =
        8.0 + 0.15 * static_cast<double>(j);
    if (j + 1 < p) {
      r_mat[static_cast<std::size_t>(j) * static_cast<std::size_t>(p) +
            static_cast<std::size_t>(j + 1)] = 0.2;
    }
  }

  FamilySpec fam;
  fam.family = FamilyKind::kPoisson;
  fam.link = LinkKind::kLog;

  std::vector<double> fit_d(n), se_d(n), fit_s(n), se_s(n);
  predict_glm(dm_dense, beta.data(), nullptr, fam, true, r_mat.data(), pivot.data(), p, 1.3, 2,
              fit_d.data(), se_d.data());
  predict_glm(dm_stream, beta.data(), nullptr, fam, true, r_mat.data(), pivot.data(), p, 1.3, 2,
              fit_s.data(), se_s.data());
  for (std::size_t i = 0; i < n; ++i) {
    check(near(fit_d[i], fit_s[i], 1e-12), "streaming kInteraction response fit matches dense");
    check(near(se_d[i], se_s[i], 1e-12), "streaming kInteraction response se matches dense");
  }

  const int tids[3] = {1, 2, 3};
  std::vector<double> tf_d(n * 3), ts_d(n * 3), tf_s(n * 3), ts_s(n * 3);
  predict_terms_glm(dm_dense, beta.data(), means.data(), tids, 3, r_mat.data(), pivot.data(), p,
                    1.3, 2, tf_d.data(), ts_d.data());
  predict_terms_glm(dm_stream, beta.data(), means.data(), tids, 3, r_mat.data(), pivot.data(), p,
                    1.3, 2, tf_s.data(), ts_s.data());
  for (std::size_t i = 0; i < n * 3; ++i) {
    check(near(tf_d[i], tf_s[i], 1e-12), "streaming kInteraction terms fit matches dense");
    check(near(ts_d[i], ts_s[i], 1e-12), "streaming kInteraction terms se matches dense");
  }

  // Validation: invalid factor code and width mismatch are rejected before writing.
  std::vector<std::int32_t> fa_bad = fa;
  fa_bad[55] = 9;
  DesignMatrix dm_bad = dm_stream;
  dm_bad.blocks[1].interaction_parts[0].codes = fa_bad.data();
  bool threw_bad_code = false;
  try {
    predict_glm(dm_bad, beta.data(), nullptr, fam, false, nullptr, nullptr, 0, 1.0, 2, fit_s.data(),
                nullptr);
  } catch (const std::exception&) {
    threw_bad_code = true;
  }
  check(threw_bad_code, "streaming kInteraction rejects out-of-range factor code");

  DesignMatrix dm_bad_w = dm_stream;
  dm_bad_w.blocks[1].n_cols = w1 + 1;
  bool threw_bad_w = false;
  try {
    predict_glm(dm_bad_w, beta.data(), nullptr, fam, false, nullptr, nullptr, 0, 1.0, 2,
                fit_s.data(), nullptr);
  } catch (const std::exception&) {
    threw_bad_w = true;
  }
  check(threw_bad_w, "streaming kInteraction rejects n_cols mismatch");
}

void test_extreme_scales_fractional_poisson_and_rank_polishing() {
  using namespace smkov::glm;

  // 1. Extreme predictor scaling (1e55, 1e180, 1e-180) must be scale-invariant
  //    without reparameterisation: full rank, exact coef scaling, deviance, and SE.
  {
    const std::size_t n = 200;
    Rng rng;
    std::vector<double> u(n);
    std::vector<double> pred(n);
    std::vector<double> y(n);
    std::vector<double> y_half(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double lv = 5e4 + (15e5 - 5e4) * static_cast<double>(i) / static_cast<double>(n - 1);
      const double lv9 = std::pow(lv, 9.0);
      u[i] = lv9 * 1e-55;
      pred[i] = -1.0 + 2.0 * rng.uniform();
      const double mu = std::exp(0.5 + 0.4 * pred[i]);
      y[i] = std::floor(mu + 2.0 * rng.uniform());
      y_half[i] = y[i] * 0.5;
    }

    auto make_dm = [&](const std::vector<double>& col1) {
      DesignMatrix dm;
      dm.n_rows = n;
      dm.n_cols = 3;
      dm.n_terms = 2;
      dm.has_intercept = true;
      dm.intercept_col = 0;
      DesignBlock b0;
      b0.kind = BlockKind::kIntercept;
      b0.col_offset = 0;
      b0.n_cols = 1;
      DesignBlock b1;
      b1.kind = BlockKind::kDense;
      b1.col_offset = 1;
      b1.n_cols = 2;
      b1.term_index = 1;
      b1.num_cols = {col1.data(), pred.data()};
      dm.blocks = {b0, b1};
      return dm;
    };

    FamilySpec pois;
    pois.family = FamilyKind::kPoisson;
    pois.link = LinkKind::kLog;
    FitOptions opt;
    opt.threads = 2;
    opt.keep_fitted = true;
    opt.compute_aic = true;

    const DesignMatrix dm_unit = make_dm(u);
    const FitResult ref = fit_glm(dm_unit, y.data(), nullptr, nullptr, pois, opt);
    check(ref.converged && ref.rank == 3, "unit-scale Poisson reference converges with rank 3");
    std::vector<double> ref_fit(n);
    std::vector<double> ref_se(n);
    predict_glm(dm_unit, ref.coefficients.data(), nullptr, pois, false, ref.r_mat.data(),
                ref.pivot.data(), ref.rank, ref.dispersion, 1, ref_fit.data(), ref_se.data());

    for (double scale : {1e55, 1e180, 1e-180}) {
      std::vector<double> x_ext(n);
      for (std::size_t i = 0; i < n; ++i) {
        x_ext[i] = u[i] * scale;
      }
      const DesignMatrix dm_ext = make_dm(x_ext);
      const FitResult got = fit_glm(dm_ext, y.data(), nullptr, nullptr, pois, opt);
      check(got.converged && got.rank == 3, "extreme-scale Poisson keeps full rank 3");
      check(near(got.coefficients[0], ref.coefficients[0], 1e-11),
            "extreme-scale intercept matches unit-scale reference");
      check(near(got.coefficients[1] * scale, ref.coefficients[1], 1e-10),
            "extreme-scale slope scales inversely with column scale");
      check(near(got.coefficients[2], ref.coefficients[2], 1e-11),
            "extreme-scale companion predictor matches reference (not dropped as NA)");
      check(near(got.deviance, ref.deviance, 1e-11), "extreme-scale deviance matches reference");
      check(near(got.aic, ref.aic, 1e-11), "extreme-scale AIC matches reference");

      std::vector<double> got_fit(n);
      std::vector<double> got_se(n);
      predict_glm(dm_ext, got.coefficients.data(), nullptr, pois, false, got.r_mat.data(),
                  got.pivot.data(), got.rank, got.dispersion, 1, got_fit.data(), got_se.data());
      for (std::size_t i = 0; i < n; ++i) {
        check(near(got_fit[i], ref_fit[i], 1e-10) && near(got_se[i], ref_se[i], 1e-9),
              "extreme-scale predictions and SE match unit-scale reference");
      }
    }

    // 2. Fractional Poisson response: exact deviance halving, intercept shift -log(2),
    //    and AIC == +Inf (matching stats::poisson()$aic) for both keep_fitted modes.
    std::vector<double> x_pow9(n);
    for (std::size_t i = 0; i < n; ++i) {
      x_pow9[i] = u[i] * 1e55;
    }
    const DesignMatrix dm_pow9 = make_dm(x_pow9);
    for (bool keep_f : {false, true}) {
      FitOptions fopt = opt;
      fopt.keep_fitted = keep_f;
      const FitResult frac = fit_glm(dm_pow9, y_half.data(), nullptr, nullptr, pois, fopt);
      check(frac.converged && frac.rank == 3, "fractional Poisson converges with full rank 3");
      check(near(frac.coefficients[0], ref.coefficients[0] - std::log(2.0), 1e-10),
            "fractional Poisson intercept shifts by -log(2)");
      check(near(frac.coefficients[1] * 1e55, ref.coefficients[1], 1e-10),
            "fractional Poisson extreme slope matches");
      check(near(frac.coefficients[2], ref.coefficients[2], 1e-10),
            "fractional Poisson companion slope matches");
      check(near(frac.deviance, ref.deviance * 0.5, 1e-10),
            "fractional Poisson deviance halves exactly");
      check(std::isinf(frac.aic) && frac.aic > 0.0,
            "fractional Poisson AIC is +Inf matching stats::poisson()");
    }
  }

  // 3. Ill-conditioned polynomial + factor interactions + empty=0 + duplicate=age:
  //    exact left-to-right aliasing (age kept, empty & duplicate NaN), no deviance blow-up,
  //    and exact parity with the reduced full-rank design across multiple seeds.
  {
    const std::size_t n = 600;
    FamilySpec pois;
    pois.family = FamilyKind::kPoisson;
    pois.link = LinkKind::kLog;
    FitOptions opt;
    opt.threads = 2;
    opt.compress = CompressMode::kOff;

    for (std::uint64_t seed : {11ULL, 22ULL, 33ULL, 44ULL}) {
      Rng rng;
      rng.state = seed;
      std::vector<double> age(n);
      std::vector<double> age2(n);
      std::vector<double> age3(n);
      std::vector<double> empty(n, 0.0);
      std::vector<double> dup(n);
      std::vector<std::int32_t> grp(n);
      std::vector<double> y(n);
      for (std::size_t i = 0; i < n; ++i) {
        age[i] = 20.0 + 55.0 * rng.uniform();
        age2[i] = age[i] * age[i];
        age3[i] = age2[i] * age[i];
        dup[i] = age[i];
        grp[i] = 1 + static_cast<std::int32_t>(i % 5);
        const double lam = std::exp(-0.5 + 0.01 * age[i]);
        y[i] = std::floor(lam + 2.0 * rng.uniform());
      }

      auto build_dm = [&](bool with_deficiency) {
        DesignMatrix dm;
        dm.n_rows = n;
        dm.has_intercept = true;
        dm.intercept_col = 0;
        int col = 0;
        DesignBlock b0;
        b0.kind = BlockKind::kIntercept;
        b0.col_offset = col;
        b0.n_cols = 1;
        col += 1;
        dm.blocks.push_back(b0);

        DesignBlock b_poly;
        b_poly.kind = BlockKind::kDense;
        b_poly.col_offset = col;
        b_poly.n_cols = 3;
        b_poly.term_index = 1;
        b_poly.num_cols = {age.data(), age2.data(), age3.data()};
        col += 3;
        dm.blocks.push_back(b_poly);

        DesignBlock b_grp;
        b_grp.kind = BlockKind::kCategorical;
        b_grp.col_offset = col;
        b_grp.n_cols = 4;
        b_grp.term_index = 2;
        b_grp.cat_codes = grp.data();
        b_grp.n_levels = 5;
        b_grp.ref_level = 1;
        col += 4;
        dm.blocks.push_back(b_grp);

        if (with_deficiency) {
          DesignBlock b_bad;
          b_bad.kind = BlockKind::kDense;
          b_bad.col_offset = col;
          b_bad.n_cols = 2;
          b_bad.term_index = 3;
          b_bad.num_cols = {empty.data(), dup.data()};
          col += 2;
          dm.blocks.push_back(b_bad);
        }

        DesignBlock b_int;
        b_int.kind = BlockKind::kCatNum;
        b_int.col_offset = col;
        b_int.n_cols = 12;
        b_int.term_index = with_deficiency ? 4 : 3;
        b_int.cat_codes = grp.data();
        b_int.n_levels = 5;
        b_int.ref_level = 1;
        b_int.num_cols = {age.data(), age2.data(), age3.data()};
        col += 12;
        dm.blocks.push_back(b_int);

        dm.n_cols = col;
        dm.n_terms = with_deficiency ? 4 : 3;
        return dm;
      };

      const DesignMatrix dm_ref = build_dm(false);
      const DesignMatrix dm_full = build_dm(true);
      const FitResult ref = fit_glm(dm_ref, y.data(), nullptr, nullptr, pois, opt);
      const FitResult got = fit_glm(dm_full, y.data(), nullptr, nullptr, pois, opt);
      check(ref.converged && ref.rank == 20, "reduced polynomial interaction fit has rank 20");
      check(got.converged && got.rank == 20,
            "rank-deficient polynomial interaction fit converges with exact rank 20");
      check(std::isfinite(got.deviance) && near(got.deviance, ref.deviance, 1e-10),
            "rank-deficient polynomial interaction deviance matches reduced fit");
      check(std::isfinite(got.coefficients[1]), "leftmost age column stays finite (not aliased)");
      check(std::isnan(got.coefficients[8]) && std::isnan(got.coefficients[9]),
            "empty and later duplicate columns are aliased as NaN");

      // Also exercise rank-deficiency polishing directly with a huge non-zero start on duplicate.
      FitOptions popt = opt;
      popt.start_beta.assign(static_cast<std::size_t>(dm_full.n_cols), 0.0);
      popt.start_beta[1] = -2.0;
      popt.start_beta[9] = 2.01;  // cancels age in eta, but sits on the aliased duplicate column
      const FitResult pol = fit_glm(dm_full, y.data(), nullptr, nullptr, pois, popt);
      check(pol.converged && pol.rank == 20 && std::isfinite(pol.deviance) &&
                near(pol.deviance, ref.deviance, 1e-10),
            "non-zero start on aliased column projects cleanly without deviance blow-up");
      check(std::isnan(pol.coefficients[8]) && std::isnan(pol.coefficients[9]),
            "polished fit keeps exact left-to-right aliasing");
    }
  }
}

void test_extreme_poly9_interactions_collinearity_and_fast_paths() {
  using namespace smkov::glm;

  FamilySpec pois;
  pois.family = FamilyKind::kPoisson;
  pois.link = LinkKind::kLog;

  // 1. Extreme ^9 combined with lower-order powers (^1,^2,^3,^6,^9), 2-way (kCatNum, kNumNum),
  //    3-way (kInteraction), tiny scale (1e-18), empty, duplicate, and near-collinear (1e-6).
  {
    const std::size_t n = 1200;
    Rng rng;
    rng.state = 20261209ULL;
    std::vector<double> lv1(n), lv2(n), lv3(n), lv6(n), lv9(n);
    std::vector<double> u1(n), u2(n), u3(n), u6(n), u9(n);
    std::vector<double> pred(n), tiny(n), empty(n, 0.0), dup(n), near_col(n), noise(n), y(n);
    std::vector<std::int32_t> grp(n), seg(n);

    for (std::size_t i = 0; i < n; ++i) {
      const double lv = 5e4 + (15e5 - 5e4) * static_cast<double>(i) / static_cast<double>(n - 1);
      const double s = lv * 1e-6;  // unit-scale equivalent in [0.05, 1.5]
      lv1[i] = lv;
      lv2[i] = lv * lv;
      lv3[i] = lv2[i] * lv;
      lv6[i] = lv3[i] * lv3[i];
      lv9[i] = lv6[i] * lv3[i];
      u1[i] = s;
      u2[i] = s * s;
      u3[i] = u2[i] * s;
      u6[i] = u3[i] * u3[i];
      u9[i] = u6[i] * u3[i];

      pred[i] = -1.0 + 2.0 * rng.uniform();
      tiny[i] = 1e-18 * (-1.0 + 2.0 * rng.uniform());
      dup[i] = pred[i];
      noise[i] = -1.0 + 2.0 * rng.uniform();
      near_col[i] = pred[i] + 1e-6 * noise[i];
      grp[i] = 1 + static_cast<std::int32_t>(i % 4);
      seg[i] = 1 + static_cast<std::int32_t>((i / 4) % 3);

      const double eta = -0.3 + 0.35 * s - 0.12 * s * s + 0.04 * u9[i] + 0.25 * pred[i] +
                         0.08 * (grp[i] == 2 ? 1.0 : 0.0) - 0.05 * u2[i] * pred[i] * seg[i];
      y[i] = std::floor(std::exp(eta) + 1.5 * rng.uniform());
    }

    auto make_dm = [&](const std::vector<double>& c1, const std::vector<double>& c2,
                       const std::vector<double>& c3, const std::vector<double>& c6,
                       const std::vector<double>& c9, const std::vector<double>& tiny_vec,
                       const std::vector<double>& nc_vec, std::vector<double>& int_storage,
                       bool include_defects, bool streaming_int) {
      DesignMatrix dm;
      dm.n_rows = n;
      dm.has_intercept = true;
      dm.intercept_col = 0;
      int col = 0;
      int term = 0;
      DesignBlock b0;
      b0.kind = BlockKind::kIntercept;
      b0.col_offset = col;
      b0.n_cols = 1;
      col += 1;
      dm.blocks.push_back(b0);

      DesignBlock b_num;
      b_num.kind = BlockKind::kDense;
      b_num.col_offset = col;
      b_num.n_cols = 7;
      b_num.term_index = ++term;
      b_num.num_cols = {c1.data(), c2.data(),   c3.data(),      c6.data(),
                        c9.data(), pred.data(), tiny_vec.data()};
      col += 7;
      dm.blocks.push_back(b_num);

      DesignBlock b_grp;
      b_grp.kind = BlockKind::kCategorical;
      b_grp.col_offset = col;
      b_grp.n_cols = 3;
      b_grp.term_index = ++term;
      b_grp.cat_codes = grp.data();
      b_grp.n_levels = 4;
      b_grp.ref_level = 1;
      col += 3;
      dm.blocks.push_back(b_grp);

      DesignBlock b_seg;
      b_seg.kind = BlockKind::kCategorical;
      b_seg.col_offset = col;
      b_seg.n_cols = 2;
      b_seg.term_index = ++term;
      b_seg.cat_codes = seg.data();
      b_seg.n_levels = 3;
      b_seg.ref_level = 1;
      col += 2;
      dm.blocks.push_back(b_seg);

      DesignBlock b_cn;
      b_cn.kind = BlockKind::kCatNum;
      b_cn.col_offset = col;
      b_cn.n_cols = 3;
      b_cn.term_index = ++term;
      b_cn.cat_codes = grp.data();
      b_cn.n_levels = 4;
      b_cn.ref_level = 1;
      b_cn.num_cols = {c9.data()};
      col += 3;
      dm.blocks.push_back(b_cn);

      DesignBlock b_nn;
      b_nn.kind = BlockKind::kNumNum;
      b_nn.col_offset = col;
      b_nn.n_cols = 1;
      b_nn.term_index = ++term;
      b_nn.num_cols = {c3.data()};
      b_nn.num_cols_b = {pred.data()};
      col += 1;
      dm.blocks.push_back(b_nn);

      InteractionPart p0;
      p0.columns = {c2.data()};
      InteractionPart p1;
      p1.columns = {pred.data()};
      InteractionPart p2;
      p2.codes = seg.data();
      p2.n_levels = 3;
      p2.ref_level = 1;
      if (streaming_int) {
        DesignBlock b_int;
        b_int.kind = BlockKind::kInteraction;
        b_int.col_offset = col;
        b_int.n_cols = 2;
        b_int.term_index = ++term;
        b_int.interaction_parts = {p0, p1, p2};
        col += 2;
        dm.blocks.push_back(b_int);
      } else {
        int_storage.resize(n * 2);
        expand_interaction({p0, p1, p2}, n, nullptr, n, int_storage.data(), 1);
        DesignBlock b_int;
        b_int.kind = BlockKind::kDense;
        b_int.col_offset = col;
        b_int.n_cols = 2;
        b_int.term_index = ++term;
        b_int.num_cols = {int_storage.data(), int_storage.data() + n};
        col += 2;
        dm.blocks.push_back(b_int);
      }

      if (include_defects) {
        DesignBlock b_def;
        b_def.kind = BlockKind::kDense;
        b_def.col_offset = col;
        b_def.n_cols = 2;
        b_def.term_index = ++term;
        b_def.num_cols = {empty.data(), dup.data()};
        col += 2;
        dm.blocks.push_back(b_def);
      }

      DesignBlock b_nc;
      b_nc.kind = BlockKind::kDense;
      b_nc.col_offset = col;
      b_nc.n_cols = 1;
      b_nc.term_index = ++term;
      b_nc.num_cols = {nc_vec.data()};
      col += 1;
      dm.blocks.push_back(b_nc);

      dm.n_cols = col;
      dm.n_terms = term;
      return dm;
    };

    std::vector<double> unit_tiny(n);
    for (std::size_t i = 0; i < n; ++i) {
      unit_tiny[i] = tiny[i] * 1e18;
    }
    std::vector<double> ref_int_buf, ext_int_buf, dummy_int_buf;
    const DesignMatrix dm_ref =
        make_dm(u1, u2, u3, u6, u9, unit_tiny, noise, ref_int_buf, false, false);
    const DesignMatrix dm_ext =
        make_dm(lv1, lv2, lv3, lv6, lv9, tiny, near_col, ext_int_buf, true, false);
    const DesignMatrix dm_ext_stream =
        make_dm(lv1, lv2, lv3, lv6, lv9, tiny, near_col, dummy_int_buf, true, true);

    FitOptions opt1;
    opt1.threads = 1;
    opt1.compress = CompressMode::kOff;
    opt1.keep_fitted = true;
    opt1.epsilon = 1e-11;
    FitOptions opt4 = opt1;
    opt4.threads = 4;

    const FitResult ref = fit_glm(dm_ref, y.data(), nullptr, nullptr, pois, opt1);
    const FitResult got1 = fit_glm(dm_ext, y.data(), nullptr, nullptr, pois, opt1);
    const FitResult got4 = fit_glm(dm_ext, y.data(), nullptr, nullptr, pois, opt4);
    check(ref.converged && ref.rank == dm_ref.n_cols, "unit-reparameterised poly9 ref full rank");
    check(got1.converged && got1.rank == dm_ref.n_cols,
          "extreme poly9 + interactions + defects converges with exact rank");
    check(got4.converged && got4.rank == got1.rank, "extreme poly9 4-thread converges identically");
    check(std::isnan(got1.coefficients[19]) && std::isnan(got1.coefficients[20]),
          "empty and duplicate columns aliased as NaN in extreme poly9");
    check(near(got1.deviance, ref.deviance, 1e-8), "extreme poly9 deviance matches oracle");
    check(near(got1.null_deviance, ref.null_deviance, 1e-10),
          "extreme poly9 null deviance matches oracle");
    check(near(got1.aic, ref.aic, 1e-8), "extreme poly9 AIC matches oracle");
    check(near(got1.deviance, got4.deviance, 1e-11), "extreme poly9 1t vs 4t deviance parity");

    std::vector<double> p1_fit(n), p1_se(n), ps_fit(n), ps_se(n), pr_fit(n), pr_se(n), p4_fit(n),
        p4_se(n);
    predict_glm(dm_ext, got1.coefficients.data(), nullptr, pois, false, got1.r_mat.data(),
                got1.pivot.data(), got1.rank, got1.dispersion, 1, p1_fit.data(), p1_se.data());
    predict_glm(dm_ext_stream, got1.coefficients.data(), nullptr, pois, false, got1.r_mat.data(),
                got1.pivot.data(), got1.rank, got1.dispersion, 2, ps_fit.data(), ps_se.data());
    predict_glm(dm_ref, ref.coefficients.data(), nullptr, pois, false, ref.r_mat.data(),
                ref.pivot.data(), ref.rank, ref.dispersion, 1, pr_fit.data(), pr_se.data());
    predict_glm(dm_ext, got4.coefficients.data(), nullptr, pois, false, got4.r_mat.data(),
                got4.pivot.data(), got4.rank, got4.dispersion, 4, p4_fit.data(), p4_se.data());
    for (std::size_t i = 0; i < n; ++i) {
      check(near(got1.linear_predictors[i], ref.linear_predictors[i], 1e-7) &&
                near(got1.fitted_values[i], ref.fitted_values[i], 1e-7) &&
                near(got1.working_weights[i], ref.working_weights[i], 1e-7) &&
                near(got1.working_residuals[i], ref.working_residuals[i], 1e-7),
            "extreme poly9 elementwise fit/eta/weights/residuals match oracle");
      check(near(p1_fit[i], pr_fit[i], 1e-7) && near(p1_se[i], pr_se[i], 1e-5),
            "extreme poly9 elementwise predict fit & se match oracle");
      check(near(ps_fit[i], p1_fit[i], 1e-11) && near(ps_se[i], p1_se[i], 1e-11),
            "extreme poly9 streaming kInteraction predict matches expanded");
      check(near(p1_fit[i], p4_fit[i], 1e-10) && near(p1_se[i], p4_se[i], 1e-10),
            "extreme poly9 1t vs 4t predict fit & se parity");
    }
  }

  // 2. Fast-path proof 1: Sparse 1e200 missed by 256-row probe triggers full-scan rescale retry
  //    and stays off TSQR while matching pre-scaled reference elementwise.
  {
    const std::size_t n = 4096;
    Rng rng;
    rng.state = 9001ULL;
    std::vector<double> x1(n), x_sp(n, 0.0), x_sp_unit(n, 0.0), y(n);
    std::vector<std::int32_t> f1(n);
    for (std::size_t i = 0; i < n; ++i) {
      x1[i] = -1.0 + 2.0 * rng.uniform();
      f1[i] = 1 + static_cast<std::int32_t>(i % 6);
      if (i >= 2049 && i < 2055 && (i % 16) != 0) {
        x_sp[i] = 1e200 * (static_cast<double>(i - 2048));
        x_sp_unit[i] = x_sp[i] * 1e-200;
      }
      y[i] = std::floor(std::exp(-0.5 + 0.3 * x1[i] + 0.2 * x_sp_unit[i]) + 1.5 * rng.uniform());
    }
    auto make_sp_dm = [&](const std::vector<double>& sp_col) {
      DesignMatrix dm;
      dm.n_rows = n;
      dm.n_cols = 8;
      dm.has_intercept = true;
      dm.intercept_col = 0;
      DesignBlock b0;
      b0.kind = BlockKind::kIntercept;
      b0.col_offset = 0;
      b0.n_cols = 1;
      DesignBlock b1;
      b1.kind = BlockKind::kDense;
      b1.col_offset = 1;
      b1.n_cols = 2;
      b1.num_cols = {sp_col.data(), x1.data()};
      DesignBlock b2;
      b2.kind = BlockKind::kCategorical;
      b2.col_offset = 3;
      b2.n_cols = 5;
      b2.cat_codes = f1.data();
      b2.n_levels = 6;
      b2.ref_level = 1;
      dm.blocks = {b0, b1, b2};
      return dm;
    };
    FitOptions opt;
    opt.threads = 2;
    opt.compress = CompressMode::kOff;
    opt.keep_fitted = true;
    const FitResult ref = fit_glm(make_sp_dm(x_sp_unit), y.data(), nullptr, nullptr, pois, opt);
    const FitResult got = fit_glm(make_sp_dm(x_sp), y.data(), nullptr, nullptr, pois, opt);
    check(got.converged && got.rank == 8, "sparse 1e200 converges full rank");
    check(got.used_full_scale_retry && !got.used_tsqr,
          "sparse 1e200 uses full-scan rescale retry without TSQR fallback");
    check(near(got.deviance, ref.deviance, 1e-11), "sparse 1e200 deviance matches unit oracle");
    check(near(got.coefficients[1] * 1e200, ref.coefficients[1], 1e-10),
          "sparse 1e200 slope scales inversely with 1e200");
    for (int j = 0; j < 8; ++j) {
      if (j != 1) {
        check(near(got.coefficients[j], ref.coefficients[j], 1e-11),
              "sparse 1e200 other coefficients match oracle");
      }
    }
  }

  // 3. Fast-path proof 2: Well-conditioned + exact duplicate uses dqrdc2_cholesky without TSQR.
  {
    const std::size_t n = 1000;
    Rng rng;
    rng.state = 9002ULL;
    std::vector<double> x1(n), x2(n), dup(n), y(n);
    std::vector<std::int32_t> f1(n);
    for (std::size_t i = 0; i < n; ++i) {
      x1[i] = -1.0 + 2.0 * rng.uniform();
      x2[i] = -1.0 + 2.0 * rng.uniform();
      dup[i] = x1[i];
      f1[i] = 1 + static_cast<std::int32_t>(i % 5);
      y[i] = std::floor(std::exp(-0.2 + 0.3 * x1[i] - 0.2 * x2[i]) + 1.5 * rng.uniform());
    }
    DesignMatrix dm_red;
    dm_red.n_rows = n;
    dm_red.n_cols = 7;
    dm_red.has_intercept = true;
    dm_red.intercept_col = 0;
    DesignBlock b0;
    b0.kind = BlockKind::kIntercept;
    b0.col_offset = 0;
    b0.n_cols = 1;
    DesignBlock b1;
    b1.kind = BlockKind::kDense;
    b1.col_offset = 1;
    b1.n_cols = 2;
    b1.num_cols = {x1.data(), x2.data()};
    DesignBlock b2;
    b2.kind = BlockKind::kCategorical;
    b2.col_offset = 3;
    b2.n_cols = 4;
    b2.cat_codes = f1.data();
    b2.n_levels = 5;
    b2.ref_level = 1;
    dm_red.blocks = {b0, b1, b2};

    DesignMatrix dm_dup = dm_red;
    DesignBlock b_dup;
    b_dup.kind = BlockKind::kDense;
    b_dup.col_offset = 7;
    b_dup.n_cols = 1;
    b_dup.num_cols = {dup.data()};
    dm_dup.blocks.push_back(b_dup);
    dm_dup.n_cols = 8;

    FitOptions opt;
    opt.threads = 2;
    opt.compress = CompressMode::kOff;
    const FitResult ref = fit_glm(dm_red, y.data(), nullptr, nullptr, pois, opt);
    const FitResult got = fit_glm(dm_dup, y.data(), nullptr, nullptr, pois, opt);
    check(got.converged && got.rank == 7, "well-conditioned duplicate has rank 7");
    check(got.used_dqrdc2_chol && !got.used_tsqr,
          "well-conditioned duplicate uses dqrdc2_cholesky without TSQR");
    check(std::isnan(got.coefficients[7]), "duplicate column is aliased NaN");
    check(near(got.deviance, ref.deviance, 1e-11), "dqrdc2_cholesky deviance matches reduced");
    for (int j = 0; j < 7; ++j) {
      check(near(got.coefficients[j], ref.coefficients[j], 1e-11),
            "dqrdc2_cholesky coefficients match reduced");
    }
  }

  // 4. Fast-path proof 3: Near-collinear 1e-6 (unpenalised & L2 ridge) uses Bjorck iterative
  //    refinement on normal equations (used_iter_refinement && !used_tsqr) and matches oracle.
  {
    const std::size_t n = 1500;
    Rng rng;
    rng.state = 9003ULL;
    std::vector<double> x1(n), u(n), x2(n), y(n);
    std::vector<std::int32_t> f1(n);
    for (std::size_t i = 0; i < n; ++i) {
      x1[i] = -1.0 + 2.0 * rng.uniform();
      u[i] = -1.0 + 2.0 * rng.uniform();
      x2[i] = x1[i] + 1e-6 * u[i];
      f1[i] = 1 + static_cast<std::int32_t>(i % 8);
      y[i] = std::floor(std::exp(-0.4 + 0.3 * x1[i] + 0.25 * u[i]) + 1.5 * rng.uniform());
    }
    auto make_nc_dm = [&](const std::vector<double>& c2) {
      DesignMatrix dm;
      dm.n_rows = n;
      dm.n_cols = 10;
      dm.has_intercept = true;
      dm.intercept_col = 0;
      DesignBlock b0;
      b0.kind = BlockKind::kIntercept;
      b0.col_offset = 0;
      b0.n_cols = 1;
      DesignBlock b1;
      b1.kind = BlockKind::kDense;
      b1.col_offset = 1;
      b1.n_cols = 2;
      b1.num_cols = {x1.data(), c2.data()};
      DesignBlock b2;
      b2.kind = BlockKind::kCategorical;
      b2.col_offset = 3;
      b2.n_cols = 7;
      b2.cat_codes = f1.data();
      b2.n_levels = 8;
      b2.ref_level = 1;
      dm.blocks = {b0, b1, b2};
      return dm;
    };
    const DesignMatrix dm_unit = make_nc_dm(u);
    const DesignMatrix dm_nc = make_nc_dm(x2);

    FitOptions opt;
    opt.threads = 2;
    opt.compress = CompressMode::kOff;
    opt.keep_fitted = true;
    const FitResult ref = fit_glm(dm_unit, y.data(), nullptr, nullptr, pois, opt);
    const FitResult got = fit_glm(dm_nc, y.data(), nullptr, nullptr, pois, opt);
    check(got.converged && got.rank == 10, "near-collinear 1e-6 converges full rank 10");
    check(got.used_iter_refinement && !got.used_tsqr,
          "near-collinear 1e-6 uses Bjorck iterative refinement without full TSQR");
    check(near(got.deviance, ref.deviance, 1e-10), "Bjorck refinement deviance matches oracle");
    check(near(got.coefficients[2] * 1e-6, ref.coefficients[2], 1e-6),
          "Bjorck refinement near-collinear slope matches oracle");
    check(near(got.coefficients[1] + got.coefficients[2], ref.coefficients[1], 1e-9),
          "Bjorck refinement x1+x2 sum matches oracle");

    std::vector<double> got_fit(n), got_se(n), ref_fit(n), ref_se(n);
    predict_glm(dm_nc, got.coefficients.data(), nullptr, pois, false, got.r_mat.data(),
                got.pivot.data(), got.rank, got.dispersion, 2, got_fit.data(), got_se.data());
    predict_glm(dm_unit, ref.coefficients.data(), nullptr, pois, false, ref.r_mat.data(),
                ref.pivot.data(), ref.rank, ref.dispersion, 2, ref_fit.data(), ref_se.data());
    for (std::size_t i = 0; i < n; ++i) {
      check(near(got_fit[i], ref_fit[i], 1e-9) && near(got_se[i], ref_se[i], 1e-6),
            "Bjorck refinement final R gives exact predict fit & se");
    }

    // L2 ridge with near-collinearity (penalty signs on !use_init and use_init)
    FitOptions ropt = opt;
    ropt.alpha = 0.0;
    ropt.lambda = 0.05;
    const FitResult rgot = fit_glm(dm_nc, y.data(), nullptr, nullptr, pois, ropt);
    ropt.rank_tol = 1e-15;
    ropt.start_beta.assign(10, 0.0);  // exercises !use_init L2 path too
    const FitResult rgot_sb = fit_glm(dm_nc, y.data(), nullptr, nullptr, pois, ropt);
    check(rgot.converged && rgot_sb.converged, "L2 near-collinear converges both init modes");
    check(near(rgot.deviance, rgot_sb.deviance, 1e-10),
          "L2 near-collinear use_init vs start_beta deviance parity");
  }

  // 5. Severe ill-conditioning (kappa(X) > 1e8): clean TSQR fallback and exact parity.
  {
    const std::size_t n = 1000;
    Rng rng;
    rng.state = 9004ULL;
    std::vector<double> x1(n), u(n), x2(n), y(n);
    for (std::size_t i = 0; i < n; ++i) {
      x1[i] = -1.0 + 2.0 * rng.uniform();
      u[i] = -1.0 + 2.0 * rng.uniform();
      x2[i] = x1[i] + 1e-8 * u[i];
      y[i] = std::floor(std::exp(-0.3 + 0.4 * x1[i] + 0.25 * u[i]) + 1.5 * rng.uniform());
    }
    auto make_sev = [&](const std::vector<double>& c2) {
      DesignMatrix dm;
      dm.n_rows = n;
      dm.n_cols = 3;
      dm.has_intercept = true;
      dm.intercept_col = 0;
      DesignBlock b0;
      b0.kind = BlockKind::kIntercept;
      b0.col_offset = 0;
      b0.n_cols = 1;
      DesignBlock b1;
      b1.kind = BlockKind::kDense;
      b1.col_offset = 1;
      b1.n_cols = 2;
      b1.num_cols = {x1.data(), c2.data()};
      dm.blocks = {b0, b1};
      return dm;
    };
    FitOptions opt;
    opt.threads = 2;
    opt.compress = CompressMode::kOff;
    opt.rank_tol = 1e-12;
    const FitResult ref = fit_glm(make_sev(u), y.data(), nullptr, nullptr, pois, opt);
    const FitResult got = fit_glm(make_sev(x2), y.data(), nullptr, nullptr, pois, opt);
    check(got.converged && got.rank == 3 && got.used_tsqr,
          "severe kappa(X)~1e8 triggers TSQR cleanly and keeps rank 3");
    check(near(got.deviance, ref.deviance, 1e-9), "severe TSQR deviance matches oracle");
  }
}

int main() {
  test_spline_polynomial();
  test_spline_knot_bounds();
  test_quasi_response_validation();
  test_boundary_flag_and_lasso_zero_curvature_and_nb();
  test_parallel_predict_validation_deterministic();
  test_streaming_interaction_prediction();
  test_full_indicator_factor_prediction();
  test_family_parser_and_contrast_classifier();
  test_fit_rejects_invalid_options();
  test_prediction_rejects_invalid_term_and_qr_indices();
  test_prediction_rejects_invalid_design_before_writing();
  test_interaction_expansion();
  test_gaussian_exact_and_aliasing();
  test_gaussian_standard_errors();
  test_poisson_compression_and_threads();
  test_observation_starts_survive_compression_request();
  test_binomial_separation_and_regularisation();
  test_shifted_predictors_and_qr_uncentre();
  test_borderline_rank_svd_fallback();
  test_tweedie_and_negbin();
  test_prep_and_structured_predict();
  test_prediction_of_weighted_and_saturated_fits();
  test_weighted_binomial_aic();
  test_tsqr_reconstructs_gram_in_original_column_order();
  test_tsqr_ill_conditioned_designs();
  test_extreme_scales_fractional_poisson_and_rank_polishing();
  test_extreme_poly9_interactions_collinearity_and_fast_paths();
  std::printf("core/glm checks passed.\n");
  return 0;
}
