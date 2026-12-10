// Thin Rcpp adapter for the header-only smkov::glm engine.
//
// Maps R numeric/integer vectors and matrices directly into zero-copy
// smkov::glm::DesignMatrix views (borrowing REAL() / INTEGER() pointers),
// wires R_CheckUserInterrupt() between IRLS iterations on the main thread,
// and translates smkov::error to Rcpp::stop().

#include <Rcpp.h>
#include <smkov/glm/glm.h>
#include <smkov/glm/opencl.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "r_errors.h"

namespace {

using smkov::glm::BlockKind;
using smkov::glm::CompressMode;
using smkov::glm::DesignBlock;
using smkov::glm::DesignMatrix;
using smkov::glm::FamilyKind;
using smkov::glm::FamilySpec;
using smkov::glm::FitOptions;
using smkov::glm::FitResult;
using smkov::glm::LinkKind;

constexpr const char* kGlmOutOfMemory =
    "Out of memory: smkov could not allocate the working storage of the GLM. Reduce the number "
    "of rows or model columns.";

// Borrow a column vector or matrix column as const double*. Non-double R inputs
// (integer / logical) are converted once into owned_num storage.
const double* borrow_num_col(SEXP obj, std::size_t n_rows, int col_idx,
                             std::vector<std::vector<double>>& owned_num) {
  if (TYPEOF(obj) == REALSXP) {
    const std::size_t len = static_cast<std::size_t>(XLENGTH(obj));
    const std::size_t offset = static_cast<std::size_t>(col_idx) * n_rows;
    if (offset + n_rows > len) {
      Rcpp::stop("internal: numeric design column shorter than n_rows.");
    }
    return REAL(obj) + offset;
  }
  if (TYPEOF(obj) == INTSXP) {
    const std::size_t len = static_cast<std::size_t>(XLENGTH(obj));
    const std::size_t offset = static_cast<std::size_t>(col_idx) * n_rows;
    if (offset + n_rows > len) {
      Rcpp::stop("internal: integer design column shorter than n_rows.");
    }
    owned_num.emplace_back(n_rows);
    double* dst = owned_num.back().data();
    const int* src = INTEGER(obj) + offset;
    for (std::size_t i = 0; i < n_rows; ++i) {
      dst[i] = src[i] == NA_INTEGER ? NA_REAL : static_cast<double>(src[i]);
    }
    return dst;
  }
  if (TYPEOF(obj) == LGLSXP) {
    const std::size_t len = static_cast<std::size_t>(XLENGTH(obj));
    const std::size_t offset = static_cast<std::size_t>(col_idx) * n_rows;
    if (offset + n_rows > len) {
      Rcpp::stop("internal: logical design column shorter than n_rows.");
    }
    owned_num.emplace_back(n_rows);
    double* dst = owned_num.back().data();
    const int* src = LOGICAL(obj) + offset;
    for (std::size_t i = 0; i < n_rows; ++i) {
      dst[i] = src[i] == NA_LOGICAL ? NA_REAL : static_cast<double>(src[i]);
    }
    return dst;
  }
  Rcpp::stop("Design column must be numeric, integer, or logical.");
}

// Borrow a numeric matrix or list of column vectors into out_ptrs.
void borrow_num_list(SEXP x, std::size_t n_rows, std::vector<const double*>& out_ptrs,
                     std::vector<std::vector<double>>& owned_num) {
  if (TYPEOF(x) == VECSXP) {
    const Rcpp::List lst(x);
    for (R_xlen_t j = 0; j < lst.size(); ++j) {
      SEXP el = lst[j];
      if (Rf_isMatrix(el)) {
        const int nc = Rf_ncols(el);
        for (int c = 0; c < nc; ++c) {
          out_ptrs.push_back(borrow_num_col(el, n_rows, c, owned_num));
        }
      } else {
        out_ptrs.push_back(borrow_num_col(el, n_rows, 0, owned_num));
      }
    }
    return;
  }
  if (Rf_isMatrix(x)) {
    const int nc = Rf_ncols(x);
    for (int c = 0; c < nc; ++c) {
      out_ptrs.push_back(borrow_num_col(x, n_rows, c, owned_num));
    }
    return;
  }
  out_ptrs.push_back(borrow_num_col(x, n_rows, 0, owned_num));
}

const std::int32_t* borrow_cat_codes(SEXP x, std::size_t n_rows) {
  if (TYPEOF(x) != INTSXP) {
    Rcpp::stop("internal: categorical codes must be an integer vector.");
  }
  if (static_cast<std::size_t>(XLENGTH(x)) != n_rows) {
    Rcpp::stop("internal: categorical code length does not match n_rows.");
  }
  return reinterpret_cast<const std::int32_t*>(INTEGER(x));
}

void read_contrast_matrix(SEXP cm, int n_levels, std::vector<double>& out_row_major,
                          int& out_ncols) {
  if (cm == R_NilValue) {
    out_row_major.clear();
    out_ncols = 0;
    return;
  }
  const Rcpp::NumericMatrix m(cm);
  if (m.nrow() != n_levels) {
    Rcpp::stop("internal: contrast matrix row count mismatch.");
  }
  out_ncols = m.ncol();
  out_row_major.resize(static_cast<std::size_t>(n_levels) * static_cast<std::size_t>(out_ncols));
  for (int r = 0; r < n_levels; ++r) {
    for (int c = 0; c < out_ncols; ++c) {
      out_row_major[static_cast<std::size_t>(r) * out_ncols + c] = m(r, c);
    }
  }
}

std::vector<smkov::glm::InteractionPart> read_interaction_parts(
    const Rcpp::List& parts_r, std::size_t n_rows, std::vector<std::vector<double>>& owned_num) {
  std::vector<smkov::glm::InteractionPart> parts(static_cast<std::size_t>(parts_r.size()));
  for (R_xlen_t i = 0; i < parts_r.size(); ++i) {
    const Rcpp::List part_r(parts_r[i]);
    smkov::glm::InteractionPart& part = parts[static_cast<std::size_t>(i)];
    if (part_r.containsElementNamed("codes")) {
      part.codes = borrow_cat_codes(part_r["codes"], n_rows);
      part.n_levels = Rcpp::as<int>(part_r["n_levels"]);
      part.ref_level = Rcpp::as<int>(part_r["ref_level"]);
      read_contrast_matrix(part_r["contrasts"], part.n_levels, part.contrasts,
                           part.n_contrast_cols);
    } else {
      borrow_num_list(part_r["values"], n_rows, part.columns, owned_num);
    }
  }
  return parts;
}

DesignMatrix build_design_matrix(const Rcpp::List& blocks_r, std::size_t n_rows, int n_cols,
                                 int n_terms, bool has_intercept, int intercept_col,
                                 std::vector<std::vector<double>>& owned_num) {
  DesignMatrix dm;
  dm.n_rows = n_rows;
  dm.n_cols = n_cols;
  dm.n_terms = n_terms;
  dm.has_intercept = has_intercept;
  dm.intercept_col = intercept_col;
  dm.blocks.reserve(static_cast<std::size_t>(blocks_r.size()));

  for (R_xlen_t i = 0; i < blocks_r.size(); ++i) {
    const Rcpp::List b(blocks_r[i]);
    DesignBlock blk;
    blk.kind = static_cast<BlockKind>(Rcpp::as<int>(b["kind"]));
    blk.col_offset = Rcpp::as<int>(b["col_offset"]);
    blk.n_cols = Rcpp::as<int>(b["n_cols"]);
    blk.term_index = Rcpp::as<int>(b["term_index"]);

    if (blk.kind == BlockKind::kDense) {
      borrow_num_list(b["num"], n_rows, blk.num_cols, owned_num);
    } else if (blk.kind == BlockKind::kCategorical) {
      blk.cat_codes = borrow_cat_codes(b["codes"], n_rows);
      blk.n_levels = Rcpp::as<int>(b["n_levels"]);
      blk.ref_level = Rcpp::as<int>(b["ref_level"]);
      read_contrast_matrix(b["contrasts"], blk.n_levels, blk.contrasts, blk.cat_ncols);
    } else if (blk.kind == BlockKind::kCatNum) {
      blk.cat_codes = borrow_cat_codes(b["codes"], n_rows);
      blk.n_levels = Rcpp::as<int>(b["n_levels"]);
      blk.ref_level = Rcpp::as<int>(b["ref_level"]);
      read_contrast_matrix(b["contrasts"], blk.n_levels, blk.contrasts, blk.cat_ncols);
      if (b.containsElementNamed("cat_fastest") && b["cat_fastest"] != R_NilValue) {
        blk.cat_fastest = Rcpp::as<bool>(b["cat_fastest"]);
      }
      borrow_num_list(b["num"], n_rows, blk.num_cols, owned_num);
    } else if (blk.kind == BlockKind::kCatCat) {
      blk.cat_codes = borrow_cat_codes(b["codes"], n_rows);
      blk.n_levels = Rcpp::as<int>(b["n_levels"]);
      blk.ref_level = Rcpp::as<int>(b["ref_level"]);
      read_contrast_matrix(b["contrasts"], blk.n_levels, blk.contrasts, blk.cat_ncols);
      blk.cat_codes_b = borrow_cat_codes(b["codes_b"], n_rows);
      blk.n_levels_b = Rcpp::as<int>(b["n_levels_b"]);
      blk.ref_level_b = Rcpp::as<int>(b["ref_level_b"]);
      read_contrast_matrix(b["contrasts_b"], blk.n_levels_b, blk.contrasts_b, blk.cat_ncols_b);
    } else if (blk.kind == BlockKind::kNumNum) {
      borrow_num_list(b["num_a"], n_rows, blk.num_cols, owned_num);
      borrow_num_list(b["num_b"], n_rows, blk.num_cols_b, owned_num);
    } else if (blk.kind == BlockKind::kInteraction) {
      blk.interaction_parts = read_interaction_parts(b["parts"], n_rows, owned_num);
    }
    dm.blocks.push_back(std::move(blk));
  }
  return dm;
}

FamilySpec parse_family_spec(const Rcpp::List& fam_r) {
  FamilySpec spec;
  spec.family = static_cast<FamilyKind>(Rcpp::as<int>(fam_r["family_id"]));
  spec.link = static_cast<LinkKind>(Rcpp::as<int>(fam_r["link_id"]));
  spec.var_power = Rcpp::as<double>(fam_r["var_power"]);
  spec.link_power = Rcpp::as<double>(fam_r["link_power"]);
  spec.theta = Rcpp::as<double>(fam_r["theta"]);
  spec.estimate_theta = Rcpp::as<bool>(fam_r["estimate_theta"]);
  spec.quasi_var_kind = Rcpp::as<int>(fam_r["quasi_var_kind"]);
  return spec;
}

std::size_t check_row_count(double count, double limit) {
  if (!(count >= 1.0 && count <= limit) || count != std::trunc(count)) {
    Rcpp::stop("Invalid GLM row count. Supply a positive whole number within R's size limit.");
  }
  return static_cast<std::size_t>(count);
}

void read_prediction_qr(SEXP r_mat, SEXP pivot, int n_cols, std::vector<double>& r_row_major,
                        std::vector<int>& pivot_zero_based) {
  const Rcpp::NumericMatrix qr(r_mat);
  const Rcpp::IntegerVector pivot_r(pivot);
  if (qr.nrow() != n_cols || qr.ncol() != n_cols || pivot_r.size() != n_cols) {
    Rcpp::stop("GLM prediction QR matrix and pivot dimensions must match the design columns.");
  }
  r_row_major.resize(static_cast<std::size_t>(qr.size()));
  pivot_zero_based.resize(static_cast<std::size_t>(n_cols));
  for (int i = 0; i < n_cols; ++i) {
    const int column = pivot_r[i];
    if (column < 1 || column > n_cols) {
      Rcpp::stop("GLM prediction pivot must index the fitted design columns.");
    }
    pivot_zero_based[static_cast<std::size_t>(i)] = column - 1;
    for (int j = 0; j < n_cols; ++j) {
      r_row_major[static_cast<std::size_t>(i) * n_cols + j] = qr(i, j);
    }
  }
}

void check_prediction_coefficients(R_xlen_t size, int n_cols) {
  if (n_cols < 1 || size != n_cols) {
    Rcpp::stop("GLM prediction coefficient count must match the design columns.");
  }
}

}  // namespace

// GLM control defaults and the option and family codes consumed by R.
// [[Rcpp::export(.sm_glm_fit_defaults, rng = false)]]
Rcpp::List sm_glm_fit_defaults() {
  using smkov::gpu::GlmDeviceMode;
  const FitOptions opt;
  const auto devices =
      Rcpp::IntegerVector::create(Rcpp::_["auto"] = static_cast<int>(GlmDeviceMode::kAuto),
                                  Rcpp::_["cpu"] = static_cast<int>(GlmDeviceMode::kCpu),
                                  Rcpp::_["gpu"] = static_cast<int>(GlmDeviceMode::kGpu));
  const auto& compression_modes = smkov::glm::kCompressModeNames;
  Rcpp::IntegerVector compression(compression_modes.size());
  Rcpp::CharacterVector compression_names(compression_modes.size());
  for (std::size_t i = 0; i < compression_modes.size(); ++i) {
    compression[i] = static_cast<int>(i);
    compression_names[i] = std::string(compression_modes[i]);
  }
  compression.names() = compression_names;
  const auto binomial_families = Rcpp::IntegerVector::create(
      static_cast<int>(FamilyKind::kBinomial), static_cast<int>(FamilyKind::kQuasiBinomial));
  return Rcpp::List::create(
      Rcpp::_["epsilon"] = opt.epsilon, Rcpp::_["maxit"] = opt.maxit,
      Rcpp::_["rank_tol"] = opt.rank_tol, Rcpp::_["devices"] = devices,
      Rcpp::_["compression"] = compression, Rcpp::_["binomial_families"] = binomial_families,
      Rcpp::_["keep_fitted_auto_max_rows"] = static_cast<int>(smkov::glm::kKeepFittedAutoMaxRows),
      Rcpp::_["negative_binomial"] = static_cast<int>(FamilyKind::kNegBinomial));
}

// The engine's design block codes (smkov::glm::BlockKind) and the persisted
// spec code of a general interaction term.
// [[Rcpp::export(.sm_glm_block_kinds, rng = false)]]
Rcpp::List sm_glm_block_kinds() {
  return Rcpp::List::create(Rcpp::_["intercept"] = static_cast<int>(BlockKind::kIntercept),
                            Rcpp::_["dense"] = static_cast<int>(BlockKind::kDense),
                            Rcpp::_["categorical"] = static_cast<int>(BlockKind::kCategorical),
                            Rcpp::_["cat_num"] = static_cast<int>(BlockKind::kCatNum),
                            Rcpp::_["cat_cat"] = static_cast<int>(BlockKind::kCatCat),
                            Rcpp::_["num_num"] = static_cast<int>(BlockKind::kNumNum),
                            Rcpp::_["interaction"] = smkov::glm::kInteractionSpecKind);
}

// The dense columns of a general interaction term
// (smkov::glm::expand_interaction()). Each part is list(values) for numeric
// columns or list(codes, n_levels, ref_level, contrasts) for a factor; all read
// `n_source` rows in place. `rows` (1-based) selects output rows, or NULL.
// [[Rcpp::export(.sm_glm_expand_interaction, rng = false)]]
Rcpp::NumericMatrix sm_glm_expand_interaction(const Rcpp::List& parts_r, double n_source_d,
                                              SEXP rows_r, int threads) {
  const std::size_t n_source = check_row_count(n_source_d, R_XLEN_T_MAX);
  std::vector<std::vector<double>> owned_num;
  const std::vector<smkov::glm::InteractionPart> parts =
      read_interaction_parts(parts_r, n_source, owned_num);
  std::vector<std::int64_t> rows;
  std::size_t n_out = n_source;
  if (rows_r != R_NilValue) {
    if (TYPEOF(rows_r) != INTSXP) {
      Rcpp::stop("internal: interaction rows must be an integer vector.");
    }
    const R_xlen_t n_rows = XLENGTH(rows_r);
    const int* src = INTEGER(rows_r);
    rows.resize(static_cast<std::size_t>(n_rows));
    for (R_xlen_t i = 0; i < n_rows; ++i) {
      rows[static_cast<std::size_t>(i)] = src[i] == NA_INTEGER ? -1 : src[i] - 1LL;
    }
    n_out = rows.size();
  }
  if (n_out > static_cast<std::size_t>(INT_MAX)) {
    Rcpp::stop("An interaction term has more rows than an R matrix can hold.");
  }
  int width = 0;
  SM_R_ERRORS(width = smkov::glm::interaction_width(parts);)
  Rcpp::NumericMatrix out(Rcpp::no_init(static_cast<int>(n_out), width));
  SM_R_ERRORS(smkov::glm::expand_interaction(parts, n_source, rows.empty() ? nullptr : rows.data(),
                                             n_out, out.begin(), std::max(1, threads));)
  return out;
}

// [[Rcpp::export(.sm_glm_fit_cpp, rng = false)]]
Rcpp::List sm_glm_fit_cpp(const Rcpp::List& blocks_r, double n_rows_d, int n_cols, int n_terms,
                          bool has_intercept, int intercept_col, SEXP y_sexp, SEXP weights_sexp,
                          SEXP offset_sexp, const Rcpp::List& family_r,
                          const Rcpp::List& options_r) {
  const std::size_t n_rows = check_row_count(n_rows_d, R_XLEN_T_MAX);

  std::vector<std::vector<double>> owned_num;
  owned_num.reserve(32);

  const double* y_ptr = borrow_num_col(y_sexp, n_rows, 0, owned_num);
  const double* w_ptr =
      weights_sexp == R_NilValue ? nullptr : borrow_num_col(weights_sexp, n_rows, 0, owned_num);
  const double* off_ptr =
      offset_sexp == R_NilValue ? nullptr : borrow_num_col(offset_sexp, n_rows, 0, owned_num);

  DesignMatrix dm = build_design_matrix(blocks_r, n_rows, n_cols, n_terms, has_intercept,
                                        intercept_col, owned_num);
  const FamilySpec fam = parse_family_spec(family_r);

  FitOptions opt;
  opt.maxit = Rcpp::as<int>(options_r["maxit"]);
  opt.epsilon = Rcpp::as<double>(options_r["epsilon"]);
  opt.rank_tol = Rcpp::as<double>(options_r["rank_tol"]);
  opt.threads = Rcpp::as<int>(options_r["threads"]);
  opt.compress = static_cast<CompressMode>(Rcpp::as<int>(options_r["compress"]));
  opt.alpha = Rcpp::as<double>(options_r["alpha"]);
  opt.lambda = Rcpp::as<double>(options_r["lambda"]);
  opt.scale_penalty_by_n = Rcpp::as<bool>(options_r["scale_penalty_by_n"]);
  opt.keep_fitted = Rcpp::as<bool>(options_r["keep_fitted"]);
  opt.compute_aic = Rcpp::as<bool>(options_r["compute_aic"]);

  if (options_r["penalty_factor"] != R_NilValue) {
    opt.penalty_factor = Rcpp::as<std::vector<double>>(options_r["penalty_factor"]);
  }
  if (options_r["start"] != R_NilValue) {
    opt.start_beta = Rcpp::as<std::vector<double>>(options_r["start"]);
  }
  if (options_r["etastart"] != R_NilValue) {
    opt.etastart = borrow_num_col(options_r["etastart"], n_rows, 0, owned_num);
  }
  if (options_r["mustart"] != R_NilValue) {
    opt.mustart = borrow_num_col(options_r["mustart"], n_rows, 0, owned_num);
  }
  opt.check_interrupt = []() { Rcpp::checkUserInterrupt(); };
  if (Rcpp::as<bool>(options_r["trace"])) {
    opt.report_iteration = [](int iteration, double deviance) {
      Rprintf("IRLS iteration %d, deviance %.10g\n", iteration, deviance);
    };
  }

  smkov::gpu::GlmGpuOptions gpu_opt;
  if (options_r.containsElementNamed("device_mode")) {
    gpu_opt.mode = static_cast<smkov::gpu::GlmDeviceMode>(Rcpp::as<int>(options_r["device_mode"]));
  }
  if (options_r.containsElementNamed("gpu_device")) {
    gpu_opt.device_index = Rcpp::as<int>(options_r["gpu_device"]);
  }
  if (options_r.containsElementNamed("gpu_fallback")) {
    gpu_opt.allow_cpu_fallback = Rcpp::as<bool>(options_r["gpu_fallback"]);
  }

  FitResult res;
  smkov::gpu::GlmGpuReport gpu_rep;
  SM_R_ERRORS_OR(kGlmOutOfMemory, res = smkov::gpu::fit_glm_device(dm, y_ptr, w_ptr, off_ptr, fam,
                                                                   opt, gpu_opt, &gpu_rep);)

  // Convert coefficients (NaN -> NA_REAL for R aliased convention).
  Rcpp::NumericVector coef_r(n_cols);
  for (int j = 0; j < n_cols; ++j) {
    const double v = res.coefficients[static_cast<std::size_t>(j)];
    coef_r[j] = std::isfinite(v) ? v : NA_REAL;
  }

  // Convert row-major R factor to column-major R matrix (p x p).
  Rcpp::NumericMatrix r_mat_r(n_cols, n_cols);
  for (int r = 0; r < n_cols; ++r) {
    for (int c = 0; c < n_cols; ++c) {
      r_mat_r(r, c) = res.r_mat[static_cast<std::size_t>(r) * n_cols + c];
    }
  }

  // 1-based pivot vector for R.
  Rcpp::IntegerVector pivot_r(n_cols);
  for (int j = 0; j < n_cols; ++j) {
    pivot_r[j] = res.pivot[static_cast<std::size_t>(j)] + 1;
  }

  Rcpp::NumericVector col_means_r(res.col_means.begin(), res.col_means.end());

  Rcpp::List out = Rcpp::List::create(
      Rcpp::Named("coefficients") = coef_r, Rcpp::Named("R") = r_mat_r,
      Rcpp::Named("pivot") = pivot_r, Rcpp::Named("rank") = res.rank,
      Rcpp::Named("deviance") = res.deviance, Rcpp::Named("null_deviance") = res.null_deviance,
      Rcpp::Named("aic") = std::isnan(res.aic) ? NA_REAL : res.aic,
      Rcpp::Named("dispersion") = res.dispersion, Rcpp::Named("df_residual") = res.df_residual,
      Rcpp::Named("df_null") = res.df_null, Rcpp::Named("theta") = res.theta,
      Rcpp::Named("iter") = res.iter, Rcpp::Named("converged") = res.converged,
      Rcpp::Named("boundary") = res.boundary, Rcpp::Named("n_obs") = static_cast<double>(res.n_obs),
      Rcpp::Named("n_obs_positive") = static_cast<double>(res.n_obs_positive),
      Rcpp::Named("n_effective_rows") = static_cast<double>(res.n_effective_rows),
      Rcpp::Named("was_compressed") = res.was_compressed, Rcpp::Named("col_means") = col_means_r,
      Rcpp::Named("used_gpu") = gpu_rep.used_gpu,
      Rcpp::Named("fell_back_to_cpu") = gpu_rep.fell_back_to_cpu,
      Rcpp::Named("device_name") = gpu_rep.device_name,
      Rcpp::Named("device_reason") = gpu_rep.reason);

  if (opt.keep_fitted) {
    out["linear_predictors"] =
        Rcpp::NumericVector(res.linear_predictors.begin(), res.linear_predictors.end());
    out["fitted_values"] = Rcpp::NumericVector(res.fitted_values.begin(), res.fitted_values.end());
    out["working_weights"] =
        Rcpp::NumericVector(res.working_weights.begin(), res.working_weights.end());
    out["working_residuals"] =
        Rcpp::NumericVector(res.working_residuals.begin(), res.working_residuals.end());
  }
  return out;
}

// [[Rcpp::export(.sm_glm_predict_cpp, rng = false)]]
SEXP sm_glm_predict_cpp(const Rcpp::List& blocks_r, double n_rows_d, int n_cols, int n_terms,
                        bool has_intercept, int intercept_col, const Rcpp::NumericVector& beta_r,
                        SEXP offset_sexp, const Rcpp::List& family_r, bool response_scale,
                        SEXP r_mat_sexp, SEXP pivot_sexp, int rank, double dispersion, bool want_se,
                        int threads) {
  const std::size_t n_rows = check_row_count(n_rows_d, R_XLEN_T_MAX);
  check_prediction_coefficients(beta_r.size(), n_cols);

  std::vector<std::vector<double>> owned_num;
  owned_num.reserve(32);

  const double* off_ptr =
      offset_sexp == R_NilValue ? nullptr : borrow_num_col(offset_sexp, n_rows, 0, owned_num);
  DesignMatrix dm = build_design_matrix(blocks_r, n_rows, n_cols, n_terms, has_intercept,
                                        intercept_col, owned_num);
  const FamilySpec fam = parse_family_spec(family_r);

  std::vector<double> r_row_major;
  std::vector<int> piv0;
  if (want_se) {
    read_prediction_qr(r_mat_sexp, pivot_sexp, n_cols, r_row_major, piv0);
  }

  Rcpp::NumericVector fit_out(Rcpp::no_init(static_cast<R_xlen_t>(n_rows)));
  Rcpp::NumericVector se_out;
  if (want_se) {
    se_out = Rcpp::NumericVector(Rcpp::no_init(static_cast<R_xlen_t>(n_rows)));
  }

  SM_R_ERRORS_OR(kGlmOutOfMemory,
                 smkov::glm::predict_glm(dm, beta_r.begin(), off_ptr, fam, response_scale,
                                         want_se ? r_row_major.data() : nullptr,
                                         want_se ? piv0.data() : nullptr, rank, dispersion, threads,
                                         fit_out.begin(), want_se ? se_out.begin() : nullptr);)

  if (want_se) {
    return Rcpp::List::create(Rcpp::Named("fit") = fit_out, Rcpp::Named("se.fit") = se_out);
  }
  return fit_out;
}

// [[Rcpp::export(.sm_glm_predict_terms_cpp, rng = false)]]
SEXP sm_glm_predict_terms_cpp(const Rcpp::List& blocks_r, double n_rows_d, int n_cols, int n_terms,
                              bool has_intercept, int intercept_col,
                              const Rcpp::NumericVector& beta_r,
                              const Rcpp::NumericVector& col_means_r,
                              const Rcpp::IntegerVector& term_indices_r, SEXP r_mat_sexp,
                              SEXP pivot_sexp, int rank, double dispersion, bool want_se,
                              int threads) {
  const std::size_t n_rows = check_row_count(n_rows_d, std::numeric_limits<int>::max());
  check_prediction_coefficients(beta_r.size(), n_cols);
  if (col_means_r.size() != n_cols) {
    Rcpp::stop("GLM prediction column means must match the design columns.");
  }
  const auto terms_size = static_cast<std::size_t>(term_indices_r.size());
  if (terms_size > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      terms_size > static_cast<std::size_t>(R_XLEN_T_MAX) / n_rows) {
    Rcpp::stop("GLM prediction term matrix is too large. Select fewer rows or terms.");
  }
  const int n_sel = static_cast<int>(term_indices_r.size());

  std::vector<std::vector<double>> owned_num;
  owned_num.reserve(32);

  DesignMatrix dm = build_design_matrix(blocks_r, n_rows, n_cols, n_terms, has_intercept,
                                        intercept_col, owned_num);

  std::vector<double> r_row_major;
  std::vector<int> piv0;
  if (want_se) {
    read_prediction_qr(r_mat_sexp, pivot_sexp, n_cols, r_row_major, piv0);
  }

  Rcpp::NumericMatrix fit_out(static_cast<int>(n_rows), n_sel);
  Rcpp::NumericMatrix se_out;
  if (want_se) {
    se_out = Rcpp::NumericMatrix(static_cast<int>(n_rows), n_sel);
  }

  SM_R_ERRORS_OR(kGlmOutOfMemory,
                 smkov::glm::predict_terms_glm(
                     dm, beta_r.begin(), col_means_r.begin(), term_indices_r.begin(), n_sel,
                     want_se ? r_row_major.data() : nullptr, want_se ? piv0.data() : nullptr, rank,
                     dispersion, threads, fit_out.begin(), want_se ? se_out.begin() : nullptr);)

  if (want_se) {
    return Rcpp::List::create(Rcpp::Named("fit") = fit_out, Rcpp::Named("se.fit") = se_out);
  }
  return fit_out;
}

// [[Rcpp::export(.sm_glm_quantiles_cpp, rng = false)]]
Rcpp::List sm_glm_quantiles_cpp(const Rcpp::NumericVector& x, const Rcpp::NumericVector& probs,
                                int threads) {
  const std::size_t n = static_cast<std::size_t>(x.size());
  const int np = static_cast<int>(probs.size());
  double lo = 0.0;
  double hi = 0.0;
  Rcpp::NumericVector q_out(np);
  SM_R_ERRORS_OR(kGlmOutOfMemory, smkov::glm::exact_range_and_quantiles(
                                      x.begin(), n, np > 0 ? probs.begin() : nullptr, np, threads,
                                      lo, hi, np > 0 ? q_out.begin() : nullptr);)
  return Rcpp::List::create(Rcpp::Named("min") = lo, Rcpp::Named("max") = hi,
                            Rcpp::Named("quantiles") = q_out);
}

// [[Rcpp::export(.sm_glm_spline_basis, rng = false)]]
SEXP sm_glm_spline_basis(const Rcpp::NumericVector& x, std::vector<double> knots,
                         const Rcpp::NumericVector& bounds, int degree, bool natural,
                         bool intercept, bool has_outside, int threads) {
  const auto rows = static_cast<std::size_t>(x.size());
  if (!smkov::glm::can_evaluate_spline_degree(degree) || bounds.size() != 2 || rows == 0 ||
      rows > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    return R_NilValue;
  }
  try {
    const auto basis =
        smkov::glm::prepare_spline_basis(knots, bounds[0], bounds[1], degree, natural, intercept);
    Rcpp::NumericMatrix result(Rcpp::no_init(static_cast<int>(rows), basis.columns));
    smkov::glm::evaluate_spline_basis(basis, x.begin(), rows, has_outside, threads, result.begin());
    return result;
  } catch (const smkov::error&) {
    // Unusual formula bases use the binding's ordinary evaluation path.
    return R_NilValue;
  }
}

// [[Rcpp::export(.sm_glm_int_pow_cpp, rng = false)]]
Rcpp::NumericVector sm_glm_int_pow_cpp(const Rcpp::NumericVector& x, int exp, int threads) {
  const std::size_t n = static_cast<std::size_t>(x.size());
  Rcpp::NumericVector out(Rcpp::no_init(static_cast<R_xlen_t>(n)));
  smkov::glm::eval_int_power(x.begin(), n, exp, threads, out.begin());
  return out;
}

// [[Rcpp::export(.sm_glm_log_cpp, rng = false)]]
Rcpp::NumericVector sm_glm_log_cpp(const Rcpp::NumericVector& x, int threads) {
  const std::size_t n = static_cast<std::size_t>(x.size());
  Rcpp::NumericVector out(Rcpp::no_init(static_cast<R_xlen_t>(n)));
  smkov::glm::eval_log_vec(x.begin(), n, threads, out.begin());
  return out;
}

// Parse family/link strings into the core FamilySpec fields.
// [[Rcpp::export(.sm_glm_parse_family_cpp, rng = false)]]
Rcpp::List sm_glm_parse_family_cpp(std::string family_name, std::string link_name,
                                   std::string quasi_var_name, bool has_var_power,
                                   double var_power_in, bool has_theta, double theta_in,
                                   bool estimate_theta) {
  FamilySpec spec;
  SM_R_ERRORS_OR(kGlmOutOfMemory, spec = smkov::glm::parse_family_spec(
                                      family_name, link_name, quasi_var_name, has_var_power,
                                      var_power_in, has_theta, theta_in, estimate_theta);)
  return Rcpp::List::create(Rcpp::_["family_id"] = static_cast<int>(spec.family),
                            Rcpp::_["link_id"] = static_cast<int>(spec.link),
                            Rcpp::_["var_power"] = spec.var_power,
                            Rcpp::_["link_power"] = spec.link_power, Rcpp::_["theta"] = spec.theta,
                            Rcpp::_["estimate_theta"] = spec.estimate_theta,
                            Rcpp::_["quasi_var_kind"] = spec.quasi_var_kind);
}

// The kind and exponent of a link name, as the fit reads it.
// [[Rcpp::export(.sm_glm_parse_link, rng = false)]]
Rcpp::List sm_glm_parse_link(std::string link_name) {
  FamilySpec spec;
  SM_R_ERRORS(smkov::glm::parse_link_name(link_name, spec.link, spec.link_power);)
  return Rcpp::List::create(Rcpp::_["kind"] = smkov::glm::link_kind_name(spec.link),
                            Rcpp::_["power"] = spec.link_power);
}

// Detect exact 1-hot treatment coding in a contrast matrix; returns 1-based
// reference row index or 0 if general contrast coding is required.
// [[Rcpp::export(.sm_glm_classify_contrast_cpp, rng = false)]]
int sm_glm_classify_contrast_cpp(const Rcpp::NumericMatrix& mat) {
  const int ref0 = smkov::glm::classify_treatment_contrast(mat.begin(), mat.nrow(), mat.ncol());
  return ref0 >= 0 ? (ref0 + 1) : 0;
}

// [[Rcpp::export(.sm_glm_spline_polynomial, rng = false)]]
Rcpp::List sm_glm_spline_polynomial(std::vector<double> knots, Rcpp::NumericVector bounds,
                                    int degree, bool natural, bool intercept) {
  if (bounds.size() != 2) {
    Rcpp::stop("A fitted spline must contain two boundary knots.");
  }
  smkov::glm::SplinePolynomial spline;
  SM_R_ERRORS(spline = smkov::glm::spline_polynomial(knots, bounds[0], bounds[1], degree, natural,
                                                     intercept);)
  Rcpp::NumericVector pivots(spline.pieces.size());
  Rcpp::List coefficients(spline.pieces.size());
  for (std::size_t i = 0; i < spline.pieces.size(); ++i) {
    const auto& piece = spline.pieces[i];
    pivots[i] = piece.pivot;
    const auto rows = static_cast<int>(piece.coefficients.size() / spline.columns);
    Rcpp::NumericMatrix matrix(rows, spline.columns);
    for (int col = 0; col < spline.columns; ++col) {
      for (int row = 0; row < rows; ++row) {
        matrix(row, col) = piece.coefficients[static_cast<std::size_t>(row) * spline.columns + col];
      }
    }
    coefficients[i] = matrix;
  }
  return Rcpp::List::create(Rcpp::_["breaks"] = spline.breaks, Rcpp::_["pivots"] = pivots,
                            Rcpp::_["coefficients"] = coefficients);
}
