// Translates the tuples of the Python layer to the smkov::glm engine.

#include <smkov/glm/glm.h>
#include <smkov/glm/opencl.h>

#include <algorithm>
#include <numeric>

#include "python_support.h"

namespace smkov_python {
namespace {

namespace glm = smkov::glm;

// The design borrows the arrays of `columns` and `codes`, so it lives with them.
struct Design {
  std::vector<ArrayView<double>> columns;
  std::vector<ArrayView<std::int32_t>> codes;
  glm::DesignMatrix matrix;
};

template <class T>
const T* borrow(PyObject* object, std::size_t rows, std::vector<ArrayView<T>>& held,
                const char* name = "a GLM column") {
  held.emplace_back(object);
  if (held.back().size() != rows) {
    smkov::fail("Expected one value per observation for %s.", name);
  }
  return held.back().data();
}

std::vector<const double*> borrow_columns(PyObject* object, Design& design) {
  const TupleView arrays(object);
  std::vector<const double*> out;
  for (std::size_t i = 0; i < arrays.size(); ++i) {
    out.push_back(borrow(arrays[i], design.matrix.n_rows, design.columns));
  }
  return out;
}

std::vector<glm::InteractionPart> read_interaction_parts(PyObject* object, Design& design) {
  const TupleView items(object);
  std::vector<glm::InteractionPart> parts(items.size());
  for (std::size_t i = 0; i < items.size(); ++i) {
    const TupleView item(items[i]);
    if (is_none(item[0])) {
      parts[i].columns = borrow_columns(item[1], design);
      continue;
    }
    const TupleView factor(item[0]);
    parts[i].codes = borrow(factor[0], design.matrix.n_rows, design.codes);
    parts[i].n_levels = to_int(factor[1]);
    parts[i].ref_level = to_int(factor[2]);
  }
  return parts;
}

// (kind, first column, column count, term, columns, second columns, factors_or_parts),
// where factors holds zero, one or two (codes, levels, reference level), or for
// kInteraction holds unexpanded (factor or None, columns) parts.
glm::DesignBlock read_block(PyObject* object, Design& design) {
  const TupleView parts(object);
  glm::DesignBlock block;
  block.kind = static_cast<glm::BlockKind>(to_int(parts[0]));
  block.col_offset = to_int(parts[1]);
  block.n_cols = to_int(parts[2]);
  block.term_index = to_int(parts[3]);
  if (block.kind == glm::BlockKind::kInteraction) {
    block.interaction_parts = read_interaction_parts(parts[6], design);
    return block;
  }
  const TupleView factors(parts[6]);
  block.num_cols = borrow_columns(parts[4], design);
  block.num_cols_b = borrow_columns(parts[5], design);
  if (factors.size() > 0) {
    const TupleView factor(factors[0]);
    block.cat_codes = borrow(factor[0], design.matrix.n_rows, design.codes);
    block.n_levels = to_int(factor[1]);
    block.ref_level = to_int(factor[2]);
  }
  if (factors.size() > 1) {
    const TupleView factor(factors[1]);
    block.cat_codes_b = borrow(factor[0], design.matrix.n_rows, design.codes);
    block.n_levels_b = to_int(factor[1]);
    block.ref_level_b = to_int(factor[2]);
  }
  return block;
}

std::size_t read_rows(PyObject* object) {
  const std::size_t rows = PyLong_AsSize_t(object);
  if (rows == static_cast<std::size_t>(-1) && PyErr_Occurred() != nullptr) {
    throw PythonError{};
  }
  return rows;
}

// (rows, columns, terms, has intercept, blocks)
Design read_design(PyObject* object) {
  const TupleView parts(object);
  Design design;
  design.matrix.n_rows = read_rows(parts[0]);
  design.matrix.n_cols = to_int(parts[1]);
  design.matrix.n_terms = to_int(parts[2]);
  design.matrix.has_intercept = to_bool(parts[3]);
  design.matrix.intercept_col = design.matrix.has_intercept ? 0 : -1;
  const TupleView blocks(parts[4]);
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    design.matrix.blocks.push_back(read_block(blocks[i], design));
  }
  return design;
}

// (family, link, variance power or None, theta or None, estimate theta[, quasi variance])
glm::FamilySpec read_family(PyObject* object) {
  const TupleView parts(object);
  const bool has_power = !is_none(parts[2]);
  const bool has_theta = !is_none(parts[3]);
  const std::string quasi =
      parts.size() > 5 && !is_none(parts[5]) ? to_string(parts[5]) : "constant";
  return glm::parse_family_spec(to_string(parts[0]), to_string(parts[1]), quasi, has_power,
                                has_power ? to_double(parts[2]) : 0.0, has_theta,
                                has_theta ? to_double(parts[3]) : 1.0, to_bool(parts[4]));
}

// (max iterations, tolerance, threads, alpha, lambda, penalty factor or None, weight scaling)
glm::FitOptions read_options(PyObject* object) {
  const TupleView parts(object);
  glm::FitOptions options;
  options.maxit = to_int(parts[0]);
  options.epsilon = to_double(parts[1]);
  options.threads = to_int(parts[2]);
  options.alpha = to_double(parts[3]);
  options.lambda = to_double(parts[4]);
  if (!is_none(parts[5])) {
    options.penalty_factor = ArrayView<double>(parts[5]).copy();
  }
  options.scale_penalty_by_n = to_bool(parts[6]);
  return options;
}

// (device mode, device index or None, allow CPU fallback[, binary cache dir])
smkov::gpu::GlmGpuOptions read_device(PyObject* object) {
  const TupleView parts(object);
  smkov::gpu::GlmGpuOptions options;
  const std::string mode = to_string(parts[0]);
  options.mode = mode == "cpu"   ? smkov::gpu::GlmDeviceMode::kCpu
                 : mode == "gpu" ? smkov::gpu::GlmDeviceMode::kGpu
                                 : smkov::gpu::GlmDeviceMode::kAuto;
  if (!is_none(parts[1])) {
    options.device_index = to_int(parts[1]);
  }
  options.allow_cpu_fallback = to_bool(parts[2]);
  if (parts.size() >= 4 && !is_none(parts[3])) {
    options.binary_cache_dir = to_string(parts[3]);
  }
  return options;
}

const double* optional_rows(PyObject* object, Design& design, const char* name = "a GLM column") {
  return is_none(object) ? nullptr : borrow(object, design.matrix.n_rows, design.columns, name);
}

// (compression, keep fitted, rank tolerance or None, coefficient, eta and mean starts)
void read_fit_controls(PyObject* object, Design& design, glm::FitOptions& options) {
  const TupleView parts(object);
  options.compress = glm::parse_compress_mode(to_string(parts[0]));
  if (PyUnicode_Check(parts[1])) {
    if (to_string(parts[1]) != "auto")
      smkov::fail("`keep_fitted` must be True, False or 'auto'.");
    options.keep_fitted = design.matrix.n_rows <= glm::kKeepFittedAutoMaxRows;
  } else {
    options.keep_fitted = to_bool(parts[1]);
  }
  if (!is_none(parts[2]))
    options.rank_tol = to_double(parts[2]);
  if (!is_none(parts[3])) {
    const ArrayView<double> coefficients(parts[3]);
    if (coefficients.size() != static_cast<std::size_t>(design.matrix.n_cols))
      smkov::fail("`start` must have one value per design column (%d).", design.matrix.n_cols);
    options.start_beta = coefficients.copy();
  }
  options.etastart = optional_rows(parts[4], design, "`etastart`");
  options.mustart = optional_rows(parts[5], design, "`mustart`");
}

// What the standard errors of predictions need.
struct Uncertainty {
  bool known = false;
  std::vector<double> r_matrix;
  std::vector<int> pivot;
  int rank = 0;
  double dispersion = 1.0;

  const double* r_matrix_or_null() const {
    return known ? r_matrix.data() : nullptr;
  }
  const int* pivot_or_null() const {
    return known ? pivot.data() : nullptr;
  }
};

// None or (R matrix, pivot, rank, dispersion)
Uncertainty read_uncertainty(PyObject* object, std::size_t columns) {
  Uncertainty out;
  if (is_none(object)) {
    return out;
  }
  const TupleView parts(object);
  const TupleView order(parts[1]);
  out.known = true;
  out.r_matrix = ArrayView<double>(parts[0]).copy();
  for (std::size_t i = 0; i < order.size(); ++i) {
    out.pivot.push_back(to_int(order[i]));
  }
  if (out.r_matrix.size() != columns * columns || out.pivot.size() != columns) {
    smkov::fail("internal: the R matrix and pivot must match the design columns.");
  }
  out.rank = to_int(parts[2]);
  out.dispersion = to_double(parts[3]);
  return out;
}

Ref predictions_to_python(std::vector<double> fitted, std::vector<double> errors, bool has_errors) {
  Ref out(PyTuple_New(2));
  set_item(out.get(), 0, to_python(std::move(fitted)));
  set_item(out.get(), 1, has_errors ? to_python(std::move(errors)) : Ref(Py_NewRef(Py_None)));
  return out;
}

Ref fit_to_python(glm::FitResult fit, const smkov::gpu::GlmGpuReport& device) {
  Ref out(PyDict_New());
  set_entry(out, "pivot", make_tuple(fit.pivot.size(), [&](std::size_t i) {
              return Ref(PyLong_FromLong(fit.pivot[i]));
            }));
  set_entry(out, "coefficients", to_python(std::move(fit.coefficients)));
  set_entry(out, "column_means", to_python(std::move(fit.col_means)));
  set_entry(out, "observations", Ref(PyLong_FromSize_t(fit.n_obs_positive)));
  set_entry(out, "effective_rows", Ref(PyLong_FromSize_t(fit.n_effective_rows)));
  set_entry(out, "was_compressed", Ref(PyBool_FromLong(fit.was_compressed)));
  if (!fit.fitted_values.empty()) {
    set_entry(out, "linear_predictors", to_python(std::move(fit.linear_predictors)));
    set_entry(out, "fitted_values", to_python(std::move(fit.fitted_values)));
    set_entry(out, "working_weights", to_python(std::move(fit.working_weights)));
    set_entry(out, "working_residuals", to_python(std::move(fit.working_residuals)));
  }
  set_entry(out, "r_matrix", to_python(std::move(fit.r_mat)));
  set_entry(out, "rank", Ref(PyLong_FromLong(fit.rank)));
  set_entry(out, "iterations", Ref(PyLong_FromLong(fit.iter)));
  set_entry(out, "converged", Ref(PyBool_FromLong(fit.converged ? 1 : 0)));
  set_entry(out, "boundary", Ref(PyBool_FromLong(fit.boundary ? 1 : 0)));
  set_entry(out, "deviance", Ref(PyFloat_FromDouble(fit.deviance)));
  set_entry(out, "null_deviance", Ref(PyFloat_FromDouble(fit.null_deviance)));
  set_entry(out, "aic", Ref(PyFloat_FromDouble(fit.aic)));
  set_entry(out, "dispersion", Ref(PyFloat_FromDouble(fit.dispersion)));
  set_entry(out, "df_residual", Ref(PyFloat_FromDouble(fit.df_residual)));
  set_entry(out, "df_null", Ref(PyFloat_FromDouble(fit.df_null)));
  set_entry(out, "theta", Ref(PyFloat_FromDouble(fit.theta)));
  set_entry(out, "used_gpu", Ref(PyBool_FromLong(device.used_gpu ? 1 : 0)));
  set_entry(out, "fell_back_to_cpu", Ref(PyBool_FromLong(device.fell_back_to_cpu ? 1 : 0)));
  set_entry(out, "device", to_python(device.device_name));
  set_entry(out, "device_reason", to_python(device.reason));
  return out;
}

}  // namespace

// (design, response, weights or None, offset or None, family, options, device[, controls])
PyObject* fit_glm(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    Design design = read_design(parts[0]);
    const double* response = borrow(parts[1], design.matrix.n_rows, design.columns);
    const double* weights = optional_rows(parts[2], design);
    const double* offset = optional_rows(parts[3], design);
    const glm::FamilySpec family = read_family(parts[4]);
    glm::FitOptions options = read_options(parts[5]);
    const smkov::gpu::GlmGpuOptions device = read_device(parts[6]);
    if (parts.size() > 7)
      read_fit_controls(parts[7], design, options);

    glm::FitResult fit;
    smkov::gpu::GlmGpuReport report;
    {
      AllowThreads unlocked;
      options.check_interrupt = [&unlocked] { unlocked.check_signals(); };
      fit = smkov::gpu::fit_glm_device(design.matrix, response, weights, offset, family, options,
                                       device, &report);
    }
    return fit_to_python(std::move(fit), report);
  });
}

// (design, coefficients, offset or None, family, response scale, uncertainty,
// threads), where uncertainty is None or (R matrix, pivot, rank, dispersion).
// Returns (fit, standard errors or None).
PyObject* predict_glm(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    Design design = read_design(parts[0]);
    const std::size_t rows = design.matrix.n_rows;
    const std::size_t columns = static_cast<std::size_t>(design.matrix.n_cols);
    const ArrayView<double> coefficients(parts[1]);
    if (coefficients.size() != columns) {
      smkov::fail("internal: one coefficient per design column is required.");
    }
    const double* offset = optional_rows(parts[2], design);
    const glm::FamilySpec family = read_family(parts[3]);
    const bool response_scale = to_bool(parts[4]);
    const int threads = to_int(parts[6]);
    const Uncertainty uncertainty = read_uncertainty(parts[5], columns);
    std::vector<double> fitted(rows);
    std::vector<double> errors(uncertainty.known ? rows : 0);
    {
      AllowThreads unlocked;
      glm::predict_glm(design.matrix, coefficients.data(), offset, family, response_scale,
                       uncertainty.r_matrix_or_null(), uncertainty.pivot_or_null(),
                       uncertainty.rank, uncertainty.dispersion, threads, fitted.data(),
                       uncertainty.known ? errors.data() : nullptr);
    }
    return predictions_to_python(std::move(fitted), std::move(errors), uncertainty.known);
  });
}

// (design, coefficients, column means, uncertainty, threads), where uncertainty is as in
// predict_glm(). Returns (contributions, standard errors or None), with one row per term.
PyObject* predict_glm_terms(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const Design design = read_design(parts[0]);
    const std::size_t rows = design.matrix.n_rows;
    const std::size_t columns = static_cast<std::size_t>(design.matrix.n_cols);
    const ArrayView<double> coefficients(parts[1]);
    const ArrayView<double> means(parts[2]);
    if (coefficients.size() != columns || means.size() != columns) {
      smkov::fail("internal: one coefficient and one mean per design column are required.");
    }
    const Uncertainty uncertainty = read_uncertainty(parts[3], columns);
    const int threads = to_int(parts[4]);
    std::vector<int> terms(static_cast<std::size_t>(design.matrix.n_terms));
    std::iota(terms.begin(), terms.end(), 1);
    std::vector<double> fitted(rows * terms.size());
    std::vector<double> errors(uncertainty.known ? fitted.size() : 0);
    {
      AllowThreads unlocked;
      glm::predict_terms_glm(design.matrix, coefficients.data(), means.data(), terms.data(),
                             design.matrix.n_terms, uncertainty.r_matrix_or_null(),
                             uncertainty.pivot_or_null(), uncertainty.rank, uncertainty.dispersion,
                             threads, fitted.data(), uncertainty.known ? errors.data() : nullptr);
    }
    return predictions_to_python(std::move(fitted), std::move(errors), uncertainty.known);
  });
}

int read_spline_degree(PyObject* item) {
  const int degree = to_int(item);
  if (!glm::can_evaluate_spline_degree(degree)) {
    smkov::fail("A spline of degree %d is not supported. Use a lower degree.", degree);
  }
  return degree;
}

// (values, knots, lower boundary, upper boundary, degree, natural, threads).
// Returns the basis of a spline without a constant, one column after another.
PyObject* spline_basis(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const ArrayView<double> values(parts[0]);
    const double lower = to_double(parts[2]);
    const double upper = to_double(parts[3]);
    const int degree = read_spline_degree(parts[4]);
    const glm::SplineBasis basis = glm::prepare_spline_basis(
        ArrayView<double>(parts[1]).copy(), lower, upper, degree, to_bool(parts[5]), false);
    const bool has_outside =
        std::any_of(values.data(), values.data() + values.size(),
                    [lower, upper](double value) { return value < lower || value > upper; });
    std::vector<double> out(values.size() * static_cast<std::size_t>(basis.columns));
    glm::evaluate_spline_basis(basis, values.data(), values.size(), has_outside, to_int(parts[6]),
                               out.data());
    return to_python(std::move(out));
  });
}

// (knots, lower boundary, upper boundary, degree, natural).
// Returns (breaks, columns, pieces), where a piece is (pivot, coefficients by power and column).
PyObject* spline_polynomial(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    glm::SplinePolynomial polynomial = glm::spline_polynomial(
        ArrayView<double>(parts[0]).copy(), to_double(parts[1]), to_double(parts[2]),
        read_spline_degree(parts[3]), to_bool(parts[4]), false);
    Ref out(PyTuple_New(3));
    set_item(out.get(), 0, to_python(std::move(polynomial.breaks)));
    set_item(out.get(), 1, Ref(PyLong_FromLong(polynomial.columns)));
    set_item(out.get(), 2, make_tuple(polynomial.pieces.size(), [&](std::size_t i) {
               Ref piece(PyTuple_New(2));
               set_item(piece.get(), 0, Ref(PyFloat_FromDouble(polynomial.pieces[i].pivot)));
               set_item(piece.get(), 1, to_python(std::move(polynomial.pieces[i].coefficients)));
               return piece;
             }));
    return out;
  });
}

// (parts, rows, threads), where a part is (factor or None, columns).
// Returns the columns of the interaction, one after another.
PyObject* expand_interaction(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView arguments(args);
    Design held;
    held.matrix.n_rows = read_rows(arguments[1]);
    const std::vector<glm::InteractionPart> parts = read_interaction_parts(arguments[0], held);
    const auto width = static_cast<std::size_t>(glm::interaction_width(parts));
    std::vector<double> out(held.matrix.n_rows * width);
    glm::expand_interaction(parts, held.matrix.n_rows, nullptr, held.matrix.n_rows, out.data(),
                            to_int(arguments[2]));
    return to_python(std::move(out));
  });
}

PyObject* parse_link(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    glm::LinkKind link = glm::LinkKind::kIdentity;
    double power = 1.0;
    glm::parse_link_name(to_string(TupleView(args)[0]), link, power);
    Ref out(PyTuple_New(2));
    set_item(out.get(), 0, to_python(std::string(glm::link_kind_name(link))));
    set_item(out.get(), 1, Ref(PyFloat_FromDouble(power)));
    return out;
  });
}

}  // namespace smkov_python
