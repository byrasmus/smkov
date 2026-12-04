// Translates the tuples of the Python layer to the smkov::glm engine.

#include "smkov/glm.h"

#include "python_support.h"
#include "smkov/gpu/glm_opencl.h"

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
const T* borrow(PyObject* object, std::size_t rows, std::vector<ArrayView<T>>& held) {
  held.emplace_back(object);
  if (held.back().size() != rows) {
    smkov::fail("internal: a GLM column does not have one value per row.");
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

// (kind, first column, column count, term, columns, second columns, factors),
// where factors holds zero, one or two (codes, levels, reference level).
glm::DesignBlock read_block(PyObject* object, Design& design) {
  const TupleView parts(object);
  const TupleView factors(parts[6]);
  glm::DesignBlock block;
  block.kind = static_cast<glm::BlockKind>(to_int(parts[0]));
  block.col_offset = to_int(parts[1]);
  block.n_cols = to_int(parts[2]);
  block.term_index = to_int(parts[3]);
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

// (rows, columns, terms, has intercept, blocks)
Design read_design(PyObject* object) {
  const TupleView parts(object);
  const Py_ssize_t rows = PyLong_AsSsize_t(parts[0]);
  if (rows == -1 && PyErr_Occurred() != nullptr) {
    throw PythonError{};
  }
  Design design;
  design.matrix.n_rows = static_cast<std::size_t>(rows);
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

// (family, link, variance power or None, theta or None, estimate theta)
glm::FamilySpec read_family(PyObject* object) {
  const TupleView parts(object);
  const bool has_power = !is_none(parts[2]);
  const bool has_theta = !is_none(parts[3]);
  return glm::parse_family_spec(to_string(parts[0]), to_string(parts[1]), "constant", has_power,
                                has_power ? to_double(parts[2]) : 0.0, has_theta,
                                has_theta ? to_double(parts[3]) : 1.0, to_bool(parts[4]));
}

// (max iterations, tolerance, threads, alpha, lambda, penalty factor or None)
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
  return options;
}

// (device mode, device index or None, allow CPU fallback)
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
  return options;
}

const double* optional_rows(PyObject* object, Design& design) {
  return is_none(object) ? nullptr : borrow(object, design.matrix.n_rows, design.columns);
}

Ref fit_to_python(glm::FitResult fit, const smkov::gpu::GlmGpuReport& device) {
  Ref out(PyDict_New());
  set_entry(out, "pivot", make_tuple(fit.pivot.size(), [&](std::size_t i) {
              return Ref(PyLong_FromLong(fit.pivot[i]));
            }));
  set_entry(out, "coefficients", to_python(std::move(fit.coefficients)));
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
  set_entry(out, "device", to_python(device.device_name));
  set_entry(out, "device_reason", to_python(device.reason));
  return out;
}

}  // namespace

// (design, response, weights or None, offset or None, family, options, device)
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
    std::vector<double> r_matrix;
    std::vector<int> pivot;
    int rank = 0;
    double dispersion = 1.0;
    const bool want_errors = !is_none(parts[5]);
    if (want_errors) {
      const TupleView uncertainty(parts[5]);
      const TupleView order(uncertainty[1]);
      r_matrix = ArrayView<double>(uncertainty[0]).copy();
      for (std::size_t i = 0; i < order.size(); ++i) {
        pivot.push_back(to_int(order[i]));
      }
      if (r_matrix.size() != columns * columns || pivot.size() != columns) {
        smkov::fail("internal: the R matrix and pivot must match the design columns.");
      }
      rank = to_int(uncertainty[2]);
      dispersion = to_double(uncertainty[3]);
    }

    std::vector<double> fitted(rows);
    std::vector<double> errors(want_errors ? rows : 0);
    {
      AllowThreads unlocked;
      glm::predict_glm(design.matrix, coefficients.data(), offset, family, response_scale,
                       want_errors ? r_matrix.data() : nullptr,
                       want_errors ? pivot.data() : nullptr, rank, dispersion, threads,
                       fitted.data(), want_errors ? errors.data() : nullptr);
    }
    Ref out(PyTuple_New(2));
    set_item(out.get(), 0, to_python(std::move(fitted)));
    set_item(out.get(), 1, want_errors ? to_python(std::move(errors)) : Ref(Py_NewRef(Py_None)));
    return out;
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
