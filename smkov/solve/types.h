// The high-level C++ model, solve request, and result types.

#ifndef SMKOV_SOLVE_TYPES_H
#define SMKOV_SOLVE_TYPES_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver.h>
#include <smkov/ir/lowering.h>
#include <smkov/model/model.h>
#include <smkov/model/plan.h>
#include <smkov/solve/batch.h>
#include <smkov/solve/ir_function.h>
#include <smkov/solve/native_block.h>

#include <cmath>
#include <cstddef>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace smkov {
namespace report {

enum class Status { Ready, Limited, Unknown };

struct Classification {
  Status status;
  std::size_t first_limitation;
};

// Bindings supply facts about each leaf. They own the wording and shape of
// the result and any diagnostics specific to their host language.
template <class ReadStatus>
inline Classification classify(bool all_fused, std::size_t count, ReadStatus read_status) {
  Status overall = all_fused ? Status::Ready : Status::Limited;
  for (std::size_t leaf = 0; leaf < count; ++leaf) {
    const Status status = read_status(leaf);
    if (status == Status::Limited) {
      return {status, leaf};
    }
    if (status == Status::Unknown && overall == Status::Ready) {
      overall = status;
    }
  }
  return {overall, count};
}

}  // namespace report
}  // namespace smkov

namespace smkov {
namespace model {

namespace detail {

inline int axis_index(const std::string& name) {
  return name == "b" ? 0 : name == "n" ? 1 : 2;
}

}  // namespace detail

// A scalar, a native SIMD row function, a language-agnostic IR v2 graph, or a
// callback at time t, duration d and zero-based individual i, called one point
// or one block of points at a time.
struct Function {
  enum Axis : unsigned {
    time = kTimeAxis,
    duration = kDurationAxis,
    individual = kIndividualAxis,
    all = kAllAxes
  };
  using Evaluate = std::function<double(double t, double d, int i)>;
  // Writes the values at the points (t[j], d[j], individual[j]) to out[j] for j < count.
  // A host language with vectorised models evaluates many points per call this way.
  using EvaluateBlock = std::function<void(const double* t, const double* d, const int* individual,
                                           std::size_t count, double* out)>;

  struct NativeBinding {
    sm_row_fn row_fn = nullptr;
    sm_points_fn points_fn = nullptr;
    const double* x = nullptr;
    std::size_t x_len = 0;
    int nx = 0;
    const double* par = nullptr;
    std::size_t par_len = 0;
    std::vector<double> x_owned;
    std::vector<double> par_owned;
    std::shared_ptr<const void> owner;
    double scale = 1.0;
  };

  // Immutable parameter and covariate buffers shared across bindings, buckets and packed blocks.
  using SharedParam = std::shared_ptr<const std::vector<double>>;
  using SharedCovariates = std::shared_ptr<const std::vector<double>>;

  // An expression with the values of its data columns and parameters.
  struct IrBinding {
    std::shared_ptr<const IrFunction> function;
    SharedCovariates x_packed;
    std::vector<SharedParam> param_values;
  };

  // A sum of products of functions, each read on the grid of its own axes: a part of `d`
  // alone once per duration, not at every (individual, step, duration) point.
  using Terms = std::vector<std::vector<Function>>;

  double value;
  Evaluate evaluate;
  EvaluateBlock evaluate_block;
  std::shared_ptr<NativeBinding> native_binding;
  std::shared_ptr<IrBinding> ir_binding;
  std::shared_ptr<const Terms> terms;
  unsigned axes = 0;

  Function(double constant = 0) : value(constant) {}
  Function(Evaluate fn, unsigned depends_on = all)
      : value(0), evaluate(std::move(fn)), axes(depends_on) {
    if (!evaluate || (axes & ~all))
      fail("Invalid model function or function axes.");
  }

  static Function from_block(EvaluateBlock fn, unsigned depends_on = all) {
    if (!fn || (depends_on & ~all))
      fail("Invalid model function or function axes.");
    Function f(0.0);
    f.evaluate_block = std::move(fn);
    f.axes = depends_on;
    return f;
  }

  bool is_callback() const noexcept {
    return evaluate || evaluate_block;
  }

  bool is_constant() const noexcept {
    return !is_callback() && !native_binding && !ir_binding && !terms;
  }

  // The sum over `terms` of the product of each term's functions. A part is a constant, a
  // native function or an IR function (or, when `allow_callbacks` is true, a callback or
  // nested sum of products); its axes are those it reads.
  static Function sum_of_products(Terms terms, bool allow_callbacks = false) {
    if (terms.empty())
      fail("A sum of products needs at least one term.");
    Function f(0.0);
    for (const auto& term : terms) {
      if (term.empty())
        fail("Each term of a sum of products needs at least one function.");
      for (const Function& part : term) {
        if (!allow_callbacks && (part.is_callback() || part.terms))
          fail("The parts of a sum of products must be constants, native or IR functions.");
        f.axes |= part.axes;
      }
    }
    f.terms = std::make_shared<const Terms>(std::move(terms));
    return f;
  }

  static Function native(sm_row_fn row_fn, sm_points_fn points_fn, const double* x,
                         std::size_t x_len, int nx, const double* par, std::size_t par_len,
                         unsigned depends_on = all, std::shared_ptr<const void> owner = {}) {
    if (row_fn == nullptr || (depends_on & ~all) != 0 || nx < 0) {
      fail("Invalid native model function or axes.");
    }
    if (nx > 0 && (x == nullptr || x_len == 0)) {
      fail("Native model function with data columns requires a non-empty covariate buffer.");
    }
    Function f(0.0);
    auto nb = std::make_shared<NativeBinding>();
    nb->row_fn = row_fn;
    nb->points_fn = points_fn;
    nb->x = x;
    nb->x_len = x_len;
    nb->nx = nx;
    if (par != nullptr && par_len > 0) {
      nb->par = par;
      nb->par_len = par_len;
    } else {
      nb->par_owned.assign(smkov::runtime::kParGuardSize, std::numeric_limits<double>::quiet_NaN());
      nb->par = nb->par_owned.data();
      nb->par_len = nb->par_owned.size();
    }
    nb->owner = std::move(owner);
    f.native_binding = std::move(nb);
    f.axes = depends_on;
    return f;
  }

  template <class PointFn>
  static Function from_point(const double* x, std::size_t x_len, const double* par,
                             std::size_t par_len, unsigned depends_on = all) {
    const auto fns = smkov::point_functions<PointFn>();
    return native(fns.row, fns.points, x, x_len, PointFn::In::n_data, par, par_len, depends_on);
  }

  static Function from_ir(ir::Graph graph, int out, std::vector<std::string> data_names = {},
                          const std::vector<const double*>& data_cols = {}, int individuals = 0,
                          std::vector<std::string> param_names = {},
                          std::vector<std::vector<double>> param_values = {}, bool allow_jit = true,
                          bool split_axes = true) {
    return bind(std::make_shared<const IrFunction>(std::move(graph), out, std::move(data_names),
                                                   std::move(param_names), allow_jit, split_axes),
                data_cols, individuals, std::move(param_values));
  }

  // Give an expression its values. Binding the same expression again reuses its machine code.
  // A table may hold numbers that no lookup uses, such as an infinite last limit, so a frontend
  // that traces functions can allow non-finite parameters.
  static Function bind_shared(std::shared_ptr<const IrFunction> function, SharedCovariates x_packed,
                              int individuals, std::vector<SharedParam> param_values,
                              bool allow_non_finite_params = false) {
    if (function == nullptr) {
      fail("An IR function is required.");
    }
    const auto& data_names = function->data_names();
    const auto& param_names = function->param_names();
    if (param_names.size() != param_values.size()) {
      fail("IR param_names and param_values must have the same length.");
    }
    const std::size_t nx = data_names.size();
    if (nx > 0) {
      if (individuals < 1) {
        fail("IR function with data columns requires a positive individual count.");
      }
      if (!x_packed || x_packed->size() < static_cast<std::size_t>(individuals) * nx) {
        fail("IR function covariate buffer is shorter than individuals * nx.");
      }
    }
    for (std::size_t p = 0; p < param_values.size(); ++p) {
      if (!param_values[p]) {
        fail("Missing parameter vector '%s' for IR function.", param_names[p].c_str());
      }
      if (!allow_non_finite_params) {
        for (double v : *param_values[p]) {
          if (!std::isfinite(v)) {
            fail("Non-finite parameter value in '%s' for IR function.", param_names[p].c_str());
          }
        }
      }
    }
    auto irb = std::make_shared<IrBinding>();
    irb->x_packed = std::move(x_packed);
    irb->param_values = std::move(param_values);
    Function f(0.0);
    f.axes = function->axes();
    irb->function = std::move(function);
    f.ir_binding = std::move(irb);
    return f;
  }

  static SharedCovariates pack_ir_covariates(const std::vector<const double*>& data_cols,
                                             int individuals,
                                             int threads = threading::max_threads()) {
    const int nx = static_cast<int>(data_cols.size());
    if (nx == 0) {
      return nullptr;
    }
    auto packed = std::make_shared<std::vector<double>>(static_cast<std::size_t>(individuals) *
                                                        static_cast<std::size_t>(nx));
    const auto err = smkov::runtime::pack_covariates(data_cols.data(), nx, individuals, false,
                                                     packed->data(), threads);
    if (err != smkov::runtime::CovariateError::Ok) {
      fail("IR function covariates must be finite (no NA, NaN, or Inf).");
    }
    return packed;
  }

  static Function bind_shared(std::shared_ptr<const IrFunction> function,
                              const std::vector<const double*>& data_cols, int individuals,
                              std::vector<SharedParam> param_values,
                              bool allow_non_finite_params = false) {
    if (function == nullptr) {
      fail("An IR function is required.");
    }
    const auto& data_names = function->data_names();
    if (data_names.size() != data_cols.size()) {
      fail("IR data_names and data_cols must have the same length.");
    }
    if (!data_names.empty() && individuals < 1) {
      fail("IR function with data columns requires a positive individual count.");
    }
    for (std::size_t j = 0; j < data_cols.size(); ++j) {
      if (data_cols[j] == nullptr) {
        fail("Missing covariate column '%s' for IR function.", data_names[j].c_str());
      }
    }
    SharedCovariates x_packed = pack_ir_covariates(data_cols, individuals);
    return bind_shared(std::move(function), std::move(x_packed), individuals,
                       std::move(param_values), allow_non_finite_params);
  }

  static Function bind(std::shared_ptr<const IrFunction> function,
                       const std::vector<const double*>& data_cols, int individuals,
                       std::vector<std::vector<double>> param_values,
                       bool allow_non_finite_params = false) {
    std::vector<SharedParam> shared;
    shared.reserve(param_values.size());
    for (auto& v : param_values) {
      shared.push_back(std::make_shared<const std::vector<double>>(std::move(v)));
    }
    return bind_shared(std::move(function), data_cols, individuals, std::move(shared),
                       allow_non_finite_params);
  }
};

// Deduplicates packed covariate blocks shared across multiple IR functions of a solve.
class CovariatePackCache {
 public:
  Function::SharedCovariates get_or_pack(const std::vector<const double*>& cols, int individuals,
                                         int threads = threading::max_threads()) {
    if (cols.empty()) {
      return nullptr;
    }
    auto it = cache_.find(cols);
    if (it != cache_.end()) {
      return it->second;
    }
    Function::SharedCovariates shared = Function::pack_ir_covariates(cols, individuals, threads);
    cache_.emplace(cols, shared);
    return shared;
  }

 private:
  std::map<std::vector<const double*>, Function::SharedCovariates> cache_;
};

class Model {
 public:
  Model(std::vector<std::string> states, std::vector<Transition> transitions,
        std::map<Transition, Function> intensities)
      : space_(make_state_space(states, transitions)) {
    for (std::size_t i = 0; i < space_.from.size(); ++i) {
      const Transition edge{space_.states[space_.from[i]], space_.states[space_.to[i]]};
      const auto at = intensities.find(edge);
      if (at == intensities.end())
        fail("No intensity assigned to transition '%s -> %s'.", edge.from.c_str(), edge.to.c_str());
      intensities_.push_back(std::move(at->second));
      intensities.erase(at);
    }
    if (!intensities.empty()) {
      const Transition& edge = intensities.begin()->first;
      fail("Intensity assigned to undeclared transition '%s -> %s'.", edge.from.c_str(),
           edge.to.c_str());
    }
  }

  const StateSpace& state_space() const {
    return space_;
  }
  const Function& intensity(int transition) const {
    return intensities_.at(transition);
  }

 private:
  StateSpace space_;
  std::vector<Function> intensities_;
};

struct InitialState {
  std::string state;
  // scalar or one value per individual
  std::vector<double> mass{1.0};
  std::vector<double> duration{0.0};
};

struct CashflowPayment {
  std::variant<std::string, Transition> where;
  Function amount;
  std::vector<double> event;  // time or duration target, scalar or per individual
  std::string shared_core;
  Function weight{1.0};  // for a payment backed by a shared core
};

struct CashflowComponent {
  std::string name;
  Kind kind;
  std::vector<CashflowPayment> payments;
};

struct Cashflows {
  std::vector<CashflowComponent> components;
  std::map<std::string, Function> cores;
};

struct ProbabilityOutput {
  std::string name = "occupancy";
  plan::Output type = plan::OUTPUT_STATE;
};

struct CashflowOutput {
  std::string name;
  ViewType type = VIEW_TOTAL;
  std::vector<std::string> members;
  bool terminal = false;
  Function weight{1.0};
  std::vector<NamedColumn> columns{};  // the leaves of VIEW_TABLE
  bool frame = false;                  // also returned as a view frame (smkov/view_frame.h)
  std::vector<double> coeffs{};  // optional per-member coefficients for VIEW_GROUP (empty = 1)
};

inline CashflowOutput present_value(std::string name, double rate,
                                    std::vector<std::string> members = {}) {
  if (!std::isfinite(rate) || rate <= -1)
    fail("Present-value rate must be finite and greater than -1.");
  const double force = std::log1p(rate);
  const ViewType type = members.empty() ? VIEW_TOTAL : VIEW_GROUP;
  return {
      std::move(name), type, std::move(members), true,
      Function([force](double t, double, int) { return std::exp(-force * t); }, Function::time)};
}

using Output = std::variant<ProbabilityOutput, CashflowOutput>;

struct Aggregation {
  // Empty for unit weights, one weight for all, or one weight per individual.
  std::vector<double> weights;
  // Optional explicit grouping keys (used by frontends with dynamic/character columns).
  bool explicit_keys = false;
  std::vector<std::vector<double>> double_keys;
  std::vector<std::vector<int>> int_keys;
};

struct SolveRequest {
  std::vector<InitialState> initial;
  plan::GridInput grid;
  int individuals = 1;
  // Horizons of the individuals in units of time, whole numbers of steps, in place of
  // `grid.horizon`. Probabilities after a horizon are NaN and payments are zero.
  std::vector<double> horizons{};
  std::vector<Output> outputs{ProbabilityOutput{}};
  // Collapse equivalent rows before projection and retain one total column per output.
  std::optional<Aggregation> aggregation;
  // Require per-individual initial masses to sum to 1 (false when caller allows unnormalised mass).
  bool check_unit_mass = true;
};

// A function that a solver calls for each row of durations, as a device needs it.
struct RowFunction {
  sm_row_fn fn = nullptr;
  const double* par = nullptr;
  std::shared_ptr<const ir::Graph> graph;
  int out = -1;
  std::vector<std::string> data_names;     // the columns of a covariate row
  std::map<std::string, int> par_offsets;  // the first element of each parameter in `par`
  std::map<std::string, int> par_lengths;  // the runtime length of each parameter in `par`
  std::size_t par_len = 0;
  ir::StageConfig stage;
  int par_head_base = 0;  // of a staged function: 0 in compiled modules, 1 in bytecode
};

// Summary of one solved batch/bucket, passed to `Execution::on_progress` and
// retained in `ExecutionReport::batches`.
struct ProgressEvent {
  int batch = 0;           // 1-based batch index
  int total_batches = 0;
  int individuals_done = 0;
  int individuals_total = 0;
  double batch_seconds = 0.0;
  double elapsed_seconds = 0.0;
  double eta_seconds = 0.0;
  std::string kernel;
  std::string device;
};

// Summary of how a solve executed (device, kernel, fallback, and shared row groups).
struct ExecutionReport {
  std::string kernel = "compiled";  // "compiled", "gpu", or "mixed"
  std::string device = "cpu";       // "cpu", "gpu-1d", "gpu-2d-coop", "gpu-cohort", or "mixed"
  std::string device_name;
  std::string precision = "float64";
  std::string fallback_reason;
  int chunks = 1;
  int row_groups = 0;  // number of shared IR row groups formed (CPU or GPU)
  bool prepared_plan = false;
  std::vector<ProgressEvent> batches;
};

// Runs solve_whole() with a number of threads and returns the milliseconds it took.
using RunOnCpu = std::function<double(int threads)>;

struct Execution {
  int threads = smkov::threading::max_threads();
  std::function<void()> interrupt;  // called on the calling thread, may throw
  bool group = true;
  bool prefer_gpu = false;
  int batch_size = 2000;  // maximum individuals per solve bucket on CPU
  // Solves the prepared solver in place of solve_whole(), for example on a GPU
  // (smkov/solve/gpu.h).
  std::function<void(Solver&, const std::vector<RowFunction>&, const RunOnCpu&)> device;
  // Optional hook called after `device` completes to copy device report fields.
  std::function<void(ExecutionReport&)> sync_report;
  // Optional callback invoked at every recording time r = 0..intervals with the live Solver state
  // and the subset of individual indices in this batch (or nullptr for all individuals).
  // Forces step-by-step CPU execution with density maintained.
  std::function<void(int r, const Solver&, const std::vector<int>* rows)> on_record;
  // Optional callback invoked on the calling thread after each solved batch/bucket completes.
  std::function<void(const ProgressEvent&)> on_progress;
  // Base index used when reporting an individual in error messages (0 for C++/Python/C, 1 for R).
  int index_base = 0;

  Execution() = default;
  Execution(int threads_in, std::function<void()> interrupt_in = {})
      : threads(threads_in), interrupt(std::move(interrupt_in)) {}
};

struct ResultArray {
  std::string name;
  std::vector<std::string> axes;
  std::vector<int> dimensions;
  std::vector<double> values;  // column-major, first axis fastest
};

struct OutputResult {
  std::string name;
  std::vector<ResultArray> arrays;
};

struct AggregationSummary {
  int individuals;
  int groups;
  double total_weight;
};

struct BucketDescription {
  int individuals = 0;
  std::vector<std::string> initial_states;
  int min_steps = 0;
  int max_steps = 0;
  bool uniform_horizon = true;
};

struct Result {
  std::vector<std::string> states;
  std::vector<double> times;
  std::vector<double> durations;  // regular duration cell midpoints, when recorded
  std::vector<OutputResult> outputs;
  std::optional<AggregationSummary> aggregation;
  std::vector<BucketDescription> buckets;
  ExecutionReport report;

  const OutputResult& at(const std::string& name) const {
    for (const auto& output : outputs)
      if (output.name == name)
        return output;
    fail("Unknown output '%s'.", name.c_str());
  }
};

struct OutputDescription {
  std::string name;
  bool is_probability = false;
  int probability_type = -1;
  bool terminal = false;
  std::vector<std::string> leaves;
  double bytes = 0.0;
};

struct SolveDescription {
  int individuals = 0;
  std::vector<std::string> states;
  int point_states = 0;
  int steps = 0;
  int steps_per_unit = 0;
  int record_every = 1;
  int intervals = 0;
  int duration_cells = 0;
  bool has_tail = false;
  int batches = 1;
  std::vector<double> times;
  std::vector<OutputDescription> outputs;
  std::vector<BucketDescription> buckets;
};

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_SOLVE_TYPES_H
