#include <smkov/cpu/builtin_kernels.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/rate_file.h>
#include <smkov/jit/jit.h>
#include <smkov/module/compiler_diagnostics.h>
#include <smkov/module/ir_cache.h>
#include <smkov/solve/gpu.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/xgboost.h>
#include <smkov/table/validation.h>
#include <smkov/xgboost/json.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "c_api_support.h"

SMKOV_DEFINE_BUILTIN_KERNELS()

namespace model = smkov::model;
namespace gpu = smkov::gpu;

struct smkov_v1_model {
  explicit smkov_v1_model(model::Model prepared) : value(std::move(prepared)) {}

  model::Model value;
};
struct smkov_v1_projection_plan {
  explicit smkov_v1_projection_plan(model::ProjectionPlan prepared) : value(std::move(prepared)) {}

  model::ProjectionPlan value;
};
struct smkov_v1_result {
  smkov_v1_result(model::Result solved, std::vector<model::ExecutionReport> reports)
      : value(std::move(solved)), execution(std::move(reports)) {}

  model::Result value;
  std::vector<model::ExecutionReport> execution;
};
struct smkov_v1_ir {
  smkov::ir::Graph graph;
  std::string last_error;
};
struct smkov_v1_compiled_fn {
  std::shared_ptr<smkov::jit::CompiledIr> mod;
  std::size_t data_count = 0;
  std::size_t param_count = 0;
};
struct smkov_v1_bound_fn {
  explicit smkov_v1_bound_fn(model::Function fn) : value(std::move(fn)) {}

  model::Function value;
};
struct smkov_v1_xgboost {
  std::shared_ptr<const smkov::xgboost::BuiltForest> forest;
};
struct smkov_v1_device_list {
  std::string cpu_name;
  std::vector<smkov::gpu::DeviceInfo> gpus;
};

namespace {

static_assert(std::is_same<int, int32_t>::value, "The C ABI requires 32-bit int dimensions.");
using smkov_c::Cancelled;
using smkov_c::check_array;
using smkov_c::invoke;
using smkov_c::report;

std::string name(const char* text, const char* context) {
  if (!text || !*text)
    smkov::fail("Missing %s name.", context);
  return text;
}

std::vector<std::string> names(const char* const* text, size_t count, const char* context) {
  check_array(text, count, context);
  std::vector<std::string> out;
  out.reserve(count);
  for (size_t i = 0; i < count; ++i)
    out.push_back(name(text[i], context));
  return out;
}

std::vector<double> values(smkov_v1_values in, const char* context) {
  check_array(in.values, in.count, context);
  return in.count ? std::vector<double>(in.values, in.values + in.count) : std::vector<double>{};
}

int32_t bound_eval_sentinel(void*, double, double, int32_t, double*) noexcept {
  return SMKOV_V1_ERROR;
}

model::Function function(smkov_v1_function in) {
  if (in.evaluate == &bound_eval_sentinel) {
    if (in.user == nullptr) {
      smkov::fail("Invalid bound function handle.");
    }
    return static_cast<const smkov_v1_bound_fn*>(in.user)->value;
  }
  if (!in.evaluate)
    return in.constant;
  return model::Function(
      [in](double t, double d, int i) {
        double value = std::numeric_limits<double>::quiet_NaN();
        if (in.evaluate(in.user, t, d, i, &value))
          smkov::fail("Model callback failed at individual %d.", i);
        return value;
      },
      in.axes);
}

model::Function weight(const smkov_v1_function* in) {
  return in ? function(*in) : model::Function(1);
}

bool flag(int32_t in, const char* context) {
  if (in != 0 && in != 1)
    smkov::fail("%s must be 0 or 1.", context);
  return in == 1;
}

smkov::plan::Limit limit(const smkov_v1_limit& in) {
  return {flag(in.set, "Limit set flag"), in.value};
}

model::SolveRequest solve_request(const smkov_v1_request& in) {
  model::SolveRequest out;
  out.grid = {in.horizon,
              in.steps_per_unit,
              in.record_every,
              limit(in.probability_limit),
              limit(in.intensity_limit),
              limit(in.payment_limit)};
  out.individuals = in.individuals;
  check_array(in.initial, in.initial_count, "initial states");
  for (size_t i = 0; i < in.initial_count; ++i) {
    const auto& x = in.initial[i];
    out.initial.push_back(
        {name(x.state, "initial state"), values(x.mass, "initial masses"),
         x.duration.count ? values(x.duration, "initial durations") : std::vector<double>{0}});
  }
  check_array(in.outputs, in.output_count, "outputs");
  if (in.output_count != 0)
    out.outputs.clear();
  for (size_t i = 0; i < in.output_count; ++i) {
    const auto& x = in.outputs[i];
    std::string id = name(x.name, "output");
    if (x.kind == SMKOV_V1_PROBABILITY && x.type >= SMKOV_V1_OCCUPANCY && x.type <= SMKOV_V1_FULL) {
      out.outputs.push_back(
          model::ProbabilityOutput{std::move(id), static_cast<smkov::plan::Output>(x.type)});
    } else if (x.kind == SMKOV_V1_CASHFLOW && x.type >= SMKOV_V1_RAW &&
               x.type <= SMKOV_V1_BY_KIND) {
      out.outputs.push_back(
          model::CashflowOutput{std::move(id), static_cast<model::ViewType>(x.type),
                                names(x.members, x.member_count, "view component"),
                                flag(x.cumulate, "Cumulate"), weight(x.weight)});
    } else {
      smkov::fail("Unknown output kind or type for '%s'.", id.c_str());
    }
  }
  return out;
}

model::Cashflows cashflow_request(const smkov_v1_request& in) {
  model::Cashflows out;
  check_array(in.cores, in.core_count, "payment cores");
  for (size_t i = 0; i < in.core_count; ++i) {
    const auto& x = in.cores[i];
    const std::string id = name(x.name, "cashflow core");
    if (!out.cores.emplace(id, function(x.amount)).second)
      smkov::fail("Duplicate cashflow core '%s'.", id.c_str());
  }
  check_array(in.cashflows, in.cashflow_count, "cashflow components");
  for (size_t i = 0; i < in.cashflow_count; ++i) {
    const auto& x = in.cashflows[i];
    const std::string id = name(x.name, "cashflow component");
    if (x.kind < SMKOV_V1_STATE_RATE || x.kind > SMKOV_V1_DURATION_EVENT) {
      smkov::fail("Unknown cashflow kind for '%s'.", id.c_str());
    }
    model::CashflowComponent component{id, static_cast<model::Kind>(x.kind), {}};
    check_array(x.payments, x.count, "payments");
    for (size_t j = 0; j < x.count; ++j) {
      const auto& p = x.payments[j];
      model::CashflowPayment payment{
          name(p.state, "payment state"), function(p.amount), values(p.event, "payment events"),
          p.shared_core ? name(p.shared_core, "cashflow core") : "", weight(p.weight)};
      if (x.kind == SMKOV_V1_TRANSITION_LUMP) {
        payment.where = model::Transition{std::get<std::string>(payment.where),
                                          name(p.target, "payment target")};
      }
      component.payments.push_back(std::move(payment));
    }
    out.components.push_back(std::move(component));
  }
  return out;
}

const model::OutputResult* output_at(const smkov_v1_result* result, size_t output) noexcept {
  return result && output < result->value.outputs.size() ? &result->value.outputs[output] : nullptr;
}

const model::ResultArray* array_at(const smkov_v1_result* result, size_t output,
                                   size_t array) noexcept {
  const auto* view = output_at(result, output);
  return view && array < view->arrays.size() ? &view->arrays[array] : nullptr;
}

smkov_v1_values borrow(const std::vector<double>& x) noexcept {
  return {x.data(), x.size()};
}

}  // namespace

int32_t smkov_v1_prepare(const char* const* states, size_t state_count,
                         const smkov_v1_transition* transitions, size_t transition_count,
                         smkov_v1_model** out, char* message, size_t message_size) {
  return invoke(out, message, message_size, [&] {
    auto state_names = names(states, state_count, "state");
    check_array(transitions, transition_count, "transitions");
    std::vector<model::Transition> edges;
    edges.reserve(transition_count);
    std::map<model::Transition, model::Function> intensities;
    for (size_t i = 0; i < transition_count; ++i) {
      const auto& x = transitions[i];
      model::Transition edge{name(x.from, "transition source"), name(x.to, "transition target")};
      intensities.emplace(edge, function(x.intensity));
      edges.push_back(std::move(edge));
    }
    return std::make_unique<smkov_v1_model>(
        model::Model(std::move(state_names), std::move(edges), std::move(intensities)));
  });
}

static gpu::SolveOptions device_options(const smkov_v1_execution_options& options) {
  gpu::SolveOptions out;
  if (options.device && !gpu::parse_device_mode(options.device, out)) {
    smkov::fail("Unknown device mode '%s'.", options.device);
  }
  if (options.precision && !gpu::parse_precision(options.precision, out.precision)) {
    smkov::fail("Unknown GPU precision '%s'. Use float64, mixed or float32.", options.precision);
  }
  out.device_index = smkov_c::device_index(options.device_index);
  if (options.max_chunk < 0) {
    smkov::fail("`max_chunk` must be non-negative.");
  }
  out.max_chunk_B = options.max_chunk;
  out.allow_cpu_fallback = !smkov_c::flag(options.require_device, "require_device");
  return out;
}

static int32_t run_request(const smkov_v1_model* model, const smkov_v1_request* request,
                           smkov_v1_values horizons, const smkov_v1_values* weights,
                           const smkov_v1_execution_options* options, smkov_v1_result** out,
                           char* message, size_t message_size,
                           const model::ProjectionPlan* plan = nullptr) {
  return invoke(out, message, message_size, [&] {
    if (!model || !request)
      smkov::fail("A prepared model and a solve request are required.");
    model::Execution execution{};
    if (request->threads < 0) {
      smkov::fail("`threads` must be non-negative (0 uses all available threads; got %d).",
                  static_cast<int>(request->threads));
    }
    execution.threads = request->threads == 0 ? smkov_v1_available_threads() : request->threads;
    execution.kernel_provider = smkov::runtime::builtin_kernel_provider;
    if (options && options->kernel && *options->kernel) {
      if (std::strcmp(options->kernel, "auto") == 0) {
        execution.kernel_mode = model::KernelMode::Auto;
      } else if (std::strcmp(options->kernel, "generic") == 0) {
        execution.kernel_mode = model::KernelMode::Generic;
      } else {
        smkov::fail("`kernel` must be \"auto\" or \"generic\", not \"%s\".", options->kernel);
      }
    }
    if (request->cancel) {
      execution.interrupt = [request] {
        if (request->cancel(request->cancel_user))
          throw Cancelled{"Solve cancelled."};
      };
      execution.interrupt();
    }
    auto inputs = solve_request(*request);
    inputs.horizons = values(horizons, "horizons");
    if (weights != nullptr) {
      inputs.aggregation = model::Aggregation{values(*weights, "weights")};
    }
    gpu::SolveReport gpu_report;
    std::vector<model::ExecutionReport> reports;
    if (options) {
      gpu::use_device(execution, device_options(*options), gpu_report);
      execution.sync_report =
          [&, sync = std::move(execution.sync_report)](model::ExecutionReport& out_rep) {
            if (sync)
              sync(out_rep);
            reports.push_back(out_rep);
          };
    }
    auto cashflows = cashflow_request(*request);
    auto solved = plan ? model::solve_prepared(*plan, model->value, inputs, cashflows, execution)
                       : model::solve(model->value, inputs, cashflows, execution);
    if (reports.empty()) {
      reports.push_back(solved.report);
    }
    return std::make_unique<smkov_v1_result>(std::move(solved), std::move(reports));
  });
}

int32_t smkov_v1_solve(const smkov_v1_model* model, const smkov_v1_request* request,
                       smkov_v1_result** out, char* message, size_t message_size) {
  return run_request(model, request, {}, nullptr, nullptr, out, message, message_size);
}

int32_t smkov_v1_solve_portfolio(const smkov_v1_model* model, const smkov_v1_request* request,
                                 smkov_v1_values horizons, smkov_v1_result** out, char* message,
                                 size_t message_size) {
  return run_request(model, request, horizons, nullptr, nullptr, out, message, message_size);
}

int32_t smkov_v1_solve_aggregate(const smkov_v1_model* model, const smkov_v1_request* request,
                                 smkov_v1_values horizons, smkov_v1_values weights,
                                 smkov_v1_result** out, char* message, size_t message_size) {
  return run_request(model, request, horizons, &weights, nullptr, out, message, message_size);
}

int32_t smkov_v1_solve_with_options(const smkov_v1_model* model, const smkov_v1_request* request,
                                    const smkov_v1_execution_options* options,
                                    smkov_v1_result** out, char* message, size_t message_size) {
  const smkov_v1_execution_options defaults{};
  const auto& opt = options ? *options : defaults;
  return run_request(model, request, opt.horizons, opt.weights, &opt, out, message, message_size);
}

int32_t smkov_v1_prepare_projection(const smkov_v1_model* model, const smkov_v1_request* request,
                                    smkov_v1_projection_plan** out, char* message,
                                    size_t message_size) {
  return invoke(out, message, message_size, [&] {
    if (!model || !request)
      smkov::fail("A prepared model and a solve request are required.");
    return std::make_unique<smkov_v1_projection_plan>(model::prepare_projection(
        model->value, solve_request(*request), cashflow_request(*request)));
  });
}

int32_t smkov_v1_solve_prepared(const smkov_v1_projection_plan* plan, const smkov_v1_model* model,
                                const smkov_v1_request* request,
                                const smkov_v1_execution_options* options, smkov_v1_result** out,
                                char* message, size_t message_size) {
  if (!plan) {
    if (out)
      *out = nullptr;
    report(message, message_size, "A projection plan is required.");
    return SMKOV_V1_ERROR;
  }
  const smkov_v1_execution_options defaults{};
  const auto& opt = options ? *options : defaults;
  return run_request(model, request, opt.horizons, opt.weights, &opt, out, message, message_size,
                     &plan->value);
}

void smkov_v1_free_projection_plan(smkov_v1_projection_plan* plan) {
  std::unique_ptr<smkov_v1_projection_plan> owner(plan);
}

int32_t smkov_v1_used_projection_plan(const smkov_v1_result* result) {
  return result && result->value.report.prepared_plan;
}

size_t smkov_v1_execution_count(const smkov_v1_result* result) {
  return result ? result->execution.size() : 0;
}

int32_t smkov_v1_get_execution(const smkov_v1_result* result, size_t batch,
                               smkov_v1_execution_report* out) {
  if (!out || batch >= smkov_v1_execution_count(result)) {
    return 0;
  }
  const auto& rep = result->execution[batch];
  *out = {rep.device.c_str(),
          rep.precision.c_str(),
          rep.device_name.c_str(),
          rep.fallback_reason.c_str(),
          rep.chunks,
          rep.kernel.c_str(),
          rep.row_groups};
  return 1;
}

smkov_v1_aggregation_info smkov_v1_aggregation(const smkov_v1_result* result) {
  if (!result || !result->value.aggregation) {
    return {};
  }
  const auto& aggregation = *result->value.aggregation;
  return {static_cast<size_t>(aggregation.individuals), static_cast<size_t>(aggregation.groups),
          aggregation.total_weight};
}

void smkov_v1_free_model(smkov_v1_model* model) {
  std::unique_ptr<smkov_v1_model> owner(model);
}
void smkov_v1_free_result(smkov_v1_result* result) {
  std::unique_ptr<smkov_v1_result> owner(result);
}

int32_t smkov_v1_compare_table(smkov_v1_values actual, smkov_v1_values reference, double tolerance,
                               smkov_v1_table_comparison* out, char* message, size_t message_size) {
  return invoke(message, message_size, [&] {
    if (!out)
      smkov::fail("A destination for the table comparison is required.");
    check_array(actual.values, actual.count, "table predictions");
    check_array(reference.values, reference.count, "model predictions");
    if (actual.count != reference.count)
      smkov::fail("Table and model predictions must have the same size.");
    const auto stats =
        smkov::table::compare(actual.values, reference.values, actual.count, tolerance);
    *out = {stats.worst,   stats.first_above,  stats.above, stats.max_abs,
            stats.max_rel, stats.max_combined, stats.rmse};
  });
}

int32_t smkov_v1_list_devices(smkov_v1_device_list** out, char* message, size_t message_size) {
  return invoke(out, message, message_size, [] {
    auto list = std::make_unique<smkov_v1_device_list>();
    list->cpu_name = std::string("CPU (") + smkov::gpu::cpu_isa_label() + ")";
    list->gpus = smkov::gpu::available_devices();
    auto& gpus = list->gpus;
    gpus.erase(std::remove_if(gpus.begin(), gpus.end(), [](const auto& d) { return !d.is_gpu(); }),
               gpus.end());
    return list;
  });
}

int32_t smkov_v1_available_threads() {
  return smkov::threading::max_threads();
}

size_t smkov_v1_device_count(const smkov_v1_device_list* list) {
  return list ? 1 + list->gpus.size() : 0;
}

int32_t smkov_v1_get_device(const smkov_v1_device_list* list, size_t position,
                            smkov_v1_device* out) {
  if (!out || position >= smkov_v1_device_count(list)) {
    return 0;
  }
  if (position == 0) {
    *out = {-1,
            list->cpu_name.c_str(),
            "host",
            "",
            static_cast<uint32_t>(smkov::threading::num_procs()),
            0,
            1,
            1,
            "",
            ""};
  } else {
    const auto& d = list->gpus[position - 1];
    *out = {d.index,
            d.name.c_str(),
            smkov::gpu::vendor_label(d.vendor),
            d.driver_version.c_str(),
            d.compute_units,
            d.global_mem_bytes,
            d.supports_fp64(),
            d.supports_fp32(),
            d.unavailable_reason.c_str(),
            d.fp32_unavailable_reason.c_str()};
  }
  return 1;
}

void smkov_v1_free_device_list(smkov_v1_device_list* list) {
  std::unique_ptr<smkov_v1_device_list> owner(list);
}

smkov_v1_result_info smkov_v1_info(const smkov_v1_result* result) {
  if (!result)
    return {};
  const auto& x = result->value;
  return {x.states.size(), x.outputs.size(), borrow(x.times), borrow(x.durations)};
}

const char* smkov_v1_state(const smkov_v1_result* result, size_t state) {
  return result && state < result->value.states.size() ? result->value.states[state].c_str()
                                                       : nullptr;
}

const char* smkov_v1_output_name(const smkov_v1_result* result, size_t output) {
  const auto* x = output_at(result, output);
  return x ? x->name.c_str() : nullptr;
}

size_t smkov_v1_array_count(const smkov_v1_result* result, size_t output) {
  const auto* x = output_at(result, output);
  return x ? x->arrays.size() : 0;
}

int32_t smkov_v1_get_array(const smkov_v1_result* result, size_t output, size_t array,
                           smkov_v1_array* out) {
  const auto* x = array_at(result, output, array);
  if (!out)
    return 0;
  *out = x ? smkov_v1_array{x->name.c_str(), x->dimensions.data(), x->dimensions.size(),
                            borrow(x->values)}
           : smkov_v1_array{};
  return x ? 1 : 0;
}

const char* smkov_v1_axis(const smkov_v1_result* result, size_t output, size_t array, size_t axis) {
  const auto* x = array_at(result, output, array);
  return x && axis < x->axes.size() ? x->axes[axis].c_str() : nullptr;
}

int32_t smkov_v1_ir_create(smkov_v1_ir** out, char* message, size_t message_size) {
  return invoke(out, message, message_size, [] { return std::make_unique<smkov_v1_ir>(); });
}

int32_t smkov_v1_ir_decode_rate(const char* bytes, size_t byte_count, smkov_v1_ir** out,
                                int32_t* out_node, char* message, size_t message_size) {
  if (out_node)
    *out_node = -1;
  return invoke(out, message, message_size, [&] {
    if (!bytes || byte_count == 0 || !out_node)
      smkov::fail("A rate file byte buffer and an output node destination are required.");
    auto rate = smkov::ir::decode_rate({bytes, byte_count});
    auto handle = std::make_unique<smkov_v1_ir>();
    handle->graph = std::move(rate.g);
    *out_node = rate.out.front();
    return handle;
  });
}

void smkov_v1_ir_free(smkov_v1_ir* ir) {
  std::unique_ptr<smkov_v1_ir> owner(ir);
}

static void set_ir_error(smkov_v1_ir* ir, const char* text) noexcept {
  if (!ir) {
    return;
  }
  try {
    ir->last_error = text ? text : "Unknown native IR error.";
  } catch (...) {
  }
}

const char* smkov_v1_ir_last_error(const smkov_v1_ir* ir) {
  return ir ? ir->last_error.c_str() : "An IR graph handle is required.";
}

int32_t smkov_v1_ir_const(smkov_v1_ir* ir, double value) {
  if (!ir) {
    return -1;
  }
  try {
    const int32_t id = ir->graph.add("const", {}, value);
    ir->last_error.clear();
    return id;
  } catch (const std::exception& e) {
    set_ir_error(ir, e.what());
    return -1;
  } catch (...) {
    set_ir_error(ir, "Unknown native IR error.");
    return -1;
  }
}

int32_t smkov_v1_ir_leaf(smkov_v1_ir* ir, const char* nm) {
  if (!ir) {
    return -1;
  }
  if (!nm || !*nm) {
    set_ir_error(ir, "Missing IR leaf name.");
    return -1;
  }
  try {
    const int32_t id = ir->graph.add("leaf", {}, smkov::ir::missing_value(), nm);
    ir->last_error.clear();
    return id;
  } catch (const std::exception& e) {
    set_ir_error(ir, e.what());
    return -1;
  } catch (...) {
    set_ir_error(ir, "Unknown native IR error.");
    return -1;
  }
}

int32_t smkov_v1_ir_ext(smkov_v1_ir* ir, const char* nm) {
  if (!ir) {
    return -1;
  }
  if (!nm || !*nm) {
    set_ir_error(ir, "Missing IR external parameter name.");
    return -1;
  }
  try {
    const int32_t id = ir->graph.add("ext", {}, smkov::ir::missing_value(), nm);
    ir->last_error.clear();
    return id;
  } catch (const std::exception& e) {
    set_ir_error(ir, e.what());
    return -1;
  } catch (...) {
    set_ir_error(ir, "Unknown native IR error.");
    return -1;
  }
}

int32_t smkov_v1_ir_op(smkov_v1_ir* ir, const char* op, const int32_t* args, size_t arg_count) {
  if (!ir) {
    return -1;
  }
  if (!op || !*op) {
    set_ir_error(ir, "Missing IR operator name.");
    return -1;
  }
  if (arg_count > 0 && !args) {
    set_ir_error(ir, "Missing IR operator argument array.");
    return -1;
  }
  try {
    std::vector<int> a;
    a.reserve(arg_count);
    for (size_t i = 0; i < arg_count; ++i) {
      a.push_back(args[i]);
    }
    const int32_t id = ir->graph.add(op, a);
    ir->last_error.clear();
    return id;
  } catch (const std::exception& e) {
    set_ir_error(ir, e.what());
    return -1;
  } catch (...) {
    set_ir_error(ir, "Unknown native IR error.");
    return -1;
  }
}

int32_t smkov_v1_ir_compile(const smkov_v1_ir* ir, int32_t out_node, const char* const* data_names,
                            size_t data_count, const char* const* param_names, size_t param_count,
                            int32_t allow_jit, smkov_v1_compiled_fn** out, char* message,
                            size_t message_size) {
  return invoke(out, message, message_size, [&] {
    if (!ir) {
      smkov::fail("An IR graph handle is required.");
    }
    if (out_node < 0 || out_node >= ir->graph.size()) {
      smkov::fail("IR output node %d is out of range.", out_node);
    }
    const auto dnames = names(data_names, data_count, "data column");
    const auto pnames = names(param_names, param_count, "parameter");
    const bool jit_ok = allow_jit != 0;
    const std::string key =
        smkov::runtime::ir_compile_cache_key(ir->graph, out_node, dnames, pnames, jit_ok);
    auto mod = smkov::runtime::compile_ir_cached(ir->graph, out_node, dnames, pnames, jit_ok,
                                                 smkov::jit::StageConfig{}, key);
    if (!mod || !mod->ok()) {
      smkov::fail("Failed to compile IR graph.");
    }
    auto handle = std::make_unique<smkov_v1_compiled_fn>();
    handle->mod = std::move(mod);
    handle->data_count = dnames.size();
    handle->param_count = pnames.size();
    return handle;
  });
}

void smkov_v1_compiled_fn_free(smkov_v1_compiled_fn* fn) {
  std::unique_ptr<smkov_v1_compiled_fn> owner(fn);
}

int32_t smkov_v1_compiled_fn_is_jit(const smkov_v1_compiled_fn* fn) {
  return (fn && fn->mod && fn->mod->is_jit()) ? 1 : 0;
}

int32_t smkov_v1_compiled_fn_eval_row(const smkov_v1_compiled_fn* fn, double time,
                                      const double* duration, int32_t count, const double* data,
                                      const double* const* params, const size_t* param_lengths,
                                      size_t param_count, double* out, char* message,
                                      size_t message_size) {
  try {
    if (!fn || !fn->mod || !fn->mod->ok()) {
      smkov::fail("A valid compiled IR function handle is required.");
    }
    if (count < 0) {
      smkov::fail("Duration count must be non-negative.");
    }
    if (count > 0 && (!duration || !out)) {
      smkov::fail("Duration and output arrays are required.");
    }
    if (fn->data_count > 0 && !data) {
      smkov::fail("Covariate data row is required.");
    }
    if (param_count != fn->param_count) {
      smkov::fail("Expected %llu parameter vectors, got %llu.",
                  static_cast<unsigned long long>(fn->param_count),
                  static_cast<unsigned long long>(param_count));
    }
    const auto par_block = smkov::runtime::pack_compiled_ir_params(
        fn->mod->is_jit(), params, param_lengths, param_count, fn->mod->bytecode());
    if (count > 0) {
      const double zero = 0.0;
      fn->mod->row_fn()(time, duration, count, data ? data : &zero, par_block.data(), out);
    }
    report(message, message_size, "");
    return SMKOV_V1_OK;
  } catch (const std::exception& e) {
    report(message, message_size, e.what());
  } catch (...) {
    report(message, message_size, "Unknown native error.");
  }
  return SMKOV_V1_ERROR;
}

int32_t smkov_v1_bind_ir(const smkov_v1_ir* ir, int32_t out_node, const char* const* data_names,
                         const double* const* data_cols, size_t data_count, int32_t individuals,
                         const char* const* param_names, const double* const* param_vals,
                         const size_t* param_lengths, size_t param_count, int32_t allow_jit,
                         smkov_v1_bound_fn** out, char* message, size_t message_size) {
  return invoke(out, message, message_size, [&] {
    if (!ir) {
      smkov::fail("An IR graph handle is required.");
    }
    const auto dnames = names(data_names, data_count, "data column");
    check_array(data_cols, data_count, "data columns");
    std::vector<const double*> dcols(data_cols, data_cols + data_count);
    const auto pnames = names(param_names, param_count, "parameter");
    check_array(param_vals, param_count, "parameter values");
    check_array(param_lengths, param_count, "parameter lengths");
    std::vector<std::vector<double>> pvals;
    pvals.reserve(param_count);
    for (size_t i = 0; i < param_count; ++i) {
      if (param_lengths[i] > 0 && !param_vals[i]) {
        smkov::fail("Missing parameter vector '%s'.", pnames[i].c_str());
      }
      pvals.emplace_back(param_vals[i], param_vals[i] + param_lengths[i]);
    }
    return std::make_unique<smkov_v1_bound_fn>(model::Function::from_ir(
        ir->graph, out_node, dnames, dcols, individuals, pnames, std::move(pvals), allow_jit != 0));
  });
}

int32_t smkov_v1_bind_native(smkov_v1_row_fn row_fn, smkov_v1_points_fn points_fn, const double* x,
                             size_t x_count, int32_t nx, const double* par, size_t par_count,
                             uint32_t axes, smkov_v1_bound_fn** out, char* message,
                             size_t message_size) {
  return invoke(out, message, message_size, [&] {
    if (!row_fn) {
      smkov::fail("A native row function pointer is required.");
    }
    check_array(x, x_count, "covariates");
    check_array(par, par_count, "parameters");
    auto x_copy = std::make_shared<std::vector<double>>(
        x_count > 0 ? std::vector<double>(x, x + x_count) : std::vector<double>{0.0});
    auto par_copy = std::make_shared<std::vector<double>>(par_count + smkov::runtime::kParGuardSize,
                                                          std::numeric_limits<double>::quiet_NaN());
    if (par_count > 0) {
      std::memcpy(par_copy->data(), par, par_count * sizeof(double));
    }
    struct OwnedBuffers {
      std::shared_ptr<std::vector<double>> x;
      std::shared_ptr<std::vector<double>> par;
    };
    auto keep = std::make_shared<OwnedBuffers>(OwnedBuffers{x_copy, par_copy});
    return std::make_unique<smkov_v1_bound_fn>(
        model::Function::native(row_fn, points_fn, x_copy->data(), x_copy->size(), nx,
                                par_copy->data(), par_copy->size(), axes, std::move(keep)));
  });
}

void smkov_v1_bound_fn_free(smkov_v1_bound_fn* fn) {
  std::unique_ptr<smkov_v1_bound_fn> owner(fn);
}

smkov_v1_function smkov_v1_bound_function(const smkov_v1_bound_fn* fn) {
  if (!fn) {
    return {0.0, 0u, nullptr, nullptr};
  }
  return {0.0, fn->value.axes, &bound_eval_sentinel, const_cast<smkov_v1_bound_fn*>(fn)};
}

int32_t smkov_v1_xgboost_read(const char* bytes, size_t byte_count, const char* const* features,
                              size_t feature_count, smkov_v1_xgboost** out, char* message,
                              size_t message_size) {
  return invoke(out, message, message_size, [&] {
    if (!bytes || byte_count == 0)
      smkov::fail("A saved XGBoost JSON model is required.");
    const auto saved = smkov::xgboost::read_saved_json({bytes, byte_count},
                                                       names(features, feature_count, "feature"));
    auto handle = std::make_unique<smkov_v1_xgboost>();
    handle->forest = std::make_shared<smkov::xgboost::BuiltForest>(smkov::xgboost::build_forest(
        saved.packed, saved.features, saved.base_score, saved.log_link, false));
    return handle;
  });
}

void smkov_v1_xgboost_free(smkov_v1_xgboost* model) {
  std::unique_ptr<smkov_v1_xgboost> owner(model);
}

size_t smkov_v1_xgboost_columns(const smkov_v1_xgboost* model) {
  return model ? model->forest->data_names.size() : 0;
}

const char* smkov_v1_xgboost_column(const smkov_v1_xgboost* model, size_t index) {
  return index < smkov_v1_xgboost_columns(model) ? model->forest->data_names[index].c_str()
                                                 : nullptr;
}

int32_t smkov_v1_bind_xgboost(const smkov_v1_xgboost* model, const double* const* columns,
                              size_t column_count, int32_t individuals, double baseline,
                              int32_t threads, smkov_v1_bound_fn** out, char* message,
                              size_t message_size) {
  return invoke(out, message, message_size, [&] {
    if (!model)
      smkov::fail("A fitted XGBoost model handle is required.");
    check_array(columns, column_count, "XGBoost covariates");
    const auto data = column_count ? std::vector<const double*>(columns, columns + column_count)
                                   : std::vector<const double*>{};
    return std::make_unique<smkov_v1_bound_fn>(
        model::bind_xgboost(model->forest, data, individuals, baseline, threads));
  });
}

const char* smkov_v1_jit_arch(void) {
  return smkov::jit::jit_arch();
}

const char* smkov_v1_simd_info(void) {
  static const std::string info = smkov::runtime::simd_info();
  return info.c_str();
}
