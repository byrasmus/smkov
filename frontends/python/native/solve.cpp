// Translates the tuples of the Python layer to smkov::model::solve().

#include <smkov/base/row_major.h>
#include <smkov/ir/rate_file.h>
#include <smkov/ir/rate_network.h>
#include <smkov/solve/gpu.h>
#include <smkov/solve/solve.h>

#include <optional>

#include "python_support.h"

namespace smkov_python {
namespace {

namespace model = smkov::model;

// ((op, (argument, ...), constant, leaf name or None), ...)
smkov::ir::Graph read_graph(PyObject* object) {
  const TupleView nodes(object);
  smkov::ir::Graph graph;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const TupleView node(nodes[i]);
    const std::string op = to_string(node[0]);
    const TupleView arguments(node[1]);
    std::vector<int> ids;
    ids.reserve(arguments.size());
    for (std::size_t j = 0; j < arguments.size(); ++j) {
      ids.push_back(to_int(arguments[j]));
    }
    const std::string name = is_none(node[3]) ? "" : to_string(node[3]);
    const double value = is_none(node[2]) ? smkov::ir::missing_value() : to_double(node[2]);
    if (graph.add(op, ids, value, name.empty() ? nullptr : name.c_str()) != static_cast<int>(i)) {
      smkov::fail("internal: the IR node list contains a duplicate at %d.", static_cast<int>(i));
    }
  }
  return graph;
}

constexpr const char* kFunctionCapsule = "smkov.IrFunction";
using FunctionHandle = std::shared_ptr<const model::IrFunction>;

// The exception that a Python callback raised while the engine ran without the interpreter
// lock. The solve raises it again once it holds the lock.
thread_local PyObject* pending_callback_error = nullptr;

void restore_callback_error() {
  if (pending_callback_error != nullptr) {
    PyErr_SetRaisedException(pending_callback_error);
    pending_callback_error = nullptr;
  } else if (!PyErr_Occurred()) {
    PyErr_SetString(PyExc_RuntimeError, "internal: a model callback failed without an error.");
  }
}

// ("callback", evaluate, axes): evaluate(t, d, individual, out) gets read-only memoryviews of
// float64 times and durations and int32 individuals, and fills the writable float64 `out`.
// The tuple, and so `evaluate`, lives as long as the solve that reads it.
model::Function read_callback(const TupleView& parts) {
  PyObject* evaluate = parts[1];
  if (!PyCallable_Check(evaluate)) {
    smkov::fail("internal: a model callback is not callable.");
  }
  const int axes = to_int(parts[2]);
  return model::Function::from_block(
      [evaluate](const double* t, const double* d, const int* individual, std::size_t count,
                 double* out) {
        const PyGILState_STATE state = PyGILState_Ensure();
        bool failed = false;
        try {
          const auto view = [count](const void* data, std::size_t width, int flags) {
            return Ref(PyMemoryView_FromMemory(static_cast<char*>(const_cast<void*>(data)),
                                               static_cast<Py_ssize_t>(count * width), flags));
          };
          const Ref t_view = view(t, sizeof(double), PyBUF_READ);
          const Ref d_view = view(d, sizeof(double), PyBUF_READ);
          const Ref individual_view = view(individual, sizeof(int), PyBUF_READ);
          const Ref out_view = view(out, sizeof(double), PyBUF_WRITE);
          const Ref result(PyObject_CallFunctionObjArgs(evaluate, t_view.get(), d_view.get(),
                                                        individual_view.get(), out_view.get(),
                                                        nullptr));
        } catch (const PythonError&) {
          failed = true;
          Py_XDECREF(pending_callback_error);
          pending_callback_error = PyErr_GetRaisedException();
        }
        PyGILState_Release(state);
        if (failed) {
          throw PythonError{};
        }
      },
      static_cast<unsigned>(axes));
}

using ParamKey = std::pair<const double*, std::size_t>;
struct BindingCache {
  std::map<ParamKey, model::Function::SharedParam> params;
  model::CovariatePackCache covariates;
};

model::Function::SharedParam cached_param(const ArrayView<double>& view, BindingCache& cache) {
  const ParamKey key{view.data(), view.size()};
  auto it = cache.params.find(key);
  if (it != cache.params.end()) {
    return it->second;
  }
  auto sp = std::make_shared<const std::vector<double>>(view.copy());
  cache.params.emplace(key, sp);
  return sp;
}

// A number, (function handle, data columns, parameter vectors) in the order of its names,
// a forest, or a callback.
model::Function read_function(PyObject* object, int individuals, BindingCache& cache) {
  if (!PyTuple_Check(object)) {
    return model::Function(to_double(object));
  }
  const TupleView parts(object);
  if (PyCapsule_IsValid(parts[0], kXgboostCapsule))
    return read_xgboost_binding(object, individuals);
  if (PyUnicode_Check(parts[0])) {
    const std::string kind = to_string(parts[0]);
    if (kind == "native" || kind == "split")
      return read_native_binding(object, individuals);
    if (kind != "callback") {
      smkov::fail("internal: unknown model function kind.");
    }
    return read_callback(parts);
  }
  auto* handle = static_cast<FunctionHandle*>(PyCapsule_GetPointer(parts[0], kFunctionCapsule));
  if (handle == nullptr) {
    throw PythonError{};
  }
  const auto& names = (*handle)->data_names();
  const TupleView data(parts[1]);
  std::vector<ArrayView<double>> arrays;
  std::vector<const double*> columns;
  for (std::size_t i = 0; i < data.size(); ++i) {
    arrays.emplace_back(data[i]);
    if (arrays.back().size() != static_cast<std::size_t>(individuals)) {
      smkov::fail("internal: data column '%s' does not have one value per individual.",
                  i < names.size() ? names[i].c_str() : "");
    }
    columns.push_back(arrays.back().data());
  }
  const TupleView parameters(parts[2]);
  std::vector<model::Function::SharedParam> values;
  values.reserve(parameters.size());
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    values.push_back(cached_param(ArrayView<double>(parameters[i]), cache));
  }
  auto x_packed = cache.covariates.get_or_pack(columns, individuals);
  return model::Function::bind_shared(*handle, std::move(x_packed), individuals, std::move(values),
                                      true);
}

std::vector<std::string> read_names(PyObject* object) {
  const TupleView names(object);
  std::vector<std::string> out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    out.push_back(to_string(names[i]));
  }
  return out;
}

// (states, ((from, to, intensity), ...))
model::Model read_model(PyObject* object, int individuals, BindingCache& cache) {
  const TupleView parts(object);
  const TupleView transitions(parts[1]);
  std::vector<model::Transition> edges;
  std::map<model::Transition, model::Function> intensities;
  for (std::size_t i = 0; i < transitions.size(); ++i) {
    const TupleView transition(transitions[i]);
    const model::Transition edge{to_string(transition[0]), to_string(transition[1])};
    edges.push_back(edge);
    intensities.emplace(edge, read_function(transition[2], individuals, cache));
  }
  return model::Model(read_names(parts[0]), std::move(edges), std::move(intensities));
}

smkov::plan::Limit read_limit(PyObject* object) {
  smkov::plan::Limit limit;
  if (!is_none(object)) {
    limit.set = true;
    limit.value = to_double(object);
  }
  return limit;
}

// (steps, steps_per_unit, record_every, probability, intensity, payment limit)
smkov::plan::GridInput read_grid(PyObject* object) {
  const TupleView parts(object);
  smkov::plan::GridInput grid;
  grid.steps = to_int(parts[0]);
  grid.steps_per_unit = to_int(parts[1]);
  grid.record_every = to_int(parts[2]);
  grid.probability = read_limit(parts[3]);
  grid.intensity = read_limit(parts[4]);
  grid.payment = read_limit(parts[5]);
  return grid;
}

// ((state, masses, durations), ...)
std::vector<model::InitialState> read_initial(PyObject* object) {
  const TupleView entries(object);
  std::vector<model::InitialState> out;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const TupleView entry(entries[i]);
    out.push_back({to_string(entry[0]), ArrayView<double>(entry[1]).copy(),
                   ArrayView<double>(entry[2]).copy()});
  }
  return out;
}

// (state, target or None, amount, event values or None, core or None, weight)
model::CashflowPayment read_payment(PyObject* object, int individuals, BindingCache& cache) {
  const TupleView parts(object);
  model::CashflowPayment payment;
  if (is_none(parts[1])) {
    payment.where = to_string(parts[0]);
  } else {
    payment.where = model::Transition{to_string(parts[0]), to_string(parts[1])};
  }
  payment.amount = read_function(parts[2], individuals, cache);
  if (!is_none(parts[3])) {
    payment.event = ArrayView<double>(parts[3]).copy();
  }
  if (!is_none(parts[4])) {
    payment.shared_core = to_string(parts[4]);
  }
  payment.weight = read_function(parts[5], individuals, cache);
  return payment;
}

// (((name, kind, payments), ...), ((name, core), ...))
model::Cashflows read_cashflows(PyObject* object, int individuals, BindingCache& cache) {
  const TupleView parts(object);
  const TupleView components(parts[0]);
  const TupleView cores(parts[1]);
  model::Cashflows out;
  for (std::size_t i = 0; i < components.size(); ++i) {
    const TupleView component(components[i]);
    const TupleView payments(component[2]);
    const int kind = to_int(component[1]);
    if (kind < model::STATE_RATE || kind > model::DURATION_EVENT) {
      smkov::fail("internal: unknown cashflow kind %d.", kind);
    }
    model::CashflowComponent entry{to_string(component[0]), static_cast<model::Kind>(kind), {}};
    for (std::size_t j = 0; j < payments.size(); ++j) {
      entry.payments.push_back(read_payment(payments[j], individuals, cache));
    }
    out.components.push_back(std::move(entry));
  }
  for (std::size_t i = 0; i < cores.size(); ++i) {
    const TupleView core(cores[i]);
    out.cores.emplace(to_string(core[0]), read_function(core[1], individuals, cache));
  }
  return out;
}

// (probability type or None, ((name, view type, members, terminal, weight), ...))
std::vector<model::Output> read_outputs(PyObject* object, int individuals, BindingCache& cache) {
  const TupleView parts(object);
  const TupleView views(parts[1]);
  std::vector<model::Output> out;
  if (!is_none(parts[0])) {
    const int type = to_int(parts[0]);
    if (type < smkov::plan::OUTPUT_STATE || type > smkov::plan::OUTPUT_FULL) {
      smkov::fail("internal: unknown probability output type %d.", type);
    }
    out.push_back(model::ProbabilityOutput{"probability", static_cast<smkov::plan::Output>(type)});
  }
  for (std::size_t i = 0; i < views.size(); ++i) {
    const TupleView view(views[i]);
    const int type = to_int(view[1]);
    if (type < model::VIEW_RAW_ALL || type > model::VIEW_BY_KIND) {
      smkov::fail("internal: unknown cashflow view type %d.", type);
    }
    model::CashflowOutput output;
    // A prefix keeps a view called "probability" apart from the output above.
    output.name = "view:" + to_string(view[0]);
    output.type = static_cast<model::ViewType>(type);
    output.members = read_names(view[2]);
    output.terminal = to_bool(view[3]);
    output.weight = read_function(view[4], individuals, cache);
    out.push_back(std::move(output));
  }
  return out;
}

struct PreparedArray {
  std::string name;
  std::vector<int> dimensions;
  std::vector<double> col_values;
  std::shared_ptr<double> row_values;
  std::size_t row_size = 0;
};

struct PreparedResult {
  std::vector<std::string> states;
  std::vector<std::vector<PreparedArray>> outputs;
  model::ExecutionReport report;
};

// Prepare output arrays without the GIL held: when row_major is requested,
// transpose each array in turn and release its column-major buffer immediately
// so peak RAM stays ~1x instead of holding both full layouts at once.
PreparedResult prepare_result(model::Result&& result, int threads, bool row_major) {
  PreparedResult out;
  out.states = std::move(result.states);
  out.report = std::move(result.report);
  out.outputs.reserve(result.outputs.size());
  for (auto& output : result.outputs) {
    std::vector<PreparedArray> prepared_arrays;
    prepared_arrays.reserve(output.arrays.size());
    for (auto& array : output.arrays) {
      PreparedArray item;
      item.name = std::move(array.name);
      item.dimensions = std::move(array.dimensions);
      const std::size_t size = array.values.size();
      if (!row_major || item.dimensions.size() < 2) {
        item.col_values = std::move(array.values);
      } else {
        // Left uninitialised so copying threads are the first to touch the memory.
        std::shared_ptr<double> values(new double[size], std::default_delete<double[]>());
        smkov::to_row_major(array.values.data(), item.dimensions, values.get(), threads);
        std::vector<double>{}.swap(array.values);
        item.row_values = std::move(values);
        item.row_size = size;
      }
      prepared_arrays.push_back(std::move(item));
    }
    out.outputs.push_back(std::move(prepared_arrays));
  }
  return out;
}

Ref array_to_python(PreparedArray& array) {
  Ref out(PyTuple_New(3));
  set_item(out.get(), 0, to_python(array.name));
  set_item(out.get(), 1, make_tuple(array.dimensions.size(), [&](std::size_t axis) {
             return Ref(PyLong_FromLong(array.dimensions[axis]));
           }));
  Ref values = array.row_values ? to_python(std::move(array.row_values), array.row_size)
                                : to_python(std::move(array.col_values));
  set_item(out.get(), 2, std::move(values));
  return out;
}

// (states, ((array name, dimensions, values), ...) for each output,
// why a GPU that started the solve did not finish it, execution report tuple)
Ref result_to_python(PreparedResult result, Ref gpu_failure) {
  Ref out(PyTuple_New(4));
  set_item(out.get(), 2, std::move(gpu_failure));
  set_item(out.get(), 0, make_tuple(result.states.size(), [&](std::size_t state) {
             return to_python(result.states[state]);
           }));
  set_item(out.get(), 1, make_tuple(result.outputs.size(), [&](std::size_t output) {
             auto& arrays = result.outputs[output];
             return make_tuple(arrays.size(),
                               [&](std::size_t i) { return array_to_python(arrays[i]); });
           }));
  const auto& rep = result.report;
  Ref batches = make_tuple(rep.batches.size(), [&](std::size_t i) {
    const auto& ev = rep.batches[i];
    return Ref(Py_BuildValue("(iiiidddss)", ev.batch, ev.total_batches, ev.individuals_done,
                             ev.individuals_total, ev.batch_seconds, ev.elapsed_seconds,
                             ev.eta_seconds, ev.kernel.c_str(), ev.device.c_str()));
  });
  Ref exec_report(Py_BuildValue("(sssssiiOO)", rep.kernel.c_str(), rep.device.c_str(),
                                rep.device_name.c_str(), rep.precision.c_str(),
                                rep.fallback_reason.c_str(), rep.chunks, rep.row_groups,
                                rep.prepared_plan ? Py_True : Py_False, batches.get()));
  set_item(out.get(), 3, std::move(exec_report));
  return out;
}

// (mode, index or None, precision, maximum chunk size, allow CPU fallback)
smkov::gpu::SolveOptions read_device(PyObject* object) {
  const TupleView parts(object);
  const std::string mode = to_string(parts[0]);
  smkov::gpu::SolveOptions options;
  if (!smkov::gpu::parse_device_mode(mode, options)) {
    smkov::fail("internal: unknown device '%s'.", mode.c_str());
  }
  if (!is_none(parts[1])) {
    options.device_index = to_int(parts[1]);
  }
  const std::string precision = to_string(parts[2]);
  if (!smkov::gpu::parse_precision(precision, options.precision)) {
    smkov::fail("internal: unknown GPU precision '%s'.", precision.c_str());
  }
  options.max_chunk_B = to_int(parts[3]);
  options.allow_cpu_fallback = to_bool(parts[4]);
  return options;
}

constexpr const char* kProjectionCapsule = "smkov.ProjectionPlan";

struct ProjectionInputs {
  model::Model model;
  model::SolveRequest request;
  model::Cashflows cashflows;
};

ProjectionInputs read_projection(const TupleView& parts, std::size_t horizons_index = 10,
                                 std::size_t aggregation_index = 11) {
  const int individuals = to_int(parts[3]);
  BindingCache cache;
  model::SolveRequest request;
  request.individuals = individuals;
  request.grid = read_grid(parts[1]);
  request.initial = read_initial(parts[2]);
  request.outputs = read_outputs(parts[5], individuals, cache);
  if (parts.size() > horizons_index && !is_none(parts[horizons_index])) {
    request.horizons = ArrayView<double>(parts[horizons_index]).copy();
  }
  if (parts.size() > aggregation_index && !is_none(parts[aggregation_index])) {
    request.aggregation = model::Aggregation{ArrayView<double>(parts[aggregation_index]).copy()};
  }
  return {read_model(parts[0], individuals, cache), std::move(request),
          read_cashflows(parts[4], individuals, cache)};
}

}  // namespace

PyObject* describe(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const auto projection = read_projection(parts, 6, 7);
    const model::SolveDescription desc =
        model::describe(projection.model, projection.request, projection.cashflows);
    Ref states = make_tuple(desc.states.size(), [&](std::size_t i) {
      return to_python(desc.states[i]);
    });
    Ref times = to_python(desc.times);
    Ref outputs = make_tuple(desc.outputs.size(), [&](std::size_t i) {
      const auto& o = desc.outputs[i];
      Ref leaves = make_tuple(o.leaves.size(), [&](std::size_t j) {
        return to_python(o.leaves[j]);
      });
      return Ref(Py_BuildValue("(sOiOOd)", o.name.c_str(), o.is_probability ? Py_True : Py_False,
                               o.probability_type, o.terminal ? Py_True : Py_False, leaves.get(),
                               o.bytes));
    });
    return Ref(Py_BuildValue("(iOiiiOO)", desc.individuals, states.get(), desc.steps,
                             desc.intervals, desc.duration_cells, times.get(), outputs.get()));
  });
}

PyObject* prepare_projection(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const auto projection = read_projection(TupleView(args));
    auto plan = std::make_unique<model::ProjectionPlan>(
        model::prepare_projection(projection.model, projection.request, projection.cashflows));
    Ref capsule(PyCapsule_New(plan.get(), kProjectionCapsule, [](PyObject* object) {
      delete static_cast<model::ProjectionPlan*>(PyCapsule_GetPointer(object, kProjectionCapsule));
    }));
    plan.release();
    return capsule;
  });
}

PyObject* solve(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const auto projection = read_projection(parts);
    const model::ProjectionPlan* plan = nullptr;
    if (parts.size() > 12 && !is_none(parts[12])) {
      plan =
          static_cast<model::ProjectionPlan*>(PyCapsule_GetPointer(parts[12], kProjectionCapsule));
      if (plan == nullptr)
        throw PythonError{};
    }

    PyObject* progress_cb = nullptr;
    if (parts.size() > 13 && !is_none(parts[13])) {
      if (!PyCallable_Check(parts[13])) {
        smkov::fail("progress must be a boolean or a callable.");
      }
      progress_cb = parts[13];
    }

    model::Execution execution(to_int(parts[6]));
    const smkov::gpu::SolveOptions device = read_device(parts[7]);
    const std::string program_directory = to_string(parts[8]);
    const bool row_major = to_bool(parts[9]);
    smkov::gpu::SolveReport report;
    Ref failure(Py_NewRef(Py_None));
    std::optional<std::string> gpu_failure;
    PreparedResult prepared_result;
    try {
      AllowThreads unlocked;
      execution.interrupt = [&unlocked] { unlocked.check_signals(); };
      if (progress_cb != nullptr) {
        execution.on_progress = [&unlocked, progress_cb](const model::ProgressEvent& ev) {
          unlocked.with_gil([&] {
            Ref call_args(Py_BuildValue("(iiiidddss)", ev.batch, ev.total_batches,
                                        ev.individuals_done, ev.individuals_total, ev.batch_seconds,
                                        ev.elapsed_seconds, ev.eta_seconds, ev.kernel.c_str(),
                                        ev.device.c_str()));
            Ref ret(PyObject_CallObject(progress_cb, call_args.get()));
            (void)ret;
          });
        };
      }
      if (device.preference != smkov::gpu::DevicePreference::Cpu) {
        smkov::gpu::use_device(execution, device, report, program_directory);
        execution.device = [&, on_device = execution.device](auto& solver, const auto& rows,
                                                             const auto& run_cpu) {
          on_device(solver, rows, run_cpu);
          if (report.fell_back_to_cpu) {
            gpu_failure = report.fallback_reason;
          }
        };
      }
      model::Result result =
          plan
              ? model::solve_prepared(*plan, projection.model, projection.request,
                                      projection.cashflows, execution)
              : model::solve(projection.model, projection.request, projection.cashflows, execution);
      prepared_result = prepare_result(std::move(result), execution.threads, row_major);
    } catch (const PythonError&) {
      restore_callback_error();
      throw;
    }
    if (gpu_failure) {
      failure = to_python(*gpu_failure);
    }
    return result_to_python(std::move(prepared_result), std::move(failure));
  });
}

PyObject* default_threads(PyObject*, PyObject*) noexcept {
  return PyLong_FromLong(smkov::threading::max_threads());
}

PyObject* devices(PyObject*, PyObject*) noexcept {
  return translate_errors([] {
    std::vector<smkov::gpu::DeviceInfo> detected;
    {
      AllowThreads unlocked;
      detected = smkov::gpu::available_devices();
    }
    Ref result(PyList_New(0));
    for (const auto& device : detected) {
      if (!device.is_gpu()) {
        continue;
      }
      Ref item(Py_BuildValue(
          "(isssIKOOss)", device.index, device.name.c_str(),
          smkov::gpu::vendor_label(device.vendor), device.driver_version.c_str(),
          static_cast<unsigned int>(device.compute_units),
          static_cast<unsigned long long>(device.global_mem_bytes),
          device.supports_fp64() ? Py_True : Py_False, device.supports_fp32() ? Py_True : Py_False,
          device.unavailable_reason.c_str(), device.fp32_unavailable_reason.c_str()));
      if (PyList_Append(result.get(), item.get()) != 0) {
        throw PythonError{};
      }
    }
    return Ref(Py_BuildValue("(siO)", smkov::gpu::cpu_isa_label(), smkov::threading::num_procs(),
                             result.get()));
  });
}

PyObject* horizon_steps(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const ArrayView<double> horizons(parts[0]);
    const auto steps = smkov::plan::resolve_horizons(horizons.data(), horizons.size(),
                                                     to_int(parts[1]), horizons.size());
    return Ref(PyLong_FromLong(*std::max_element(steps.begin(), steps.end())));
  });
}

PyObject* rate_limits(PyObject*, PyObject*) noexcept {
  return Py_BuildValue("(ii)", smkov::ir::kRateFileMaxBytes, smkov::ir::kRateFileMaxNodes);
}

PyObject* encode_rate(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const auto bytes = smkov::ir::encode_rate(read_graph(parts[0]), to_int(parts[1]));
    return Ref(PyBytes_FromStringAndSize(bytes.data(), static_cast<Py_ssize_t>(bytes.size())));
  });
}

PyObject* encode_rate_network(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const auto bytes = smkov::ir::encode_rate_network(
        read_names(parts[0]), ArrayView<std::int32_t>(parts[1]).copy(),
        ArrayView<std::int32_t>(parts[2]).copy(), ArrayView<double>(parts[3]).copy(),
        read_names(parts[4]), to_int(parts[5]), to_bool(parts[6]));
    return Ref(PyBytes_FromStringAndSize(bytes.data(), static_cast<Py_ssize_t>(bytes.size())));
  });
}

PyObject* is_json_file(PyObject*, PyObject* arg) noexcept {
  return translate_errors([arg] {
    const bool json = smkov::ir::is_json_file(std::filesystem::u8path(to_string(arg)));
    return Ref(PyBool_FromLong(json ? 1 : 0));
  });
}

PyObject* write_rate_file(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    char* bytes = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(parts[1], &bytes, &size) != 0)
      throw PythonError{};
    smkov::ir::write_rate_file(std::filesystem::u8path(to_string(parts[0])),
                               {bytes, static_cast<std::size_t>(size)});
    return Ref(Py_NewRef(Py_None));
  });
}

PyObject* read_rate_file(PyObject*, PyObject* arg) noexcept {
  return translate_errors([arg] {
    const auto rate = smkov::ir::read_rate_file(std::filesystem::u8path(to_string(arg)));
    const auto& graph = rate.g;
    Ref nodes(PyTuple_New(graph.size()));
    for (int id = 0; id < graph.size(); ++id) {
      const auto& args = graph.args[id];
      Ref inputs(PyTuple_New(static_cast<Py_ssize_t>(args.size())));
      for (std::size_t i = 0; i < args.size(); ++i)
        PyTuple_SetItem(inputs.get(), static_cast<Py_ssize_t>(i),
                        Ref(PyLong_FromLong(args[i])).release());
      const auto& op = graph.op[id];
      Ref value(op == "const" ? PyFloat_FromDouble(graph.val[id]) : Py_NewRef(Py_None));
      Ref name(graph.named[id] ? PyUnicode_FromString(graph.name[id].c_str()) : Py_NewRef(Py_None));
      Ref node(Py_BuildValue("(sOOO)", op.c_str(), inputs.get(), value.get(), name.get()));
      PyTuple_SetItem(nodes.get(), id, node.release());
    }
    return Ref(Py_BuildValue("(Oi)", nodes.get(), rate.out.front()));
  });
}

// (nodes, output node, data column names, parameter names)
PyObject* ir_function(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    auto handle = std::make_unique<FunctionHandle>(std::make_shared<const model::IrFunction>(
        read_graph(parts[0]), to_int(parts[1]), read_names(parts[2]), read_names(parts[3]), true,
        true));
    Ref capsule(PyCapsule_New(handle.get(), kFunctionCapsule, [](PyObject* object) {
      delete static_cast<FunctionHandle*>(PyCapsule_GetPointer(object, kFunctionCapsule));
    }));
    handle.release();
    return capsule;
  });
}

PyObject* is_machine_code(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    auto* handle = static_cast<FunctionHandle*>(PyCapsule_GetPointer(parts[0], kFunctionCapsule));
    if (handle == nullptr) {
      throw PythonError{};
    }
    return Ref(PyBool_FromLong((*handle)->is_jit() ? 1 : 0));
  });
}

}  // namespace smkov_python
