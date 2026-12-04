// Translates the tuples of the Python layer to smkov::model::solve().

#include "smkov/solve.h"

#include "python_support.h"
#include "smkov/runtime/builtin_kernels.h"
#include "smkov/runtime/ir_cache.h"

SMKOV_DEFINE_BUILTIN_KERNELS()

namespace smkov_python {
namespace {

namespace model = smkov::model;

struct NamedArrays {
  std::vector<std::string> names;
  std::vector<ArrayView<double>> arrays;
};

// ((name, array), ...)
NamedArrays read_named_arrays(PyObject* object) {
  const TupleView entries(object);
  NamedArrays out;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const TupleView entry(entries[i]);
    out.names.push_back(to_string(entry[0]));
    out.arrays.emplace_back(entry[1]);
  }
  return out;
}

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

// A number, or (nodes, output node, data columns, parameter vectors).
model::Function read_function(PyObject* object, int individuals) {
  if (!PyTuple_Check(object)) {
    return model::Function(to_double(object));
  }
  const TupleView parts(object);
  smkov::ir::Graph graph = read_graph(parts[0]);
  NamedArrays data = read_named_arrays(parts[2]);
  NamedArrays parameters = read_named_arrays(parts[3]);
  std::vector<const double*> columns;
  for (std::size_t i = 0; i < data.arrays.size(); ++i) {
    if (data.arrays[i].size() != static_cast<std::size_t>(individuals)) {
      smkov::fail("internal: data column '%s' does not have one value per individual.",
                  data.names[i].c_str());
    }
    columns.push_back(data.arrays[i].data());
  }
  std::vector<std::vector<double>> values;
  for (const auto& array : parameters.arrays) {
    values.push_back(array.copy());
  }
  return model::Function::from_ir(std::move(graph), to_int(parts[1]), std::move(data.names),
                                  columns, individuals, std::move(parameters.names),
                                  std::move(values));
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
model::Model read_model(PyObject* object, int individuals) {
  const TupleView parts(object);
  const TupleView transitions(parts[1]);
  std::vector<model::Transition> edges;
  std::map<model::Transition, model::Function> intensities;
  for (std::size_t i = 0; i < transitions.size(); ++i) {
    const TupleView transition(transitions[i]);
    const model::Transition edge{to_string(transition[0]), to_string(transition[1])};
    edges.push_back(edge);
    intensities.emplace(edge, read_function(transition[2], individuals));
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

// (horizon, steps_per_unit, record_every, probability, intensity, payment limit)
smkov::plan::GridInput read_grid(PyObject* object) {
  const TupleView parts(object);
  smkov::plan::GridInput grid;
  grid.horizon = to_int(parts[0]);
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
model::CashflowPayment read_payment(PyObject* object, int individuals) {
  const TupleView parts(object);
  model::CashflowPayment payment;
  if (is_none(parts[1])) {
    payment.where = to_string(parts[0]);
  } else {
    payment.where = model::Transition{to_string(parts[0]), to_string(parts[1])};
  }
  payment.amount = read_function(parts[2], individuals);
  if (!is_none(parts[3])) {
    payment.event = ArrayView<double>(parts[3]).copy();
  }
  if (!is_none(parts[4])) {
    payment.shared_core = to_string(parts[4]);
  }
  payment.weight = read_function(parts[5], individuals);
  return payment;
}

// (((name, kind, payments), ...), ((name, core), ...))
model::Cashflows read_cashflows(PyObject* object, int individuals) {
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
      entry.payments.push_back(read_payment(payments[j], individuals));
    }
    out.components.push_back(std::move(entry));
  }
  for (std::size_t i = 0; i < cores.size(); ++i) {
    const TupleView core(cores[i]);
    out.cores.emplace(to_string(core[0]), read_function(core[1], individuals));
  }
  return out;
}

// (probability type or None, ((name, view type, members, terminal, weight), ...))
std::vector<model::Output> read_outputs(PyObject* object, int individuals) {
  const TupleView parts(object);
  const TupleView views(parts[1]);
  std::vector<model::Output> out;
  if (!is_none(parts[0])) {
    const int type = to_int(parts[0]);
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
    output.weight = read_function(view[4], individuals);
    out.push_back(std::move(output));
  }
  return out;
}

Ref array_to_python(model::ResultArray& array) {
  Ref out(PyTuple_New(3));
  set_item(out.get(), 0, to_python(array.name));
  set_item(out.get(), 1, make_tuple(array.dimensions.size(), [&](std::size_t axis) {
             return Ref(PyLong_FromLong(array.dimensions[axis]));
           }));
  set_item(out.get(), 2, to_python(std::move(array.values)));
  return out;
}

// (states, ((array name, dimensions, values), ...) for each output)
Ref result_to_python(model::Result result) {
  Ref out(PyTuple_New(2));
  set_item(out.get(), 0, make_tuple(result.states.size(), [&](std::size_t state) {
             return to_python(result.states[state]);
           }));
  set_item(out.get(), 1, make_tuple(result.outputs.size(), [&](std::size_t output) {
             auto& arrays = result.outputs[output].arrays;
             return make_tuple(arrays.size(),
                               [&](std::size_t i) { return array_to_python(arrays[i]); });
           }));
  return out;
}

}  // namespace

PyObject* solve(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const int individuals = to_int(parts[3]);
    model::SolveRequest request;
    request.individuals = individuals;
    request.grid = read_grid(parts[1]);
    request.initial = read_initial(parts[2]);
    request.outputs = read_outputs(parts[5], individuals);
    const model::Model prepared = read_model(parts[0], individuals);
    const model::Cashflows cashflows = read_cashflows(parts[4], individuals);

    model::Execution execution(to_int(parts[6]));
    execution.kernel_provider = smkov::runtime::builtin_kernel_provider;

    model::Result result;
    {
      AllowThreads unlocked;
      execution.interrupt = [&unlocked] { unlocked.check_signals(); };
      result = model::solve(prepared, request, cashflows, execution);
    }
    return result_to_python(std::move(result));
  });
}

PyObject* default_threads(PyObject*, PyObject*) noexcept {
  return PyLong_FromLong(smkov::threading::max_threads());
}

PyObject* is_machine_code(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView arguments(args);
    const TupleView parts(arguments[0]);
    const smkov::ir::Graph graph = read_graph(parts[0]);
    const int output = to_int(parts[1]);
    const std::vector<std::string> data = read_named_arrays(parts[2]).names;
    const std::vector<std::string> parameters = read_named_arrays(parts[3]).names;
    const std::string key =
        smkov::runtime::ir_compile_cache_key(graph, output, data, parameters, true);
    const auto compiled = smkov::runtime::compile_ir_cached(graph, output, data, parameters, true,
                                                            smkov::jit::StageConfig{}, key);
    return Ref(PyBool_FromLong(compiled && compiled->is_jit() ? 1 : 0));
  });
}

}  // namespace smkov_python
