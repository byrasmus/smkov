// Rows compiled from IR graphs that share a node of time, duration and person are put into one
// group (runtime::group_rows), and the group gives the numbers of the rows evaluated apart.

#include <smkov/cpu/solver.h>
#include <smkov/jit/jit.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/row_groups.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../shared_work.h"

namespace {

namespace ir = smkov::ir;

constexpr int kIndividuals = 7;
constexpr int kSteps = 24;
constexpr int kCells = 10;
constexpr double kStep = 0.25;

void check(bool ok, const std::string& message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

// A row compiled from its graph, with the description runtime::group_rows() reads.
struct Row {
  std::shared_ptr<smkov::jit::CompiledIr> module;
  std::vector<double> par;
  smkov::ir::IrBinding ir;
};

// Builds sin(scale * t * d + x) and lets `finish` build the row's value from it.
template <class Finish>
Row compile_row(double scale, bool allow_jit, Finish finish) {
  ir::Graph graph;
  const double none = ir::missing_value();
  const int t = graph.add("leaf", {}, none, "t");
  const int d = graph.add("leaf", {}, none, "d");
  const int x = graph.add("leaf", {}, none, "x");
  const int a = graph.add("leaf", {}, none, "a");
  const int product = graph.add("*", {graph.add("*", {a, t}), d});
  const int shared = graph.add("sin", {graph.add("+", {product, x})});
  const int out = finish(graph, shared, d);
  Row row;
  row.module = smkov::jit::compile(graph, out, {"x"}, {"a"}, allow_jit);
  check(row.module && row.module->ok(), "a row did not compile");
  const double* values[] = {&scale};
  const std::size_t lengths[] = {1};
  row.par = smkov::runtime::pack_compiled_ir_params(row.module->is_jit(), values, lengths, 1,
                                                    row.module->bytecode());
  const auto layout = row.module->is_jit() ? smkov::runtime::ParLayout::Module
                                           : smkov::runtime::ParLayout::IrInterp;
  row.ir.graph = graph;
  row.ir.out = out;
  row.ir.data_col = {{"x", 0}};
  row.ir.par_off = {
      {"a", smkov::runtime::extract_par_offsets(layout, row.par.data(), row.par.size(), 1)[0]}};
  return row;
}

int constant(ir::Graph& graph, double value) {
  return graph.add("const", {}, value);
}

// 0.05 + 0.03 * s * s, 0.2 + 0.1 * s + 0.01 * d and 100 * (1.5 + s).
std::vector<Row> rows(double scale_of_payment, bool allow_jit = true) {
  std::vector<Row> out;
  out.push_back(compile_row(1.0, allow_jit, [](ir::Graph& g, int s, int) {
    return g.add("+", {constant(g, 0.05), g.add("*", {constant(g, 0.03), g.add("*", {s, s})})});
  }));
  out.push_back(compile_row(1.0, allow_jit, [](ir::Graph& g, int s, int d) {
    const int linear = g.add("+", {constant(g, 0.2), g.add("*", {constant(g, 0.1), s})});
    return g.add("+", {linear, g.add("*", {constant(g, 0.01), d})});
  }));
  out.push_back(compile_row(scale_of_payment, allow_jit, [](ir::Graph& g, int s, int) {
    return g.add("*", {constant(g, 100.0), g.add("+", {constant(g, 1.5), s})});
  }));
  return out;
}

struct Model {
  std::vector<double> times;
  std::vector<double> durations;
  std::vector<double> data;
  double initial[2] = {1.0, 0.0};
  double point_rate = 0.05;
  double arrival = 150.0;
  smkov::ModelSpec spec;

  smkov::ExprSpec compiled(const Row& row) {
    smkov::FactorSpec factor;
    factor.fn = row.module->row_fn();
    factor.t = {times.data(), times.size(), 0, 1, 0};
    factor.d = {durations.data(), durations.size(), 0, 0, 1};
    factor.x = data.data();
    factor.x_len = data.size();
    factor.nx = 1;
    factor.par = row.par.data();
    factor.par_len = row.par.size();
    return {{{factor}}};
  }

  explicit Model(const std::vector<Row>& rows)
      : times(kSteps), durations(kCells + 1), data(kIndividuals) {
    for (int n = 0; n < kSteps; ++n) {
      times[n] = (n + 0.5) * kStep;
    }
    for (int k = 0; k < kCells; ++k) {
      durations[k] = (k + 0.5) * kStep;
    }
    durations[kCells] = kCells * kStep;
    for (int b = 0; b < kIndividuals; ++b) {
      data[b] = 0.3 * b - 0.4;
    }
    spec.B = kIndividuals;
    spec.S = 2;
    spec.N = kSteps;
    spec.Kr = kCells;
    spec.Wt = kCells + 1;
    spec.has_tail = true;
    spec.h = kStep;
    spec.whole = true;
    spec.slots = 1;
    spec.record_every = 4;
    spec.rec_mask = 1;
    spec.need_density = true;
    spec.point_init = initial;
    spec.point_init_len = 2;
    spec.init_ss = 1;
    spec.states.resize(2);
    smkov::FactorSpec point;
    point.v = &point_rate;
    point.len = 1;
    spec.states[0].has_point = true;
    spec.states[0].incoming = true;
    spec.states[0].exits.push_back({1, compiled(rows[0]), {{{point}}}});
    spec.states[1].incoming = true;
    spec.states[1].exits.push_back({0, compiled(rows[1]), {}});
    smkov::TaskSpec rate;
    rate.kind = 0;
    rate.state = 1;
    rate.grid = compiled(rows[2]);
    smkov::FactorSpec inflow;
    inflow.v = &arrival;
    inflow.len = 1;
    rate.inflow = {{{inflow}}};
    spec.tasks.push_back(std::move(rate));
    spec.atts.push_back({0, false, {}});
    spec.views = {{{}, {}, false, {{0}}}, {{}, {}, true, {{0}}}};
  }
};

void register_rows(const std::vector<Row>& rows, smkov::ir::IrRegistry& out) {
  for (const Row& row : rows) {
    out.register_fn(row.module->row_fn(), row.ir, row.par.data());
  }
}

template <class V>
bool same_bits(const V& a, const V& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

void rows_that_share_a_field_are_one_group_with_the_same_numbers(bool allow_jit) {
  const std::vector<Row> compiled = rows(1.0, allow_jit);
  Model apart(compiled);
  Model together(compiled);
  smkov::ir::IrRegistry functions;
  register_rows(compiled, functions);
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(together.spec, functions, store) == 1,
        "three rows that share sin(a * t * d + x) are not one group");
  check(together.spec.groups[0].outputs == 3, "the group does not have one output per row");
  if (!allow_jit || !compiled[0].module->is_jit()) {
    check(together.spec.groups[0].fn == &smkov::jit::ir_multi_row_eval,
          "bytecode rows did not use the portable multi-row bytecode entry");
  }
  smkov::Solver one_by_one(apart.spec);
  smkov::Solver grouped(together.spec);
  smkov::solve_whole(one_by_one, 1, [] {});
  smkov::solve_whole(grouped, 1, [] {});
  check(same_bits(one_by_one.rec[0], grouped.rec[0]) &&
            same_bits(one_by_one.stream_rec, grouped.stream_rec),
        "the group gives other numbers than its rows");
}

void rows_with_other_parameters_share_only_what_is_equal(bool allow_jit) {
  // The payment's `a` differs, so its sin() is another node: two rows form the group.
  const std::vector<Row> compiled = rows(2.0, allow_jit);
  Model together(compiled);
  smkov::ir::IrRegistry functions;
  register_rows(compiled, functions);
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(together.spec, functions, store) == 1,
        "the intensities are not one group");
  check(together.spec.groups[0].outputs == 2 && together.spec.tasks[0].grid.terms[0][0].group < 0,
        "a payment with another parameter joined the group");
}

void grouped_tables_keep_their_lengths_and_captures(bool allow_jit) {
  auto compiled = rows(1.0, allow_jit);
  for (int i = 0; i < 2; ++i) {
    Row& row = compiled[i];
    row.ir = {};
    auto& g = row.ir.graph;
    const double none = ir::missing_value();
    const int t = g.add("leaf", {}, none, "t");
    const int d = g.add("leaf", {}, none, "d");
    const int x = g.add("leaf", {}, none, "x");
    const int index = g.add("+", {g.add("-", {t, d}), x});
    const int table = g.add(i ? "ext_table" : "table", {}, none, "curve");
    const int shift = g.add("ext", {}, none, "shift[1]");
    row.ir.out = g.add("+", {g.add("sm_interp", {index, table}), shift});
    row.module = smkov::jit::compile(g, row.ir.out, {"x"}, {i ? "ext:curve" : "curve", "ext:shift"},
                                     allow_jit);
    check(row.module && row.module->ok(), "table row did not compile");
    const double knots[] = {2, 4, 6};
    const double offset = 10.0 * i;
    const double* values[] = {knots, &offset};
    const std::size_t lengths[] = {static_cast<std::size_t>(2 + i), 1};
    row.par = smkov::runtime::pack_compiled_ir_params(row.module->is_jit(), values, lengths, 2,
                                                      row.module->bytecode());
    const int first = row.module->is_jit() ? 3 : 4;
    row.ir.data_col = {{"x", 0}};
    row.ir.par_off = {{"curve", first}, {"shift", first + 2 + i}};
    row.ir.par_len_map = {{"curve", 2 + i}, {"shift", 1}};
  }
  Model model(compiled);
  smkov::ir::IrRegistry functions;
  register_rows(compiled, functions);
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(model.spec, functions, store) == 1, "table group missing");
  const auto& group = model.spec.groups.front();
  check(group.outputs == 2, "distinct tables collapsed");
  check(store.modules.front()->is_jit() == (allow_jit && smkov::jit::jit_available()),
        "unexpected table group dispatch");
  const double durations[] = {0, 0.5, 1, 1.5, 3};
  double result[10];
  group.fn(2.0, durations, 5, group.x, group.par, result, 5);
  for (int i = 0; i < 2; ++i) {
    for (int k = 0; k < 5; ++k) {
      const double index = std::clamp(2.0 - durations[k] + model.data[0], 0.0, 1.0 + i);
      check(std::abs(result[i * 5 + k] - (2 + 2 * index + 10 * i)) < 1e-14,
            "wrong grouped interpolation");
    }
  }
  ir::RowGraph merged(kIndividuals);
  auto invalid = compiled[0].ir;
  invalid.par_len_map.clear();
  const ir::RowInput input{model.data.data(), model.data.size(), 1, compiled[0].par.data(),
                           compiled[0].par.size()};
  check(merged.add(input, invalid) < 0, "table without length was grouped");
  invalid.par_len_map["curve"] = static_cast<int>(input.par_len);
  check(merged.add(input, invalid) < 0, "out-of-bounds table was grouped");
}

void separate_groups_on_one_grid_share_inputs(bool allow_jit) {
  const auto compiled = rows(2.0, allow_jit);
  Model model(compiled);
  model.spec.tasks.push_back(model.spec.tasks.front());
  smkov::ir::IrRegistry functions;
  register_rows(compiled, functions);
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(model.spec, functions, store) == 2, "expected two groups");
  const auto& a = model.spec.groups[0];
  const auto& b = model.spec.groups[1];
  check(a.x == b.x, "copied grid columns");
  const bool jit = store.modules[0]->is_jit() && store.modules[1]->is_jit();
  check((a.par == b.par) == jit, "only machine code groups can share packed parameters");
}

void jit_groups_borrow_matching_parameter_blocks() {
  if (!smkov::jit::jit_available())
    return;
  auto compiled = rows(1.0);
  const double unused[] = {99.0, 98.0};
  const double scale = 1.0;
  const double* values[] = {unused, &scale};
  const std::size_t lengths[] = {2, 1};
  auto par = smkov::runtime::pack_compiled_ir_params(true, values, lengths, 2, {});
  smkov::ir::IrRegistry functions;
  for (auto& row : compiled) {
    row.module = smkov::jit::compile(row.ir.graph, row.ir.out, {"x"}, {"unused", "a"}, true);
    check(row.module->is_jit(), "expected compiled row");
    row.ir.par_off = {{"unused", 3}, {"a", 5}};
    functions.register_fn(row.module->row_fn(), row.ir, par.data());
  }
  Model model(compiled);
  for (auto* row : smkov::runtime::detail::compiled_rows(model.spec)) {
    row->par = par.data();
    row->par_len = par.size();
  }
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(model.spec, functions, store) == 1,
        "missing shared block group");
  const auto& group = model.spec.groups.front();
  check(group.par == par.data() && group.par_len == par.size(), "copied an existing table block");
  const double d = 0.25;
  double result[3];
  group.fn(0.5, &d, 1, group.x, group.par, result, 1);
  const double wave = std::sin(0.5 * d + model.data.front());
  check(std::abs(result[0] - (0.05 + 0.03 * wave * wave)) < 1e-15,
        "merged function read the unused slot");
}

void duration_cuts_respect_data_and_branches() {
  ir::SharedRowGroups rows;
  auto& g = rows.graph;
  const int d = g.add("leaf", {}, ir::missing_value(), "d");
  const int x = g.add("leaf", {}, ir::missing_value(), "x0");
  const int value = g.add("exp", {g.add("+", {d, x})});
  const int test = g.add("<", {value, constant(g, 2)});
  rows.data_names = {"x0"};
  rows.columns = {{0.0, -0.0}};
  check(ir::shared_duration_cuts(rows, {value}).empty(), "merged different zero signs");
  rows.columns = {{1, 1, 1}};
  check(ir::shared_duration_cuts(rows, {value}) == std::vector<int>{value},
        "missed a duration-only expression with a constant column");
  check(ir::shared_duration_cuts(rows, {value, test}).empty(),
        "staged a shared operand of a comparison");
  rows.columns[0].back() = 2;
  check(ir::shared_duration_cuts(rows, {value}).empty(), "missed the last individual's data");
}

void precomputed_duration_columns() {
  auto compiled = rows(1);
  for (int i = 0; i < 2; ++i) {
    compiled[i] = compile_row(1, true, [i](ir::Graph& g, int shared, int d) {
      const int curve = g.add("exp", {g.add("*", {constant(g, -0.5), d})});
      return g.add("+", {g.add("+", {shared, curve}), constant(g, i + 1)});
    });
  }
  Model model(compiled);
  smkov::ir::IrRegistry functions;
  register_rows(compiled, functions);
  model.spec.has_tail = false;
  model.spec.Wt = model.spec.Kr = 131;
  model.durations.resize(131);
  for (int i = 0; i < 131; ++i)
    model.durations[i] = i / 64.0;
  for (auto* f : smkov::runtime::detail::compiled_rows(model.spec))
    f->d = {model.durations.data(), 131, 0, 0, 1};
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(model.spec, functions, store) == 1, "grid group missing");
  const auto& group = model.spec.groups.front();
  check((group.d.v != model.durations.data()) == smkov::jit::jit_available(),
        "unexpected precomputed grid path");
  for (int b = 0; b < kIndividuals; ++b) {
    for (int n : {1, 3, 5, 19, 63, 64, 65, 130, 131}) {
      std::vector<double> out(n * group.outputs);
      group.fn(0.5, group.d.v, n, group.x + b * group.nx, group.par, out.data(), n);
      for (int k = 0; k < n; ++k) {
        const double d = model.durations[k];
        const double curve = std::exp(-0.5 * d);
        for (int i = 0; i < 2; ++i) {
          const double expected = std::sin(0.5 * d + model.data[b]) + curve + (i + 1);
          check(std::abs(out[i * n + k] - expected) < 1e-14, "wrong precomputed curve");
        }
      }
    }
  }
}

void guarded_duration_rows(bool jit) {
  auto compiled = rows(1.0, jit);
  compiled[2] = compile_row(1.25, jit, [](ir::Graph& g, int shared, int d) {
    const int limit = g.add("/", {g.add("leaf", {}, ir::missing_value(), "a"), constant(g, 2)});
    const int early = g.add("<=", {d, limit});
    return g.add("+", {constant(g, 5), g.add("ifelse", {early, shared, constant(g, 1)})});
  });
  auto& ir = compiled[2].ir;
  ir.par_len_map["a"] = 1;
  Model full(compiled), reduced(compiled);
  smkov::ir::IrRegistry functions;
  register_rows(compiled, functions);
  smkov::runtime::RowGroupStore store;
  smkov::runtime::group_rows(reduced.spec, functions, store);
  const auto& row = reduced.spec.tasks[0].grid.terms[0][0];
  // d = 0.125, 0.375, 0.625 (equality), then the first constant cell.
  check(row.duration_prefix == 4, "guard did not bound the duration row");
  smkov::Solver before(full.spec), after(reduced.spec);
  smkov::solve_whole(before, 1, [] {});
  smkov::solve_whole(after, 1, [] {});
  check(same_bits(before.stream_rec, after.stream_rec), "guard changed a payment");
  const auto prefix = [&] {
    return smkov::ir::duration_prefix(ir, row.par, row.par_len, row.d.v, kCells);
  };
  ir.stage.active = true;
  ir.stage.cut_varies_d = {1};
  check(prefix() == kCells, "interpreted staged duration indices as times");
  ir.stage.cut_varies_d = {0};
  reduced.durations[7] = 0;
  check(prefix() == 9, "skipped a later crossing of the threshold");
  reduced.durations[9] = std::numeric_limits<double>::quiet_NaN();
  check(prefix() == kCells, "skipped a nonfinite duration");
  reduced.durations[9] = 2;
  const auto select = ir.graph.args[ir.out][1];
  ir.graph.op[ir.graph.args[select][0]] = ">";
  check(prefix() == kCells, "selected branch still varies with duration");
}

void guarded_lookup_with_offsets() {
  smkov::ir::IrBinding ir;
  auto& g = ir.graph;
  const double na = smkov::ir::missing_value();
  const int d = g.add("leaf", {}, na, "d");
  const int x = g.add("leaf", {}, na, "x");
  const int tab = g.add("table", {}, na, "limits");
  const int cutoff = g.add("sm_lookup", {constant(g, 1), tab});
  const int guard = g.add(">=", {cutoff, g.add("+", {d, x})});
  ir.out = g.add("ifelse", {guard, d, constant(g, -1)});
  ir.data_col["x"] = 0;
  ir.par_off["limits"] = 1;
  ir.par_len_map["limits"] = 2;
  double values[] = {0, 0.25, 1};
  double offsets[] = {0, 0.25, -0.5};
  const double grid[] = {0, 0.5, 1, 1.5, 2, 2.5, 3};
  const auto prefix = [&] {
    return smkov::ir::duration_prefix(ir, values, 3, grid, 7, {offsets, 3, 1, 3});
  };
  check(prefix() == 5, "a later individual needs the equality cell");
  values[2] = 2;
  check(prefix() == 7, "the table changed between solves");
  values[2] = 1;
  offsets[1] = std::numeric_limits<double>::infinity();
  check(prefix() == 7, "nonfinite shift inferred a cutoff");
  offsets[1] = 0;
  ir.par_len_map.clear();
  check(prefix() == 7, "assumed an unknown table length");
}

void rows_without_their_graphs_stay_apart() {
  const std::vector<Row> compiled = rows(1.0);
  Model together(compiled);
  const smkov::ir::IrRegistry functions;
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(together.spec, functions, store) == 0,
        "rows without a graph were grouped");
}

// The payment of shared_work.h as a graph. The columns are those of kPaymentColumns.
const std::vector<std::string> kPaymentColumns{"start", "end", "deductible", "amount"};

int payment_graph(ir::Graph& graph) {
  const double none = ir::missing_value();
  const auto leaf = [&](const char* name) { return graph.add("leaf", {}, none, name); };
  const int t = leaf("t");
  const int price =
      graph.add("+", {graph.add("*", {graph.add("-", {constant(graph, 1.0), t}), leaf("start")}),
                      graph.add("*", {t, leaf("end")})});
  const int exponent = graph.add("*", {graph.add("neg", {leaf("rate")}), leaf("d")});
  const int decay = graph.add("exp", {exponent});
  const int left = graph.add("-", {graph.add("*", {price, decay}), leaf("deductible")});
  return graph.add("*", {leaf("amount"), graph.add("pmax", {constant(graph, 0.0), left})});
}

// The payments of all states as rows, merged the way a solve merges them.
struct MergedPayments {
  std::vector<double> columns;
  std::vector<double> rates;
  ir::SharedRowGroups shared;

  explicit MergedPayments(const shared_work::Portfolio& p) : rates(p.rate) {
    for (int i = 0; i < shared_work::kPolicies; ++i) {
      columns.insert(columns.end(),
                     {p.curve_start[i], p.curve_end[i], p.deductible[i], p.amount[i]});
    }
    std::vector<ir::RowInput> rows;
    std::vector<smkov::ir::IrBinding> bindings;
    for (const double& rate : rates) {
      smkov::ir::IrBinding binding;
      binding.out = payment_graph(binding.graph);
      for (std::size_t j = 0; j < kPaymentColumns.size(); ++j) {
        binding.data_col[kPaymentColumns[j]] = static_cast<int>(j);
      }
      binding.par_off = {{"rate", 0}};
      bindings.push_back(std::move(binding));
      rows.push_back(
          {columns.data(), columns.size(), static_cast<long>(kPaymentColumns.size()), &rate, 1});
    }
    shared = ir::group_shared_rows(shared_work::kPolicies, rows, bindings);
  }

  // The states whose payment shares no costly node with another, so that it stays a row.
  std::vector<int> alone() const {
    std::vector<int> states(rates.size());
    std::iota(states.begin(), states.end(), 0);
    for (const auto& group : shared.groups) {
      for (const std::size_t member : group.members) {
        states.erase(std::find(states.begin(), states.end(), static_cast<int>(member)));
      }
    }
    return states;
  }

  // The values that all nodes of operation `op` take on their own axes at one time.
  std::size_t values_of(const std::string& op) const {
    std::vector<int> outs;
    for (const auto& group : shared.groups) {
      outs.insert(outs.end(), group.outs.begin(), group.outs.end());
    }
    ir::Graph graph;
    const int out = payment_graph(graph);
    return count_values(shared.graph, outs, shared.data_names, op) +
           alone().size() * count_values(graph, {out}, kPaymentColumns, op);
  }

  static std::size_t count_values(const ir::Graph& graph, const std::vector<int>& outs,
                                  const std::vector<std::string>& columns, const std::string& op) {
    std::map<std::string, ir::Axes> leaves{{"t", {"n"}}, {"d", {"k"}}};
    for (const auto& name : columns) {
      leaves.emplace(name, ir::Axes{"b"});
    }
    const auto axes = ir::axes(graph, leaves);
    std::size_t values = 0;
    for (const int id : ir::reachable(graph, outs)) {
      if (graph.op[id] != op) {
        continue;
      }
      std::size_t extent = 1;
      for (const auto& axis : axes[id]) {
        extent *= axis == "b" ? shared_work::kPolicies : axis == "k" ? shared_work::kDurations : 1;
      }
      values += extent;
    }
    return values;
  }
};

double state_mass(int i, int s, int k) {
  return (1.0 + (i + s + k + 3) % 23) / 10000.0;
}

double cell_duration(int k) {
  return (k + 0.5) / 12.0;
}

// The discounted payments of every policy at time t, one value at a time.
std::vector<double> payments_one_by_one(const shared_work::Portfolio& p, double t) {
  std::vector<double> total(shared_work::kPolicies);
  for (int i = 0; i < shared_work::kPolicies; ++i) {
    for (int s = 0; s < shared_work::kStates; ++s) {
      for (int k = 0; k < shared_work::kDurations; ++k) {
        total[i] += state_mass(i, s, k) * shared_work::payment(p, i, s, t, cell_duration(k));
      }
    }
    total[i] *= shared_work::discount(p, i, t);
  }
  return total;
}

// The same totals from the merged rows.
std::vector<double> payments_from_groups(const shared_work::Portfolio& p, double t,
                                         bool allow_jit) {
  const MergedPayments merged(p);
  const ir::SharedRowGroups& shared = merged.shared;
  std::vector<const double*> values;
  std::vector<std::size_t> lengths;
  for (const auto& param : shared.params) {
    values.push_back(param.values);
    lengths.push_back(param.length);
  }
  std::vector<double> durations(shared_work::kDurations);
  for (int k = 0; k < shared_work::kDurations; ++k) {
    durations[k] = cell_duration(k);
  }
  std::vector<double> total(shared_work::kPolicies);
  std::vector<int> paid(shared_work::kStates);
  const auto pay = [&](int i, int s, const double* row) {
    for (int k = 0; k < shared_work::kDurations; ++k) {
      total[i] += state_mass(i, s, k) * row[k];
    }
    ++paid[s];
  };
  for (const auto& group : shared.groups) {
    const auto module = smkov::jit::compile_multi(shared.graph, group.outs, shared.data_names,
                                                  shared.param_names, allow_jit);
    check(module && module->ok(), "the merged payments did not compile");
    check(module->is_jit() == (allow_jit && smkov::jit::jit_available()),
          "the merged payments ran another way than asked");
    const auto par = smkov::runtime::pack_compiled_ir_params(
        module->is_jit(), values.data(), lengths.data(), values.size(), module->bytecode());
    std::vector<double> out(group.outs.size() * shared_work::kDurations);
    std::vector<double> x(shared.columns.size());
    for (int i = 0; i < shared_work::kPolicies; ++i) {
      for (std::size_t j = 0; j < x.size(); ++j) {
        x[j] = shared.columns[j][i];
      }
      module->multi_row_fn()(t, durations.data(), shared_work::kDurations, x.data(), par.data(),
                             out.data(), shared_work::kDurations);
      for (std::size_t m = 0; m < group.members.size(); ++m) {
        pay(i, static_cast<int>(group.members[m]),
            out.data() + group.output_of[m] * shared_work::kDurations);
      }
    }
  }
  for (const int s : merged.alone()) {
    ir::Graph graph;
    const int root = payment_graph(graph);
    const auto module = smkov::jit::compile(graph, root, kPaymentColumns, {"rate"}, allow_jit);
    check(module && module->ok(), "a payment did not compile");
    const double* rate[] = {&merged.rates[s]};
    const std::size_t one[] = {1};
    const auto par =
        smkov::runtime::pack_compiled_ir_params(module->is_jit(), rate, one, 1, module->bytecode());
    std::vector<double> out(shared_work::kDurations);
    for (int i = 0; i < shared_work::kPolicies; ++i) {
      module->row_fn()(t, durations.data(), shared_work::kDurations,
                       merged.columns.data() + i * kPaymentColumns.size(), par.data(), out.data());
      pay(i, s, out.data());
    }
  }
  for (const int count : paid) {
    check(count == shared_work::kPolicies, "a state is missing from the groups or paid twice");
  }
  for (int i = 0; i < shared_work::kPolicies; ++i) {
    total[i] *= shared_work::discount(p, i, t);
  }
  return total;
}

std::vector<int> policies_that_differ(const std::vector<double>& a, const std::vector<double>& b) {
  std::vector<int> out;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!(std::abs(a[i] - b[i]) <= 1e-13 * std::abs(b[i]))) {
      out.push_back(static_cast<int>(i));
    }
  }
  return out;
}

void payments_of_many_states_give_the_numbers_of_each_alone(bool allow_jit) {
  const double t = 0.5;
  for (const auto& p :
       {shared_work::overlapping_portfolio(), shared_work::distinct_portfolio(),
        shared_work::identical_portfolio(), shared_work::flat_first_curve_portfolio()}) {
    check(policies_that_differ(payments_from_groups(p, t, allow_jit), payments_one_by_one(p, t))
              .empty(),
          "the merged payments give other numbers than one value at a time");
  }
  // One policy leaves the curve it shares with 39 others. Only its own answer moves.
  const auto before = shared_work::overlapping_portfolio();
  auto after = before;
  after.curve_start[0] = before.curve_start[1];
  after.curve_end[0] = before.curve_end[1];
  const auto moved = payments_from_groups(after, t, allow_jit);
  check(policies_that_differ(moved, payments_one_by_one(after, t)).empty(),
        "a policy that left its curve has the wrong payments");
  check(policies_that_differ(moved, payments_one_by_one(before, t)) == std::vector<int>{0},
        "a changed curve changed the payments of other policies or of none");
  check(policies_that_differ(payments_from_groups(before, 0.51, allow_jit),
                             payments_one_by_one(before, t))
                .size() == static_cast<std::size_t>(shared_work::kPolicies),
        "payments at another time passed for the payments at this one");
}

void payments_of_many_states_do_no_more_than_the_direct_work() {
  const std::size_t direct = static_cast<std::size_t>(shared_work::kPolicies) *
                             shared_work::kStates * shared_work::kDurations;
  const auto overlapping = shared_work::overlapping_portfolio();
  const auto least = shared_work::needed(overlapping, shared_work::kDurations);
  check(least.prices == 3 && least.decays == 95 && least.bases == 1140 && least.payments == 11400 &&
            least.masses == direct && least.discounts == 3 && least.weights == 120,
        "the portfolio does not share its inputs as described");
  const struct {
    const char* name;
    shared_work::Portfolio portfolio;
  } cases[] = {{"overlapping", overlapping},
               {"distinct", shared_work::distinct_portfolio()},
               {"identical", shared_work::identical_portfolio()}};
  for (const auto& item : cases) {
    const auto need = shared_work::needed(item.portfolio, shared_work::kDurations);
    const MergedPayments merged(item.portfolio);
    const std::size_t decays = merged.values_of("exp");
    const std::size_t bases = merged.values_of("pmax");
    std::printf("%s: decays %zu of at least %zu, bases %zu of at least %zu, direct %zu\n",
                item.name, decays, need.decays, bases, need.bases, direct);
    check(decays == need.decays, "an exponential of rate and duration is evaluated twice");
    check(bases >= need.bases && bases <= direct, "impossible number of payment values");
  }
  const MergedPayments distinct(shared_work::distinct_portfolio());
  check(distinct.values_of("pmax") == direct, "payments with different inputs were merged");
}

// Two 3-axis (b, n, k) rows that share a substantial (b, k) multi-exp fraction
// (payment_fraction from check_reuse.R) must group into one multi-output kernel
// with per-policy padded-grid stripes (d.sb > 0), reuse the compiled module across
// new wages without recompiling, and keep a 1-ULP coefficient change distinct.
void shared_policy_duration_cut_in_solve() {
  if (!smkov::jit::jit_available()) {
    return;
  }
  const double none = ir::missing_value();
  auto build_frac = [&](ir::Graph& g, int d, int wage, double c0) {
    const double coef[4][2] = {{c0, -0.5}, {0.3, -0.2}, {0.2, 0.1}, {0.1, 0.3}};
    int acc = -1;
    for (const auto& c : coef) {
      const int e = g.add("exp", {g.add("*", {g.add("const", {}, c[1]), d})});
      const int denom = g.add("+", {g.add("const", {}, 1.0), g.add("*", {wage, e})});
      const int term = g.add("/", {g.add("const", {}, c[0]), denom});
      acc = acc < 0 ? term : g.add("+", {acc, term});
    }
    return acc;
  };
  auto make_pair = [&](double c0_second) {
    std::vector<Row> out(2);
    // Row 0: benefit = pmax(0, (wage - t) * frac(d, wage))
    {
      ir::Graph g;
      const int t = g.add("leaf", {}, none, "t");
      const int d = g.add("leaf", {}, none, "d");
      const int w = g.add("leaf", {}, none, "wage");
      const int f = build_frac(g, d, w, 0.4);
      const int root = g.add("pmax", {g.add("const", {}, 0.0), g.add("*", {g.add("-", {w, t}), f})});
      out[0].module = smkov::jit::compile(g, root, {"wage"}, {}, true);
      check(out[0].module && out[0].module->is_jit(), "benefit row did not JIT");
      out[0].par = smkov::runtime::pack_compiled_ir_params(true, nullptr, nullptr, 0, {});
      out[0].ir.graph = g;
      out[0].ir.out = root;
      out[0].ir.data_col = {{"wage", 0}};
    }
    // Row 1: reserve = (0.25 * frac(d, wage)) * exp(-0.02 * t)
    {
      ir::Graph g;
      const int t = g.add("leaf", {}, none, "t");
      const int d = g.add("leaf", {}, none, "d");
      const int w = g.add("leaf", {}, none, "wage");
      const int f = build_frac(g, d, w, c0_second);
      const int scaled = g.add("*", {g.add("const", {}, 0.25), f});
      const int disc = g.add("exp", {g.add("*", {g.add("const", {}, -0.02), t})});
      const int root = g.add("*", {scaled, disc});
      out[1].module = smkov::jit::compile(g, root, {"wage"}, {}, true);
      check(out[1].module && out[1].module->is_jit(), "reserve row did not JIT");
      out[1].par = smkov::runtime::pack_compiled_ir_params(true, nullptr, nullptr, 0, {});
      out[1].ir.graph = g;
      out[1].ir.out = root;
      out[1].ir.data_col = {{"wage", 0}};
    }
    return out;
  };

  auto run_solve = [&](const std::vector<Row>& pair, const std::vector<double>& wages,
                       bool with_group, smkov::jit::sm_multi_row_fn* fn_out, long* sb_out) {
    constexpr int B = 5;
    constexpr int N = 16;
    constexpr int Kr = 36;
    constexpr double h = 1.0 / 12.0;
    std::vector<double> times(N);
    std::vector<double> durs(Kr);
    for (int n = 0; n < N; ++n)
      times[n] = (n + 0.5) * h;
    for (int k = 0; k < Kr; ++k)
      durs[k] = (k + 0.5) * h;
    double init[2] = {1.0, 0.0};
    double rate_in = 0.08;
    double rate_out = 0.04;
    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = 2;
    spec.N = N;
    spec.Kr = Kr;
    spec.Wt = Kr;
    spec.has_tail = false;
    spec.h = h;
    spec.whole = true;
    spec.slots = 1;
    spec.record_every = 4;
    spec.rec_mask = 1;
    spec.need_density = true;
    spec.point_init = init;
    spec.point_init_len = 2;
    spec.init_ss = 1;
    spec.states.resize(2);
    spec.states[0].has_point = true;
    spec.states[0].incoming = true;
    smkov::FactorSpec f_in;
    f_in.v = &rate_in;
    f_in.len = 1;
    spec.states[0].exits.push_back({1, {{{f_in}}}, {{{f_in}}}});
    spec.states[1].incoming = true;
    smkov::FactorSpec f_out;
    f_out.v = &rate_out;
    f_out.len = 1;
    spec.states[1].exits.push_back({0, {{{f_out}}}, {}});
    auto make_factor = [&](const Row& r) {
      smkov::FactorSpec f;
      f.fn = r.module->row_fn();
      f.t = {times.data(), times.size(), 0, 1, 0};
      f.d = {durs.data(), durs.size(), 0, 0, 1};
      f.x = wages.data();
      f.x_len = wages.size();
      f.nx = 1;
      f.par = r.par.data();
      f.par_len = r.par.size();
      return smkov::ExprSpec{{{f}}};
    };
    smkov::TaskSpec t0;
    t0.kind = 0;
    t0.state = 1;
    t0.grid = make_factor(pair[0]);
    t0.inflow = {{{f_in}}};
    smkov::TaskSpec t1;
    t1.kind = 0;
    t1.state = 1;
    t1.grid = make_factor(pair[1]);
    t1.inflow = {{{f_in}}};
    spec.tasks.push_back(std::move(t0));
    spec.tasks.push_back(std::move(t1));
    spec.atts.push_back({0, false, {}});
    spec.atts.push_back({1, false, {}});
    spec.views = {{{}, {}, false, {{0}}}, {{}, {}, false, {{1}}}};

    smkov::runtime::RowGroupStore store;
    if (with_group) {
      smkov::ir::IrRegistry reg;
      register_rows(pair, reg);
      const int ng = smkov::runtime::group_rows(spec, reg, store);
      check(ng == 1, "expected 1 shared (b, k) row group");
      check(spec.groups[0].outputs == 2, "expected 2 outputs in shared (b, k) group");
      check(spec.groups[0].d.sb > 0, "expected per-policy padded-grid stride d.sb > 0");
      if (fn_out)
        *fn_out = spec.groups[0].fn;
      if (sb_out)
        *sb_out = spec.groups[0].d.sb;
    }
    smkov::Solver solver(spec);
    smkov::solve_whole(solver, 1, [] {});
    return std::vector<double>(solver.stream_rec.data(),
                               solver.stream_rec.data() + solver.stream_rec.size());
  };

  const auto shared_pair = make_pair(0.4);
  // Consecutive identical wages (indices 1 and 2) exercise row deduplication.
  const std::vector<double> wages_a = {1.2, 2.5, 2.5, 0.8, 3.1};
  const std::vector<double> wages_b = {0.9, 1.7, 4.2, 2.1, 1.5};
  smkov::jit::sm_multi_row_fn fn_a = nullptr, fn_b = nullptr;
  long sb_a = 0, sb_b = 0;
  const auto direct_a = run_solve(shared_pair, wages_a, false, nullptr, nullptr);
  const auto grouped_a = run_solve(shared_pair, wages_a, true, &fn_a, &sb_a);
  const auto direct_b = run_solve(shared_pair, wages_b, false, nullptr, nullptr);
  const auto grouped_b = run_solve(shared_pair, wages_b, true, &fn_b, &sb_b);
  check(fn_a != nullptr && fn_a == fn_b && sb_a == sb_b,
        "rebind with new wages must reuse the exact compiled padded-grid kernel");
  check(direct_a.size() == grouped_a.size() && direct_b.size() == grouped_b.size(),
        "grouped solve output length mismatch");
  for (std::size_t i = 0; i < direct_a.size(); ++i) {
    check(std::abs(direct_a[i] - grouped_a[i]) <= 1e-12 * std::max(1.0, std::abs(direct_a[i])),
          "grouped (b, k) solve A diverges from direct solve");
    check(std::abs(direct_b[i] - grouped_b[i]) <= 1e-12 * std::max(1.0, std::abs(direct_b[i])),
          "grouped (b, k) solve B diverges from direct solve");
  }
  // Confirm wages_b actually changed outputs (not stale cached values from wages_a).
  bool any_changed = false;
  for (std::size_t i = 0; i < grouped_a.size(); ++i) {
    if (std::abs(grouped_a[i] - grouped_b[i]) > 1e-6)
      any_changed = true;
  }
  check(any_changed, "rebound wages must produce updated outputs");

  // Negative control: 1-ULP change in c0 produces two distinct cuts, never aliased.
  const auto ulp_pair = make_pair(std::nextafter(0.4, 1.0));
  std::vector<ir::RowInput> inputs;
  std::vector<ir::IrBinding> bindings;
  for (const auto& r : ulp_pair) {
    inputs.push_back({wages_a.data(), wages_a.size(), 1, r.par.data(), r.par.size()});
    bindings.push_back(r.ir);
  }
  const ir::SharedRowGroups shared_ulp = ir::group_shared_rows(5, inputs, bindings);
  // They still share terms t1, t2, t3 (3 costly exps) so they group, but their
  // full fractions differ by 1 ULP -> shared_staged_cuts must pick 2 distinct cuts!
  check(shared_ulp.groups.size() == 1u, "1-ULP pair shares 3 unchanged exp terms");
  const ir::SharedRowGroups shared_same = ir::group_shared_rows(
      5,
      {{wages_a.data(), wages_a.size(), 1, shared_pair[0].par.data(), shared_pair[0].par.size()},
       {wages_a.data(), wages_a.size(), 1, shared_pair[1].par.data(), shared_pair[1].par.size()}},
      {shared_pair[0].ir, shared_pair[1].ir});
  const ir::SharedCuts cuts_same =
      ir::shared_staged_cuts(shared_same, shared_same.groups[0].outs, true);
  const ir::SharedCuts cuts_ulp = ir::shared_staged_cuts(shared_ulp, shared_ulp.groups[0].outs, true);
  check(cuts_same.cuts.size() == 1u && cuts_same.per_policy,
        "identical frac with 0.25* wrapper must collapse to 1 per-policy cut");
  check(cuts_ulp.cuts.size() == 2u && cuts_ulp.per_policy,
        "1-ULP constant difference must keep 2 distinct per-policy cuts");
}

// Regression: `ext` and `ext_table` nodes store their parameter offsets under
// `"ext:" + name` in IrBinding (matching JIT/GPU packing). RowGraph::rename()
// must look up `"ext:" + base` so closures with captured scalars or tables can
// still merge into shared row groups.
void ext_captures_group_shared_rows(bool allow_jit) {
  const std::vector<double> demand = {1.0, 2.5, 4.0, 3.0, 1.5};
  const std::vector<double> offsets = {0.0, 0.5, 1.0};
  const std::vector<double> modes = {1.0, 2.0};
  const std::vector<double> d_grid = {0.0, 0.25, 0.5, 0.75, 1.0};
  std::vector<ir::RowInput> inputs;
  std::vector<ir::IrBinding> bindings;
  std::vector<std::vector<double>> pars(2);
  std::vector<std::shared_ptr<smkov::jit::CompiledIr>> mods;

  for (int r = 0; r < 2; ++r) {
    ir::Graph g;
    const int t = g.add("leaf", {}, 0.0, "t");
    const int d = g.add("leaf", {}, 0.0, "d");
    const int off = g.add("leaf", {}, 0.0, "offset");
    const int mode = g.add("ext", {}, 0.0, "mode[1]");
    const int tbl = g.add("ext_table", {}, 0.0, "demand");
    const int diff = g.add("-", {t, d});
    const int zero = g.add("const", {}, 0.0);
    const int idx = g.add("+", {off, g.add("pmax", {zero, diff})});
    const int shared_val = g.add("sm_interp", {idx, tbl});
    const int out = g.add("*", {shared_val, mode});

    const std::vector<std::string> dnames = {"offset"};
    const std::vector<std::string> pnames = {"ext:demand", "ext:mode"};
    auto mod = smkov::jit::CompiledIr::build(g, out, dnames, pnames, allow_jit);
    check(mod && mod->ok(), "ext capture row compilation failed");
    const double* p_ptrs[2] = {demand.data(), &modes[r]};
    const std::size_t p_lens[2] = {demand.size(), 1u};
    pars[r] = smkov::runtime::pack_compiled_ir_params(mod->is_jit(), p_ptrs, p_lens, 2,
                                                      mod->bytecode());
    const auto layout =
        mod->is_jit() ? smkov::runtime::ParLayout::Module : smkov::runtime::ParLayout::IrInterp;
    const auto offs =
        smkov::runtime::extract_par_offsets(layout, pars[r].data(), pars[r].size(), 2);
    const auto lens =
        smkov::runtime::extract_par_lengths(layout, pars[r].data(), pars[r].size(), 2);

    ir::IrBinding irb;
    irb.graph = g;
    irb.out = out;
    irb.data_col["offset"] = 0;
    irb.par_off["ext:demand"] = offs[0];
    irb.par_off["ext:mode"] = offs[1];
    irb.par_len_map["ext:demand"] = lens[0];
    irb.par_len_map["ext:mode"] = lens[1];
    irb.par_len = smkov::runtime::par_payload_length(pars[r].size());
    irb.par_head_base = smkov::runtime::par_header_base(layout);

    inputs.push_back({offsets.data(), offsets.size(), 1, pars[r].data(), pars[r].size()});
    bindings.push_back(std::move(irb));
    mods.push_back(std::move(mod));
  }

  const ir::SharedRowGroups grouped =
      ir::group_shared_rows(static_cast<int>(offsets.size()), inputs, bindings);
  check(grouped.groups.size() == 1u && grouped.groups[0].outs.size() == 2u,
        "rows with ext and ext_table captures must merge into one shared row group");

  auto multi = smkov::jit::compile_multi(grouped.graph, grouped.groups[0].outs, grouped.data_names,
                                         grouped.param_names, allow_jit);
  check(multi && multi->ok() && multi->multi_row_fn() != nullptr,
        "grouped ext capture multi-row compilation failed");
  std::vector<const double*> p_ptrs;
  std::vector<std::size_t> p_lens;
  for (const auto& p : grouped.params) {
    p_ptrs.push_back(p.values);
    p_lens.push_back(p.length);
  }
  const auto mpar = smkov::runtime::pack_compiled_ir_params(
      multi->is_jit(), p_ptrs.data(), p_lens.data(), p_ptrs.size(), multi->bytecode());
  const int n = static_cast<int>(d_grid.size());
  std::vector<double> gout(static_cast<std::size_t>(2 * n), 0.0);
  std::vector<double> ref0(static_cast<std::size_t>(n), 0.0);
  std::vector<double> ref1(static_cast<std::size_t>(n), 0.0);
  for (std::size_t b = 0; b < offsets.size(); ++b) {
    const double x = offsets[b];
    multi->multi_row_fn()(1.25, d_grid.data(), n, &x, mpar.data(), gout.data(), n);
    mods[0]->row_fn()(1.25, d_grid.data(), n, &x, pars[0].data(), ref0.data());
    mods[1]->row_fn()(1.25, d_grid.data(), n, &x, pars[1].data(), ref1.data());
    for (int k = 0; k < n; ++k) {
      check(std::abs(gout[k] - ref0[k]) <= 1e-13, "ext capture group output 0 mismatch");
      check(std::abs(gout[n + k] - ref1[k]) <= 1e-13, "ext capture group output 1 mismatch");
    }
  }
}

}  // namespace

int main() {
  try {
    duration_cuts_respect_data_and_branches();
    precomputed_duration_columns();
    guarded_lookup_with_offsets();
    guarded_duration_rows(false);
    guarded_duration_rows(true);
    rows_that_share_a_field_are_one_group_with_the_same_numbers(true);
    rows_that_share_a_field_are_one_group_with_the_same_numbers(false);
    rows_with_other_parameters_share_only_what_is_equal(true);
    rows_with_other_parameters_share_only_what_is_equal(false);
    grouped_tables_keep_their_lengths_and_captures(true);
    grouped_tables_keep_their_lengths_and_captures(false);
    separate_groups_on_one_grid_share_inputs(true);
    separate_groups_on_one_grid_share_inputs(false);
    jit_groups_borrow_matching_parameter_blocks();
    rows_without_their_graphs_stay_apart();
    payments_of_many_states_do_no_more_than_the_direct_work();
    payments_of_many_states_give_the_numbers_of_each_alone(true);
    payments_of_many_states_give_the_numbers_of_each_alone(false);
    shared_policy_duration_cut_in_solve();
    ext_captures_group_shared_rows(true);
    ext_captures_group_shared_rows(false);
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("ir_row_groups: ok\n");
  return 0;
}
