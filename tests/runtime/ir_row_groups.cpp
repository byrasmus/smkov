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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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
  smkov::gpu::GpuIrBinding ir;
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

void register_rows(const std::vector<Row>& rows, smkov::gpu::IrRegistry& out) {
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
  smkov::gpu::IrRegistry functions;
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
  smkov::solve_whole(one_by_one, 1, nullptr, [] {});
  smkov::solve_whole(grouped, 1, nullptr, [] {});
  check(same_bits(one_by_one.rec[0], grouped.rec[0]) &&
            same_bits(one_by_one.stream_rec, grouped.stream_rec),
        "the group gives other numbers than its rows");
}

void rows_with_other_parameters_share_only_what_is_equal(bool allow_jit) {
  // The payment's `a` differs, so its sin() is another node: two rows form the group.
  const std::vector<Row> compiled = rows(2.0, allow_jit);
  Model together(compiled);
  smkov::gpu::IrRegistry functions;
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
  smkov::gpu::IrRegistry functions;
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
  smkov::gpu::IrRegistry functions;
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
  smkov::gpu::IrRegistry functions;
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
  smkov::gpu::IrRegistry functions;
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
  smkov::gpu::IrRegistry functions;
  register_rows(compiled, functions);
  smkov::runtime::RowGroupStore store;
  smkov::runtime::group_rows(reduced.spec, functions, store);
  const auto& row = reduced.spec.tasks[0].grid.terms[0][0];
  // d = 0.125, 0.375, 0.625 (equality), then the first constant cell.
  check(row.duration_prefix == 4, "guard did not bound the duration row");
  smkov::Solver before(full.spec), after(reduced.spec);
  smkov::solve_whole(before, 1, nullptr, [] {});
  smkov::solve_whole(after, 1, nullptr, [] {});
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
  smkov::gpu::GpuIrBinding ir;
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
  const smkov::gpu::IrRegistry functions;
  smkov::runtime::RowGroupStore store;
  check(smkov::runtime::group_rows(together.spec, functions, store) == 0,
        "rows without a graph were grouped");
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
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("ir_row_groups: ok\n");
  return 0;
}
