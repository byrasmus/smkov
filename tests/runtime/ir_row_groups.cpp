// Rows compiled from IR graphs that share a node of time, duration and person are put into one
// group (runtime::group_rows), and the group gives the numbers of the rows evaluated apart.

#include <smkov/cpu/solver.h>
#include <smkov/jit/jit.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/row_groups.h>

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
    rows_that_share_a_field_are_one_group_with_the_same_numbers(true);
    rows_that_share_a_field_are_one_group_with_the_same_numbers(false);
    rows_with_other_parameters_share_only_what_is_equal(true);
    rows_with_other_parameters_share_only_what_is_equal(false);
    rows_without_their_graphs_stay_apart();
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("ir_row_groups: ok\n");
  return 0;
}
