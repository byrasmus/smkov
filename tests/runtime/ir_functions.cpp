// Tables of IR functions within one solve: what they share and how constants are applied.
#include <smkov/solve/solve.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

namespace ir = smkov::ir;
namespace model = smkov::model;
using model::Function;

constexpr int kPeople = 3;
constexpr int kSteps = 5;

void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

// before * exp(rate * t + age) * after, with `rate` a parameter.
std::shared_ptr<const model::IrFunction> growth(double before, double after) {
  ir::Graph graph;
  const double none = ir::missing_value();
  const int t = graph.add("leaf", {}, none, "t");
  const int age = graph.add("leaf", {}, none, "age");
  const int rate = graph.add("leaf", {}, none, "rate");
  const int exponent = graph.add("+", {graph.add("*", {rate, t}), age});
  const int left = graph.add("*", {graph.add("const", {}, before), graph.add("exp", {exponent})});
  const int out = graph.add("*", {left, graph.add("const", {}, after)});
  return std::make_shared<const model::IrFunction>(std::move(graph), out,
                                                   std::vector<std::string>{"age"},
                                                   std::vector<std::string>{"rate"}, true, true);
}

smkov::batch::Context context() {
  smkov::batch::Context grid;
  grid.nb = kPeople;
  grid.nn = kSteps;
  grid.nk = 1;
  grid.t.present = true;
  grid.t.dims = {"n"};
  for (int step = 0; step < kSteps; ++step) {
    grid.t.v.push_back(0.5 * step);
  }
  return grid;
}

class Solve {
 public:
  explicit Solve(smkov::batch::Context grid = context()) : grid_(std::move(grid)) {}

  // Compares the engine's product of factors with the formula in every cell.
  void expect(double before, double after, const std::vector<double>& age, double rate) {
    expect(growth(before, after), before, after, age, rate);
  }

  void expect(const std::shared_ptr<const model::IrFunction>& function, double before, double after,
              const std::vector<double>& age, double rate) {
    // The tables refer to the data of their function, as they do to a model's during a solve.
    functions_.push_back(Function::bind(function, {age.data()}, kPeople, {{rate}}));
    const auto expression =
        model::detail::evaluate_ir_function(*functions_.back().ir_binding, grid_, 1, storage_);
    for (int person = 0; person < kPeople; ++person) {
      for (int step = 0; step < kSteps; ++step) {
        double value = 0.0;
        for (const auto& term : expression.terms) {
          double product = 1.0;
          for (const auto& factor : term) {
            product *= factor.v[person * factor.sb + step * factor.sn];
          }
          value += product;
        }
        const double t = grid_.t.v[static_cast<std::size_t>(step)];
        const double expected =
            before * std::exp(rate * t + age[static_cast<std::size_t>(person)]) * after;
        check(std::fabs(value - expected) <= 1e-13 * std::fabs(expected), "value of a function");
      }
    }
  }

  std::size_t tables() const {
    return storage_.shared.size();
  }

 private:
  smkov::batch::Context grid_;
  std::vector<Function> functions_;
  model::detail::SolveStorage storage_;
};

void check_sharing() {
  const std::vector<double> age{0.1, 0.2, 0.3};
  const std::vector<double> older{0.1, 0.2, 0.4};
  const std::vector<double> copy = age;
  Solve solve;
  solve.expect(1.0, 1.0, age, 0.7);
  const std::size_t one = solve.tables();
  solve.expect(1.0, 1.0, copy, 0.7);
  solve.expect(0.25, 1.0, age, 0.7);
  solve.expect(-3.0, 1.0 / 32.0, age, 0.7);
  check(solve.tables() == one, "functions that differ in constants share their tables");

  solve.expect(1.0, 1.0, age, 0.8);
  const std::size_t other_rate = solve.tables();
  check(other_rate > one, "another parameter needs another table");
  solve.expect(1.0, 1.0, older, 0.8);
  check(solve.tables() > other_rate, "other data need another table");
}

// One function with new values in every solve, as a traced program uses it.
void check_reuse() {
  const auto function = growth(2.0, 0.5);
  for (const double rate : {0.1, 0.2, 0.3}) {
    const std::vector<double> age{rate, 2 * rate, 3 * rate};
    Solve solve;
    solve.expect(function, 2.0, 0.5, age, rate);
  }
}

// The product of the constants is out of range, but the function brings it back.
void check_extreme_constants() {
  Solve solve;
  solve.expect(1e200, 1e200, {-600.0, -601.0, -602.0}, 0.1);
  solve.expect(1e-200, 1e-200, {600.0, 601.0, 602.0}, 0.1);
  solve.expect(1e-160, 1e-160, {300.0, 301.0, 302.0}, 0.1);
}

void check_staged_coordinates() {
  for (const bool duration_cut : {false, true}) {
    ir::Graph graph;
    const double none = ir::missing_value();
    const int t = graph.add("leaf", {}, none, "t");
    const int d = graph.add("leaf", {}, none, "d");
    const int age = graph.add("leaf", {}, none, "age");
    const int limits = graph.add("table", {}, none, "limits");
    const int levels = graph.add("table", {}, none, "levels");
    const int attained = graph.add("+", {age, duration_cut ? d : t});
    const int interval = graph.add("sm_find_interval", {attained, limits}, 4.0);
    const int lookup = graph.add("sm_lookup", {interval, levels});
    const int decay = graph.add("*", {graph.add("const", {}, -1.0 / 90), duration_cut ? t : d});
    const int out = graph.add("*", {lookup, graph.add("exp", {graph.add("*", {decay, attained})})});

    const std::vector<double> ages{38.0, 40.0, 60.0};
    auto grid = context();
    grid.nn = grid.nk = 24;
    grid.t.v.resize(grid.nn);
    grid.d.present = true;
    grid.d.dims = {"k"};
    for (int step = 0; step < grid.nn; ++step) {
      grid.t.v[step] = 0.5 * step;
      grid.d.v.push_back(0.5 * (step / 2));
    }
    const auto function =
        Function::from_ir(std::move(graph), out, {"age"}, {ages.data()}, kPeople,
                          {"limits", "levels"}, {{40.0, 60.0}, {0.01, 0.02, 0.05}});
    model::detail::SolveStorage storage;
    const auto expression =
        model::detail::evaluate_ir_function(*function.ir_binding, grid, 1, storage);
    const auto& factor = expression.terms.at(0).at(0);
    check(factor.fn && !storage.row_functions.empty(), "the rate uses a native row");
    const auto& stage = storage.row_functions.front().stage;
    check(stage.active && (std::find(stage.cut_varies_d.begin(), stage.cut_varies_d.end(), 1) !=
                           stage.cut_varies_d.end()) == duration_cut,
          "the lookup was staged on its own axes");
    const auto owned = [&](const double* ptr) {
      return ptr == &storage.zero || ptr == grid.t.v.data() || ptr == grid.d.v.data() ||
             std::any_of(storage.tables.begin(), storage.tables.end(),
                         [ptr](const auto& values) { return values.data() == ptr; });
    };
    check(owned(factor.t.v) && owned(factor.d.v), "the staged row retains both coordinates");
    for (const auto& table : storage.shared) {
      check(owned(table.t.v) && owned(table.d.v), "the shared cut retains both coordinates");
    }
    std::vector<double> actual(grid.nk);
    for (int person = 0; person < kPeople; ++person) {
      for (int step = 0; step < grid.nn; ++step) {
        factor.fn(factor.t.v[step], factor.d.v, grid.nk, factor.x + person * factor.nx, factor.par,
                  actual.data());
        for (int k = 0; k < grid.nk; ++k) {
          const double a = ages[person] + (duration_cut ? grid.d.v[k] : grid.t.v[step]);
          const double x = duration_cut ? grid.t.v[step] : grid.d.v[k];
          const double level = a <= 40.0 ? 0.01 : a <= 60.0 ? 0.02 : 0.05;
          check(std::fabs(actual[k] - level * std::exp(-x * a / 90)) < 1e-14,
                "a lookup and decay share the same attained age");
        }
      }
    }
  }
}

// Two 3-axis functions with renamed data columns (`wage` vs `salary`) that share a
// multi-exp (b, k) subexpression must stage it automatically and reuse one SharedTable.
void check_shared_staged_cuts_across_leaf_names() {
  const double none = ir::missing_value();
  auto add_frac = [&](ir::Graph& g, int d, int col) {
    const double coef[4][2] = {{0.4, -0.5}, {0.3, -0.2}, {0.2, 0.1}, {0.1, 0.3}};
    int acc = -1;
    for (const auto& c : coef) {
      const int e = g.add("exp", {g.add("*", {g.add("const", {}, c[1]), d})});
      const int term =
          g.add("/", {g.add("const", {}, c[0]), g.add("+", {g.add("const", {}, 1.0), g.add("*", {col, e})})});
      acc = acc < 0 ? term : g.add("+", {acc, term});
    }
    return acc;
  };
  ir::Graph g1;
  const int t1 = g1.add("leaf", {}, none, "t");
  const int d1 = g1.add("leaf", {}, none, "d");
  const int w1 = g1.add("leaf", {}, none, "wage");
  const int out1 =
      g1.add("pmax", {g1.add("const", {}, 0.0), g1.add("*", {g1.add("-", {w1, t1}), add_frac(g1, d1, w1)})});

  ir::Graph g2;
  const int t2 = g2.add("leaf", {}, none, "t");
  const int d2 = g2.add("leaf", {}, none, "d");
  const int w2 = g2.add("leaf", {}, none, "salary");
  const int out2 = g2.add(
      "pmax",
      {g2.add("const", {}, 0.0),
       g2.add("-", {g2.add("*", {g2.add("const", {}, 0.25), add_frac(g2, d2, w2)}),
                    g2.add("*", {g2.add("const", {}, 0.05), t2})})});

  const std::vector<double> wages{1.2, 2.5, 0.8};
  auto grid = context();
  grid.nn = grid.nk = 24;
  grid.t.v.resize(grid.nn);
  grid.d.present = true;
  grid.d.dims = {"k"};
  for (int i = 0; i < grid.nn; ++i) {
    grid.t.v[i] = (i + 0.5) / 12.0;
    grid.d.v.push_back((i + 0.5) / 12.0);
  }
  const auto f1 = Function::from_ir(std::move(g1), out1, {"wage"}, {wages.data()}, kPeople);
  const auto f2 = Function::from_ir(std::move(g2), out2, {"salary"}, {wages.data()}, kPeople);
  model::detail::SolveStorage storage;
  const auto e1 = model::detail::evaluate_ir_function(*f1.ir_binding, grid, 1, storage);
  const std::size_t after_first = storage.shared.size();
  const auto e2 = model::detail::evaluate_ir_function(*f2.ir_binding, grid, 1, storage);
  check(after_first == 1u && storage.shared.size() == 1u,
        "renamed multi-exp (b, k) cuts must share one staged SharedTable");
  check(storage.row_functions.size() == 2u && storage.row_functions[0].stage.active &&
            storage.row_functions[1].stage.active,
        "both multi-exp functions must stage automatically");
  const auto& fac1 = e1.terms.at(0).at(0);
  const auto& fac2 = e2.terms.at(0).at(0);
  std::vector<double> r1(grid.nk), r2(grid.nk);
  for (int p = 0; p < kPeople; ++p) {
    for (int n = 0; n < grid.nn; ++n) {
      fac1.fn(fac1.t.v[n], fac1.d.v, grid.nk, fac1.x + p * fac1.nx, fac1.par, r1.data());
      fac2.fn(fac2.t.v[n], fac2.d.v, grid.nk, fac2.x + p * fac2.nx, fac2.par, r2.data());
      const double tv = grid.t.v[n];
      const double wv = wages[p];
      for (int k = 0; k < grid.nk; ++k) {
        const double dv = grid.d.v[k];
        const double frac = 0.4 / (1.0 + wv * std::exp(-0.5 * dv)) +
                            0.3 / (1.0 + wv * std::exp(-0.2 * dv)) +
                            0.2 / (1.0 + wv * std::exp(0.1 * dv)) +
                            0.1 / (1.0 + wv * std::exp(0.3 * dv));
        const double ref1 = std::max(0.0, (wv - tv) * frac);
        const double ref2 = std::max(0.0, 0.25 * frac - 0.05 * tv);
        check(std::fabs(r1[k] - ref1) <= 1e-13 * std::max(1.0, std::fabs(ref1)),
              "staged benefit matches reference");
        check(std::fabs(r2[k] - ref2) <= 1e-13 * std::max(1.0, std::fabs(ref2)),
              "staged reserve matches reference");
      }
    }
  }
}

}  // namespace

int main() {
  try {
    check_sharing();
    check_reuse();
    check_extreme_constants();
    check_staged_coordinates();
    check_shared_staged_cuts_across_leaf_names();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("Checked shared tables, reused functions and extreme constants.");
  return 0;
}
