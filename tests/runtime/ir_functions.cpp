// Tables of IR functions within one solve: what they share and how constants are applied.
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include <smkov/solve/solve.h>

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

}  // namespace

int main() {
  try {
    check_sharing();
    check_reuse();
    check_extreme_constants();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("Checked shared tables, reused functions and extreme constants.");
  return 0;
}
