// The generic solver skips the duration cells that hold no probability.
//
// With a duration limit, everybody who has been in a state for longer shares one
// last cell. If nobody enters the state for a while, that cell is the only one in
// use, and the next arrivals land in cell 0 again. The window of cells in use has
// to follow both.
//
// The reference solves the same model with all cells (`track_active = false`), so
// it has no window that can be wrong. Entry rates are switched on and off at random
// steps, and the limits are shorter and longer than the pauses. Both must also keep
// a total probability of one.
//
//   smkov_duration_windows [models] [first seed]

#include <smkov/cpu/solver.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr double kTolerance = 1e-13;
constexpr int kStates = 4;

struct Tables {
  int steps = 0;
  int cells = 0;  // the regular duration cells, without the last one
  std::vector<double> entry;
  std::vector<double> back;
  std::vector<double> leave;
  std::vector<double> pay;
};

smkov::ExprSpec table(const std::vector<double>& values, long step, long cell) {
  smkov::FactorSpec factor;
  factor.v = values.data();
  factor.len = values.size();
  factor.sn = step;
  factor.sk = cell;
  return {{{factor}}};
}

// A rate that is zero in random intervals. The sequence of std::mt19937 is the same
// on every platform.
std::vector<double> paused_rate(std::mt19937& engine, int steps) {
  std::vector<double> rate(static_cast<std::size_t>(steps));
  bool on = true;
  int left = 0;
  for (double& value : rate) {
    if (left-- == 0) {
      on = !on;
      left = static_cast<int>(engine() % 24u);
    }
    value = on ? 0.1 + 0.8 * (engine() / 4294967296.0) : 0.0;
  }
  return rate;
}

Tables make_tables(unsigned seed) {
  std::mt19937 engine(seed);
  Tables t;
  t.steps = 40 + static_cast<int>(engine() % 60u);
  t.cells = 1 + static_cast<int>(engine() % 16u);
  t.entry = paused_rate(engine, t.steps);
  t.back = paused_rate(engine, t.steps);
  const std::size_t width = static_cast<std::size_t>(t.cells) + 1;
  for (std::size_t i = 0; i < static_cast<std::size_t>(t.steps) * width; ++i) {
    t.leave.push_back(0.1 + 0.5 * (engine() / 4294967296.0));
    t.pay.push_back(1.0 + engine() / 4294967296.0);
  }
  return t;
}

// 0 -> 1 -> 2 with pauses in the entry, 2 -> 1 with pauses of its own, and 1 -> 3.
std::vector<double> solve(const Tables& t, bool track_active) {
  static const double kInitial[kStates] = {1.0, 0.0, 0.0, 0.0};
  const long width = t.cells + 1;
  smkov::ModelSpec spec;
  spec.B = 1;
  spec.S = kStates;
  spec.N = t.steps;
  spec.Kr = t.cells;
  spec.Wt = t.cells + 1;
  spec.has_tail = true;
  spec.h = 0.25;
  spec.whole = true;
  spec.record_every = 1;
  spec.rec_mask = 1;
  spec.need_density = true;
  spec.track_active = track_active;
  spec.point_init = kInitial;
  spec.point_init_len = kStates;
  spec.init_sb = kStates;
  spec.init_ss = 1;
  spec.states.resize(kStates);
  spec.states[0].has_point = true;
  spec.states[0].exits.push_back({1, table(t.entry, 1, 0), table(t.entry, 1, 0)});
  spec.states[1].incoming = true;
  spec.states[1].exits.push_back({2, table(t.leave, width, 1), {}});
  spec.states[1].exits.push_back({3, table(t.leave, width, 1), {}});
  spec.states[2].incoming = true;
  spec.states[2].exits.push_back({1, table(t.back, 1, 0), {}});
  spec.states[3].incoming = true;
  smkov::TaskSpec rate;
  rate.kind = smkov::model::STATE_RATE;
  rate.state = 1;
  rate.grid = table(t.pay, width, 1);
  rate.inflow = table(t.pay, width, 1);
  spec.tasks.push_back(rate);
  spec.atts.push_back({0, false, {}});
  spec.views.push_back({{}, {}, true, {{0}}});
  smkov::Solver solver(spec);
  solver.run_whole(0, 1, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
  std::vector<double> out(solver.rec[0].begin(), solver.rec[0].end());
  out.push_back(solver.terminal[0]);
  return out;
}

bool check(unsigned seed) {
  const Tables t = make_tables(seed);
  const std::vector<double> got = solve(t, true);
  const std::vector<double> want = solve(t, false);
  if (got.size() != want.size())
    return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double scale = std::fmax(1.0, std::fabs(want[i]));
    if (!(std::fabs(got[i] - want[i]) <= kTolerance * scale)) {
      std::fprintf(stderr, "FAIL seed %u, %d steps, %d cells, value %zu: %.17g, all cells %.17g\n",
                   seed, t.steps, t.cells, i, got[i], want[i]);
      return false;
    }
  }
  const std::size_t times = (got.size() - 1) / kStates;
  for (std::size_t n = 0; n < times; ++n) {
    double total = 0;
    for (std::size_t s = 0; s < kStates; ++s)
      total += want[s * times + n];
    if (!(std::fabs(total - 1.0) <= kTolerance)) {
      std::fprintf(stderr, "FAIL seed %u: the probability at record %zu is %.17g\n", seed, n,
                   total);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const int models = argc > 1 ? std::atoi(argv[1]) : 400;
  const unsigned first = argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)) : 1;
  int failures = 0;
  for (int i = 0; i < models; ++i)
    failures += check(first + static_cast<unsigned>(i)) ? 0 : 1;
  if (failures != 0)
    std::fprintf(stderr, "%d of %d models failed\n", failures, models);
  return failures == 0 && models > 0 ? 0 : 1;
}
