// Rows that several functions share: a row group gives the numbers of its rows evaluated one by
// one, and is evaluated once per individual and step, in the generic and the fused kernel.

#include <smkov/fused.h>
#include <smkov/solver.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kIndividuals = 7;
constexpr int kSteps = 24;
constexpr int kCells = 10;  // regular duration cells; durations beyond them share the tail cell
constexpr double kStep = 0.25;

std::atomic<long> group_calls{0};

// The three rows share sin(t * d + x): two intensities and a payment rate.
double shared(double t, double d, double x) {
  return std::sin(t * d + x);
}
double sickness(double t, double d, double x) {
  return 0.05 + 0.03 * shared(t, d, x) * shared(t, d, x);
}
double recovery(double t, double d, double x) {
  return 0.2 + 0.1 * shared(t, d, x) + 0.01 * d;
}
double benefit(double t, double d, double x) {
  return 100.0 * (1.5 + shared(t, d, x));
}

// Duration cells evaluated by the rows one by one.
std::atomic<long> row_points{0};

template <double (*f)(double, double, double)>
void row(double t, const double* d, int n, const double* x, const double*, double* out) {
  row_points += n;
  for (int k = 0; k < n; ++k) {
    out[k] = f(t, d[k], x[0]);
  }
}

void rows(double t, const double* d, int n, const double* x, const double*, double* out,
          int stride) {
  ++group_calls;
  for (int k = 0; k < n; ++k) {
    out[k] = sickness(t, d[k], x[0]);
    out[stride + k] = recovery(t, d[k], x[0]);
    out[2 * stride + k] = benefit(t, d[k], x[0]);
  }
}

struct Model {
  std::vector<double> times;
  std::vector<double> durations;
  std::vector<double> data;
  double par = 0.0;
  double initial[2] = {1.0, 0.0};
  double point_rate = 0.05;  // the intensity of the initial point mass
  double arrival = 150.0;    // the benefit at the duration of arrival
  smkov::ModelSpec spec;

  smkov::ExprSpec compiled(smkov::sm_row_fn fn, int output, bool grouped) {
    smkov::FactorSpec factor;
    factor.fn = fn;
    factor.t = {times.data(), times.size(), 0, 1, 0};
    factor.d = {durations.data(), durations.size(), 0, 0, 1};
    factor.x = data.data();
    factor.x_len = data.size();
    factor.nx = 1;
    factor.par = &par;
    factor.par_len = 1;
    if (grouped) {
      factor.group = 0;
      factor.output = output;
    }
    return {{{factor}}};
  }

  Model(bool grouped, bool track_active, int slots)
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
    spec.slots = slots;
    spec.record_every = 4;
    spec.rec_mask = 1;
    spec.need_density = true;
    spec.track_active = track_active;
    spec.point_init = initial;
    spec.point_init_len = 2;
    spec.init_ss = 1;
    spec.states.resize(2);
    spec.states[0].has_point = true;
    spec.states[0].incoming = true;
    smkov::FactorSpec point;
    point.v = &point_rate;
    point.len = 1;
    spec.states[0].exits.push_back({1, compiled(&row<sickness>, 0, grouped), {{{point}}}});
    spec.states[1].incoming = true;
    spec.states[1].exits.push_back({0, compiled(&row<recovery>, 1, grouped), {}});
    smkov::TaskSpec rate;
    rate.kind = 0;
    rate.state = 1;
    rate.grid = compiled(&row<benefit>, 2, grouped);
    smkov::FactorSpec inflow;
    inflow.v = &arrival;
    inflow.len = 1;
    rate.inflow = {{{inflow}}};
    spec.tasks.push_back(std::move(rate));
    spec.atts.push_back({0, false, {}});
    spec.views = {{{}, {}, false, {{0}}}, {{}, {}, true, {{0}}}};
    if (grouped) {
      smkov::RowGroupSpec group;
      group.fn = &rows;
      group.t = {times.data(), times.size(), 0, 1, 0};
      group.d = {durations.data(), durations.size(), 0, 0, 1};
      group.x = data.data();
      group.x_len = data.size();
      group.nx = 1;
      group.par = &par;
      group.par_len = 1;
      group.outputs = 3;
      spec.groups.push_back(group);
    }
  }
};

// The fused kernel of Model: the same structure with and without the group, which the kernel
// reads at run time.
using namespace smkov::fused;
struct FusedModel
    : model<1, 1, 1, 1, 0,
            list<state<0, 1, 1, 0,
                       list<exit_<0, 1, expr<term<nat<0, -1, 1, 1>>>, expr<term<tab<1, 0>>>>>>,
                 state<1, 0, 1, 0, list<exit_<1, 0, expr<term<nat<2, -1, 1, 1>>>, expr<>>>>>,
            list<task<0, 1, -1, expr<term<nat<3, -1, 1, 1>>>, expr<>, expr<term<tab<4, 0>>>, expr<>,
                      expr<>>>,
            list<att<0, 0, expr<>>>,
            list<view<0, 0, expr<>, expr<>, src<0>>, view<1, 0, expr<>, expr<>, src<0>>>> {};
using FusedKernel = kernel<FusedModel>;

std::atomic<long> fused_solves{0};

smkov::KernelEntry fused_entry() {
  smkov::KernelEntry result;
  result.lanes = [] { return FusedKernel::kLanes; };
  result.work = [](const sm_kernel_io* io) { return sizeof(double) * FusedKernel::workspace(io); };
  result.check = [](const sm_kernel_io* io) { return io->abi == SM_KERNEL_ABI ? 0 : 1; };
  result.solve = [](const sm_kernel_io* io, const int* members, int count, int, void* workspace) {
    ++fused_solves;
    FusedKernel::solve(io, members, count, static_cast<double*>(workspace));
    return 0;
  };
  return result;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

int check(bool track_active, int threads) {
  Model apart(false, track_active, threads);
  Model together(true, track_active, threads);
  smkov::Solver one_by_one(apart.spec);
  smkov::Solver grouped(together.spec);
  smkov::solve_whole(one_by_one, threads, nullptr, [] {});
  group_calls = 0;
  smkov::solve_whole(grouped, threads, nullptr, [] {});
  int failures = 0;
  if (!same_bits(one_by_one.rec[0], grouped.rec[0]) ||
      !same_bits(one_by_one.stream_rec, grouped.stream_rec)) {
    std::printf("FAIL: grouped rows differ (track_active %d, threads %d)\n", track_active, threads);
    ++failures;
  }
  // State 0 holds mass at every step, so its intensity asks for the group at every step.
  const long expected = static_cast<long>(kIndividuals) * kSteps;
  if (group_calls != expected) {
    std::printf("FAIL: the group ran %ld times, not once per individual and step (%ld)\n",
                group_calls.load(), expected);
    ++failures;
  }
  return failures;
}

bool close(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!(std::fabs(a[i] - b[i]) <= 1e-12 * (1.0 + std::fabs(b[i])))) {
      return false;
    }
  }
  return true;
}

// The fused kernel reads the group too: the same numbers as its rows one by one (bit for bit)
// and as the generic kernel (to rounding), with one group call per individual and step.
int check_fused(bool track_active, int threads) {
  Model apart(false, track_active, threads);
  Model together(true, track_active, threads);
  smkov::Solver generic(apart.spec);
  smkov::Solver one_by_one(apart.spec);
  smkov::Solver grouped(together.spec);
  const smkov::KernelEntry entry = fused_entry();
  smkov::solve_whole(generic, threads, nullptr, [] {});
  smkov::solve_whole(one_by_one, threads, &entry, [] {});
  group_calls = 0;
  fused_solves = 0;
  smkov::solve_whole(grouped, threads, &entry, [] {});
  int failures = 0;
  if (fused_solves == 0) {
    std::printf("FAIL: the fused kernel did not run (track_active %d, threads %d)\n", track_active,
                threads);
    ++failures;
  }
  if (!same_bits(one_by_one.rec[0], grouped.rec[0]) ||
      !same_bits(one_by_one.stream_rec, grouped.stream_rec)) {
    std::printf("FAIL: fused grouped rows differ (track_active %d, threads %d)\n", track_active,
                threads);
    ++failures;
  }
  if (!close(grouped.rec[0], generic.rec[0]) || !close(grouped.stream_rec, generic.stream_rec)) {
    std::printf("FAIL: fused and generic kernels differ (track_active %d, threads %d)\n",
                track_active, threads);
    ++failures;
  }
  const long expected = static_cast<long>(kIndividuals) * kSteps;
  if (group_calls != expected) {
    std::printf("FAIL: the fused group ran %ld times, not once per individual and step (%ld)\n",
                group_calls.load(), expected);
    ++failures;
  }
  return failures;
}

// Both kernels evaluate rows only over cells that can hold density: while no mass has left
// the point mass, the fused kernel must not evaluate a whole row per step (it did, and so ran
// slower than the generic kernel on expensive rows).
[[maybe_unused]] int check_support(double point_rate) {
  long points[2] = {0, 0};
  const smkov::KernelEntry entry = fused_entry();
  for (const bool fused : {false, true}) {
    Model model(false, true, 1);
    model.point_rate = point_rate;
    smkov::Solver solver(model.spec);
    row_points = 0;
    fused_solves = 0;
    smkov::solve_whole(solver, 1, fused ? &entry : nullptr, [] {});
    if (fused && fused_solves == 0) {
      std::printf("FAIL: the fused kernel did not run (point rate %g)\n", point_rate);
      return 1;
    }
    points[fused] = row_points;
  }
  if (points[1] > points[0]) {
    std::printf(
        "FAIL: the fused kernel evaluated %ld row cells, the generic kernel %ld "
        "(point rate %g)\n",
        points[1], points[0], point_rate);
    return 1;
  }
  return 0;
}

}  // namespace

int main() {
  int failures = 0;
  for (const bool track_active : {true, false}) {
    for (const int threads : {1, 2}) {
      failures += check(track_active, threads);
      failures += check_fused(track_active, threads);
    }
  }
#ifndef SMKOV_COUNTERS
  // A counting build visits every cell on purpose, so it does not track the support.
  for (const double point_rate : {0.0, 0.05}) {
    failures += check_support(point_rate);
  }
#endif
  if (failures == 0) {
    std::printf("row_groups: ok\n");
  }
  return failures == 0 ? 0 : 1;
}
