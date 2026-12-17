// Verify shared-state grouped CPU execution against individual execution across
// scheduled events, weighted views, duration events, native rows, support
// tracking, and NaN hazard propagation.

#include <smkov/cpu/solver.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int kSteps = 32;
constexpr int kRecordEvery = 4;

struct Fixture {
  static constexpr double kEntry = 0.04;
  static constexpr double kAmount = -40.0;
  static constexpr double kInitial[] = {1.0, 0.0, 0.0};
  std::vector<double> exit_rates;
  std::vector<double> amounts;
  smkov::ModelSpec spec;

  explicit Fixture(int individuals, bool varies_amount, bool varies_event)
      : exit_rates(kSteps), amounts(individuals) {
    for (int cell = 0; cell < kSteps; ++cell)
      exit_rates[cell] = 0.05 + 0.002 * cell;
    for (int individual = 0; individual < individuals; ++individual)
      amounts[individual] = kAmount - individual;
    spec.B = individuals;
    spec.S = 3;
    spec.N = kSteps;
    spec.Wt = kSteps;
    spec.Kr = kSteps;
    spec.h = 0.125;
    spec.whole = true;
    spec.slots = 3;
    spec.record_every = kRecordEvery;
    spec.rec_mask = 23;
    spec.need_density = true;
    spec.point_init = kInitial;
    spec.point_init_len = 3;
    spec.init_ss = 1;
    spec.states.resize(3);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back({1, {}, table(&kEntry, 1, 0, 0)});
    spec.states[1].incoming = true;
    spec.states[1].exits.push_back({2, table(exit_rates.data(), exit_rates.size(), 0, 1), {}});
    spec.states[2].incoming = true;
    smkov::TaskSpec payment;
    payment.kind = smkov::model::SCHEDULED_EVENT;
    payment.point =
        varies_amount ? table(amounts.data(), amounts.size(), 1, 0) : table(&kAmount, 1, 0, 0);
    payment.ev_idx.assign(individuals, 5);
    if (varies_event)
      payment.ev_idx.back() = 2;
    spec.tasks.push_back(std::move(payment));
    spec.atts.push_back({0, true, {}});
    spec.views = {{{}, {}, false, {{0}}}, {{}, {}, true, {{0}}}};
  }

  static smkov::ExprSpec table(const double* values, std::size_t len, long individuals,
                               long duration) {
    smkov::FactorSpec factor;
    factor.v = values;
    factor.len = len;
    factor.sb = individuals;
    factor.sk = duration;
    return {{{factor}}};
  }
};

template <class V>
bool close_vec(const V& a, const V& b, double tol = 1e-12) {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double diff = std::fabs(a[i] - b[i]);
    if (std::isnan(a[i]) != std::isnan(b[i]) ||
        (!std::isnan(a[i]) && diff > tol * (1.0 + std::fabs(b[i])))) {
      return false;
    }
  }
  return true;
}

bool close_solvers(const smkov::Solver& a, const smkov::Solver& b, double tol = 1e-12) {
  for (int type = 0; type < 5; ++type) {
    if (!close_vec(a.rec[type], b.rec[type], tol))
      return false;
  }
  return close_vec(a.stream_rec, b.stream_rec, tol) && close_vec(a.terminal, b.terminal, tol);
}

void native_exit_fn(double t, const double* d, int n, const double* x, const double* par,
                    double* out) {
  for (int k = 0; k < n; ++k)
    out[k] = par[0] * (1.0 + 0.05 * t + 0.02 * x[0] + 0.01 * d[k]);
}

void native_pay_fn(double t, const double* d, int n, const double* x, const double* par,
                   double* out) {
  for (int k = 0; k < n; ++k)
    out[k] = par[0] * (10.0 + x[0] + 0.5 * t + 0.25 * d[k]);
}

bool check_native_rows() {
  constexpr int kInd = 13;
  std::vector<double> exit_rates(kSteps);
  for (int cell = 0; cell < kSteps; ++cell)
    exit_rates[cell] = 0.05 + 0.002 * cell;
  std::vector<double> times(kSteps);
  for (int step = 0; step < kSteps; ++step)
    times[step] = (step + 0.5) * 0.125;
  std::vector<double> durs(kSteps, 0.0);
  std::vector<double> covs(kInd);
  for (int i = 0; i < kInd; ++i)
    covs[i] = 1.0 + 0.3 * i;
  const double par[1] = {0.03};
  auto make_native = [&](sm_kernel_row_fn fn) {
    smkov::FactorSpec f;
    f.fn = fn;
    f.t = {times.data(), times.size(), 0, 1, 0};
    f.d = {durs.data(), durs.size(), 0, 1, 0};
    f.x = covs.data();
    f.x_len = covs.size();
    f.nx = 1;
    f.par = par;
    f.par_len = 1;
    return smkov::ExprSpec{{{f}}};
  };

  smkov::ModelSpec spec;
  spec.B = kInd;
  spec.S = 3;
  spec.N = kSteps;
  spec.Wt = kSteps;
  spec.Kr = kSteps;
  spec.h = 0.125;
  spec.whole = true;
  spec.slots = 3;
  spec.record_every = kRecordEvery;
  spec.rec_mask = 1;
  spec.need_density = false;
  spec.point_init = Fixture::kInitial;
  spec.point_init_len = 3;
  spec.init_ss = 1;
  spec.states.resize(3);
  spec.states[0].has_point = true;
  spec.states[0].exits.push_back({1, {}, make_native(&native_exit_fn)});
  spec.states[1].incoming = true;
  spec.states[1].exits.push_back(
      {2, Fixture::table(exit_rates.data(), exit_rates.size(), 0, 1), {}});
  spec.states[2].incoming = true;
  smkov::TaskSpec rate;
  rate.kind = smkov::model::STATE_RATE;
  rate.state = 0;
  rate.point = make_native(&native_pay_fn);
  spec.tasks.push_back(std::move(rate));
  spec.atts.push_back({0, false, {}});
  spec.views = {{{}, {}, false, {{0}}}, {{}, {}, true, {{0}}}};

  smkov::Solver single(spec);
  smkov::Solver multi(spec);
  smkov::solve_whole(single, 1, [] {}, false);
  smkov::solve_whole(multi, 3, [] {}, true);
  return close_solvers(single, multi);
}

bool check_sched_group_weighted_views() {
  Fixture fixture(17, false, true);
  fixture.spec.rec_mask = 1;
  const double second_amount = 25.0;
  smkov::TaskSpec second = fixture.spec.tasks.front();
  second.point = Fixture::table(&second_amount, 1, 0, 0);
  second.ev_idx.front() = 9;
  fixture.spec.tasks.push_back(std::move(second));
  fixture.spec.atts.push_back({1, true, {}});
  fixture.spec.views[0].sources = {{0, 1}};
  fixture.spec.views[1].sources = {{0, 1}};
  fixture.spec.views[0].coeffs = {{-2.5, 0.25}};
  fixture.spec.views[1].coeffs = {{-1.75, 0.5}};
  smkov::Solver ref(fixture.spec);
  smkov::Solver grouped(fixture.spec);
  smkov::solve_whole(ref, 1, [] {}, false);
  smkov::solve_whole(grouped, 3, [] {}, true);
  return grouped.shared_states && close_solvers(ref, grouped);
}

bool check_dur_group_weighted_views(bool varies_amount) {
  constexpr int kInd = 17;
  std::vector<double> amounts(varies_amount ? kInd : 1);
  for (std::size_t i = 0; i < amounts.size(); ++i)
    amounts[i] = 100.0 + 10.0 * static_cast<double>(i);
  std::vector<double> exit_rates(kSteps);
  for (int cell = 0; cell < kSteps; ++cell)
    exit_rates[cell] = 0.05 + 0.002 * cell;
  smkov::ModelSpec spec;
  spec.B = kInd;
  spec.S = 3;
  spec.N = kSteps;
  spec.Wt = kSteps;
  spec.Kr = kSteps;
  spec.h = 0.125;
  spec.whole = true;
  spec.slots = 3;
  spec.record_every = kRecordEvery;
  spec.rec_mask = 1;
  spec.need_density = true;
  spec.point_init = Fixture::kInitial;
  spec.point_init_len = 3;
  spec.init_ss = 1;
  spec.states.resize(3);
  spec.states[0].has_point = true;
  spec.states[0].exits.push_back({1, {}, Fixture::table(&Fixture::kEntry, 1, 0, 0)});
  spec.states[1].incoming = true;
  spec.states[1].exits.push_back(
      {2, Fixture::table(exit_rates.data(), exit_rates.size(), 0, 1), {}});
  spec.states[2].incoming = true;
  smkov::TaskSpec dur;
  dur.kind = smkov::model::DURATION_EVENT;
  dur.state = 1;
  dur.value = Fixture::table(amounts.data(), amounts.size(), varies_amount ? 1 : 0, 0);
  dur.dur_cell.resize(kInd);
  dur.dur_trig.assign(kInd, -1);
  for (int individual = 0; individual < kInd; ++individual)
    dur.dur_cell[individual] = 2 + (individual % 5);
  spec.tasks.push_back(std::move(dur));
  spec.atts.push_back({0, true, {}});
  smkov::ViewSpec vw;
  vw.terminal = true;
  vw.sources = {{0}};
  vw.coeffs = {{-3.25}};
  spec.views = {std::move(vw)};

  smkov::Solver ref(spec);
  smkov::Solver grouped(spec);
  smkov::solve_whole(ref, 1, [] {}, false);
  smkov::solve_whole(grouped, 3, [] {}, true);
  return grouped.shared_states && close_solvers(ref, grouped);
}

bool check_shared_five_track_support() {
  constexpr int kTailSteps = 32;
  constexpr int kKr = 8;
  constexpr int kWt = kKr + 1;
  std::vector<double> r_early(kTailSteps, 0.08);
  std::vector<double> r_late(kTailSteps, 0.0);
  std::vector<double> r_latest(kTailSteps, 0.0);
  for (int n = 12; n < kTailSteps; ++n)
    r_late[n] = 0.06;
  for (int n = 20; n < kTailSteps; ++n)
    r_latest[n] = 0.05;
  std::vector<double> r_exit(kWt);
  for (int k = 0; k < kWt; ++k)
    r_exit[k] = 0.04 + 0.005 * k;
  const double pay = 10.0;
  const double init[7] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  auto tab_n = [](const std::vector<double>& v) {
    smkov::FactorSpec f;
    f.v = v.data();
    f.len = v.size();
    f.sn = 1;
    return smkov::ExprSpec{{{f}}};
  };

  smkov::ModelSpec spec;
  spec.B = 5;
  spec.S = 7;
  spec.N = kTailSteps;
  spec.Kr = kKr;
  spec.Wt = kWt;
  spec.has_tail = true;
  spec.h = 0.125;
  spec.whole = true;
  spec.slots = 3;
  spec.record_every = kRecordEvery;
  spec.rec_mask = 23;
  spec.need_density = true;
  spec.point_init = init;
  spec.point_init_len = 7;
  spec.init_sb = 0;
  spec.init_ss = 1;
  spec.states.resize(7);
  spec.states[0].has_point = true;
  spec.states[0].exits.push_back({1, {}, tab_n(r_late)});
  spec.states[0].exits.push_back({3, {}, tab_n(r_early)});
  spec.states[0].exits.push_back({5, {}, tab_n(r_latest)});
  const auto ex_d = Fixture::table(r_exit.data(), r_exit.size(), 0, 1);
  for (int s = 1; s <= 5; ++s) {
    spec.states[s].incoming = true;
    spec.states[s].exits.push_back({6, ex_d, {}});
  }
  spec.states[6].incoming = true;
  const auto pay_e = Fixture::table(&pay, 1, 0, 0);
  for (int st : {1, 3}) {
    smkov::TaskSpec tk;
    tk.kind = smkov::model::STATE_RATE;
    tk.state = st;
    tk.grid = pay_e;
    tk.inflow = pay_e;
    spec.tasks.push_back(std::move(tk));
  }
  spec.atts = {{0, false, {}}, {1, false, {}}};
  spec.views = {{{}, {}, false, {{0, 1}}}, {{}, {}, true, {{0, 1}}}};

  smkov::Solver ref(spec);
  smkov::Solver grouped(spec);
  smkov::solve_whole(ref, 1, [] {}, false);
  smkov::solve_whole(grouped, 3, [] {}, true);
  return grouped.shared_states && close_solvers(ref, grouped);
}

bool check_nan_survival() {
  Fixture fixture(8, false, false);
  fixture.exit_rates[6] = std::numeric_limits<double>::quiet_NaN();
  smkov::Solver single(fixture.spec);
  smkov::Solver grouped(fixture.spec);
  single.run_whole(0, fixture.spec.B, 1, false);
  grouped.run_whole(0, fixture.spec.B, 2, true);
  const int rows = kSteps / kRecordEvery + 1;
  const std::size_t off_s1 = static_cast<std::size_t>(1) * fixture.spec.B * rows;
  for (int b = 0; b < fixture.spec.B; ++b) {
    const std::size_t idx = off_s1 + static_cast<std::size_t>(b) * rows + (rows - 1);
    if (!std::isnan(single.rec[0][idx]) || !std::isnan(grouped.rec[0][idx]))
      return false;
  }
  return true;
}

}  // namespace

int main() {
  for (int scenario = 0; scenario < 3; ++scenario) {
    const Fixture fixture(97, scenario == 1, scenario == 2);
    smkov::Solver base(fixture.spec);
    smkov::Solver shared(fixture.spec);
    smkov::solve_whole(base, 1, [] {}, false);
    smkov::solve_whole(shared, 3, [] {}, true);
    if (!shared.shared_states || !close_solvers(base, shared)) {
      std::fputs("grouped shared-state outputs differ from individual execution\n", stderr);
      return 1;
    }
  }
  if (!check_native_rows()) {
    std::fputs("native row multi-threaded outputs differ from single-threaded\n", stderr);
    return 1;
  }
  if (!check_sched_group_weighted_views()) {
    std::fputs("scheduled grouped weighted view outputs differ from individual execution\n", stderr);
    return 1;
  }
  for (const bool varies_amount : {false, true}) {
    if (!check_dur_group_weighted_views(varies_amount)) {
      std::fprintf(stderr, "duration grouped outputs differ (%s amounts)\n",
                   varies_amount ? "individual" : "shared");
      return 1;
    }
  }
  if (!check_nan_survival()) {
    std::fputs("NaN survival mass was silently zeroed instead of propagating NaN\n", stderr);
    return 1;
  }
  if (!check_shared_five_track_support()) {
    std::fputs("5-state shared-state track_support differs from individual execution\n", stderr);
    return 1;
  }
  return 0;
}
