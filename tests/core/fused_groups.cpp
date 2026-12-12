// Verify shared fused SIMD results against ordinary lanes with the same model.

#include <smkov/cpu/fused.h>
#include <smkov/cpu/solver.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace smkov::fused;

struct GroupModel
    : model<0, 23, 1, 1, 0,
            list<state<0, 1, 0, 0, list<exit_<0, 1, expr<>, expr<term<tab<0, 0>>>>>>,
                 state<1, 0, 1, 0, list<exit_<1, 2, expr<term<tab<1, 1>>>, expr<>>>>,
                 state<2, 0, 1, 0, list<>>>,
            list<task<SCHEDULED, 0, -1, expr<>, expr<term<tab<2, 0>>>, expr<>, expr<>, expr<>>>,
            list<att<0, 1, expr<>>>,
            list<view<0, 0, expr<>, expr<>, src<0>>, view<1, 0, expr<>, expr<>, src<0>>>> {};

using GroupKernel = kernel<GroupModel>;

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
    spec.rec_mask = GroupModel::rec_mask;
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
    payment.kind = SCHEDULED;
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

template <class Kernel>
smkov::KernelEntry entry(bool group) {
  smkov::KernelEntry result;
  result.group = group;
  result.lanes = [] { return Kernel::kLanes; };
  result.work = [](const sm_kernel_io* io) { return sizeof(double) * Kernel::workspace(io); };
  result.check = [](const sm_kernel_io* io) { return io->abi == SM_KERNEL_ABI ? 0 : 1; };
  result.solve = [](const sm_kernel_io* io, const int* members, int count, int, void* workspace) {
    Kernel::solve(io, members, count, static_cast<double*>(workspace));
    return 0;
  };
  return result;
}

template <class V>
bool identical(const V& a, const V& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

bool identical(const smkov::Solver& a, const smkov::Solver& b) {
  for (int type = 0; type < 5; ++type) {
    if (!identical(a.rec[type], b.rec[type]))
      return false;
  }
  return identical(a.stream_rec, b.stream_rec) && identical(a.terminal, b.terminal);
}

// Model with native (non-tabulated) leaves on point exits and state-rate
// payments alongside a duration-dependent table state: must use SIMD row lanes
// and match the generic solver elementwise.
struct NativeRowLanesModel
    : model<0, 1, 1, 1, 0,
            list<state<0, 1, 0, 0, list<exit_<0, 1, expr<>, expr<term<nat<0, -1, 0, 0>>>>>>,
                 state<1, 0, 1, 0, list<exit_<1, 2, expr<term<tab<1, 1>>>, expr<>>>>,
                 state<2, 0, 1, 0, list<>>>,
            list<task<STATE_RATE, 0, -1, expr<>, expr<term<nat<2, -1, 0, 0>>>, expr<>, expr<>,
                      expr<>>>,
            list<att<0, 0, expr<>>>,
            list<view<0, 0, expr<>, expr<>, src<0>>, view<1, 0, expr<>, expr<>, src<0>>>> {};

using NativeRowLanesKernel = kernel<NativeRowLanesModel>;

void native_exit_fn(double t, const double* d, int n, const double* x, const double*, double* out) {
  for (int i = 0; i < n; ++i)
    out[i] = 0.03 + 0.005 * x[0] + 0.004 * t + 0.002 * d[i];
}

void native_pay_fn(double t, const double*, int n, const double* x, const double*, double* out) {
  for (int i = 0; i < n; ++i)
    out[i] = -50.0 - 3.0 * x[0] - 2.0 * t;
}

template <class V>
bool close_vec(const V& a, const V& b, double tol) {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!(std::abs(a[i] - b[i]) <= tol))
      return false;
  }
  return true;
}

bool check_native_row_lanes() {
#if SM_HAVE_SIMD && !defined(SMKOV_COUNTERS)
  static_assert(NativeRowLanesKernel::kUseRowLanes,
                "native point/payment leaves must activate SIMD row lanes");
#endif
  constexpr int kInd = 13;
  std::vector<double> exit_rates(kSteps);
  for (int k = 0; k < kSteps; ++k)
    exit_rates[k] = 0.06 + 0.003 * k;
  std::vector<double> t_vals(kSteps);
  for (int n = 0; n < kSteps; ++n)
    t_vals[n] = (n + 0.5) * 0.125;
  std::vector<double> d_zero(1, 0.0);
  std::vector<double> x_cov(kInd);
  for (int b = 0; b < kInd; ++b)
    x_cov[b] = 1.0 + 0.25 * b;

  double par_dummy = 0.0;
  auto make_native = [&](smkov::sm_row_fn fn) -> smkov::ExprSpec {
    smkov::FactorSpec f;
    f.fn = fn;
    f.t = {t_vals.data(), t_vals.size(), 0, 1, 0};
    f.d = {d_zero.data(), d_zero.size(), 0, 0, 0};
    f.x = x_cov.data();
    f.x_len = x_cov.size();
    f.nx = 1;
    f.par = &par_dummy;
    f.par_len = 1;
    return {{{f}}};
  };

  smkov::ModelSpec spec;
  spec.B = kInd;
  spec.S = 3;
  spec.N = kSteps;
  spec.Wt = kSteps;
  spec.Kr = kSteps;
  spec.h = 0.125;
  spec.whole = true;
  spec.slots = 1;
  spec.record_every = kRecordEvery;
  spec.rec_mask = NativeRowLanesModel::rec_mask;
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
  rate.kind = STATE_RATE;
  rate.state = 0;
  rate.point = make_native(&native_pay_fn);
  spec.tasks.push_back(std::move(rate));
  spec.atts.push_back({0, false, {}});
  spec.views = {{{}, {}, false, {{0}}}, {{}, {}, true, {{0}}}};

  const auto ke = entry<NativeRowLanesKernel>(false);
  smkov::Solver ref(spec);
  smkov::Solver fused(spec);
  smkov::solve_whole(ref, 1, nullptr, [] {});
  smkov::solve_whole(fused, 1, &ke, [] {});
  return close_vec(ref.rec[0], fused.rec[0], 1e-12) &&
         close_vec(ref.stream_rec, fused.stream_rec, 1e-12) &&
         close_vec(ref.terminal, fused.terminal, 1e-12);
}

// Regression test: grouped scheduled-event and duration-task fast paths must
// preserve signed/scaled view coefficients (`wview`) identically to the generic solver.
struct SchedWeightedModel
    : model<0, 1, 1, 1, 0,
            list<state<0, 1, 0, 0, list<exit_<0, 1, expr<>, expr<term<tab<0, 0>>>>>>,
                 state<1, 0, 1, 0, list<exit_<1, 2, expr<term<tab<1, 1>>>, expr<>>>>,
                 state<2, 0, 1, 0, list<>>>,
            list<task<SCHEDULED, 0, -1, expr<>, expr<term<tab<2, 0>>>, expr<>, expr<>, expr<>>,
                 task<SCHEDULED, 0, -1, expr<>, expr<term<tab<3, 0>>>, expr<>, expr<>, expr<>>>,
            list<att<0, 1, expr<>>, att<1, 1, expr<>>>,
            list<wview<0, 0, 0, expr<>, expr<>, src<0, 1>>,
                 wview<1, 0, 2, expr<>, expr<>, src<0, 1>>>> {};

struct DurWeightedModel
    : model<0, 1, 0, 1, 0,
            list<state<0, 1, 0, 0, list<exit_<0, 1, expr<>, expr<term<tab<0, 0>>>>>>,
                 state<1, 0, 1, 0, list<exit_<1, 2, expr<term<tab<1, 1>>>, expr<>>>>,
                 state<2, 0, 1, 0, list<>>>,
            list<task<DURATION, 1, -1, expr<>, expr<>, expr<>, expr<>, expr<term<tab<2, 0>>>>>,
            list<att<0, 1, expr<>>>, list<wview<1, 0, 0, expr<>, expr<>, src<0>>>> {};

bool check_sched_group_weighted_views() {
#ifndef SMKOV_COUNTERS
  static_assert(kernel<SchedWeightedModel>::kSchedGroupEligible,
                "fixture must exercise sched_group_step");
#endif
  Fixture fixture(17, false, true);
  fixture.spec.rec_mask = SchedWeightedModel::rec_mask;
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
  const auto ke = entry<kernel<SchedWeightedModel>>(true);
  smkov::Solver ref(fixture.spec);
  smkov::Solver grouped(fixture.spec);
  smkov::solve_whole(ref, 1, nullptr, [] {});
  smkov::solve_whole(grouped, 1, &ke, [] {});
  return grouped.shared_states && close_vec(ref.stream_rec, grouped.stream_rec, 1e-12) &&
         close_vec(ref.terminal, grouped.terminal, 1e-12);
}

// With `varies_amount`, every individual also has an amount of their own. The
// shared payment step reads one amount for the whole group, so it must not run.
bool check_dur_group_weighted_views(bool varies_amount) {
#ifndef SMKOV_COUNTERS
  static_assert(kernel<DurWeightedModel>::kDurGroupEligible,
                "fixture must exercise dur_group_step");
#endif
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
  spec.rec_mask = DurWeightedModel::rec_mask;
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
  dur.kind = DURATION;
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

  const auto ke = entry<kernel<DurWeightedModel>>(true);
  smkov::Solver ref(spec);
  smkov::Solver grouped(spec);
  smkov::solve_whole(ref, 1, nullptr, [] {});
  smkov::solve_whole(grouped, 1, &ke, [] {});
  return grouped.shared_states && close_vec(ref.terminal, grouped.terminal, 1e-12);
}

// 5 states sharing identical duration-dependent exit hazards (> kMaxCoStepStates = 4,
// exercising leads_share/follows) with a tail cell and staggered activation: leader (state 1)
// starts empty while follower (state 3) activates at step 0, then leader activates at step 12,
// and follower (state 5) activates at step 20. Must track support and match generic solver.
struct SharedFiveModel
    : model<1, 23, 1, 1, 0,
            list<state<0, 1, 0, 0,
                       list<exit_<0, 1, expr<>, expr<term<tab<0, 0>>>>,
                            exit_<1, 3, expr<>, expr<term<tab<1, 0>>>>,
                            exit_<2, 5, expr<>, expr<term<tab<2, 0>>>>>>,
                 state<1, 0, 1, 0, list<exit_<3, 6, expr<term<tab<3, 1>>>, expr<>>>>,
                 state<2, 0, 1, 0, list<exit_<4, 6, expr<term<tab<3, 1>>>, expr<>>>>,
                 state<3, 0, 1, 0, list<exit_<5, 6, expr<term<tab<3, 1>>>, expr<>>>>,
                 state<4, 0, 1, 0, list<exit_<6, 6, expr<term<tab<3, 1>>>, expr<>>>>,
                 state<5, 0, 1, 0, list<exit_<7, 6, expr<term<tab<3, 1>>>, expr<>>>>,
                 state<6, 0, 1, 0, list<>>>,
            list<task<STATE_RATE, 1, -1, expr<term<tab<4, 0>>>, expr<>, expr<term<tab<4, 0>>>,
                      expr<>, expr<>>,
                 task<STATE_RATE, 3, -1, expr<term<tab<4, 0>>>, expr<>, expr<term<tab<4, 0>>>,
                      expr<>, expr<>>>,
            list<att<0, 0, expr<>>, att<1, 0, expr<>>>,
            list<view<0, 0, expr<>, expr<>, src<0, 1>>, view<1, 0, expr<>, expr<>, src<0, 1>>>> {};

bool check_shared_five_track_support() {
  using K5 = kernel<SharedFiveModel>;
#ifndef SMKOV_COUNTERS
  static_assert(K5::leads_share<1>, "5-state shared class must use leads_share");
  static_assert(K5::follows<2> && K5::follows<5>, "followers must be marked follows");
  static_assert(K5::track_support<1> && K5::track_support<3> && K5::track_support<5>,
                "leads_share and followers must track support");
#endif
  constexpr int kInd = 4;
  constexpr int kN = 28;
  constexpr int kKr = 8;
  constexpr int kWt = kKr + 1;
  std::vector<double> r_late(kN, 0.0);
  std::vector<double> r_early(kN, 0.08);
  std::vector<double> r_latest(kN, 0.0);
  for (int n = 12; n < kN; ++n)
    r_late[n] = 0.06;
  for (int n = 20; n < kN; ++n)
    r_latest[n] = 0.05;
  std::vector<double> r_exit(kWt);
  for (int k = 0; k < kWt; ++k)
    r_exit[k] = 0.04 + 0.015 * k;
  const double pay = 2.5;
  std::vector<double> init(static_cast<std::size_t>(kInd) * 7, 0.0);
  for (int b = 0; b < kInd; ++b)
    init[static_cast<std::size_t>(b) * 7 + 0] = 1.0;

  auto tab_n = [](const std::vector<double>& v) {
    smkov::FactorSpec f;
    f.v = v.data();
    f.len = v.size();
    f.sn = 1;
    return smkov::ExprSpec{{{f}}};
  };
  smkov::ModelSpec spec;
  spec.B = kInd;
  spec.S = 7;
  spec.N = kN;
  spec.Kr = kKr;
  spec.Wt = kWt;
  spec.has_tail = true;
  spec.h = 0.25;
  spec.whole = true;
  spec.record_every = 4;
  spec.rec_mask = SharedFiveModel::rec_mask;
  spec.need_density = true;
  spec.point_init = init.data();
  spec.point_init_len = init.size();
  spec.init_sb = 7;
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
    tk.kind = STATE_RATE;
    tk.state = st;
    tk.grid = pay_e;
    tk.inflow = pay_e;
    spec.tasks.push_back(std::move(tk));
  }
  spec.atts = {{0, false, {}}, {1, false, {}}};
  spec.views = {{{}, {}, false, {{0, 1}}}, {{}, {}, true, {{0, 1}}}};

  const auto ke = entry<K5>(false);
  smkov::Solver ref(spec);
  smkov::Solver fus(spec);
  smkov::solve_whole(ref, 1, nullptr, [] {});
  smkov::solve_whole(fus, 1, &ke, [] {});
  for (int t = 0; t < 5; ++t) {
    if (!close_vec(ref.rec[t], fus.rec[t], 1e-12))
      return false;
  }
  return close_vec(ref.stream_rec, fus.stream_rec, 1e-12) &&
         close_vec(ref.terminal, fus.terminal, 1e-12);
}

// NaN exit hazard on state 1 must propagate NaN to state 1's surviving occupancy
// in both SIMD row-lane and grouped/co-stepped fused execution, matching generic.
bool check_fused_nan_survival() {
  Fixture fixture(8, false, false);
  fixture.exit_rates[6] = std::numeric_limits<double>::quiet_NaN();
  const auto lanes = entry<GroupKernel>(false);
  const auto groups = entry<GroupKernel>(true);

  smkov::Solver gen(fixture.spec);
  gen.run_whole(0, fixture.spec.B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
  smkov::Solver fus_lanes(fixture.spec);
  fus_lanes.run_whole(0, fixture.spec.B, 1, lanes.solve, lanes.work(&fus_lanes.io), false,
                      lanes.lanes(), true);
  smkov::Solver fus_group(fixture.spec);
  fus_group.run_whole(0, fixture.spec.B, 1, groups.solve, groups.work(&fus_group.io), true,
                      groups.lanes(), true);

  const int rows = kSteps / kRecordEvery + 1;
  const std::size_t off_s1 = static_cast<std::size_t>(1) * fixture.spec.B * rows;
  for (int b = 0; b < fixture.spec.B; ++b) {
    const std::size_t idx = off_s1 + static_cast<std::size_t>(b) * rows + (rows - 1);
    if (!std::isnan(gen.rec[0][idx]) || !std::isnan(fus_lanes.rec[0][idx]) ||
        !std::isnan(fus_group.rec[0][idx])) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
#if SM_HAVE_SIMD && !defined(SMKOV_COUNTERS)
  static_assert(GroupKernel::kLanes > 1, "fixture must exercise SIMD row lanes");
#endif
  const auto lanes = entry<GroupKernel>(false);
  const auto groups = entry<GroupKernel>(true);
  for (int scenario = 0; scenario < 3; ++scenario) {
    const Fixture fixture(97, scenario == 1, scenario == 2);
    smkov::Solver base(fixture.spec);
    smkov::Solver shared(fixture.spec);
    smkov::solve_whole(base, 1, &lanes, [] {});
    smkov::solve_whole(shared, 3, &groups, [] {});
    if (!shared.shared_states || !identical(base, shared)) {
      std::fputs("grouped fused outputs differ from ordinary lanes\n", stderr);
      return 1;
    }
  }
  if (!check_native_row_lanes()) {
    std::fputs("native row-lanes fused outputs differ from generic solver\n", stderr);
    return 1;
  }
  if (!check_sched_group_weighted_views()) {
    std::fputs("sched_group_step weighted view outputs differ from generic solver\n", stderr);
    return 1;
  }
  for (const bool varies_amount : {false, true}) {
    if (!check_dur_group_weighted_views(varies_amount)) {
      std::fprintf(stderr, "dur_group_step outputs differ from generic solver (%s amounts)\n",
                   varies_amount ? "individual" : "shared");
      return 1;
    }
  }
  if (!check_fused_nan_survival()) {
    std::fputs("fused NaN survival mass was silently zeroed instead of propagating NaN\n", stderr);
    return 1;
  }
  if (!check_shared_five_track_support()) {
    std::fputs("5-state shared class track_support differs from generic solver\n", stderr);
    return 1;
  }
  return 0;
}
