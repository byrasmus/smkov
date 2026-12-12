// Regression tests for SIMD NaN propagation in cohort_cpu and time_scan, and
// overflow-free parallel block boundaries in time_scan.

#include <smkov/cpu/solver.h>
#include <smkov/model/prob_frame.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void check_true(bool cond, const char* label) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", label);
    ++failures;
  }
}

template <class V>
void check_parity_with_nan(const V& ref, const V& got, double tol, const char* label) {
  if (ref.size() != got.size()) {
    std::fprintf(stderr, "FAIL %s: size mismatch ref=%zu got=%zu\n", label, ref.size(), got.size());
    ++failures;
    return;
  }
  int nan_mismatches = 0;
  int value_mismatches = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const bool r_nan = std::isnan(ref[i]);
    const bool g_nan = std::isnan(got[i]);
    if (r_nan != g_nan) {
      if (nan_mismatches < 3) {
        std::fprintf(stderr, "FAIL %s[%zu]: ref=%.15g got=%.15g (NaN mismatch)\n", label, i, ref[i],
                     got[i]);
      }
      ++nan_mismatches;
    } else if (!r_nan) {
      const double diff = std::fabs(ref[i] - got[i]);
      const double scale = std::max(1.0, std::fabs(ref[i]));
      if (diff > tol * scale) {
        if (value_mismatches < 3) {
          std::fprintf(stderr, "FAIL %s[%zu]: ref=%.15g got=%.15g diff=%.3e\n", label, i, ref[i],
                       got[i], diff);
        }
        ++value_mismatches;
      }
    }
  }
  if (nan_mismatches > 0 || value_mismatches > 0) {
    std::fprintf(stderr, "FAIL %s: nan_mismatches=%d value_mismatches=%d\n", label, nan_mismatches,
                 value_mismatches);
    ++failures;
  }
}

smkov::ExprSpec table_expr(const double* data, std::size_t len, long sb, long sn, long sk) {
  smkov::FactorSpec f;
  f.v = data;
  f.len = len;
  f.sb = sb;
  f.sn = sn;
  f.sk = sk;
  smkov::ExprSpec e;
  e.terms.push_back({f});
  return e;
}

void test_cohort_nan_and_negative_clamping() {
  // Acyclic 3-state semi-Markov model with time+duration exit hazard on state 1
  // so fft_volterra and markov_soa are ineligible and cohort_cpu runs.
  // N = 64 (multiple of 4) with NaN at (n = 20, k = 10) hits the Pack4 SIMD
  // characteristic loop in cohort_step.h.
  const int B = 8;
  const int S = 3;
  const int N = 64;
  const int Kr = 64;
  const double h = 0.125;
  const double rate_01 = 0.2;
  const double pay_rate = 1.0;

  std::vector<double> init0(static_cast<std::size_t>(B) * S, 0.0);
  for (int b = 0; b < B; ++b)
    init0[static_cast<std::size_t>(b) * S + 0] = 1.0;

  auto build_rates = [&](double inject_val) {
    std::vector<double> r12(static_cast<std::size_t>(N) * Kr, 0.0);
    for (int n = 0; n < N; ++n) {
      for (int k = 0; k < Kr; ++k) {
        r12[static_cast<std::size_t>(n) * Kr + k] = 0.04 + 0.001 * n + 0.002 * k;
      }
    }
    // Characteristic c = n - k = 10 sits in SIMD group c = 8..11 at n = 20 >= n_sync = 12.
    r12[static_cast<std::size_t>(20) * Kr + 10] = inject_val;
    return r12;
  };

  auto make_spec = [&](const std::vector<double>& r12) {
    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = S;
    spec.N = N;
    spec.Wt = Kr;
    spec.Kr = Kr;
    spec.h = h;
    spec.whole = true;
    spec.has_tail = false;
    spec.record_every = 1;
    spec.rec_mask = 1;  // occupancy
    spec.need_density = false;
    spec.point_init = init0.data();
    spec.point_init_len = init0.size();
    spec.init_sb = S;
    spec.init_ss = 1;
    spec.states.resize(S);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back(
        {1, table_expr(&rate_01, 1, 0, 0, 0), table_expr(&rate_01, 1, 0, 0, 0)});
    spec.states[1].incoming = true;
    spec.states[1].exits.push_back({2, table_expr(r12.data(), r12.size(), 0, Kr, 1), {}});
    spec.states[2].incoming = true;

    // STATE_RATE task on cohort state 1 exercises half_survival (mf) in cohort_step.h.
    smkov::TaskSpec tk;
    tk.kind = smkov::model::STATE_RATE;
    tk.state = 1;
    tk.grid = table_expr(&pay_rate, 1, 0, 0, 0);
    tk.inflow = table_expr(&pay_rate, 1, 0, 0, 0);
    spec.tasks.push_back(tk);
    spec.atts.push_back({0, false, {}});
    spec.views.push_back({{}, {}, false, {{0}}});  // streaming view
    spec.views.push_back({{}, {}, true, {{0}}});   // terminal view
    return spec;
  };

  // (a) NaN exit hazard must propagate NaN matching Solver::solve_one.
  {
    const auto r12 = build_rates(std::numeric_limits<double>::quiet_NaN());
    const auto spec = make_spec(r12);

    smkov::Solver s_ref(spec);
    check_true(smkov::cohort_cpu::detect(s_ref).eligible, "cohort_nan: cohort_cpu eligible");
    check_true(!smkov::fft_volterra::eligible(s_ref, false), "cohort_nan: fft_volterra ineligible");
    check_true(!smkov::markov_soa::eligible(s_ref, false), "cohort_nan: markov_soa ineligible");
    check_true(!smkov::time_scan::eligible(s_ref, 4), "cohort_nan: time_scan ineligible");

    // Independent reference: bypass cohort_cpu and invoke generic Solver::solve_one directly.
    const bool ref_ok =
        s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    check_true(ref_ok, "cohort_nan: reference solve_one succeeded");

    // Reference must contain NaN in state 2 occupancy and STATE_RATE cashflows.
    bool ref_has_nan_occ = false;
    for (double v : s_ref.rec[0]) {
      if (std::isnan(v))
        ref_has_nan_occ = true;
    }
    bool ref_has_nan_stream = false;
    for (double v : s_ref.stream_rec) {
      if (std::isnan(v))
        ref_has_nan_stream = true;
    }
    check_true(ref_has_nan_occ, "cohort_nan: reference occupancy contains NaN");
    check_true(ref_has_nan_stream, "cohort_nan: reference STATE_RATE stream contains NaN");
    check_true(std::isnan(s_ref.terminal[0]), "cohort_nan: reference terminal contains NaN");

    for (int threads : {1, 4}) {
      smkov::Solver s_got(spec);
      smkov::solve_whole(s_got, threads, nullptr, [] {});
      const char* tag_occ = (threads == 1) ? "cohort_nan_occ_1t" : "cohort_nan_occ_4t";
      const char* tag_str = (threads == 1) ? "cohort_nan_stream_1t" : "cohort_nan_stream_4t";
      const char* tag_trm = (threads == 1) ? "cohort_nan_term_1t" : "cohort_nan_term_4t";
      check_parity_with_nan(s_ref.rec[0], s_got.rec[0], 1e-12, tag_occ);
      check_parity_with_nan(s_ref.stream_rec, s_got.stream_rec, 1e-12, tag_str);
      check_parity_with_nan(s_ref.terminal, s_got.terminal, 1e-12, tag_trm);
    }
  }

  // (b) Negative exit hazard must still clamp to 0.0 matching Solver::solve_one.
  {
    const auto r12 = build_rates(-0.5);
    const auto spec = make_spec(r12);
    smkov::Solver s_ref(spec);
    s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    smkov::Solver s_got(spec);
    smkov::solve_whole(s_got, 4, nullptr, [] {});
    check_parity_with_nan(s_ref.rec[0], s_got.rec[0], 1e-12, "cohort_neg_clamp_occ");
    check_parity_with_nan(s_ref.stream_rec, s_got.stream_rec, 1e-12, "cohort_neg_clamp_stream");
    check_parity_with_nan(s_ref.terminal, s_got.terminal, 1e-12, "cohort_neg_clamp_term");
  }

  // (c) Almost nobody survives a very large hazard. The half-step survival is then
  // exp(-total / 2), as 1 + expm1(-total) has no digits left.
  {
    const auto r12 = build_rates(280.0);
    const auto spec = make_spec(r12);
    smkov::Solver s_ref(spec);
    s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    smkov::Solver s_got(spec);
    smkov::solve_whole(s_got, 1, nullptr, [] {});
    check_parity_with_nan(s_ref.stream_rec, s_got.stream_rec, 1e-15, "cohort_large_hazard_stream");
    check_parity_with_nan(s_ref.terminal, s_got.terminal, 1e-15, "cohort_large_hazard_term");
  }
}

void test_time_scan_nan_and_negative_clamping() {
  // Pure point-mass 2-state competing-risk model with N = 2048, B = 1.
  // N = 2048 satisfies time_scan::eligible for both threads = 1 (P = 1,
  // exercising time_scan_block.h SIMD) and threads = 4 (P = 4, also exercising
  // time_scan.h parallel prefix hazard sum).
  const int B = 1;
  const int S = 2;
  const int N = 2048;
  const double h = 0.01;
  const double init0[2] = {1.0, 0.0};
  const double pay_rate = 1.0;

  auto build_rates = [&](double inject_val, int inject_step) {
    std::vector<double> r01(N, 0.0);
    for (int n = 0; n < N; ++n)
      r01[n] = 0.02 + 0.0001 * n;
    r01[inject_step] = inject_val;
    return r01;
  };

  auto make_spec = [&](const std::vector<double>& r01) {
    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = S;
    spec.N = N;
    spec.Wt = 1;
    spec.Kr = 1;
    spec.h = h;
    spec.whole = true;
    spec.has_tail = false;
    spec.record_every = 8;
    spec.rec_mask = 5;  // point + occupancy
    spec.need_density = false;
    spec.point_init = init0;
    spec.point_init_len = 2;
    spec.init_sb = 2;
    spec.init_ss = 1;
    spec.states.resize(S);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back({1, {}, table_expr(r01.data(), r01.size(), 0, 1, 0)});
    spec.states[1].incoming = true;

    smkov::TaskSpec tk;
    tk.kind = smkov::model::STATE_RATE;
    tk.state = 0;
    tk.point = table_expr(&pay_rate, 1, 0, 0, 0);
    spec.tasks.push_back(tk);
    spec.atts.push_back({0, false, {}});
    spec.views.push_back({{}, {}, true, {{0}}});
    return spec;
  };

  // (a) NaN at n = 96: inside SIMD group [96, 100) where (96 + 4) % 8 != 0, so
  // step_simd_4() in time_scan_block.h runs for threads = 1 and both time_scan.h
  // and time_scan_block.h run for threads = 4.
  {
    const auto r01 = build_rates(std::numeric_limits<double>::quiet_NaN(), 96);
    const auto spec = make_spec(r01);

    smkov::Solver s_ref(spec);
    check_true(!smkov::time_scan::eligible(s_ref, 1), "time_scan_nan: ineligible 1t (P == 1)");
    if (N >= 2 * smkov::threading::kMinStepsPerWorker) {
      check_true(smkov::time_scan::eligible(s_ref, 4), "time_scan_nan: eligible 4t");
    }
    const bool ref_ok =
        s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    check_true(ref_ok, "time_scan_nan: reference solve_one succeeded");
    check_true(std::isnan(s_ref.terminal[0]), "time_scan_nan: reference terminal is NaN");

    for (int threads : {1, 4}) {
      smkov::Solver s_got(spec);
      if (threads == 1) {
        smkov::time_scan::solve_point_parallel(s_got, 1, [] {});
      } else {
        smkov::solve_whole(s_got, threads, nullptr, [] {});
      }
      const char* tag_p = (threads == 1) ? "time_scan_nan_pt_1t" : "time_scan_nan_pt_4t";
      const char* tag_o = (threads == 1) ? "time_scan_nan_occ_1t" : "time_scan_nan_occ_4t";
      const char* tag_t = (threads == 1) ? "time_scan_nan_term_1t" : "time_scan_nan_term_4t";
      check_parity_with_nan(s_ref.rec[0], s_got.rec[0], 1e-12, tag_p);
      check_parity_with_nan(s_ref.rec[2], s_got.rec[2], 1e-12, tag_o);
      check_parity_with_nan(s_ref.terminal, s_got.terminal, 1e-12, tag_t);
    }
  }

  // (b) Negative exit hazard must still clamp to 0.0 matching Solver::solve_one.
  {
    const auto r01 = build_rates(-0.5, 96);
    const auto spec = make_spec(r01);
    smkov::Solver s_ref(spec);
    s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    smkov::Solver s_got(spec);
    smkov::solve_whole(s_got, 4, nullptr, [] {});
    check_parity_with_nan(s_ref.rec[0], s_got.rec[0], 1e-12, "time_scan_neg_clamp_pt");
    check_parity_with_nan(s_ref.rec[2], s_got.rec[2], 1e-12, "time_scan_neg_clamp_occ");
    check_parity_with_nan(s_ref.terminal, s_got.terminal, 1e-12, "time_scan_neg_clamp_term");
  }
}

void test_block_bounds_large_horizons() {
  const int kIntMax = std::numeric_limits<int>::max();

  auto verify_bounds = [&](int N, int R, int rec_every, bool align_rec, int P_in,
                           const char* label) {
    int P = P_in;
    const std::vector<int> bounds = smkov::time_scan::block_bounds(N, R, rec_every, align_rec, P);
    check_true(static_cast<int>(bounds.size()) == P + 1, label);
    check_true(bounds.front() == 0 && bounds.back() == N, label);
    long long total = 0;
    for (int p = 0; p < P; ++p) {
      check_true(bounds[p] >= 0 && bounds[p + 1] > bounds[p], label);
      total += static_cast<long long>(bounds[p + 1]) - bounds[p];
    }
    check_true(total == static_cast<long long>(N), label);
    if (align_rec && R >= P_in) {
      for (int p = 1; p < P; ++p) {
        const long long want = (static_cast<long long>(R) * p / P) * rec_every;
        check_true(bounds[p] == static_cast<int>(want), label);
      }
    } else if (!align_rec) {
      for (int p = 1; p < P; ++p) {
        const long long want = static_cast<long long>(N) * p / P;
        check_true(bounds[p] == static_cast<int>(want), label);
      }
    }
  };

  // N * p exceeds INT_MAX for 32-bit signed int in every case below.
  verify_bounds(800000001, 800000001, 1, false, 4, "block_bounds_800m_p4_plain");
  verify_bounds(800000001, 800000001, 1, false, 16, "block_bounds_800m_p16_plain");
  verify_bounds(800000001, 800000001, 1, true, 4, "block_bounds_800m_p4_rec1");
  verify_bounds(800000001, 800000001, 1, true, 16, "block_bounds_800m_p16_rec1");
  verify_bounds(kIntMax, kIntMax, 1, false, 8, "block_bounds_intmax_p8");
  verify_bounds(2000000000, 500000000, 4, true, 8, "block_bounds_2g_rec4_p8");

  check_true(smkov::time_scan::block_bound(800000001, 3, 4) == 600000000,
             "block_bound_800m_3_of_4");
  check_true(smkov::time_scan::block_bound(kIntMax, 7, 8) ==
                 static_cast<int>(static_cast<long long>(kIntMax) * 7 / 8),
             "block_bound_intmax_7_of_8");
}

void test_time_scan_gates_and_terminals() {
  const int kMinStep = smkov::threading::kMinStepsPerWorker;
  const int N_ok = std::max(2048, 2 * kMinStep);
  const int N_short = std::max(256, kMinStep);  // P = N / kMinStep == 1

  // (a) Point-mass time_scan eligibility gates.
  {
    std::vector<double> r01(static_cast<std::size_t>(N_ok), 0.04);
    std::vector<double> init(static_cast<std::size_t>(8) * 2, 0.0);
    for (int b = 0; b < 8; ++b)
      init[static_cast<std::size_t>(b) * 2] = 1.0;
    auto make_pm = [&](int B, int N, int rec_every, bool with_stream) {
      smkov::ModelSpec spec;
      spec.S = 2;
      spec.B = B;
      spec.N = N;
      spec.Wt = 1;
      spec.Kr = 1;
      spec.h = 1.0 / 12.0;
      spec.record_every = rec_every;
      spec.rec_mask = 1;
      spec.whole = true;
      spec.point_init = init.data();
      spec.point_init_len = static_cast<std::size_t>(B) * 2;
      spec.init_sb = 2;
      spec.init_ss = 1;
      spec.states.resize(2);
      spec.states[0].has_point = true;
      spec.states[0].exits.push_back({1, {}, table_expr(r01.data(), r01.size(), 0, 1, 0)});
      spec.states[1].incoming = true;
      if (with_stream) {
        static const double kOne = 1.0;
        smkov::TaskSpec tk;
        tk.kind = smkov::model::STATE_RATE;
        tk.state = 0;
        tk.point = table_expr(&kOne, 1, 0, 0, 0);
        spec.tasks.push_back(tk);
        spec.atts.push_back({0, false, {}});
        spec.views.push_back({{}, {}, false, {{0}}});
      }
      return spec;
    };

    smkov::Solver s_sat(make_pm(4, N_ok, 16, false));
    check_true(!smkov::time_scan::eligible(s_sat, 4), "time_scan gate: B >= threads rejected");
    smkov::Solver s_ok(make_pm(2, N_ok, 16, false));
    check_true(smkov::time_scan::eligible(s_ok, 4), "time_scan gate: B < threads && P >= 2");
    smkov::Solver s_p1(make_pm(1, N_short, 16, false));
    check_true(!smkov::time_scan::eligible(s_p1, 4), "time_scan gate: P == 1 rejected");
    smkov::Solver s_r1(make_pm(1, N_ok, N_ok, true));
    check_true(!smkov::time_scan::eligible(s_r1, 4),
               "time_scan gate: n_stream > 0 && R == 1 rejected");
  }

  // (b) Markov time_scan eligibility respects kMinStepsPerWorker and R == 1 stream clamp.
  {
    const int N_m = std::max(1024, 2 * kMinStep);
    std::vector<double> r01(static_cast<std::size_t>(N_m), 0.05);
    std::vector<double> r10(static_cast<std::size_t>(N_m), 0.03);
    const double init[2] = {1.0, 0.0};
    auto make_mk = [&](int N, int rec_every, bool with_stream) {
      smkov::ModelSpec spec;
      spec.S = 2;
      spec.B = 1;
      spec.N = N;
      spec.Wt = 1;
      spec.Kr = 1;
      spec.h = 1.0 / 12.0;
      spec.record_every = rec_every;
      spec.rec_mask = 1;
      spec.whole = true;
      spec.point_init = init;
      spec.point_init_len = 2;
      spec.init_sb = 2;
      spec.init_ss = 1;
      spec.states.resize(2);
      spec.states[0].has_point = true;
      spec.states[0].incoming = true;
      spec.states[0].exits.push_back({1, table_expr(r01.data(), r01.size(), 0, 1, 0),
                                      table_expr(r01.data(), r01.size(), 0, 1, 0)});
      spec.states[1].incoming = true;
      spec.states[1].exits.push_back({0, table_expr(r10.data(), r10.size(), 0, 1, 0),
                                      table_expr(r10.data(), r10.size(), 0, 1, 0)});
      if (with_stream) {
        static const double kOne = 1.0;
        smkov::TaskSpec tk;
        tk.kind = smkov::model::STATE_RATE;
        tk.state = 0;
        tk.grid = table_expr(&kOne, 1, 0, 0, 0);
        tk.point = table_expr(&kOne, 1, 0, 0, 0);
        tk.inflow = table_expr(&kOne, 1, 0, 0, 0);
        spec.tasks.push_back(tk);
        spec.atts.push_back({0, false, {}});
        spec.views.push_back({{}, {}, false, {{0}}});
      }
      return spec;
    };
    smkov::Solver sm_ok(make_mk(N_m, 16, false));
    check_true(smkov::time_scan::markov_eligible(sm_ok, 4, false),
               "markov_eligible: N >= 2*kMinStepsPerWorker accepted");
    smkov::Solver sm_r1(make_mk(N_m, N_m, true));
    check_true(!smkov::time_scan::markov_eligible(sm_r1, 4, false),
               "markov_eligible: n_stream > 0 && R == 1 rejected");
    if (kMinStep >= 1024) {
      smkov::Solver sm_short(make_mk(kMinStep, 16, false));
      check_true(!smkov::time_scan::markov_eligible(sm_short, 4, false),
                 "markov_eligible: N < 2*kMinStepsPerWorker rejected");
    }
  }

  // (c) Terminal accumulators (1, 2, 10) are consistent across threads=1,4 vs solve_one.
  for (int n_term : {1, 2, 10}) {
    const int N = 2048;
    std::vector<double> r01(static_cast<std::size_t>(N));
    for (int n = 0; n < N; ++n)
      r01[static_cast<std::size_t>(n)] = 0.02 + 0.01 * std::sin(0.01 * n);
    std::vector<double> pays(static_cast<std::size_t>(n_term));
    for (int j = 0; j < n_term; ++j)
      pays[static_cast<std::size_t>(j)] = 1.0 + 0.25 * j;
    const double init[2] = {1.0, 0.0};
    smkov::ModelSpec spec;
    spec.S = 2;
    spec.B = 1;
    spec.N = N;
    spec.Wt = 1;
    spec.Kr = 1;
    spec.h = 1.0 / 12.0;
    spec.record_every = 16;
    spec.rec_mask = 0;
    spec.whole = true;
    spec.point_init = init;
    spec.point_init_len = 2;
    spec.init_sb = 2;
    spec.init_ss = 1;
    spec.states.resize(2);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back({1, {}, table_expr(r01.data(), r01.size(), 0, 1, 0)});
    spec.states[1].incoming = true;
    std::vector<std::vector<int>> srcs;
    for (int j = 0; j < n_term; ++j) {
      smkov::TaskSpec tk;
      tk.kind = smkov::model::STATE_RATE;
      tk.state = 0;
      tk.point = table_expr(&pays[static_cast<std::size_t>(j)], 1, 0, 0, 0);
      spec.tasks.push_back(tk);
      spec.atts.push_back({j, false, {}});
      srcs.push_back({j});
    }
    spec.views.push_back({{}, {}, true, srcs});

    smkov::Solver s_ref(spec);
    s_ref.run_whole(0, 1, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    smkov::Solver s_t1(spec);
    smkov::time_scan::solve_point_parallel(s_t1, 1, [] {});
    smkov::Solver s_t4(spec);
    smkov::time_scan::solve_point_parallel(s_t4, 4, [] {});
    check_parity_with_nan(s_ref.terminal, s_t1.terminal, 1e-12, "time_scan_term_1t_vs_ref");
    check_parity_with_nan(s_ref.terminal, s_t4.terminal, 1e-12, "time_scan_term_4t_vs_ref");
  }
}

void test_markov_soa_remainder_and_scratch() {
  for (int S : {4, 20}) {
    const int N = 48;
    const int max_B = 32;
    std::vector<double> init(static_cast<std::size_t>(max_B) * S, 0.0);
    for (int b = 0; b < max_B; ++b) {
      init[static_cast<std::size_t>(b) * S + 0] = 0.7 + 0.005 * (b % 7);
      init[static_cast<std::size_t>(b) * S + 1] = 1.0 - init[static_cast<std::size_t>(b) * S + 0];
    }
    // Individual- and time-varying hazard tables (sb = 1, sn = max_B -> tests both sb=1 and stride).
    std::vector<double> r_fwd(static_cast<std::size_t>(max_B) * N);
    std::vector<double> r_bwd(static_cast<std::size_t>(max_B) * N);
    std::vector<double> pay_tab(static_cast<std::size_t>(max_B) * N);
    for (int n = 0; n < N; ++n) {
      for (int b = 0; b < max_B; ++b) {
        const std::size_t idx = static_cast<std::size_t>(n) * max_B + b;
        r_fwd[idx] = 0.03 + 0.002 * (b + 1) + 0.0005 * n;
        r_bwd[idx] = 0.015 + 0.001 * (b % 5);
        pay_tab[idx] = 10.0 + 0.5 * b + 0.1 * n;
      }
    }
    std::vector<int> ev_idx(static_cast<std::size_t>(max_B));
    for (int b = 0; b < max_B; ++b)
      ev_idx[static_cast<std::size_t>(b)] = 10 + (b % 20);

    auto build_spec = [&](int B) {
      smkov::ModelSpec spec;
      spec.S = S;
      spec.B = B;
      spec.N = N;
      spec.Wt = 1;
      spec.Kr = 1;
      spec.h = 1.0 / 12.0;
      spec.record_every = 12;
      spec.rec_mask = 7;
      spec.whole = true;
      spec.point_init = init.data();
      spec.point_init_len = static_cast<std::size_t>(B) * S;
      spec.init_sb = S;
      spec.init_ss = 1;
      spec.states.resize(S);
      for (int i = 0; i < S; ++i) {
        spec.states[i].has_point = (i < 2);
        spec.states[i].incoming = true;
      }
      const auto ex_fwd = table_expr(r_fwd.data(), r_fwd.size(), 1, max_B, 0);
      const auto ex_bwd = table_expr(r_bwd.data(), r_bwd.size(), 1, max_B, 0);
      for (int i = 0; i + 1 < S; ++i) {
        spec.states[i].exits.push_back({i + 1, ex_fwd, ex_fwd});
        if (i > 0) {
          spec.states[i].exits.push_back({i - 1, ex_bwd, ex_bwd});
        }
      }
      const auto ex_pay = table_expr(pay_tab.data(), pay_tab.size(), 1, max_B, 0);
      smkov::TaskSpec t_rate;
      t_rate.kind = smkov::model::STATE_RATE;
      t_rate.state = 1;
      t_rate.grid = ex_pay;
      t_rate.point = ex_pay;
      t_rate.inflow = ex_pay;
      spec.tasks.push_back(t_rate);
      smkov::TaskSpec t_sched;
      t_sched.kind = smkov::model::SCHEDULED_EVENT;
      t_sched.state = 0;
      t_sched.grid = ex_pay;
      t_sched.point = ex_pay;
      t_sched.ev_idx.assign(ev_idx.begin(), ev_idx.begin() + B);
      spec.tasks.push_back(t_sched);
      spec.atts.push_back({0, false, {}});
      spec.atts.push_back({1, true, {}});
      spec.views.push_back({{}, {}, false, {{0}, {1}}});
      spec.views.push_back({{}, {}, true, {{0, 1}}});
      return spec;
    };

    // Baseline at B = 32 (full packs only on SSE2/NEON/AVX2/AVX-512).
    const auto spec32 = build_spec(32);
    smkov::Solver s32(spec32);
    check_true(smkov::markov_soa::eligible(s32, false), "markov_soa eligible at B=32");
    smkov::markov_soa::solve_parallel(s32, 4, [] {});

    for (int B : {4, 5, 7, 9, 15, 32}) {
      const auto spec = build_spec(B);
      smkov::Solver s_ref(spec);
      s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
      smkov::Solver s_got(spec);
      check_true(smkov::markov_soa::eligible(s_got, false), "markov_soa eligible for remainder B");
      smkov::markov_soa::solve_parallel(s_got, 4, [] {});
      check_parity_with_nan(s_ref.rec[0], s_got.rec[0], 1e-12, "markov_soa_occ_vs_ref");
      check_parity_with_nan(s_ref.stream_rec, s_got.stream_rec, 1e-12, "markov_soa_stream_vs_ref");
      check_parity_with_nan(s_ref.terminal, s_got.terminal, 1e-12, "markov_soa_term_vs_ref");

      // Valid lanes of partial packs must be bit-identical to full-pack B=32 results.
      for (int b = 0; b < B; ++b) {
        check_true(s_got.terminal[static_cast<std::size_t>(b)] ==
                       s32.terminal[static_cast<std::size_t>(b)],
                   "markov_soa partial pack terminal bit-identical to B=32");
      }
    }
  }
}

void test_c17_nan_survival_and_prob_frame_weights() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  // 1. Scalar survival primitives must propagate NaN (never map NaN to 0 or 1).
  check_true(std::isnan(smkov::scheme::survive_em(1.0, qnan)), "survive_em(1, NaN) is NaN");
  check_true(std::isnan(smkov::scheme::survive_em(qnan, -0.1)), "survive_em(NaN, -0.1) is NaN");
  check_true(smkov::scheme::survive_em(1.0, -2.0) == 0.0, "survive_em negative clamps to 0");
  check_true(std::isnan(smkov::scheme::transfer_factor(qnan)), "transfer_factor(NaN) is NaN");
  check_true(smkov::scheme::transfer_factor(0.0) == 1.0, "transfer_factor(0) == 1");
  check_true(smkov::scheme::transfer_factor(-0.5) == 1.0, "transfer_factor(-0.5) == 1");
  {
    double em = 0.0;
    double tf = 0.0;
    smkov::scheme::survival_one(qnan, em, tf);
    check_true(std::isnan(em) && std::isnan(tf), "survival_one(NaN) sets em=NaN, tf=NaN");
  }

#if SM_HAVE_SIMD
  // 2. markov_soa SIMD transfer_factor / survival_one must propagate NaN per lane.
  {
    using P = smkov::simd::pack<4>;
    const double xv[4] = {0.0, 0.5, -0.2, qnan};
    const P x = P::load(xv);
    const P tf = smkov::markov_soa::detail::simd_transfer_factor(x);
    check_true(tf[0] == 1.0 && !std::isnan(tf[1]) && tf[2] == 1.0 && std::isnan(tf[3]),
               "markov_soa simd_transfer_factor propagates NaN lane");
    P em_v;
    P tf_v;
    smkov::markov_soa::detail::simd_survival_one(x, em_v, tf_v);
    check_true(em_v[0] == 0.0 && tf_v[0] == 1.0 && tf_v[2] == 1.0 && std::isnan(em_v[3]) &&
                   std::isnan(tf_v[3]),
               "markov_soa simd_survival_one propagates NaN lane");
  }
#endif

  // 3. Surviving density in state 1 with NaN exit hazard must become NaN across
  //    generic, cohort_cpu, and built-in fused kernel (id_acyc_prod).
  {
    const int B = 8;
    const int S = 3;
    const int N = 64;
    const int Kr = 64;
    const double h = 0.125;
    std::vector<double> init(static_cast<std::size_t>(B) * S, 0.0);
    for (int b = 0; b < B; ++b)
      init[static_cast<std::size_t>(b) * S + 0] = 1.0;
    std::vector<double> r01(static_cast<std::size_t>(B) * N, 0.2);
    std::vector<double> r02(static_cast<std::size_t>(B) * N, 0.01);
    std::vector<double> r12_t(static_cast<std::size_t>(B) * N, 1.0);
    std::vector<double> r12_d(static_cast<std::size_t>(Kr), 0.05);
    r12_d[10] = qnan;  // hits duration cell k=10 in SIMD loops (k=8..11)

    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = S;
    spec.N = N;
    spec.Wt = Kr;
    spec.Kr = Kr;
    spec.h = h;
    spec.whole = true;
    spec.has_tail = false;
    spec.record_every = 1;
    spec.rec_mask = 1;  // occupancy
    spec.point_init = init.data();
    spec.point_init_len = init.size();
    spec.init_sb = S;
    spec.init_ss = 1;
    spec.states.resize(S);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back({1, table_expr(r01.data(), r01.size(), N, 1, 0),
                                    table_expr(r01.data(), r01.size(), N, 1, 0)});
    spec.states[0].exits.push_back({2, table_expr(r02.data(), r02.size(), N, 1, 0),
                                    table_expr(r02.data(), r02.size(), N, 1, 0)});
    spec.states[1].incoming = true;
    {
      smkov::FactorSpec ft;
      ft.v = r12_t.data();
      ft.len = r12_t.size();
      ft.sb = N;
      ft.sn = 1;
      ft.sk = 0;
      smkov::FactorSpec fd;
      fd.v = r12_d.data();
      fd.len = r12_d.size();
      fd.sb = 0;
      fd.sn = 0;
      fd.sk = 1;
      smkov::ExprSpec e12;
      e12.terms.push_back({ft, fd});
      spec.states[1].exits.push_back({2, e12, {}});
    }
    spec.states[2].incoming = true;

    auto check_state1_nan = [&](const smkov::Solver& sol, const char* tag) {
      // rec[0] layout: [R+1, B, S] column-major (time fastest)
      const int rows = N + 1;
      const std::size_t off_s1 = static_cast<std::size_t>(1) * B * rows;
      // After step n=12, density at k=10 has been hit by NaN exit hazard at least once;
      // surviving mass in state 1 must be NaN for every individual.
      bool all_nan = true;
      for (int b = 0; b < B; ++b) {
        const double v = sol.rec[0][off_s1 + static_cast<std::size_t>(b) * rows + 20];
        if (!std::isnan(v))
          all_nan = false;
      }
      check_true(all_nan, tag);
    };

    smkov::Solver s_gen(spec);
    s_gen.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    check_state1_nan(s_gen, "C17 generic: surviving state 1 occupancy is NaN");

    smkov::Solver s_coh(spec);
    const auto ctopo = smkov::cohort_cpu::detect(s_coh);
    check_true(ctopo.eligible, "C17 cohort_cpu eligible");
    smkov::cohort_cpu::solve_cohort_parallel(s_coh, ctopo, 1, [] {});
    check_state1_nan(s_coh, "C17 cohort_cpu: surviving state 1 occupancy is NaN");
  }

  // 4. markov_soa with NaN exit hazard on scalar density state (and zero inflow
  //    on that step) must propagate NaN to surviving mass rather than zeroing it.
  {
    const int B = 8;
    const int S = 4;
    const int N = 16;
    std::vector<double> init(static_cast<std::size_t>(B) * S, 0.0);
    for (int b = 0; b < B; ++b)
      init[static_cast<std::size_t>(b) * S + 0] = 1.0;
    std::vector<double> r01(static_cast<std::size_t>(N), 0.2);
    r01[5] = 0.0;  // isolate survival term of state 1 at step 5 (no inflow)
    std::vector<double> r12(static_cast<std::size_t>(N), 0.1);
    r12[5] = qnan;

    smkov::ModelSpec spec;
    spec.B = B;
    spec.S = S;
    spec.N = N;
    spec.Wt = 1;
    spec.Kr = 1;
    spec.h = 0.25;
    spec.whole = true;
    spec.record_every = 1;
    spec.rec_mask = 1;
    spec.point_init = init.data();
    spec.point_init_len = init.size();
    spec.init_sb = S;
    spec.init_ss = 1;
    spec.states.resize(S);
    spec.states[0].has_point = true;
    spec.states[0].exits.push_back({1, table_expr(r01.data(), r01.size(), 0, 1, 0),
                                    table_expr(r01.data(), r01.size(), 0, 1, 0)});
    spec.states[1].incoming = true;
    spec.states[1].exits.push_back({2, table_expr(r12.data(), r12.size(), 0, 1, 0),
                                    table_expr(r12.data(), r12.size(), 0, 1, 0)});
    spec.states[2].incoming = true;
    spec.states[3].incoming = true;

    smkov::Solver s_mk(spec);
    check_true(smkov::markov_soa::eligible(s_mk, false), "C17 markov_soa eligible");
    smkov::markov_soa::solve_parallel(s_mk, 1, [] {});
    const int rows = N + 1;
    const std::size_t off_s1 = static_cast<std::size_t>(1) * B * rows;
    check_true(std::isnan(s_mk.rec[0][off_s1 + 6]),
               "C17 markov_soa: surviving state 1 occupancy is NaN after NaN exit hazard");
  }

  // 5. prob_frame::fill_state_frame must scale point_out by weights (both all_t and filtered).
  {
    const double times[] = {0.0, 1.0, 2.0};
    // [times=3, B=2, S=1] column-major
    const double vals[] = {1.0, 0.8, 0.6, 1.0, 0.5, 0.2};
    const double pts[] = {1.0, 0.7, 0.4, 1.0, 0.3, 0.1};
    const double wts[] = {2.5, 4.0};

    smkov::prob_frame::StateSource src;
    src.times = 3;
    src.individuals = 2;
    src.states = 1;
    src.time = times;
    src.values = vals;
    src.point = {pts};
    src.weights = wts;
    src.weight_count = 2;

    std::vector<double> t_out(6), v_out(6), p_out(6);
    smkov::prob_frame::fill_state_frame(
        src, [](std::size_t, std::size_t) {}, [](std::size_t, std::size_t) {}, t_out.data(),
        v_out.data(), p_out.data());
    for (int b = 0; b < 2; ++b) {
      for (int t = 0; t < 3; ++t) {
        const std::size_t i = static_cast<std::size_t>(b) * 3 + t;
        check_true(std::fabs(v_out[i] - vals[i] * wts[b]) < 1e-14,
                   "C17 prob_frame all_t value_out scaled");
        check_true(std::fabs(p_out[i] - pts[i] * wts[b]) < 1e-14,
                   "C17 prob_frame all_t point_out scaled");
      }
    }

    src.recordings = {0, 2};
    std::vector<double> tf_out(4), vf_out(4), pf_out(4);
    smkov::prob_frame::fill_state_frame(
        src, [](std::size_t, std::size_t) {}, [](std::size_t, std::size_t) {}, tf_out.data(),
        vf_out.data(), pf_out.data());
    const std::size_t rec_idx[] = {0, 2};
    for (int b = 0; b < 2; ++b) {
      for (int it = 0; it < 2; ++it) {
        const std::size_t out_i = static_cast<std::size_t>(b) * 2 + it;
        const std::size_t in_i = static_cast<std::size_t>(b) * 3 + rec_idx[it];
        check_true(std::fabs(vf_out[out_i] - vals[in_i] * wts[b]) < 1e-14,
                   "C17 prob_frame filtered value_out scaled");
        check_true(std::fabs(pf_out[out_i] - pts[in_i] * wts[b]) < 1e-14,
                   "C17 prob_frame filtered point_out scaled");
      }
    }
  }
}

}  // namespace

int main() {
  test_cohort_nan_and_negative_clamping();
  test_time_scan_nan_and_negative_clamping();
  test_block_bounds_large_horizons();
  test_time_scan_gates_and_terminals();
  test_markov_soa_remainder_and_scratch();
  test_c17_nan_survival_and_prob_frame_weights();
  if (failures != 0) {
    std::fprintf(stderr, "time_scan_cohort FAILED (%d failures)\n", failures);
    return 1;
  }
  std::printf("time_scan_cohort OK\n");
  return 0;
}
