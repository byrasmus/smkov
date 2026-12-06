// Regression tests for SIMD NaN propagation in cohort_cpu and time_scan, and
// overflow-free parallel block boundaries in time_scan.

#include <smkov/solver.h>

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

void check_parity_with_nan(const std::vector<double>& ref, const std::vector<double>& got,
                           double tol, const char* label) {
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
    check_true(smkov::time_scan::eligible(s_ref, 1), "time_scan_nan: eligible 1t");
    check_true(smkov::time_scan::eligible(s_ref, 4), "time_scan_nan: eligible 4t");
    const bool ref_ok =
        s_ref.run_whole(0, B, 1, smkov::engine::generic_kernel_fn(), 0, false, 1, true);
    check_true(ref_ok, "time_scan_nan: reference solve_one succeeded");
    check_true(std::isnan(s_ref.terminal[0]), "time_scan_nan: reference terminal is NaN");

    for (int threads : {1, 4}) {
      smkov::Solver s_got(spec);
      smkov::solve_whole(s_got, threads, nullptr, [] {});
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

}  // namespace

int main() {
  test_cohort_nan_and_negative_clamping();
  test_time_scan_nan_and_negative_clamping();
  test_block_bounds_large_horizons();
  if (failures != 0) {
    std::fprintf(stderr, "time_scan_cohort FAILED (%d failures)\n", failures);
    return 1;
  }
  std::printf("time_scan_cohort OK\n");
  return 0;
}
