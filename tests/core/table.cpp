// Standalone verification of smkov::interp_table: 1D/2D linear and constant
// (right/left continuous) interpolation, regular vs irregular knots,
// extrapolation rules, grouped deduplicated tabulation, and multi-column
// group tuple matching.

#include <smkov/table/table.h>
#include <smkov/table/validation.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace tbl = smkov::interp_table;

static int failures = 0;

static void check_near(double got, double want, double tol, const char* label) {
  if (!std::isfinite(got) || std::abs(got - want) > tol) {
    std::fprintf(stderr, "FAIL %s: got=%.15g want=%.15g diff=%.3e\n", label, got, want,
                 std::abs(got - want));
    ++failures;
  }
}

static void check_true(bool cond, const char* label) {
  if (!cond) {
    std::fprintf(stderr, "FAIL %s\n", label);
    ++failures;
  }
}

int main() {
  // 1. 1D regular & irregular linear + constant (right/left) + extrapolation
  {
    const std::vector<double> knots_reg{0.0, 0.1, 0.2, 0.3, 0.4};
    const std::vector<double> knots_irr{0.0, 0.15, 0.5, 1.0, 2.5};
    const std::vector<double> vals{10.0, 20.0, 40.0, 30.0, 50.0};

    // Regular grid exact knot boundary test (0.3 is notoriously prone to 1-ULP floor drift)
    tbl::TableSpec s_right;
    s_right.has_t = true;
    s_right.t_method = tbl::kConstant;
    s_right.t_continuity = tbl::kRight;
    s_right.t_extrap = tbl::kClamp;
    tbl::GroupData g_reg;
    g_reg.t_knots = knots_reg;
    g_reg.values = vals;
    const std::vector<double> par_r = tbl::pack(s_right, {g_reg});

    const std::vector<double> qs{-0.5,         0.0, 0.05, 0.1, 0.15, 0.2,
                                 0.2999999999, 0.3, 0.35, 0.4, 1.0};
    const std::vector<double> want_r{10.0, 10.0, 10.0, 20.0, 20.0, 40.0,
                                     40.0, 30.0, 30.0, 50.0, 50.0};
    std::vector<double> out(qs.size(), 0.0);
    std::vector<double> zeros(qs.size(), 0.0);
    tbl::table_points(qs.data(), zeros.data(), static_cast<int>(qs.size()), nullptr, par_r.data(),
                      out.data());
    for (std::size_t i = 0; i < qs.size(); ++i)
      check_near(out[i], want_r[i], 0.0, "1d_reg_const_right");

    // Left-continuous constant on regular grid
    tbl::TableSpec s_left = s_right;
    s_left.t_continuity = tbl::kLeft;
    const std::vector<double> par_l = tbl::pack(s_left, {g_reg});
    const std::vector<double> want_l{10.0, 10.0, 20.0, 20.0, 40.0, 40.0,
                                     30.0, 30.0, 50.0, 50.0, 50.0};
    tbl::table_points(qs.data(), zeros.data(), static_cast<int>(qs.size()), nullptr, par_l.data(),
                      out.data());
    for (std::size_t i = 0; i < qs.size(); ++i)
      check_near(out[i], want_l[i], 0.0, "1d_reg_const_left");

    // Irregular linear with linear extrapolation
    tbl::TableSpec s_lin;
    s_lin.has_t = true;
    s_lin.t_method = tbl::kLinear;
    s_lin.t_extrap = tbl::kExtrapLinear;
    tbl::GroupData g_irr;
    g_irr.t_knots = knots_irr;
    g_irr.values = vals;
    const std::vector<double> par_lin = tbl::pack(s_lin, {g_irr});
    const std::vector<double> ql{-0.15, 0.0, 0.075, 0.325, 1.0, 1.75, 4.0};
    const std::vector<double> want_lin{0.0, 10.0, 15.0, 30.0, 30.0, 40.0, 70.0};
    out.assign(ql.size(), 0.0);
    zeros.assign(ql.size(), 0.0);
    tbl::table_points(ql.data(), zeros.data(), static_cast<int>(ql.size()), nullptr, par_lin.data(),
                      out.data());
    for (std::size_t i = 0; i < ql.size(); ++i)
      check_near(out[i], want_lin[i], 1e-12, "1d_irr_linear_extrap");

    // Extrapolate zero and error
    tbl::TableSpec s_zero = s_lin;
    s_zero.t_extrap = tbl::kZero;
    const std::vector<double> par_zero = tbl::pack(s_zero, {g_irr});
    double z_lo = 1.0;
    double z_hi = 1.0;
    const double d0 = 0.0;
    tbl::table_row(-0.1, &d0, 1, nullptr, par_zero.data(), &z_lo);
    tbl::table_row(3.0, &d0, 1, nullptr, par_zero.data(), &z_hi);
    check_near(z_lo, 0.0, 0.0, "1d_extrap_zero_lo");
    check_near(z_hi, 0.0, 0.0, "1d_extrap_zero_hi");

    tbl::TableSpec s_err = s_lin;
    s_err.t_extrap = tbl::kError;
    const std::vector<double> par_err = tbl::pack(s_err, {g_irr});
    double err_v = 0.0;
    tbl::table_row(-0.1, &d0, 1, nullptr, par_err.data(), &err_v);
    check_true(std::isnan(err_v), "1d_extrap_error_nan");
  }

  // 2. 2D grouped bilinear + t_offset + mixed (constant in t, linear in d)
  {
    tbl::TableSpec s2;
    s2.has_t = true;
    s2.has_d = true;
    s2.has_by = true;
    s2.has_t_offset = true;
    s2.t_method = tbl::kLinear;
    s2.d_method = tbl::kLinear;
    s2.t_extrap = tbl::kClamp;
    s2.d_extrap = tbl::kClamp;
    s2.has_missing_val = true;
    s2.missing_val = 0.123;

    // Group 0: f(t, d) = 2*t + 3*d + 1
    tbl::GroupData g0;
    g0.t_knots = {0.0, 2.0, 5.0};
    g0.d_knots = {0.0, 1.0, 4.0};
    for (double tk : g0.t_knots)
      for (double dk : g0.d_knots)
        g0.values.push_back(2.0 * tk + 3.0 * dk + 1.0);

    // Group 1: f(t, d) = 10*t - d + 5
    tbl::GroupData g1;
    g1.t_knots = {0.0, 1.0, 2.0, 3.0};
    g1.d_knots = {0.0, 0.5, 1.0};
    for (double tk : g1.t_knots)
      for (double dk : g1.d_knots)
        g1.values.push_back(10.0 * tk - dk + 5.0);

    const std::vector<double> par = tbl::pack(s2, {g0, g1});
    const std::vector<double> ds{0.0, 0.25, 0.5, 1.5, 3.5, 4.0};
    std::vector<double> out(ds.size(), 0.0);

    // Group 0, t = 1.0, t_offset = 1.5 -> t_q = 2.5
    const double x0[2] = {0.0, 1.5};
    tbl::table_row(1.0, ds.data(), static_cast<int>(ds.size()), x0, par.data(), out.data());
    for (std::size_t k = 0; k < ds.size(); ++k) {
      check_near(out[k], 2.0 * 2.5 + 3.0 * ds[k] + 1.0, 1e-12, "2d_g0_bilinear");
    }

    // Group 1, t = 0.5, t_offset = 0.25 -> t_q = 0.75, d > 1.0 clamps to 1.0
    const double x1[2] = {1.0, 0.25};
    tbl::table_row(0.5, ds.data(), static_cast<int>(ds.size()), x1, par.data(), out.data());
    for (std::size_t k = 0; k < ds.size(); ++k) {
      const double dc = std::min(ds[k], 1.0);
      check_near(out[k], 10.0 * 0.75 - dc + 5.0, 1e-12, "2d_g1_bilinear");
    }

    // Missing group fallback
    const double xm[2] = {-1.0, 0.0};
    tbl::table_row(0.5, ds.data(), static_cast<int>(ds.size()), xm, par.data(), out.data());
    for (std::size_t k = 0; k < ds.size(); ++k) {
      check_near(out[k], 0.123, 0.0, "2d_missing_group_fallback");
    }
  }

  // 3. Grouped deduplicated tabulation matches per-individual tabulation bit-for-bit
  {
    tbl::TableSpec sg;
    sg.has_t = true;
    sg.has_by = true;
    sg.t_method = tbl::kLinear;
    tbl::GroupData g0{{0.0, 1.0, 3.0}, {}, {1.0, 2.0, 8.0}};
    tbl::GroupData g1{{0.0, 2.0}, {}, {5.0, 9.0}};
    const std::vector<double> par = tbl::pack(sg, {g0, g1});

    const int nb = 256;
    const int nn = 25;
    std::vector<double> ts(nn);
    for (int n = 0; n < nn; ++n)
      ts[n] = 0.13 * n;
    const double d0 = 0.0;
    std::vector<double> gx(nb);
    for (int b = 0; b < nb; ++b)
      gx[b] = static_cast<double>(b % 2);

    smkov::table::TableCoord tc{ts.data(), ts.size(), 0.0, 1.0, 0.0};
    smkov::table::TableCoord dc{&d0, 1u, 0.0, 0.0, 0.0};
    std::vector<double> out_dedup(static_cast<std::size_t>(nb) * nn, 0.0);
    std::vector<double> out_plain(static_cast<std::size_t>(nb) * nn, 0.0);
    tbl::tabulate_grouped(tc, dc, gx.data(), nb, par.data(), par.size(), nn, 1, 2,
                          out_dedup.data());
    smkov::table::tabulate_rows(&tbl::table_row, &tbl::table_points, tc, dc, gx.data(), gx.size(),
                                1, par.data(), par.size(), nb, nn, 1, 2, out_plain.data());
    for (std::size_t i = 0; i < out_dedup.size(); ++i)
      check_near(out_dedup[i], out_plain[i], 0.0, "tabulate_grouped_exact");
  }

  // 4. Multi-column tuple matching (LUT path)
  {
    const int k0[3] = {0, 0, 1};
    const int k1[3] = {0, 1, 0};
    const int* keys[2] = {k0, k1};
    const int cards[2] = {2, 2};
    const int q0[5] = {1, 0, 0, 1, -1};
    const int q1[5] = {0, 1, 0, 1, 0};
    const int* qs[2] = {q0, q1};
    int out[5] = {-9, -9, -9, -9, -9};
    tbl::match_group_tuples(qs, 2, 5, keys, 3, cards, out);
    check_true(out[0] == 2 && out[1] == 1 && out[2] == 0 && out[3] == -1 && out[4] == -1,
               "match_group_tuples_lut");
  }

  // Test 7: pack_grouped_rows + string enum parsers.
  {
    tbl::TableSpec spec;
    spec.has_t = true;
    spec.has_d = true;
    spec.has_by = true;
    spec.t_method = tbl::parse_method("linear");
    spec.d_method = tbl::parse_method("constant");
    spec.t_continuity = tbl::parse_continuity("right");
    spec.d_continuity = tbl::parse_continuity("left");
    spec.t_extrap = tbl::parse_extrapolate("clamp");
    spec.d_extrap = tbl::parse_extrapolate("zero");

    // 2 groups x (2 t knots x 2 d knots), deliberately unsorted rows.
    const double tv[8] = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0};
    const double dv[8] = {2.0, 0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0};
    const double vv[8] = {12.0, 10.0, 11.0, 13.0, 21.0, 23.0, 22.0, 20.0};
    const int ord[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int starts[2] = {0, 4};
    const int ends[2] = {4, 8};
    const std::vector<std::string> labels = {"group (g=0)", "group (g=1)"};
    const auto packed = tbl::pack_grouped_rows(spec, 8, ord, starts, ends, 2, tv, dv, vv, labels);
    const int gids[2] = {0, 1};
    const double qt[2] = {0.5, 0.5};
    const double qd[2] = {1.0, 1.0};
    double res[2] = {};
    tbl::eval_direct(packed.data(), packed.size(), gids, qt, qd, nullptr, 2, 1, res);
    // d is left-continuous constant -> d=1.0 hits d_knot=2.0: group0 (13+12)/2=12.5, group1 (23+22)/2=22.5
    check_true(std::fabs(res[0] - 12.5) < 1e-12 && std::fabs(res[1] - 22.5) < 1e-12,
               "pack_grouped_rows_2d_eval");

    bool caught_dup = false;
    try {
      const double bad_d[4] = {0.0, 0.0, 0.0, 2.0};
      const int s1[1] = {0};
      const int e1[1] = {4};
      (void)tbl::pack_grouped_rows(spec, 4, ord, s1, e1, 1, tv, bad_d, vv, {"g"});
    } catch (const smkov::error&) {
      caught_dup = true;
    }
    check_true(caught_dup, "pack_grouped_rows_rejects_duplicate_cell");
  }

  // Rows grouped by two code columns, first column most significant, ties in
  // row order: (1,0) rows 0,3; (0,1) row 1; (0,0) rows 2,4 -> groups (0,0),
  // (0,1), (1,0).
  {
    const int a[] = {1, 0, 0, 1, 0};
    const int b[] = {0, 1, 0, 0, 0};
    const int* cols[] = {a, b};
    const int cards[] = {2, 2};
    const tbl::TableGroups g = tbl::group_table_rows(cols, 2, 5, cards);
    check_true(g.row_order == std::vector<int>({2, 4, 1, 0, 3}), "group_rows_stable_order");
    check_true(g.group_starts == std::vector<int>({0, 2, 3}), "group_rows_starts");
    check_true(g.group_ends == std::vector<int>({2, 3, 5}), "group_rows_ends");
    check_true(g.key_cols[0] == std::vector<int>({0, 0, 1}) &&
                   g.key_cols[1] == std::vector<int>({0, 1, 0}),
               "group_rows_keys");
    const tbl::TableGroups all = tbl::group_table_rows(nullptr, 0, 3, nullptr);
    check_true(all.group_starts == std::vector<int>({0}) && all.group_ends == std::vector<int>({3}),
               "group_rows_without_columns");
    bool caught_code = false;
    const int bad[] = {0, 2, 0, 0, 0};
    const int* bad_cols[] = {bad};
    try {
      (void)tbl::group_table_rows(bad_cols, 1, 5, cards);
    } catch (const smkov::error&) {
      caught_code = true;
    }
    check_true(caught_code, "group_rows_rejects_out_of_range_code");
  }

  // Classify only the data passed to this function. The first occurrence
  // can be on another thread, and signed zeros name different profiles.
  {
    static std::atomic<int> calls{0};
    constexpr int nb = 257, n = 65;
    std::vector<double> x(2 * nb), grid(n), out(nb * n);
    for (int b = 0; b < nb; ++b) {
      x[2 * b] = b % 3;
      x[2 * b + 1] = b % 2 ? -0.0 : 0.0;
    }
    for (int i = 0; i < n; ++i)
      grid[i] = i;
    const smkov::table::TableCoord t{grid.data(), n, 0, 1, 0};
    const smkov::table::TableCoord d{grid.data(), n, 0, 0, 1};
    const auto row = [](double, const double* k, int count, const double* v, const double*,
                        double* dst) {
      ++calls;
      for (int i = 0; i < count; ++i)
        dst[i] = std::copysign(v[0] + k[i], v[1]);
    };
    const auto points = [](const double* time, const double*, int count, const double* v,
                           const double*, double* dst) {
      ++calls;
      for (int i = 0; i < count; ++i)
        dst[i] = std::copysign(v[0] + time[i], v[1]);
    };
    int map[n];
    for (int i = 0; i < n; ++i)
      map[i] = n - 1 - i;
    for (int layout : {0, 1, 2}) {
      calls = 0;
      smkov::table::tabulate_rows(row, points, t, d, x.data(), x.size(), 2, grid.data(), n, nb,
                                  layout == 0 ? n : 1, layout == 0 ? 1 : n, 4, out.data(),
                                  layout == 2 ? map : nullptr, n);
      check_true(calls == 6, "only six distinct inputs");
      for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < n; ++i) {
          const double value = out[b * n + i];
          check_true(std::abs(value) == b % 3 + (layout == 2 ? map[i] : i) &&
                         std::signbit(value) == (b % 2 != 0),
                     "scattered profile or sign of zero");
        }
      }
    }
  }

  // Row functions see each selected duration from a strided coordinate.
  {
    const double values[] = {0.0, 1.0, 2.0, 3.0};
    const double dummy = 0.0;
    double out[4] = {};
    const auto row_fn = [](double t, const double* d, int n, const double*, const double*,
                           double* dst) {
      for (int i = 0; i < n; ++i)
        dst[i] = t + d[i];
    };
    const smkov::table::TableCoord time{values, 4, 0, 1, 0};
    const smkov::table::TableCoord duration{values, 4, 0, 0, 2};
    smkov::table::tabulate_rows(row_fn, nullptr, time, duration, &dummy, 1, 0, &dummy, 1, 1, 2, 2,
                                1, out);
    check_true(out[0] == 0.0 && out[1] == 2.0 && out[2] == 1.0 && out[3] == 3.0,
               "tabulate_rows_gathers_strided_durations");

    const auto expect_bad_coord = [&](const smkov::table::TableCoord& bad, const char* label) {
      bool caught = false;
      try {
        smkov::table::tabulate_rows(row_fn, nullptr, time, bad, &dummy, 1, 0, &dummy, 1, 2, 2, 1, 1,
                                    out);
      } catch (const smkov::error&) {
        caught = true;
      }
      check_true(caught, label);
    };
    expect_bad_coord({values, 4, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0},
                     "tabulate_rows_rejects_nan_stride");
    expect_bad_coord({values, 4, 0.0, std::numeric_limits<double>::infinity(), 0.0},
                     "tabulate_rows_rejects_inf_stride");
    expect_bad_coord({values, 4, 0.0, 1.5, 0.0}, "tabulate_rows_rejects_fractional_stride");
    expect_bad_coord({values, 4, 0.0, 4.0, 0.0}, "tabulate_rows_rejects_out_of_buffer_stride");
    expect_bad_coord({values, 4, 0.0, 0x1p53, 0.0}, "tabulate_rows_rejects_out_of_range_stride");
  }

  // Non-integer, out-of-range, +/-Inf, and NaN group codes must never truncate
  // to valid groups or trigger float-to-int UB across table_row, table_points,
  // and tabulate_grouped.
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> raw_groups{0.0, -0.0,         2.0,  -0.5, 1.9,  2.0000001, -1.0,
                                         3.0, 2147483648.0, 1e10, inf,  -inf, nan};
    const std::vector<double> expect_with_missing{10.0, 10.0, 30.0, 99.0, 99.0, 99.0, 99.0,
                                                  99.0, 99.0, 99.0, 99.0, 99.0, nan};
    const std::vector<double> expect_no_missing{10.0, 10.0, 30.0, nan, nan, nan, nan,
                                                nan,  nan,  nan,  nan, nan, nan};

    auto run_group_edge_case = [&](bool has_missing, const std::vector<double>& want,
                                   const char* tag) {
      tbl::TableSpec spec;
      spec.has_t = true;
      spec.has_by = true;
      spec.t_method = tbl::kLinear;
      spec.has_missing_val = has_missing;
      spec.missing_val = 99.0;
      tbl::GroupData g0{{0.0, 1.0}, {}, {10.0, 10.0}};
      tbl::GroupData g1{{0.0, 1.0}, {}, {20.0, 20.0}};
      tbl::GroupData g2{{0.0, 1.0}, {}, {30.0, 30.0}};
      const std::vector<double> par = tbl::pack(spec, {g0, g1, g2});

      const double t0 = 0.5;
      const double d0 = 0.0;
      for (std::size_t i = 0; i < raw_groups.size(); ++i) {
        const double x = raw_groups[i];
        double out_row = -1.0;
        double out_pts = -1.0;
        tbl::table_row(t0, &d0, 1, &x, par.data(), &out_row);
        tbl::table_points(&t0, &d0, 1, &x, par.data(), &out_pts);
        if (std::isnan(want[i])) {
          check_true(std::isnan(out_row), tag);
          check_true(std::isnan(out_pts), tag);
        } else {
          check_near(out_row, want[i], 0.0, tag);
          check_near(out_pts, want[i], 0.0, tag);
        }
      }

      // Repeat raw_groups twice so nb > n_unique and tabulate_grouped takes its
      // deduplicated group-to-slot path.
      std::vector<double> batch_g;
      batch_g.reserve(raw_groups.size() * 2u);
      batch_g.insert(batch_g.end(), raw_groups.begin(), raw_groups.end());
      batch_g.insert(batch_g.end(), raw_groups.begin(), raw_groups.end());
      const int nb = static_cast<int>(batch_g.size());
      const double ts[2] = {0.25, 0.75};
      smkov::table::TableCoord tc{ts, 2u, 0.0, 1.0, 0.0};
      smkov::table::TableCoord dc{&d0, 1u, 0.0, 0.0, 0.0};
      std::vector<double> out_grp(static_cast<std::size_t>(nb) * 2u, -1.0);
      tbl::tabulate_grouped(tc, dc, batch_g.data(), nb, par.data(), par.size(), 2, 1, 2,
                            out_grp.data());
      for (int b = 0; b < nb; ++b) {
        const double w = want[static_cast<std::size_t>(b) % raw_groups.size()];
        for (int n = 0; n < 2; ++n) {
          const double got = out_grp[static_cast<std::size_t>(b) * 2u + n];
          if (std::isnan(w)) {
            check_true(std::isnan(got), tag);
          } else {
            check_near(got, w, 0.0, tag);
          }
        }
      }
    };

    run_group_edge_case(true, expect_with_missing, "group_code_edge_with_missing");
    run_group_edge_case(false, expect_no_missing, "group_code_edge_no_missing");
  }

  {
    const double actual[] = {7.0, 3.0, 5e-14};
    const double reference[] = {5.0, 2.0, 0.0};
    const auto found = smkov::table::compare(actual, reference, 3, 0.45);
    check_true(found.worst == 0 && found.first_above == 1 && found.above == 1,
               "comparison distinguishes largest absolute error from failed tolerance");
    check_near(found.max_abs, 2.0, 0.0, "comparison absolute error");

    check_true(smkov::table::checked_grid_rows({2u, 3u, 4u}) == 24u, "checked_grid_rows");
    const auto full_s = smkov::table::sample_grid({2u, 3u}, 10u);
    check_true(full_s.count == 6u && full_s.axis_indices.size() == 2u, "sample_grid full");
    check_true(full_s.axis_indices[0][5] == 1u && full_s.axis_indices[1][5] == 2u,
               "sample_grid unravel");
    const auto sub_s = smkov::table::sample_grid({10u, 10u}, 5u);
    check_true(sub_s.count == 5u && sub_s.axis_indices[0][0] == 0u &&
                   sub_s.axis_indices[0][4] == 9u && sub_s.axis_indices[1][4] == 9u,
               "sample_grid subsampled endpoints");
    const double ks[] = {1.0, 3.0, 7.0};
    const auto mids = smkov::table::knot_midpoints(ks, 3u);
    check_true(mids.size() == 2u && mids[0] == 2.0 && mids[1] == 5.0, "knot_midpoints");
    const double r1[] = {1.0, 2.0};
    const double r2[] = {1.0, 2.5};
    std::size_t bad = 0u;
    check_true(smkov::table::check_deterministic(r1, r1, 2u, 0.0), "deterministic exact");
    check_true(!smkov::table::check_deterministic(r1, r2, 2u, 1e-12, &bad) && bad == 1u,
               "non-deterministic row detected");
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double nf1[] = {inf, -inf, nan};
    const double nf2[] = {inf, -inf, nan};
    const double nf3[] = {inf, inf, nan};
    check_true(smkov::table::check_deterministic(nf1, nf2, 3u, 1e-12),
               "deterministic matching Inf and NaN");
    check_true(!smkov::table::check_deterministic(nf1, nf3, 3u, 1e-12, &bad) && bad == 1u,
               "opposite-sign Inf mismatch detected");
    check_near(found.max_rel, 0.5, 0.0, "comparison relative error");
    check_near(found.max_combined, 0.5, 0.0, "comparison combined error");
    check_near(found.rmse, std::sqrt(5.0 / 3), 1e-15, "comparison root mean square error");
    const auto near_zero = smkov::table::compare(actual + 2, reference + 2, 1);
    check_near(near_zero.max_rel, 0.05, 1e-16, "comparison relative error near zero");

    const double large_actual[] = {1e308, 0.0, 0.0, 0.0};
    const double large_reference[] = {-1e308, 0.0, 0.0, 0.0};
    const auto large = smkov::table::compare(large_actual, large_reference, 4);
    check_true(std::isinf(large.max_abs), "comparison overflow in absolute difference");
    check_near(large.max_rel, 2.0, 0.0, "comparison overflow does not affect relative error");
    check_near(large.rmse / 1e308, 1.0, 1e-15, "comparison scaled root mean square error");
  }

  if (failures > 0) {
    std::fprintf(stderr, "table example FAILED (%d failures)\n", failures);
    return 1;
  }
  std::printf("table example OK\n");
  return 0;
}
