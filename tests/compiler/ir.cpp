// The IR passes of the smkov engine, used directly from C++.
//
// Builds the graph of 0.01 * exp(0.05 * age) * (1 + sin(d)) * log1p(t) by
// hand, as a binding without R would, and checks its text form, axis sets,
// split by axes, cut into smaller tables and the emitted C++ source; then
// R's %% and %/% from smkov/r_ops.h.
//
//   cmake -S . -B build
//   cmake --build build && ctest --test-dir build

#include <smkov/ir/emit_opencl.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/r_ops.h>
#include <smkov/jit/jit.h>
#include <smkov/module/ir_cache.h>
#include <smkov/table/table.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

bool contains(const std::string& s, const std::string& part) {
  return s.find(part) != std::string::npos;
}

// Splitting exp(c * (a + b) + e) adds nodes while the sum is being read. The graph
// is full here, so the first new node moves all the others.
void check_split_in_full_graph() {
  smkov::ir::Graph g;
  const int t = g.add("leaf", {}, smkov::ir::missing_value(), "t");
  const int d = g.add("leaf", {}, smkov::ir::missing_value(), "d");
  const int c = g.add("const", {}, 0.25);
  const int e = g.add("sin", {t});
  const int sum = g.add("+", {g.add("*", {c, g.add("+", {t, d})}), e});
  const int root = g.add("exp", {sum});
  g.op.shrink_to_fit();
  g.args.shrink_to_fit();
  const int before = g.size();
  const auto roots = smkov::ir::split_table_roots(g, root, {{"t", {"n"}}, {"d", {"k"}}});
  bool keeps_e = false;
  for (int id = before; id < g.size(); ++id)
    keeps_e = keeps_e || (g.op[id] == "+" && std::count(g.args[id].begin(), g.args[id].end(), e));
  check(!roots.empty() && keeps_e, "a split keeps every term when the graph has to grow");
}

// Values printed by R for divisors that are infinite or much larger than the
// dividend, and for quotients that are tiny or beyond 2^52. Multiplying the
// quotient back gives NaN or the wrong whole number there.
void check_r_division() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  struct Case {
    double a;
    double b;
    double mod;
    double intdiv;
  };
  const Case cases[] = {{5, inf, 5, 0},
                        {-5, inf, inf, -1},
                        {5, -inf, -inf, -1},
                        {-5, -inf, -5, 0},
                        {0, inf, 0, 0},
                        {inf, inf, nan, nan},
                        {inf, 2, nan, inf},
                        {nan, inf, nan, nan},
                        {5, 0, nan, inf},
                        {3, 1e300, 3, 0},
                        {-3, 1e300, 1e300, -1},
                        {1e300, 1e300, 0, 1},
                        {-1e-300, 1e300, 1e300, -1},
                        {-1e-20, 1, 0, -1},
                        {1e17, 3, nan, 33333333333333332.0},
                        {7.5, 2, 1.5, 3},
                        {-7.5, 2, 0.5, -4}};
  const auto same = [](double got, double want) {
    return got == want || (std::isnan(got) && std::isnan(want));
  };
  for (const Case& c : cases) {
    const bool lost = c.a == 1e17;  // R warns that the remainder has no digits left
    bool ok = same(sm_r_ops::intdiv<double>(c.a, c.b), c.intdiv) &&
              (lost || same(sm_r_ops::mod<double>(c.a, c.b), c.mod));
#if SM_HAVE_SIMD
    using Pack = smkov::simd::pack<2>;
    double mod[2];
    double intdiv[2];
    sm_r_ops::mod(Pack(c.a), Pack(c.b)).store(mod);
    sm_r_ops::intdiv(Pack(c.a), Pack(c.b)).store(intdiv);
    ok = ok && same(intdiv[1], c.intdiv) && (lost || same(mod[1], c.mod));
#endif
    if (!ok)
      std::fprintf(stderr, "%g and %g: %%%% gives %g, %%/%% gives %g\n", c.a, c.b,
                   sm_r_ops::mod<double>(c.a, c.b), sm_r_ops::intdiv<double>(c.a, c.b));
    check(ok, "R's %% and %/% for large and infinite divisors");
  }
}

}  // namespace

int main() {
  namespace ir = smkov::ir;
  ir::Trace tr;
  ir::Graph& g = tr.g;
  const double none = ir::missing_value();
  const int c1 = g.add("const", {}, 0.01);
  const int c2 = g.add("const", {}, 0.05);
  const int age = g.add("leaf", {}, none, "age");
  const int e = g.add("exp", {g.add("*", {c2, age})});
  const int left = g.add("*", {c1, e});
  const int d = g.add("leaf", {}, none, "d");
  const int right = g.add("+", {g.add("const", {}, 1.0), g.add("sin", {d})});
  const int t = g.add("leaf", {}, none, "t");
  const int out = g.add("*", {g.add("*", {left, right}), g.add("log1p", {t})});
  tr.out = {out};
  check(g.add("leaf", {}, none, "t") == t, "nodes are hash-consed");

  const std::vector<std::string> text = ir::text(g, tr.out);
  check(text.front() == "%1 = const(0.01)" && text.back() == "out %14", "text form");
  check(ir::key_text(g, tr.out).rfind("ir 2\n", 0) == 0, "key text starts with the IR version");

  const std::map<std::string, ir::Axes> grid{{"t", {"n"}}, {"d", {"k"}}, {"age", {"b"}}};
  const std::vector<ir::Axes> ax = ir::axes(g, grid);
  check(ax[out] == ir::Axes({"b", "n", "k"}) && ax[left] == ir::Axes({"b"}), "axis sets");

  const auto parts = ir::split(g, out, grid);
  check(parts.size() == 1 && parts[0].size() == 3, "one term in three parts by axes");

  const auto roots = ir::table_roots(g, out, grid);
  check(roots.size() == 1 && roots[0].size() == 2, "cut into two smaller tables");

  const ir::Lowered lw = ir::lower(tr, {"t", "d", "age"}, {"age"});
  check(lw.ok && lw.has_tables && lw.tables[0].size() == 3,
        "lowered recursively to three 1D tables");

  // Separable exp(c * (age + t - 30)) and ifelse(age + t >= 67, 0.45, 0) split into
  // smaller tables and hoist positive constants for sharing.
  {
    ir::Trace etr;
    ir::Graph& eg = etr.g;
    const int et = eg.add("leaf", {}, none, "t");
    const int eage = eg.add("leaf", {}, none, "age");
    const int eout = eg.add(
        "exp", {eg.add("*", {eg.add("const", {}, 0.085),
                             eg.add("-", {eg.add("+", {eage, et}), eg.add("const", {}, 30.0)})})});
    etr.out = {eout};
    const ir::Lowered elw = ir::lower(etr, {"t", "age"}, {"age"});
    check(elw.ok && elw.has_tables && elw.has_table_graph && elw.tables[0].size() == 2,
          "separable exp(c*(age+t-30)) factors into two 1D tables");

    ir::Trace itr;
    ir::Graph& ig = itr.g;
    const int it = ig.add("leaf", {}, none, "t");
    const int iage = ig.add("leaf", {}, none, "age");
    const int icond = ig.add(">=", {ig.add("+", {iage, it}), ig.add("const", {}, 67.0)});
    const int iout = ig.add("ifelse", {icond, ig.add("const", {}, 0.45), ig.add("const", {}, 0.0)});
    itr.out = {iout};
    const ir::Lowered ilw = ir::lower(itr, {"t", "age"}, {"age"});
    check(ilw.ok && ilw.has_tables && ilw.has_table_graph && ilw.tables[0].size() == 2 &&
              ilw.tables[0][0].number && ilw.tables[0][0].value == 0.45,
          "ifelse(cond, c, 0) hoists positive constant factor");
  }

  // 0.1 + 0.02 * (d + x + 0.01 * t) + 0.05 * sin(d): nothing worth staging,
  // so its cheap parts and its single sine are computed at each row point
  {
    ir::Graph h;
    const int hd = h.add("leaf", {}, none, "d"), hx = h.add("leaf", {}, none, "x"),
              ht = h.add("leaf", {}, none, "t");
    const int sum = h.add("+", {h.add("+", {hd, hx}), h.add("*", {h.add("const", {}, 0.01), ht})});
    const int f = h.add(
        "+", {h.add("+", {h.add("const", {}, 0.1), h.add("*", {h.add("const", {}, 0.02), sum})}),
              h.add("*", {h.add("const", {}, 0.05), h.add("sin", {hd})})});
    const std::map<std::string, ir::Axes> row{{"t", {"n"}}, {"d", {"k"}}, {"x", {"b"}}};
    check(ir::stage_roots(h, f, row).roots.empty(), "a single sine is not staged");
    check(ir::recompute_reasons(h, f, row, {}) == (ir::RECOMPUTE_CHEAP | ir::RECOMPUTE_COSTLY),
          "cheap parts and one costly operation recomputed");
    // x * sin(cos(d)) * t: two costly operations in duration, staged with x;
    // a row that does not stage them computes them without a reason
    const int heavy = h.add("sin", {h.add("cos", {hd})});
    const int g2 = h.add("*", {h.add("*", {hx, heavy}), ht});
    const ir::StageRoots cut = ir::stage_roots(h, g2, row);
    check(cut.roots == std::vector<int>({h.add("*", {hx, heavy})}),
          "two costly operations are staged");
    check(ir::recompute_reasons(h, g2, row, cut.roots) == 0, "nothing recomputed once staged");
    check(ir::recompute_reasons(h, g2, row, {}) & ir::RECOMPUTE_UNEXPLAINED,
          "an unstaged heavy part is unexplained");
    check(ir::recompute_by_caller(ir::RECOMPUTE_UNEXPLAINED | ir::RECOMPUTE_CHEAP) ==
              (ir::RECOMPUTE_SHORT_ROW | ir::RECOMPUTE_CHEAP),
          "the caller's whole row explains an unstaged part");
    check(ir::recompute_by_caller(ir::RECOMPUTE_BRANCH) == ir::RECOMPUTE_BRANCH,
          "explained reasons stay as they are");

    // Duration branch blocks only condition ancestors, not value branches.
    const int heavy_bn = h.add("sin", {h.add("cos", {h.add("+", {ht, hx})})});
    const int d_cond = h.add(">=", {hd, h.add("const", {}, 0.25)});
    const int wait_val = h.add("ifelse", {d_cond, heavy_bn, h.add("const", {}, 0.0)});
    const ir::StageRoots wait_cut = ir::stage_roots(h, wait_val, row);
    check(wait_cut.roots == std::vector<int>({heavy_bn}),
          "ifelse value branch on (b, n) is staged despite duration condition");
    check((ir::recompute_reasons(h, wait_val, row, wait_cut.roots) & ir::RECOMPUTE_BRANCH) == 0,
          "staged value branch has no branch recompute reason");
    const int cond_dep = h.add(">", {h.add("+", {heavy_bn, hd}), h.add("const", {}, 1.0)});
    const int cond_val =
        h.add("ifelse", {cond_dep, h.add("const", {}, 0.01), h.add("const", {}, 0.02)});
    check(ir::stage_roots(h, cond_val, row).roots.empty(),
          "subexpression feeding duration condition stays unstaged");
    check((ir::recompute_reasons(h, cond_val, row, {}) & ir::RECOMPUTE_BRANCH) != 0,
          "unstaged condition ancestor reports RECOMPUTE_BRANCH");
  }

  // R: 5.5 %% -2 is -0.5, -5.5 %/% 2 is -3
  check(sm_r_ops::mod<double>(5.5, -2.0) == -0.5 && sm_r_ops::intdiv<double>(-5.5, 2.0) == -3.0,
        "R's %% and %/%");
  check_r_division();
  check_split_in_full_graph();

  // Out-of-range node ids are rejected rather than indexing out of bounds.
  {
    ir::Graph bad;
    bad.add("const", {}, 1.0);
    bool threw = false;
    try {
      (void)ir::reachable(bad, {99});
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "out-of-range node id throws");
  }

  // In-process IR JIT and portable SIMD bytecode evaluator agree with closed
  // formulas across row/points modes, tail lengths, scalar-only prologue ops,
  // parameter spans (dot, sm_lookup, sm_interp) and three-valued logic.
  {
    auto make_par = [](const std::vector<std::vector<double>>& params,
                       const std::vector<double>* bc) {
      std::vector<double> p;
      const int shift = bc ? 1 : 0;
      if (bc)
        p.push_back(0.0);
      const std::size_t off_slots = params.empty() ? 0u : (params.size() + 1u);
      std::size_t off = static_cast<std::size_t>(shift) + off_slots;
      if (!params.empty()) {
        for (const auto& v : params) {
          p.push_back(static_cast<double>(off));
          off += v.size();
        }
        p.push_back(static_cast<double>(off));
      }
      for (const auto& v : params)
        p.insert(p.end(), v.begin(), v.end());
      if (bc) {
        p[0] = static_cast<double>(p.size());
        p.insert(p.end(), bc->begin(), bc->end());
      }
      return p;
    };
    auto nearly_equal = [](double a, double b) {
      if (std::isnan(a) && std::isnan(b))
        return true;
      return std::isfinite(a) && std::isfinite(b) &&
             std::fabs(a - b) <= 1e-12 * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    };

    // (a) 3-axis hazard with dot span, sm_interp, and scalar prologue pmax/comparison
    ir::Graph jg;
    const int jage = jg.add("leaf", {}, none, "age");
    const int jt = jg.add("leaf", {}, none, "t");
    const int jd = jg.add("leaf", {}, none, "d");
    const int w1 = jg.add("leaf", {}, none, "w[1]");
    const int w2 = jg.add("leaf", {}, none, "w[2]");
    const int w3 = jg.add("leaf", {}, none, "w[3]");
    const int q1 = jg.add("leaf", {}, none, "q[1]");
    const int q2 = jg.add("leaf", {}, none, "q[2]");
    const int q3 = jg.add("leaf", {}, none, "q[3]");
    const int s_part =
        jg.add("pmax", {jg.add("const", {}, 0.0),
                        jg.add("-", {jg.add("+", {jage, jt}), jg.add("const", {}, 50.0)})});
    const int s_flag = jg.add(">", {jage, jg.add("const", {}, 45.0)});
    const int d_part = jg.add("tanh", {jg.add("dot", {jage, jt, jd, w1, w2, w3})});
    const int q_part = jg.add("sm_interp", {jd, q1, q2, q3});
    const int jout =
        jg.add("+", {jg.add("*", {jg.add("+", {jg.add("const", {}, 1.0),
                                               jg.add("*", {jg.add("const", {}, 0.01), s_part})}),
                                  jg.add("+", {jg.add("const", {}, 0.5), s_flag})}),
                     jg.add("+", {d_part, q_part})});

    auto m_jit = smkov::jit::compile(jg, jout, {"age"}, {"w", "q"}, true);
    auto m_int = smkov::jit::compile(jg, jout, {"age"}, {"w", "q"}, false);
    check(m_jit && m_jit->ok() && m_int && m_int->ok() && !m_int->is_jit(),
          "jit compiles 3-axis IR");
    check(m_jit->is_jit() == smkov::jit::jit_available(), "3-axis IR runs as machine code");

    const std::vector<std::vector<double>> pvals{{0.01, 0.02, 0.15}, {0.1, 0.4, 0.9}};
    const auto par_jit = make_par(pvals, m_jit->is_jit() ? nullptr : &m_jit->bytecode());
    const auto par_int = make_par(pvals, &m_int->bytecode());
    const double x_age = 55.0;
    const double d_vals[9] = {0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 0.75, 1.25};
    const double t_vals[9] = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5};
    for (int n : {1, 3, 5, 9}) {
      std::vector<double> oj(static_cast<std::size_t>(n)), oi(static_cast<std::size_t>(n));
      m_jit->row_fn()(2.0, d_vals, n, &x_age, par_jit.data(), oj.data());
      m_int->row_fn()(2.0, d_vals, n, &x_age, par_int.data(), oi.data());
      for (int k = 0; k < n; ++k) {
        const double interp_ref =
            d_vals[k] <= 0.0 ? 0.1
            : d_vals[k] >= 2.0
                ? 0.9
                : (d_vals[k] < 1.0 ? 0.1 + d_vals[k] * 0.3 : 0.4 + (d_vals[k] - 1.0) * 0.5);
        const double ref = (1.0 + 0.01 * 7.0) * 1.5 +
                           std::tanh(55.0 * 0.01 + 2.0 * 0.02 + d_vals[k] * 0.15) + interp_ref;
        check(nearly_equal(oj[k], ref) && nearly_equal(oi[k], ref),
              "jit/interp row parity with closed formula");
      }
      m_jit->points_fn()(t_vals, d_vals, n, &x_age, par_jit.data(), oj.data());
      m_int->points_fn()(t_vals, d_vals, n, &x_age, par_int.data(), oi.data());
      for (int k = 0; k < n; ++k) {
        check(nearly_equal(oj[k], oi[k]), "jit/interp points parity");
      }
    }

    // (a2) x-only batched JIT parity across non-multiple-of-4 and multi-tile sizes
    {
      ir::Graph xg;
      const int x0 = xg.add("leaf", {}, none, "a");
      const int x1 = xg.add("leaf", {}, none, "b");
      const int w0 = xg.add("leaf", {}, none, "w[1]");
      const int w1 = xg.add("leaf", {}, none, "w[2]");
      const int xout = xg.add("exp", {xg.add("tanh", {xg.add("dot", {x0, x1, w0, w1})})});
      auto mx_jit = smkov::jit::compile(xg, xout, {"a", "b"}, {"w"}, true);
      check(mx_jit && mx_jit->ok(), "x-only IR compiles");
      check(mx_jit->is_jit() == smkov::jit::jit_available(), "x-only IR runs as machine code");
      if (mx_jit->is_jit()) {
        check(mx_jit->x_batch_fn() != nullptr, "x-only JIT emits x_batch_fn");
        const auto px = make_par({{0.3, -0.5}}, nullptr);
        const double z = 0.0;
        const smkov::table::TableCoord tc{&z, 1, 0, 0, 0};
        for (int nb : {1, 4, 7, 64, 73}) {
          std::vector<double> xs(static_cast<std::size_t>(nb) * 2);
          for (int b = 0; b < nb; ++b) {
            xs[static_cast<std::size_t>(b) * 2 + 0] = -1.5 + 0.05 * b;
            xs[static_cast<std::size_t>(b) * 2 + 1] = 0.8 - 0.03 * b;
          }
          std::vector<double> o_ref(nb), o_bat(nb);
          smkov::table::tabulate_rows(mx_jit->row_fn(), mx_jit->points_fn(), tc, tc, xs.data(),
                                      xs.size(), 2, px.data(), px.size(), nb, 1, 1, 1,
                                      o_ref.data());
          smkov::table::tabulate_rows(mx_jit->row_fn(), mx_jit->points_fn(), tc, tc, xs.data(),
                                      xs.size(), 2, px.data(), px.size(), nb, 1, 1, 2, o_bat.data(),
                                      nullptr, 0, mx_jit->x_batch_fn());
          for (int b = 0; b < nb; ++b) {
            check(nearly_equal(o_bat[b], o_ref[b]), "x-only batched JIT matches scalar row_fn");
          }
        }
      }
    }

    // (a3) One value per individual of a function of time, duration and data. Each of the
    // three is shared by the individuals or has its own value.
    {
      ir::Graph g;
      const int time = g.add("leaf", {}, none, "t");
      const int duration = g.add("leaf", {}, none, "d");
      const int age = g.add("leaf", {}, none, "a");
      const int sum = g.add("+", {g.add("*", {age, time}), g.add("sin", {duration})});
      const int with_data = g.add("exp", {g.add("*", {sum, g.add("leaf", {}, none, "w[1]")})});
      const int without_data = g.add("tanh", {g.add("-", {time, duration})});
      const int individuals = 73;
      std::vector<double> ages, times, durations;
      for (int b = 0; b < individuals; ++b) {
        ages.push_back(-1.5 + 0.05 * b);
        times.push_back(0.1 * b);
        durations.push_back(3.0 - 0.07 * b);
      }
      const auto block = make_par({{0.3}}, nullptr);
      for (const int out : {with_data, without_data}) {
        const int columns = out == with_data ? 1 : 0;
        const std::vector<std::string> names(static_cast<std::size_t>(columns), "a");
        const auto module = smkov::jit::compile(g, out, names, {"w"}, true);
        check(module->ok(), "IR of one value per individual compiles");
        if (!module->is_jit())
          continue;
        check(module->x_batch_fn() != nullptr, "time and duration run over individuals");
        for (const double time_stride : {0.0, 1.0}) {
          for (const double duration_stride : {0.0, 1.0}) {
            const smkov::table::TableCoord t{times.data(), times.size(), time_stride, 0, 0};
            const smkov::table::TableCoord d{durations.data(), durations.size(), duration_stride, 0,
                                             0};
            std::vector<double> values(ages.size());
            smkov::table::tabulate_rows(module->row_fn(), module->points_fn(), t, d, ages.data(),
                                        ages.size(), columns, block.data(), block.size(),
                                        individuals, 1, 1, 2, values.data(), nullptr, 0,
                                        module->x_batch_fn());
            for (int b = 0; b < individuals; ++b) {
              const double at_t = times[time_stride > 0 ? b : 0];
              const double at_d = durations[duration_stride > 0 ? b : 0];
              const double expected = out == with_data
                                          ? std::exp((ages[b] * at_t + std::sin(at_d)) * 0.3)
                                          : std::tanh(at_t - at_d);
              check(nearly_equal(values[b], expected), "one value per individual matches");
            }
          }
        }
      }
    }

    // (b) Scalar-only prologue ops (pmax, >, &, |, not, ifelse)
    ir::Graph sg;
    const int sage = sg.add("leaf", {}, none, "age");
    const int st = sg.add("leaf", {}, none, "t");
    const int pm =
        sg.add("pmax", {sg.add("const", {}, 0.0),
                        sg.add("-", {sg.add("+", {sage, st}), sg.add("const", {}, 50.0)})});
    const int cond = sg.add("&", {sg.add(">", {sage, sg.add("const", {}, 40.0)}),
                                  sg.add("not", {sg.add("<", {st, sg.add("const", {}, 0.0)})})});
    const int sout = sg.add(
        "ifelse",
        {cond,
         sg.add("+", {sg.add("const", {}, 1.0), sg.add("*", {sg.add("const", {}, 0.01), pm})}),
         sg.add("const", {}, 0.0)});
    auto sm_jit = smkov::jit::compile(sg, sout, {"age"}, {}, true);
    auto sm_int = smkov::jit::compile(sg, sout, {"age"}, {}, false);
    const auto spar_j = make_par({}, sm_jit->is_jit() ? nullptr : &sm_jit->bytecode());
    const auto spar_i = make_par({}, &sm_int->bytecode());
    double soj[5];
    double soi[5];
    sm_jit->row_fn()(3.0, d_vals, 5, &x_age, spar_j.data(), soj);
    sm_int->row_fn()(3.0, d_vals, 5, &x_age, spar_i.data(), soi);
    for (int k = 0; k < 5; ++k) {
      check(nearly_equal(soj[k], 1.08) && nearly_equal(soi[k], 1.08),
            "scalar prologue pmax/cmp/logic/ifelse");
    }

    // A one-ulp phase change can dominate a small residual after sin or cos.
    for (const char* op : {"sin", "cos"}) {
      ir::Graph phase;
      const int duration = phase.add("leaf", {}, none, "d");
      const int time = phase.add("leaf", {}, none, "t");
      const int product = phase.add("*", {phase.add("const", {}, 22.0), duration});
      const int wave = phase.add(op, {phase.add("+", {time, product})});
      const double step = 1.0 / 24;
      const std::vector<double> durations(5, 629.0 / 24);
      volatile double rounded = 22.0 * durations[0];
      const double angle = step + rounded;
      const double expected = std::string(op) == "sin" ? std::sin(angle) : std::cos(angle);
      for (bool use_jit : {true, false}) {
        const auto module = smkov::jit::compile(phase, wave, {}, {}, use_jit);
        check(module->is_jit() == (use_jit && smkov::jit::jit_available()), "phase dispatch");
        const auto params = make_par({}, module->is_jit() ? nullptr : &module->bytecode());
        double result[5];
        module->row_fn()(step, durations.data(), 5, &step, params.data(), result);
        for (double value : result)
          check(std::abs(value - expected) < 1e-15, "preserve rounded trigonometric phase");
      }
    }

    // (b2) A product without duration that one sum and the duration loop both
    // read: folding it into the sum would leave the loop without its value.
    {
      ir::Graph shared;
      const int sx = shared.add("leaf", {}, none, "x");
      const int sy = shared.add("leaf", {}, none, "y");
      const int sd = shared.add("leaf", {}, none, "d");
      const int product = shared.add("*", {sx, sy});
      const int level =
          shared.add("exp", {shared.add("+", {product, shared.add("const", {}, 0.5)})});
      const int wave = shared.add("sin", {shared.add("*", {product, sd})});
      const int total = shared.add("+", {shared.add("*", {level, sd}), wave});
      const double x_shared[2] = {0.7, -1.25};
      const double product_ref = 0.7 * -1.25;
      for (const bool use_jit : {true, false}) {
        const auto module = smkov::jit::compile(shared, total, {"x", "y"}, {}, use_jit);
        const auto multi =
            smkov::jit::compile_multi(shared, {total, wave}, {"x", "y"}, {}, use_jit);
        const auto shared_par = make_par({}, module->is_jit() ? nullptr : &module->bytecode());
        double single_out[5];
        double multi_out[10];
        module->row_fn()(0.0, d_vals, 5, x_shared, shared_par.data(), single_out);
        multi->eval(0.0, d_vals, 5, x_shared, shared_par.data(), multi_out, 5);
        for (int k = 0; k < 5; ++k) {
          const double wave_ref = std::sin(product_ref * d_vals[k]);
          const double total_ref = std::exp(product_ref + 0.5) * d_vals[k] + wave_ref;
          check(nearly_equal(single_out[k], total_ref) && nearly_equal(multi_out[k], total_ref) &&
                    nearly_equal(multi_out[5 + k], wave_ref),
                "a scalar product shared by a sum and the duration loop");
        }
      }
    }

    // (b3) More live logical values than vector registers, so that `&` and `|`
    // also write to and read from the stack.
    for (const char* logical : {"&", "|"}) {
      ir::Graph many;
      const int md = many.add("leaf", {}, none, "d");
      const int count = 24;
      std::vector<int> terms;
      for (int k = 0; k < count; ++k) {
        const int low = many.add("-", {md, many.add("const", {}, 0.5 * (k % 6))});
        const int high = many.add("sqrt", {many.add("-", {many.add("const", {}, 0.4 * k), md})});
        terms.push_back(many.add(logical, {low, high}));
      }
      int total = terms.back();
      for (int k = count - 1; k-- > 0;)
        total = many.add("+", {many.add("*", {total, many.add("const", {}, 2.0)}), terms[k]});
      const double d_many[5] = {0.0, 1.0, 2.5, 0.4, 2.0};
      const bool is_and = logical[0] == '&';
      for (const bool use_jit : {true, false}) {
        const auto module = smkov::jit::compile(many, total, {}, {}, use_jit);
        const auto many_par = make_par({}, module->is_jit() ? nullptr : &module->bytecode());
        double out[5];
        module->row_fn()(0.0, d_many, 5, nullptr, many_par.data(), out);
        for (int j = 0; j < 5; ++j) {
          double ref = 0.0;
          for (int k = count; k-- > 0;) {
            const double low = d_many[j] - 0.5 * (k % 6);
            const double high = std::sqrt(0.4 * k - d_many[j]);
            const bool unknown = std::isnan(high);
            double term = is_and ? (low != 0.0 && high != 0.0) : (low != 0.0 || high != 0.0);
            if (unknown && (is_and ? low != 0.0 : low == 0.0))
              term = std::nan("");
            else if (unknown)
              term = is_and ? 0.0 : 1.0;
            ref = 2.0 * ref + term;
          }
          check(nearly_equal(out[j], ref) || (std::isnan(out[j]) && std::isnan(ref)),
                "logical operators with more live values than registers");
        }
      }
    }

    // (c) Staged row (OP_STAGE_TIME, OP_STAGE_SCALAR, OP_STAGE_DUR, OP_STAGE_ROW)
    {
      ir::Graph stg;
      const int sx = stg.add("leaf", {}, none, "age");
      const int st_t = stg.add("leaf", {}, none, "t");
      const int st_d = stg.add("leaf", {}, none, "d");
      const int cut_bn =
          stg.add("exp", {stg.add("*", {stg.add("const", {}, 0.02), stg.add("+", {sx, st_t})})});
      const int cut_bk = stg.add("*", {stg.add("sin", {st_d}), sx});
      const int st_out =
          stg.add("+", {stg.add("+", {cut_bn, cut_bk}),
                        stg.add("+", {stg.add("*", {stg.add("const", {}, 0.1), st_t}),
                                      stg.add("*", {stg.add("const", {}, 0.05), st_d})})});
      smkov::jit::StageConfig cfg;
      cfg.active = true;
      cfg.stage_par_start = 0;
      cfg.b_data_col = 1;
      cfg.cuts = {cut_bn, cut_bk};
      cfg.cut_varies_d = {0, 1};
      auto st_jit = smkov::jit::compile(stg, st_out, {"age"}, {}, true, cfg);
      auto st_int = smkov::jit::compile(stg, st_out, {"age"}, {}, false, cfg);
      check(st_jit && st_jit->ok() && st_int && st_int->ok(), "staged row compiles");
      const std::vector<double> t_grid{0.0, 1.0, 2.0};
      const std::vector<double> d_grid{0.0, 0.5, 1.0, 1.5, 2.0};
      const double age_val = 20.0;
      std::vector<double> time_tab{3.0, 0.0, 1.0, 2.0};
      std::vector<double> tab0{3.0, 1.0, 3.0, std::exp(0.4), std::exp(0.42), std::exp(0.44)};
      std::vector<double> tab1{5.0, 0.0, 5.0};
      for (double dv : d_grid)
        tab1.push_back(std::sin(dv) * age_val);
      std::vector<double> dur_tab{5.0, 0.0, 0.5, 1.0, 1.5, 2.0};
      const std::vector<std::vector<double>> sp{time_tab, tab0, tab1, dur_tab};
      const auto pj = make_par(sp, st_jit->is_jit() ? nullptr : &st_jit->bytecode());
      const auto pi = make_par(sp, &st_int->bytecode());
      const double x_st[2] = {age_val, 0.0};
      const double k_idx[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
      double rj[5];
      double ri[5];
      st_jit->row_fn()(2.0, k_idx, 5, x_st, pj.data(), rj);
      st_int->row_fn()(2.0, k_idx, 5, x_st, pi.data(), ri);
      for (int k = 0; k < 5; ++k) {
        const double ref = std::exp(0.02 * (age_val + t_grid[2])) + std::sin(d_grid[k]) * age_val +
                           0.1 * t_grid[2] + 0.05 * d_grid[k];
        check(nearly_equal(rj[k], ref) && nearly_equal(ri[k], ref), "staged row parity");
      }
    }

    // (d) Multi-output JIT + portable evaluator (mixed scalar + vector outputs)
    {
      ir::Graph mg;
      const int ma = mg.add("leaf", {}, none, "age");
      const int mt = mg.add("leaf", {}, none, "t");
      const int md = mg.add("leaf", {}, none, "d");
      const int tr_s =
          mg.add("exp", {mg.add("*", {mg.add("const", {}, 0.03), mg.add("+", {ma, mt})})});
      const int tr_v = mg.add("tanh", {mg.add("+", {md, tr_s})});
      const int mo0 = mg.add("*", {mg.add("const", {}, 0.01), tr_s});
      const int mo1 = mg.add("+", {tr_v, mg.add("*", {mg.add("const", {}, 0.2), md})});
      auto mm_jit = smkov::jit::compile_multi(mg, {mo0, mo1}, {"age"}, {}, true);
      auto mm_int = smkov::jit::compile_multi(mg, {mo0, mo1}, {"age"}, {}, false);
      check(mm_jit && mm_jit->ok() && mm_int && mm_int->ok(), "multi-output compiles");
      check(mm_int->multi_row_fn() == &smkov::jit::ir_multi_row_eval,
            "multi-output bytecode exposes stateless entry");
      const auto mpar = make_par({}, nullptr);
      const auto mpar_bc = make_par({}, &mm_int->bytecode());
      const int points = 2 * smkov::jit::detail::kEvalTile + 5;
      const int stride = points + 2;
      std::vector<double> durations(points);
      for (int k = 0; k < points; ++k)
        durations[k] = (k - points / 2) * 0.125;
      std::vector<double> mj(2 * stride, -5.0), mi(2 * stride, -5.0), ms(2 * stride, -5.0);
      mm_jit->eval(1.5, durations.data(), points, &x_age, mpar.data(), mj.data(), stride);
      mm_int->eval(1.5, durations.data(), points, &x_age, mpar.data(), mi.data(), stride);
      mm_int->multi_row_fn()(1.5, durations.data(), points, &x_age, mpar_bc.data(), ms.data(),
                             stride);
      for (int k = 0; k < points; ++k) {
        const double ts = std::exp(0.03 * (x_age + 1.5));
        const double ref0 = 0.01 * ts;
        const double ref1 = std::tanh(durations[k] + ts) + 0.2 * durations[k];
        check(nearly_equal(mj[k], ref0) && nearly_equal(mi[k], ref0) && nearly_equal(ms[k], ref0),
              "multi-output scalar lane");
        check(nearly_equal(mj[stride + k], ref1) && nearly_equal(mi[stride + k], ref1) &&
                  nearly_equal(ms[stride + k], ref1),
              "multi-output vector lane");
      }
      for (int k = points; k < stride; ++k) {
        check(mj[k] == -5.0 && mj[stride + k] == -5.0 && mi[k] == -5.0 && mi[stride + k] == -5.0 &&
                  ms[k] == -5.0 && ms[stride + k] == -5.0,
              "multi-output stride guard");
      }
    }

    // (e) IR optimizer: dead branches and staged cut remapping.
    {
      ir::Graph og;
      const int oa = og.add("leaf", {}, none, "age");
      const int ot = og.add("leaf", {}, none, "t");
      const int od = og.add("leaf", {}, none, "d");
      const int dead_sub = og.add("sin", {og.add("cos", {od})});
      const int d1 = og.add("+", {od, og.add("const", {}, 1.0)});
      const int p_half = og.add("^", {d1, og.add("const", {}, 0.5)});
      const int p_mhalf = og.add("^", {d1, og.add("const", {}, -0.5)});
      const int em1 = og.add("-", {og.add("exp", {og.add("*", {og.add("const", {}, 0.1), od})}),
                                   og.add("const", {}, 1.0)});
      const int l1p = og.add("log", {og.add("+", {og.add("const", {}, 1.0), od})});
      const int div1 = og.add("/", {og.add("+", {oa, ot}), og.add("const", {}, 50.0)});
      const int div2 = og.add("/", {og.add("+", {ot, oa}), og.add("const", {}, 50.0)});
      const int live_part =
          og.add("+", {og.add("+", {p_half, p_mhalf}),
                       og.add("+", {og.add("+", {em1, l1p}), og.add("+", {div1, div2})})});
      const int oout = og.add("ifelse", {og.add("const", {}, 0.0), dead_sub, live_part});
      const auto opt = ir::optimize(og, {oout});
      check(std::find(opt.g.op.begin(), opt.g.op.end(), "sin") == opt.g.op.end(),
            "ir::optimize eliminates the dead branch");
      const auto opt_cut = ir::optimize(og, {oout}, {dead_sub, l1p});
      check(opt_cut.cuts.size() == 2 && opt_cut.cuts[0] == -1 && opt_cut.cuts[1] >= 0 &&
                opt_cut.g.op[static_cast<std::size_t>(opt_cut.cuts[1])] == "leaf",
            "ir::optimize eliminates dead cuts and preserves live cut barriers");

      auto oj = smkov::jit::compile(og, oout, {"age"}, {}, true);
      auto oi = smkov::jit::compile(og, oout, {"age"}, {}, false);
      check(oj && oj->ok() && oi && oi->ok(), "optimized IR compiles in JIT and interp");
      const auto opj = make_par({}, oj->is_jit() ? nullptr : &oj->bytecode());
      const auto opi = make_par({}, &oi->bytecode());
      double rj[5];
      double ri[5];
      oj->row_fn()(2.0, d_vals, 5, &x_age, opj.data(), rj);
      oi->row_fn()(2.0, d_vals, 5, &x_age, opi.data(), ri);
      for (int k = 0; k < 5; ++k) {
        const double dv = d_vals[k];
        const double ref = std::pow(dv + 1.0, 0.5) + std::pow(dv + 1.0, -0.5) +
                           (std::exp(0.1 * dv) - 1.0) + std::log(1.0 + dv) +
                           2.0 * ((x_age + 2.0) / 50.0);
        check(nearly_equal(rj[k], ref) && nearly_equal(ri[k], ref),
              "optimized IR JIT/interp parity");
      }
    }

    {
      ir::Graph graph;
      const int duration = graph.add("leaf", {}, none, "d");
      const int time = graph.add("leaf", {}, none, "t");
      const int covariate = graph.add("leaf", {}, none, "age");
      const int one = graph.add("const", {}, 1.0);
      const int ten = graph.add("const", {}, 10.0);
      const int half = graph.add("const", {}, 0.5);
      const int sum = graph.add("sum", {duration, covariate, time});
      const int division = graph.add("/", {duration, ten});
      const int power = graph.add("^", {duration, half});
      const int exponential = graph.add("-", {graph.add("exp", {duration}), one});
      const int logarithm = graph.add("log", {graph.add("+", {one, duration})});
      const std::vector<int> outputs{sum, division, power, exponential, logarithm};
      const double small = std::ldexp(1.0, -54);
      const double durations[] = {1e16, 3.0, -0.0, small};
      const double age_value = -1e16;
      const int stride = 4;
      for (bool prefer_jit : {false, true}) {
        const auto module = smkov::jit::compile_multi(graph, outputs, {"age"}, {}, prefer_jit);
        check(module && module->ok(), "IEEE-754 regression graph compiles");
        if (!module || !module->ok())
          continue;
        const auto parameters = make_par({}, nullptr);
        double values[5 * stride] = {};
        module->eval(1.0, durations, stride, &age_value, parameters.data(), values, stride);
        check(values[0] == 1.0, "variadic sum follows the declared order");
        check(values[stride + 1] == 0.3, "division rounds once");
        check(values[2 * stride + 2] == 0.0 && !std::signbit(values[2 * stride + 2]),
              "fractional power of negative zero returns positive zero");
        check(values[3 * stride + 3] == 0.0, "exp(x) - 1 preserves cancellation");
        check(values[4 * stride + 3] == 0.0, "log(1 + x) preserves rounding of 1 + x");
      }
    }

    // (f) Inline JIT exp fast path (|x| <= 700) and slow path (subnormals, overflow, NaN, +/-Inf).
    {
      ir::Graph eg;
      const int ed = eg.add("leaf", {}, none, "d");
      const int eout = eg.add("exp", {ed});
      auto ej = smkov::jit::compile(eg, eout, {}, {}, true);
      auto ei = smkov::jit::compile(eg, eout, {}, {}, false);
      check(ej && ej->ok() && ei && ei->ok(), "exp edge-case graph compiles");
      const auto pj = make_par({}, ej->is_jit() ? nullptr : &ej->bytecode());
      const auto pi = make_par({}, &ei->bytecode());
      const double inf = std::numeric_limits<double>::infinity();
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const double xs[13] = {0.0,
                             -0.0,
                             1.0,
                             -1.0,
                             699.5,
                             -699.5,
                             -720.0,
                             -800.0,
                             800.0,
                             inf,
                             -inf,
                             qnan,
                             0.34657359027997264};
      double rj[13] = {};
      double ri[13] = {};
      const double dummy = 0.0;
      ej->row_fn()(0.0, xs, 13, &dummy, pj.data(), rj);
      ei->row_fn()(0.0, xs, 13, &dummy, pi.data(), ri);
      for (int k = 0; k < 13; ++k) {
        const double ref = std::exp(xs[k]);
        if (std::isnan(ref)) {
          check(std::isnan(rj[k]) && std::isnan(ri[k]), "exp(NaN) stays NaN");
        } else if (std::isinf(ref)) {
          check(std::isinf(rj[k]) && !std::signbit(rj[k]) && std::isinf(ri[k]),
                "exp(overflow/+Inf) stays +Inf");
        } else if (ref == 0.0) {
          check(rj[k] == 0.0 && ri[k] == 0.0, "exp(underflow/-Inf) stays 0");
        } else {
          const double rel_j = std::fabs(rj[k] - ref) / ref;
          const double rel_i = std::fabs(ri[k] - ref) / ref;
          check(rel_j <= 1e-13 && rel_i <= 1e-13, "exp fast/slow path matches std::exp");
        }
      }
    }
    // (g) Signed zero preservation across fastmath, JIT, and portable bytecode.
    // A wrong sign turns 1 / ceiling(0) into -Inf.
    {
      const double vals[4] = {-0.0, 0.0, -0.0, 0.25};
      const double dummy = 0.0;
      for (const char* op : {"expm1", "log1p", "sin", "floor", "ceiling", "trunc"}) {
        ir::Graph zg;
        const int zd = zg.add("leaf", {}, none, "d");
        const int zout = zg.add(op, {zd});
        auto zj = smkov::jit::compile(zg, zout, {}, {}, true);
        auto zi = smkov::jit::compile(zg, zout, {}, {}, false);
        check(zj && zj->ok() && zi && zi->ok(), "signed-zero unary graph compiles");
        const auto pj = make_par({}, zj->is_jit() ? nullptr : &zj->bytecode());
        const auto pi = make_par({}, &zi->bytecode());
        double rj[4] = {};
        double ri[4] = {};
        zj->row_fn()(0.0, vals, 4, &dummy, pj.data(), rj);
        zi->row_fn()(0.0, vals, 4, &dummy, pi.data(), ri);
        check(rj[0] == 0.0 && std::signbit(rj[0]) && ri[0] == 0.0 && std::signbit(ri[0]),
              "signed zero -0.0 preserved");
        check(rj[1] == 0.0 && !std::signbit(rj[1]) && ri[1] == 0.0 && !std::signbit(ri[1]),
              "signed zero +0.0 preserved");
        check(rj[2] == 0.0 && std::signbit(rj[2]) && ri[2] == 0.0 && std::signbit(ri[2]),
              "signed zero -0.0 preserved in lane 2");
        const std::string name = op;
        const double ref3 = name == "expm1"     ? std::expm1(0.25)
                            : name == "log1p"   ? std::log1p(0.25)
                            : name == "sin"     ? std::sin(0.25)
                            : name == "ceiling" ? 1.0
                                                : 0.0;
        check(nearly_equal(rj[3], ref3) && nearly_equal(ri[3], ref3),
              "non-zero lane accurate alongside -0.0");
      }
    }

    {
      // Reassociating the subtraction can hide overflow in the source expression.
      ir::Graph polynomial;
      const int duration = polynomial.add("leaf", {}, none, "d");
      const int squared = polynomial.add("^", {duration, polynomial.add("const", {}, 2.0)});
      const int cubed = polynomial.add("^", {duration, polynomial.add("const", {}, 3.0)});
      const int result = polynomial.add("-", {cubed, polynomial.add("+", {squared, duration})});
      const double durations[] = {1.0, 1e155};
      const double dummy = 0.0;
      for (bool prefer_jit : {false, true}) {
        const auto program = smkov::jit::compile(polynomial, result, {}, {}, prefer_jit);
        check(program && program->ok(), "polynomial with potentially overflowing powers compiles");
        if (program && program->ok()) {
          const auto params = make_par({}, program->is_jit() ? nullptr : &program->bytecode());
          double output[2];
          program->row_fn()(0.0, durations, 2, &dummy, params.data(), output);
          check(output[0] == -1.0 && std::isnan(output[1]),
                "polynomial preserves source subtraction when both powers overflow");
        }
      }
    }

    // (i) Scalar pow(double, double) matches SIMD pow_impl bit-for-bit across
    // all lane positions and preserves std::pow edge-case semantics.
    {
      const double exp_val = 1.37;
      ir::Graph pg;
      const int pd = pg.add("leaf", {}, none, "d");
      const int pout = pg.add("^", {pd, pg.add("const", {}, exp_val)});
      const auto prog = smkov::jit::compile(pg, pout, {}, {}, false);
      check(prog && prog->ok(), "pow graph compiles to bytecode");
      if (prog && prog->ok()) {
        const auto params = make_par({}, &prog->bytecode());
        const double dummy = 0.0;
        int pow_mismatches = 0;
        for (int bi = 0; bi < 16; ++bi) {
          const double base_val = 1.07 + 0.13 * bi;
          const double scalar_ref = smkov::math::pow(base_val, exp_val);
          for (int len : {1, 3, 5, 9}) {
            std::vector<double> ds(static_cast<std::size_t>(len), base_val);
            std::vector<double> out(static_cast<std::size_t>(len), 0.0);
            prog->row_fn()(0.0, ds.data(), len, &dummy, params.data(), out.data());
            for (int k = 0; k < len; ++k) {
              if (std::memcmp(&out[static_cast<std::size_t>(k)], &scalar_ref, sizeof(double)) != 0)
                ++pow_mismatches;
            }
          }
        }
        check(pow_mismatches == 0, "OP_POW is bit-identical across SIMD body and scalar tail");
      }
      // Special values match std::pow.
      const double inf = std::numeric_limits<double>::infinity();
      const double nan = std::numeric_limits<double>::quiet_NaN();
      const std::pair<double, double> edges[] = {
          {0.0, 2.0},     {-0.0, 3.0}, {-2.0, 3.0}, {-2.0, 0.5}, {1e-310, 0.5},
          {1.0, nan},     {nan, 0.0},  {inf, -1.0}, {-inf, 3.0}, {2.0, 2000.0},
          {2.0, -2000.0}, {1.5, 0.0},  {0.0, -1.0}, {nan, 2.0},
      };
      for (const auto& [a, b] : edges) {
        const double got = smkov::math::pow(a, b);
        const double want = std::pow(a, b);
        if (std::isnan(want)) {
          check(std::isnan(got), "scalar pow special value preserves NaN");
        } else {
          check(got == want && std::signbit(got) == std::signbit(want),
                "scalar pow special value matches std::pow");
        }
      }
    }

    // pmin and pmax return the first of two equal arguments, as in R, so the
    // sign of zero is the same in machine code, in bytecode and in every lane.
    for (const char* op : {"pmin", "pmax"}) {
      for (const bool swapped : {false, true}) {
        smkov::ir::Graph zeros;
        const int duration = zeros.add("leaf", {}, none, "d");
        const int negated = zeros.add("neg", {duration});
        const int first = swapped ? negated : duration;
        const int second = swapped ? duration : negated;
        const int smallest = zeros.add(op, {first, second});
        for (const bool allow_jit : {false, true}) {
          const auto module = smkov::jit::compile(zeros, smallest, {}, {}, allow_jit);
          check(module && module->ok(), "a minimum of two zeros compiles");
          if (!module || !module->ok())
            continue;
          const auto params = make_par({}, module->is_jit() ? nullptr : &module->bytecode());
          const double unused = 0.0;
          for (const int length : {1, 3, 5, 19}) {
            std::vector<double> durations(static_cast<std::size_t>(length));
            for (int k = 0; k < length; ++k)
              durations[static_cast<std::size_t>(k)] = k % 2 == 0 ? 0.0 : -0.0;
            std::vector<double> values(durations.size(), 1.0);
            module->row_fn()(0.0, durations.data(), length, &unused, params.data(), values.data());
            for (std::size_t k = 0; k < values.size(); ++k) {
              const bool negative = std::signbit(swapped ? -durations[k] : durations[k]);
              check(values[k] == 0.0 && std::signbit(values[k]) == negative,
                    "pmin and pmax keep the first of two equal zeros");
            }
          }
        }
      }
    }

    // (j) OP_FMA and OP_DOT_SPAN produce bit-identical results across SIMD body
    // and scalar tail even on non-FMA builds (-DSMKOV_NO_DISPATCH).
    {
      // (1 + 2^-27) * (1 - 2^-27) - 1 is 0.0 unfused vs -2^-54 under std::fma.
      const double x_val = 1.0 + std::ldexp(1.0, -27);
      const double w_val = 1.0 - std::ldexp(1.0, -27);
      const double dummy = 0.0;

      // OP_FMA: d * w + (-1.0)
      {
        ir::Graph fg;
        const int fd = fg.add("leaf", {}, none, "d");
        const int prod = fg.add("*", {fd, fg.add("const", {}, w_val)});
        const int fout = fg.add("+", {prod, fg.add("const", {}, -1.0)});
        const auto prog = smkov::jit::compile(fg, fout, {}, {}, false);
        check(prog && prog->ok(), "OP_FMA graph compiles to bytecode");
        if (prog && prog->ok()) {
          const auto params = make_par({}, &prog->bytecode());
          for (int len : {5, 33}) {
            std::vector<double> ds(static_cast<std::size_t>(len), x_val);
            std::vector<double> out(static_cast<std::size_t>(len), 0.0);
            prog->row_fn()(0.0, ds.data(), len, &dummy, params.data(), out.data());
            for (int k = 1; k < len; ++k) {
              check(std::memcmp(&out[static_cast<std::size_t>(k)], &out[0], sizeof(double)) == 0,
                    "OP_FMA is bit-identical across SIMD body and scalar tail");
            }
          }
        }
      }

      // OP_DOT_SPAN: dot([t, d, d, d, d], w[1..5]) with t = -1.0 and w = [1.0, w_val, 0, 0, 0]
      {
        ir::Graph dg;
        const int dt = dg.add("leaf", {}, none, "t");
        const int dd = dg.add("leaf", {}, none, "d");
        const int w1 = dg.add("leaf", {}, none, "w[1]");
        const int w2 = dg.add("leaf", {}, none, "w[2]");
        const int w3 = dg.add("leaf", {}, none, "w[3]");
        const int w4 = dg.add("leaf", {}, none, "w[4]");
        const int w5 = dg.add("leaf", {}, none, "w[5]");
        const int dout = dg.add("dot", {dt, dd, dd, dd, dd, w1, w2, w3, w4, w5});
        const auto prog = smkov::jit::compile(dg, dout, {}, {"w"}, false);
        check(prog && prog->ok(), "OP_DOT_SPAN graph compiles to bytecode");
        if (prog && prog->ok()) {
          const std::vector<std::vector<double>> pvals{{1.0, w_val, 0.0, 0.0, 0.0}};
          const auto params = make_par(pvals, &prog->bytecode());
          for (int len : {5, 33}) {
            std::vector<double> ds(static_cast<std::size_t>(len), x_val);
            std::vector<double> out(static_cast<std::size_t>(len), 0.0);
            prog->row_fn()(-1.0, ds.data(), len, &dummy, params.data(), out.data());
            for (int k = 1; k < len; ++k) {
              check(std::memcmp(&out[static_cast<std::size_t>(k)], &out[0], sizeof(double)) == 0,
                    "OP_DOT_SPAN is bit-identical across SIMD body and scalar tail");
            }
          }
        }
      }

      // Wide multi-output OP_DOT_SPAN (len = 128, 4 outputs, n = 100) exercises
      // hoisted DotScratch reuse across multiple kEvalTile tiles.
      {
        ir::Graph wg;
        const int wd = wg.add("leaf", {}, none, "d");
        std::vector<int> inputs(128);
        for (int j = 0; j < 128; ++j) {
          inputs[j] = wg.add("+", {wd, wg.add("const", {}, 0.01 * (j + 1))});
        }
        std::vector<int> outs;
        for (int o = 0; o < 4; ++o) {
          std::vector<int> args = inputs;
          for (int j = 0; j < 128; ++j) {
            const std::string wn = "w[" + std::to_string(o * 128 + j + 1) + "]";
            args.push_back(wg.add("leaf", {}, none, wn.c_str()));
          }
          outs.push_back(wg.add("dot", args));
        }
        int acc = outs[0];
        for (int o = 1; o < 4; ++o) {
          acc = wg.add("+", {acc, outs[o]});
        }
        const auto m_bc = smkov::jit::compile(wg, acc, {}, {"w"}, false);
        check(m_bc && m_bc->ok(), "wide 128-input 4-output OP_DOT_SPAN compiles to bytecode");
        if (m_bc && m_bc->ok()) {
          std::vector<double> wv(4 * 128);
          for (int i = 0; i < 4 * 128; ++i) {
            wv[static_cast<std::size_t>(i)] = 0.001 * ((i % 19) - 9);
          }
          const auto par_bc = make_par({wv}, &m_bc->bytecode());
          const int n = 100;
          std::vector<double> dv(n), obc(n);
          for (int k = 0; k < n; ++k) {
            dv[static_cast<std::size_t>(k)] = 0.02 * k;
          }
          m_bc->row_fn()(0.0, dv.data(), n, &dummy, par_bc.data(), obc.data());
          bool ok_wide = true;
          for (int k = 0; k < n; ++k) {
            double ref = 0.0;
            for (int o = 0; o < 4; ++o) {
              double dot = 0.0;
              for (int j = 0; j < 128; ++j) {
                dot += (dv[static_cast<std::size_t>(k)] + 0.01 * (j + 1)) *
                       wv[static_cast<std::size_t>(o * 128 + j)];
              }
              ref += dot;
            }
            if (!nearly_equal(obc[static_cast<std::size_t>(k)], ref)) {
              ok_wide = false;
            }
          }
          check(ok_wide, "wide 128-input OP_DOT_SPAN matches scalar reference over n = 100");
        }
      }

      // Vector OP_LOOKUP and OP_INTERP edge cases (NaN, +/-Inf, -0.0, OOB, len=1..13)
      // across both 4-wide and 8-wide dual-loop JIT vs portable bytecode/scalar.
      {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        for (int tlen : {1, 4, 8, 13}) {
          std::vector<double> tab(static_cast<std::size_t>(tlen));
          for (int i = 0; i < tlen; ++i) {
            tab[static_cast<std::size_t>(i)] = 1.25 + 0.37 * i + 0.01 * i * i;
          }
          const std::vector<double> xs = {qnan,
                                          -inf,
                                          inf,
                                          -0.0,
                                          -1.0,
                                          0.0,
                                          0.25,
                                          0.999999999999,
                                          1.0,
                                          static_cast<double>(std::max(0, tlen - 2)) + 0.75,
                                          static_cast<double>(tlen - 1),
                                          static_cast<double>(tlen),
                                          1e20,
                                          -1e20,
                                          0.5,
                                          qnan};
          for (bool is_interp : {false, true}) {
            for (bool force_dual : {false, true}) {
              ir::Graph tg;
              const int td = tg.add("leaf", {}, none, "d");
              std::vector<int> args = {td};
              for (int i = 1; i <= tlen; ++i) {
                const std::string qn = "q[" + std::to_string(i) + "]";
                args.push_back(tg.add("leaf", {}, none, qn.c_str()));
              }
              int res = tg.add(is_interp ? "sm_interp" : "sm_lookup", args);
              if (force_dual) {
                // Force high live vector count + heavy unary ops so the 8-wide
                // dual-vector JIT emitter is exercised alongside the 4-wide loop.
                std::vector<int> tlive;
                for (int r = 0; r < 14; ++r) {
                  const int c = tg.add("const", {}, 0.01 * (r + 1));
                  tlive.push_back(tg.add("tanh", {tg.add("+", {res, c})}));
                }
                int tsum = tlive[0];
                for (int r = 1; r < 14; ++r) {
                  tsum = tg.add("+", {tsum, tlive[static_cast<std::size_t>(r)]});
                }
                res = tg.add("+", {res, tg.add("*", {tg.add("const", {}, 1e-6), tsum})});
              }
              const auto mj = smkov::jit::compile(tg, res, {}, {"q"}, true);
              const auto mb = smkov::jit::compile(tg, res, {}, {"q"}, false);
              check(mj && mj->ok() && mb && mb->ok(), "table edge-case graph compiles");
              if (mj && mj->ok() && mb && mb->ok()) {
                const auto pj = make_par({tab}, mj->is_jit() ? nullptr : &mj->bytecode());
                const auto pb = make_par({tab}, &mb->bytecode());
                for (int n : {1, 3, 4, 7, 8, 13, 16}) {
                  std::vector<double> oj(static_cast<std::size_t>(n));
                  std::vector<double> ob(static_cast<std::size_t>(n));
                  mj->row_fn()(0.0, xs.data(), n, &dummy, pj.data(), oj.data());
                  mb->row_fn()(0.0, xs.data(), n, &dummy, pb.data(), ob.data());
                  bool ok = true;
                  for (int k = 0; k < n; ++k) {
                    const double a = oj[static_cast<std::size_t>(k)];
                    const double b = ob[static_cast<std::size_t>(k)];
                    if (std::isnan(a) && std::isnan(b)) {
                      continue;
                    }
                    if (!is_interp && !force_dual) {
                      if (std::memcmp(&a, &b, sizeof(double)) != 0) {
                        ok = false;
                      }
                    } else if (!std::isfinite(a) || !std::isfinite(b) ||
                               std::fabs(a - b) > 1e-14 * std::max(1.0, std::fabs(b))) {
                      ok = false;
                    }
                  }
                  check(ok, "JIT OP_LOOKUP/OP_INTERP matches bytecode on NaN/Inf/OOB edge cases");
                }
              }
            }
          }
        }
      }

      // (k) O(1) runtime-bound table references (`table`, `sm_table_len`, dynamic
      // `sm_lookup`/`sm_interp`, and `sm_find_interval`): one compiled module runs
      // identically across changing table lengths without compile-time expansion.
      {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        // 1. Dynamic-length sm_lookup + sm_table_len + sm_interp compiled ONCE,
        //    evaluated on length 1, 5, 25, and 5000 tables across JIT & bytecode.
        for (bool is_interp : {false, true}) {
          for (bool force_dual : {false, true}) {
            ir::Graph dg;
            const int dd = dg.add("leaf", {}, none, "d");
            const int tbl = dg.add("table", {}, none, "q");
            const int tlen = dg.add("sm_table_len", {tbl});
            const int val = dg.add(is_interp ? "sm_interp" : "sm_lookup", {dd, tbl});
            int out = dg.add("+", {val, dg.add("*", {dg.add("const", {}, 1e-4), tlen})});
            if (force_dual) {
              std::vector<int> live;
              for (int r = 0; r < 14; ++r) {
                live.push_back(dg.add("tanh", {dg.add("+", {out, dg.add("const", {}, 0.01 * r)})}));
              }
              int s = live[0];
              for (int r = 1; r < 14; ++r)
                s = dg.add("+", {s, live[static_cast<std::size_t>(r)]});
              out = dg.add("+", {out, dg.add("*", {dg.add("const", {}, 1e-6), s})});
            }
            check(ir::size(dg, {out}) < (force_dual ? 80 : 12),
                  "runtime table ref keeps IR size O(1)");
            const auto mj = smkov::jit::compile(dg, out, {}, {"q"}, true);
            const auto mb = smkov::jit::compile(dg, out, {}, {"q"}, false);
            check(mj && mj->ok() && mb && mb->ok(), "dynamic table ref compiles to JIT & bytecode");
            if (mj && mj->ok() && mb && mb->ok()) {
              for (int mlen : {1, 5, 25, 5000}) {
                std::vector<double> tab(static_cast<std::size_t>(mlen));
                for (int i = 0; i < mlen; ++i)
                  tab[static_cast<std::size_t>(i)] = 0.5 + 0.013 * i;
                const auto pj = make_par({tab}, mj->is_jit() ? nullptr : &mj->bytecode());
                const auto pb = make_par({tab}, &mb->bytecode());
                const std::vector<double> xs = {qnan,
                                                -inf,
                                                -1.0,
                                                0.0,
                                                0.5,
                                                static_cast<double>(mlen - 1) * 0.5,
                                                static_cast<double>(mlen - 1),
                                                static_cast<double>(mlen) + 3.0,
                                                inf};
                std::vector<double> oj(xs.size()), ob(xs.size());
                mj->row_fn()(0.0, xs.data(), static_cast<int>(xs.size()), &dummy, pj.data(),
                             oj.data());
                mb->row_fn()(0.0, xs.data(), static_cast<int>(xs.size()), &dummy, pb.data(),
                             ob.data());
                bool ok = true;
                for (std::size_t k = 0; k < xs.size(); ++k) {
                  if (std::isnan(oj[k]) && std::isnan(ob[k]))
                    continue;
                  if (!std::isfinite(oj[k]) || !std::isfinite(ob[k]) ||
                      std::fabs(oj[k] - ob[k]) > 1e-13 * std::max(1.0, std::fabs(ob[k]))) {
                    ok = false;
                  }
                  if (!force_dual) {
                    const double ref =
                        (is_interp ? smkov::math::sm_interp(tab.data(), xs[k], mlen)
                                   : smkov::math::sm_lookup(tab.data(), xs[k], mlen)) +
                        1e-4 * static_cast<double>(mlen);
                    if (std::isnan(ref)) {
                      if (!std::isnan(oj[k]))
                        ok = false;
                    } else if (std::fabs(oj[k] - ref) > 1e-13 * std::max(1.0, std::fabs(ref))) {
                      ok = false;
                    }
                  }
                }
                check(ok, "dynamic-length table ref matches reference across changing lengths");
              }
            }
          }
        }

        // 2. sm_find_interval across all flag combinations, JIT vs bytecode vs scalar,
        //    plus OpenCL C emission and C++ emission.
        const std::vector<double> knots = {0.0, 1.0, 3.0, 5.0};
        const std::vector<double> qx = {-inf, -1.0, 0.0, 0.5, 1.0, 3.0, 5.0, 6.0, inf, qnan};
        for (int flags = 0; flags <= smkov::math::kIntervalFlagMask; ++flags) {
          ir::Graph fg;
          const int fd = fg.add("leaf", {}, none, "d");
          const int kn = fg.add("table", {}, none, "knots");
          const int fi = fg.add("sm_find_interval", {fd, kn}, static_cast<double>(flags));
          const auto mj = smkov::jit::compile(fg, fi, {}, {"knots"}, true);
          const auto mb = smkov::jit::compile(fg, fi, {}, {"knots"}, false);
          check(mj && mj->ok() && mb && mb->ok(), "sm_find_interval compiles to JIT & bytecode");
          if (mj && mj->ok() && mb && mb->ok()) {
            const auto pj = make_par({knots}, mj->is_jit() ? nullptr : &mj->bytecode());
            const auto pb = make_par({knots}, &mb->bytecode());
            std::vector<double> oj(qx.size()), ob(qx.size());
            mj->row_fn()(0.0, qx.data(), static_cast<int>(qx.size()), &dummy, pj.data(), oj.data());
            mb->row_fn()(0.0, qx.data(), static_cast<int>(qx.size()), &dummy, pb.data(), ob.data());
            bool ok = true;
            for (std::size_t k = 0; k < qx.size(); ++k) {
              const double ref = smkov::math::sm_find_interval(
                  knots.data(), qx[k], static_cast<int>(knots.size()), flags);
              if (std::isnan(ref)) {
                if (!std::isnan(oj[k]) || !std::isnan(ob[k]))
                  ok = false;
              } else if (oj[k] != ref || ob[k] != ref) {
                ok = false;
              }
            }
            check(ok, "sm_find_interval JIT & bytecode match scalar for every flag combination");
            if (flags & smkov::math::kIntervalNanLast) {
              const double end = static_cast<double>(knots.size());
              check(oj.back() == end && ob.back() == end,
                    "NaN-last returns the end of the runtime table on both execution paths");
            }
          }
          // Verify OpenCL C emission includes runtime lengths and flags.
          smkov::gpu::GpuIrBinding gb;
          gb.graph = fg;
          gb.out = fi;
          gb.par_off["knots"] = 2;
          gb.par_len_map["knots"] = 4;
          std::string cl_src;
          std::string cl_err;
          check(smkov::gpu::emit_opencl_ir_function(gb, "test_fi", cl_src, cl_err) &&
                    cl_src.find("sm_find_interval_d(") != std::string::npos,
                "emit_opencl_ir_function emits sm_find_interval_d");
        }

        // 3. stage_roots() automatically stages (b, k) subexpressions with sm_find_interval
        //    or multiple table lookups so they are evaluated once across all calculation months.
        {
          ir::Graph sg;
          const int st = sg.add("leaf", {}, none, "t");
          const int sd = sg.add("leaf", {}, none, "d");
          const int sage = sg.add("leaf", {}, none, "age");
          const int stbl = sg.add("table", {}, none, "tbl");
          const int idx = sg.add("+", {sage, sd});
          const int fi = sg.add("sm_find_interval", {idx, stbl}, 3.0);
          const int val = sg.add("sm_lookup", {fi, stbl});
          const int pay =
              sg.add("*", {val, sg.add("exp", {sg.add("*", {sg.add("const", {}, -0.02), st})})});
          const std::map<std::string, ir::Axes> lax{{"t", {"n"}}, {"d", {"k"}}, {"age", {"b"}}};
          const ir::StageRoots sr = ir::stage_roots(sg, pay, lax);
          check(!sr.roots.empty() &&
                    std::find(sr.roots.begin(), sr.roots.end(), val) != sr.roots.end(),
                "stage_roots stages (b, k) table-lookup + find_interval subexpression");
        }

        // 4. Multi-exp (b, k) subexpressions stage automatically while a single exp stays inline.
        {
          ir::Graph eg;
          const int et = eg.add("leaf", {}, none, "t");
          const int ed = eg.add("leaf", {}, none, "d");
          const int ew = eg.add("leaf", {}, none, "wage");
          const std::map<std::string, ir::Axes> lax{{"t", {"n"}}, {"d", {"k"}}, {"wage", {"b"}}};

          // Single exp in duration stays inline (score 1).
          const int single =
              eg.add("*", {eg.add("exp", {eg.add("neg", {ed})}), eg.add("+", {ew, et})});
          check(ir::stage_roots(eg, single, lax).roots.empty(),
                "single exp(d) stays inline");

          // Four-term exponential fraction (check_reuse.R) stages on (b, k).
          const double coef[4][2] = {{0.4, -0.5}, {0.3, -0.2}, {0.2, 0.1}, {0.1, 0.3}};
          int frac = -1;
          for (const auto& c : coef) {
            const int e = eg.add("exp", {eg.add("*", {eg.add("const", {}, c[1]), ed})});
            const int denom = eg.add("+", {eg.add("const", {}, 1.0), eg.add("*", {ew, e})});
            const int part = eg.add("/", {eg.add("const", {}, c[0]), denom});
            frac = frac < 0 ? part : eg.add("+", {frac, part});
          }
          const int pay = eg.add("pmax", {eg.add("const", {}, 0.0),
                                          eg.add("*", {eg.add("-", {ew, et}), frac})});
          const ir::StageRoots sr = ir::stage_roots(eg, pay, lax);
          check(!sr.roots.empty() &&
                    std::find(sr.roots.begin(), sr.roots.end(), frac) != sr.roots.end(),
                "multi-exp (b, k) fraction stages automatically");
        }

        // 5. Slot-canonical key text ignores user leaf names at identical slots, but distinguishes
        //    swapped slots, slot counts, element offsets, -0 vs +0, and 1-ULP constants.
        {
          auto make_graph = [&](const char* xname, const char* pname, double cval) {
            ir::Graph g;
            const int d = g.add("leaf", {}, none, "d");
            const int x = g.add("leaf", {}, none, xname);
            const int p = g.add("leaf", {}, none, pname);
            const int out = g.add("+", {g.add("*", {x, g.add("exp", {g.add("*", {g.add("const", {}, cval), d})})}), p});
            return std::make_pair(g, out);
          };
          auto a = make_graph("wage", "rate[1]", 0.4);
          auto b = make_graph("salary", "coef[1]", 0.4);
          auto c_ulp = make_graph("salary", "coef[1]", std::nextafter(0.4, 1.0));
          auto c_idx = make_graph("salary", "coef[2]", 0.4);
          auto z_pos = make_graph("wage", "rate[1]", 0.0);
          auto z_neg = make_graph("wage", "rate[1]", -0.0);

          const std::string ka = ir::canonical_key_text(a.first, {a.second}, {"wage"}, {"rate"});
          const std::string kb = ir::canonical_key_text(b.first, {b.second}, {"salary"}, {"coef"});
          const std::string k_swap =
              ir::canonical_key_text(b.first, {b.second}, {"unused", "salary"}, {"coef"});
          const std::string k_n =
              ir::canonical_key_text(b.first, {b.second}, {"salary", "unused"}, {"coef"});
          const std::string k_ulp =
              ir::canonical_key_text(c_ulp.first, {c_ulp.second}, {"salary"}, {"coef"});
          const std::string k_idx =
              ir::canonical_key_text(c_idx.first, {c_idx.second}, {"salary"}, {"coef"});
          const std::string k_zp =
              ir::canonical_key_text(z_pos.first, {z_pos.second}, {"wage"}, {"rate"});
          const std::string k_zn =
              ir::canonical_key_text(z_neg.first, {z_neg.second}, {"wage"}, {"rate"});

          check(ka == kb, "renamed leaves at same slots produce identical canonical key");
          check(ka != k_swap, "different data column slot produces distinct canonical key");
          check(ka != k_n, "different data slot count produces distinct canonical key");
          check(ka != k_ulp, "1-ULP constant difference produces distinct canonical key");
          check(ka != k_idx, "different parameter element index produces distinct canonical key");
          check(k_zp != k_zn, "signed zero produces distinct canonical key");
        }

        // 6. Entry-time (t - d) axis classification and negative counterexamples.
        {
          ir::Graph eg;
          const int et = eg.add("leaf", {}, none, "t");
          const int ed = eg.add("leaf", {}, none, "d");
          const int eoff = eg.add("leaf", {}, none, "offset");
          const int etbl = eg.add("table", {}, none, "demand");
          const std::map<std::string, ir::Axes> lax{
              {"t", {"n"}}, {"d", {"k"}}, {"offset", {"b"}}};

          const int td = eg.add("-", {et, ed});
          const int clamped = eg.add("pmax", {eg.add("const", {}, 0.0), td});
          const int idx = eg.add("+", {eoff, eg.add("*", {eg.add("const", {}, 4.0), clamped})});
          const int prior = eg.add("sm_interp", {idx, etbl});
          const int warranty = eg.add(
              "/", {eg.add("const", {}, 1.0),
                    eg.add("+", {eg.add("const", {}, 1.0),
                                 eg.add("exp", {eg.add("*", {eg.add("const", {}, 0.18), td})})})});
          // Mixed consumers: read t or d independently -> NOT entry-time.
          const int mixed_add = eg.add("+", {et, ed});
          const int mixed_sin = eg.add("sin", {eg.add("+", {et, eg.add("*", {eg.add("const", {}, 2.0), ed})})});
          const int guarded = eg.add("ifelse", {eg.add("<", {ed, eg.add("const", {}, 1.0)}), prior, eg.add("const", {}, 0.0)});
          const int entry_prod = eg.add("*", {prior, warranty});
          const int out = eg.add("+", {entry_prod, eg.add("+", {mixed_sin, guarded})});

          const auto masks = ir::axis_masks(eg, lax);
          check((masks[td] & ir::kAxisEntry) != 0 && (masks[td] & (ir::kAxisN | ir::kAxisK)) == 0,
                "t - d is classified as entry-time");
          check((masks[prior] & ir::kAxisEntry) != 0 && (masks[prior] & ir::kAxisB) != 0,
                "demand(offset + 4 * pmax(0, t - d)) is classified as (b, entry)");
          check((masks[warranty] & ir::kAxisEntry) != 0 && (masks[warranty] & ir::kAxisB) == 0,
                "warranty(t - d) is classified as pure entry-time");
          check((masks[entry_prod] & ir::kAxisEntry) != 0 && (masks[entry_prod] & ir::kAxisB) != 0,
                "product of two entry-time nodes stays entry-time");
          check((masks[mixed_add] & ir::kAxisEntry) == 0 && (masks[mixed_sin] & ir::kAxisEntry) == 0,
                "t + d and sin(t + 2*d) are NOT entry-time");
          check((masks[guarded] & ir::kAxisEntry) == 0,
                "duration-guarded branch reading d is NOT entry-time");

          const auto ecuts = ir::entry_time_cuts(eg, {out}, lax);
          check(std::find(ecuts.begin(), ecuts.end(), prior) != ecuts.end() &&
                    std::find(ecuts.begin(), ecuts.end(), entry_prod) != ecuts.end() &&
                    std::find(ecuts.begin(), ecuts.end(), mixed_sin) == ecuts.end(),
                "entry_time_cuts selects maximal entry-time boundaries and excludes mixed sin(t + 2*d)");
        }

        // 7. Unified ir_compile_cache_key with StageConfig & grid_tiles uses canonical cut positions.
        {
          ir::Graph g1;
          const int t1 = g1.add("leaf", {}, none, "t");
          const int d1 = g1.add("leaf", {}, none, "d");
          const int x1 = g1.add("leaf", {}, none, "wage");
          const int cut1 = g1.add("exp", {g1.add("*", {x1, d1})});
          const int out1 = g1.add("+", {t1, cut1});

          // Same semantics, different leaf name AND extra dead node shifting raw cut ID.
          ir::Graph g2;
          (void)g2.add("const", {}, 123.0);
          const int x2 = g2.add("leaf", {}, none, "salary");
          const int d2 = g2.add("leaf", {}, none, "d");
          const int t2 = g2.add("leaf", {}, none, "t");
          const int cut2 = g2.add("exp", {g2.add("*", {x2, d2})});
          const int out2 = g2.add("+", {t2, cut2});
          check(cut1 != cut2, "raw cut ids differ across constructions");

          ir::StageConfig st1;
          st1.active = true;
          st1.stage_par_start = 1;
          st1.b_data_col = 1;
          st1.cuts = {cut1};
          st1.cut_varies_d = {1};

          ir::StageConfig st2 = st1;
          st2.cuts = {cut2};

          const std::string k1 =
              smkov::runtime::ir_compile_cache_key(g1, out1, {"wage"}, {"p"}, true, st1, 0);
          const std::string k2 =
              smkov::runtime::ir_compile_cache_key(g2, out2, {"salary"}, {"q"}, true, st2, 0);
          check(k1 == k2, "staged cache key ignores leaf names and raw cut node ids");

          ir::StageConfig st_scalar = st2;
          st_scalar.cut_varies_d = {0};
          const std::string k_scalar =
              smkov::runtime::ir_compile_cache_key(g2, out2, {"salary"}, {"q"}, true, st_scalar, 0);
          const std::string k_tiles =
              smkov::runtime::ir_compile_cache_key(g2, out2, {"salary"}, {"q"}, true, st2, 4);
          check(k1 != k_scalar, "staged cache key distinguishes varies_d flag");
          check(k1 != k_tiles, "staged cache key distinguishes grid_tiles");
        }

        // 8. EntryMask::kEntryRow skips points_fn / x_batch_fn while matching kEntryAll row output.
        {
          ir::Graph eg;
          const int et = eg.add("leaf", {}, none, "t");
          const int ed = eg.add("leaf", {}, none, "d");
          const int ex = eg.add("leaf", {}, none, "age");
          const int eout = eg.add("+", {eg.add("exp", {eg.add("*", {eg.add("const", {}, -0.1), ed})}),
                                        eg.add("*", {ex, et})});
          auto all = smkov::jit::CompiledIr::build(eg, eout, {"age"}, {}, true,
                                                   smkov::jit::StageConfig{}, smkov::jit::kEntryAll);
          auto row_only = smkov::jit::CompiledIr::build(
              eg, eout, {"age"}, {}, true, smkov::jit::StageConfig{}, smkov::jit::kEntryRow);
          check(all && all->ok() && row_only && row_only->ok(),
                "kEntryAll and kEntryRow both compile");
          if (all->is_jit() && row_only->is_jit()) {
            check(row_only->points_fn() == nullptr && row_only->x_batch_fn() == nullptr,
                  "kEntryRow omits points_fn and x_batch_fn on JIT");
            check(row_only->code_bytes() < all->code_bytes(),
                  "kEntryRow emits strictly fewer machine-code bytes than kEntryAll");
          }
          const auto par_all = make_par({}, all->is_jit() ? nullptr : &all->bytecode());
          const auto par_row = make_par({}, row_only->is_jit() ? nullptr : &row_only->bytecode());
          const double dv[5] = {0.0, 0.5, 1.0, 2.0, 4.0};
          const double xv = 35.0;
          double out_all[5], out_row[5];
          all->row_fn()(1.5, dv, 5, &xv, par_all.data(), out_all);
          row_only->row_fn()(1.5, dv, 5, &xv, par_row.data(), out_row);
          for (int k = 0; k < 5; ++k) {
            check(std::memcmp(&out_all[k], &out_row[k], sizeof(double)) == 0,
                  "kEntryRow produces bit-identical row results to kEntryAll");
          }
        }
      }
    }
  }

  if (failures == 0)
    std::printf("all IR checks passed\n");
  return failures == 0 ? 0 : 1;
}
