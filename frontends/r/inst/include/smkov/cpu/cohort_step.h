// SIMD evolution of duration cohorts for one individual.

#ifndef SMKOV_DETAIL_COHORT_STEP_H
#define SMKOV_DETAIL_COHORT_STEP_H

#include <smkov/cpu/cohort_topology.h>
#include <smkov/cpu/view_fold.h>

namespace smkov {
namespace cohort_cpu {

struct CohortScratch {
  std::vector<double> PV;
  std::vector<double> PI;
  std::vector<double> LS;
  std::vector<double> DS;
  std::vector<double> c_next0;
  std::vector<double> c_next1;
  std::vector<double> down_in;
  std::vector<double> cohort_occ;
  std::vector<double> task_series;
  std::vector<double> ptotal;
  std::vector<double> ptf;
  std::vector<double> ph;
  std::vector<double> dh0;
  std::vector<double> tot0;
  std::vector<double> sc_em;
  std::vector<double> exit_sum;
  std::vector<double> raw;
  std::vector<double> surv_in;
  std::vector<double> chained;
  std::vector<double> next0;
  std::vector<double> next1;
  std::vector<double> att_c;
  std::vector<double> strm_buf;
  std::vector<double> term_buf;
  std::vector<int> c_tasks;
};

template <class SolverT>
SM_INLINE void solve_one_cohort(SolverT& s, const Topology& topo, int b, CohortScratch& sc) {
  using namespace smkov::scheme;
  const int S = s.S;
  const int N = s.N;
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const int E = static_cast<int>(s.exits.size());
  const int NT = static_cast<int>(s.tasks.size());
  const int NA = static_cast<int>(s.atts.size());
  const double h = s.h;
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1;
  const std::size_t B_sz = static_cast<std::size_t>(s.B);
  const int NC = static_cast<int>(topo.cohort_states.size());

  // Reuse per-thread scratch across individuals (zero heap allocations in hot loop).
  sc.PV.resize(S);
  sc.PI.resize(S);
  sc.LS.assign(S, 0.0);
  sc.DS.assign(S, 0.0);
  auto& PV = sc.PV;
  auto& PI = sc.PI;
  auto& LS = sc.LS;
  auto& DS = sc.DS;
  for (int i = 0; i < S; ++i)
    PI[i] = PV[i] = s.init0[static_cast<std::size_t>(b) * S + i];

  // Record t = 0.
  if (rec_mask != 0) {
    for (int i = 0; i < S; ++i) {
      const std::size_t at = T_rec * (static_cast<std::size_t>(b) + B_sz * i);
      if (rec_mask & 1)
        s.rec_ptr[0][at] = s.st[i].has_point ? PI[i] : 0.0;
      if (rec_mask & 2)
        s.rec_ptr[1][at] = 0.0;
      if (rec_mask & 4)
        s.rec_ptr[2][at] = PI[i];
    }
  }

  // Per-step cashflow contributions for tasks (NT x N), plus per-cohort inflow
  // split into next0[c][n] and next1[c][n], and per-downstream step inflow.
  sc.c_next0.assign(static_cast<std::size_t>(NC) * N, 0.0);
  sc.c_next1.assign(static_cast<std::size_t>(NC) * N, 0.0);
  sc.down_in.assign(static_cast<std::size_t>(S) * N, 0.0);
  sc.cohort_occ.assign(static_cast<std::size_t>(NC) * (R + 1), 0.0);
  sc.task_series.assign(static_cast<std::size_t>(NT) * N, 0.0);
  auto& c_next0 = sc.c_next0;
  auto& c_next1 = sc.c_next1;
  auto& down_in = sc.down_in;
  auto& cohort_occ = sc.cohort_occ;
  auto& task_series = sc.task_series;

  // Upstream states and cohort half-step inflow over n = 0..N-1 (O(N)).
  sc.ptotal.resize(S);
  sc.ptf.resize(S);
  sc.ph.resize(E);
  sc.dh0.resize(E);
  sc.tot0.resize(S);
  sc.sc_em.resize(S);
  sc.exit_sum.resize(E);
  sc.raw.resize(S);
  sc.surv_in.resize(S);
  sc.chained.resize(E);
  sc.next0.resize(S);
  sc.next1.resize(S);
  auto& ptotal = sc.ptotal;
  auto& ptf = sc.ptf;
  auto& ph = sc.ph;
  auto& dh0 = sc.dh0;
  auto& tot0 = sc.tot0;
  auto& sc_em = sc.sc_em;
  auto& exit_sum = sc.exit_sum;
  auto& raw = sc.raw;
  auto& surv_in = sc.surv_in;
  auto& chained = sc.chained;
  auto& next0 = sc.next0;
  auto& next1 = sc.next1;
  for (int n = 0; n < N; ++n) {
    std::fill(raw.begin(), raw.end(), 0.0);
    std::fill(surv_in.begin(), surv_in.end(), 0.0);
    std::fill(next0.begin(), next0.end(), 0.0);
    std::fill(next1.begin(), next1.end(), 0.0);
    std::fill(chained.begin(), chained.end(), 0.0);

    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      ptotal[i] = 0.0;
      ptf[i] = 1.0;
      tot0[i] = 0.0;
      sc_em[i] = 0.0;
      if (sd.has_point && !sd.exits.empty()) {
        for (int e : sd.exits) {
          const double v = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n, 0);
          ph[e] = v < 0.0 ? 0.0 : v;
          ptotal[i] += ph[e];
        }
        ptf[i] = transfer_factor(ptotal[i]);
      }
      if (topo.is_upstream[i] && !sd.empty && sd.scalar && !sd.exits.empty()) {
        double tot = 0.0;
        for (int e : sd.exits) {
          const double v = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, n, 0);
          dh0[e] = v < 0.0 ? 0.0 : v;
          tot += dh0[e];
        }
        double em0;
        double tf0;
        survival_one(tot, em0, tf0);
        tot0[i] = tot;
        sc_em[i] = em0;
        for (int e : sd.exits) {
          exit_sum[e] = DS[i] * (dh0[e] * tf0);
          raw[s.exits[e].target] += exit_sum[e];
        }
      } else if (topo.is_cohort[i] && !sd.exits.empty()) {
        double tot = 0.0;
        for (int e : sd.exits) {
          const double v = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, n, 0);
          dh0[e] = v < 0.0 ? 0.0 : v;
          tot += dh0[e];
        }
        tot0[i] = tot;
      }
      if (sd.has_point && !sd.exits.empty()) {
        for (int e : sd.exits)
          raw[s.exits[e].target] += PV[i] * ph[e] * ptf[i];
      }
    }

    // Half-step inflow for upstream and cohort states.
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (!sd.incoming)
        continue;
      if (topo.is_downstream[i]) {
        down_in[static_cast<std::size_t>(i) * N + n] += raw[i];
        continue;
      }
      const double in = raw[i];
      if (!sd.exits.empty()) {
        const double ht = 0.5 * tot0[i];
        const double hs = smkov::math::exp(-ht);
        const double htf = transfer_factor(ht);
        const double sv = in * hs;
        surv_in[i] = sv;
        const double z = 0.5 * sv;
        next0[i] += z;
        next1[i] += sv - z;
        for (int e : sd.exits) {
          const double ch = in * (0.5 * dh0[e]) * htf;
          chained[e] = ch;
          const int tgt = s.exits[e].target;
          if (topo.is_downstream[tgt])
            down_in[static_cast<std::size_t>(tgt) * N + n] += ch;
          else
            next0[tgt] += ch;
        }
      } else {
        surv_in[i] = in;
        const double z = 0.5 * in;
        next0[i] += z;
        next1[i] += in - z;
      }
    }

    for (int ci = 0; ci < NC; ++ci) {
      const int cs = topo.cohort_states[ci];
      c_next0[static_cast<std::size_t>(ci) * N + n] = next0[cs];
      c_next1[static_cast<std::size_t>(ci) * N + n] = next1[cs];
    }

    // Upstream task contributions + cohort inflow/chain contributions.
    for (int ti = 0; ti < NT; ++ti) {
      const auto& tk = s.tasks[ti];
      const int st_i = tk.state;
      double cv = 0.0;
      if (topo.is_upstream[st_i]) {
        if (s.st[st_i].has_point) {
          if (tk.kind == model::STATE_RATE) {
            const double pmid = PI[st_i] * smkov::math::exp(LS[st_i] - 0.5 * ptotal[st_i]);
            cv += h * pmid * smkov::detail::eval_table_expr(tk.point, b, n, 0);
          } else if (tk.kind == model::TRANSITION_LUMP) {
            cv += PV[st_i] * ph[tk.exit] * ptf[st_i] *
                  smkov::detail::eval_table_expr(tk.point, b, n, 0);
          } else if (tk.kind == model::SCHEDULED_EVENT && tk.ev_idx[b] == n) {
            cv += PV[st_i] * smkov::detail::eval_table_expr(tk.point, b, n, 0);
          } else if (tk.kind == model::DURATION_EVENT && tk.dur_trig[b] == n) {
            cv += PV[st_i] * smkov::detail::eval_table_expr(tk.value, b, n, 0);
          }
        }
        if (!s.st[st_i].empty && s.st[st_i].scalar) {
          if (tk.kind == model::STATE_RATE) {
            const double mf =
                s.st[st_i].exits.empty() ? 1.0 : half_survival(tot0[st_i], sc_em[st_i]);
            cv += h * (DS[st_i] * mf) * smkov::detail::eval_table_expr(tk.grid, b, n, 0);
            cv += 0.5 * h * surv_in[st_i] * smkov::detail::eval_table_expr(tk.inflow, b, n, 0);
          } else if (tk.kind == model::TRANSITION_LUMP) {
            cv += exit_sum[tk.exit] * smkov::detail::eval_table_expr(tk.grid, b, n, 0);
            cv += chained[tk.exit] * smkov::detail::eval_table_expr(tk.chain, b, n, 0);
          } else if (tk.kind == model::SCHEDULED_EVENT && tk.ev_idx[b] == n) {
            cv += DS[st_i] * smkov::detail::eval_table_expr(tk.grid, b, n, 0);
          }
        }
      } else if (topo.is_cohort[st_i]) {
        if (tk.kind == model::STATE_RATE) {
          cv += 0.5 * h * surv_in[st_i] * smkov::detail::eval_table_expr(tk.inflow, b, n, 0);
        } else if (tk.kind == model::TRANSITION_LUMP) {
          cv += chained[tk.exit] * smkov::detail::eval_table_expr(tk.chain, b, n, 0);
        }
      }
      task_series[static_cast<std::size_t>(ti) * N + n] = cv;
    }

    // Advance upstream point masses and scalar densities.
    for (int i = 0; i < S; ++i) {
      if (s.st[i].has_point) {
        LS[i] -= ptotal[i];
        PV[i] = PI[i] * smkov::math::exp(LS[i]);
      }
      if (topo.is_upstream[i] && !s.st[i].empty && s.st[i].scalar) {
        DS[i] = (s.st[i].exits.empty() ? DS[i] : survive_em(DS[i], sc_em[i])) + next0[i] + next1[i];
      }
    }

    // Record upstream states at recording times.
    if (rec_mask != 0 && (n + 1) % rec_every == 0) {
      const int r = (n + 1) / rec_every;
      for (int i = 0; i < S; ++i) {
        if (!topo.is_upstream[i])
          continue;
        const std::size_t at =
            static_cast<std::size_t>(r) + T_rec * (static_cast<std::size_t>(b) + B_sz * i);
        const double d_tot = s.st[i].empty ? 0.0 : DS[i];
        const double p_tot = s.st[i].has_point ? PV[i] : 0.0;
        if (rec_mask & 1)
          s.rec_ptr[0][at] = d_tot + p_tot;
        if (rec_mask & 2)
          s.rec_ptr[1][at] = d_tot;
        if (rec_mask & 4)
          s.rec_ptr[2][at] = PV[i];
      }
    }
  }

  // Register-resident SIMD characteristic sweep for each cohort state.
  // Characteristic c (0 <= c < N) tracks mass at duration cell k = n - c:
  //   - enters at step n = c (k = 0) with mass c_next0[c - 1] (0 for c = 0),
  //   - absorbs c_next1[c] at step n = c + 1 (k = 1),
  //   - advances in a single SIMD register across n = c..N-1 with zero density memory traffic!
  for (int ci = 0; ci < NC; ++ci) {
    const int cs = topo.cohort_states[ci];
    const auto& sd = s.st[cs];
    const double* n0_arr = c_next0.data() + static_cast<std::size_t>(ci) * N;
    const double* n1_arr = c_next1.data() + static_cast<std::size_t>(ci) * N;
    double* occ = cohort_occ.data() + static_cast<std::size_t>(ci) * (R + 1);
    const int n_ex = static_cast<int>(sd.exits.size());
    auto& c_tasks = sc.c_tasks;
    c_tasks.clear();
    for (int ti = 0; ti < NT; ++ti) {
      if (s.tasks[ti].state == cs)
        c_tasks.push_back(ti);
    }

    auto step_scalar_cohort = [&](int c_idx, int n_start, int n_stop, double& mass) {
      for (int n = n_start; n < n_stop; ++n) {
        if (n == c_idx + 1)
          mass += n1_arr[c_idx];
        const int k = n - c_idx;
        if (mass == 0.0) {
          if (rec_mask != 0 && (n + 1) % rec_every == 0) { /* adds 0 */
          }
          continue;
        }
        double tot = 0.0;
        double em = 0.0;
        double tf = 1.0;
        double dh_loc[16];
        for (int j = 0; j < n_ex; ++j) {
          const int e = sd.exits[j];
          const double v = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, n, k);
          dh_loc[j] = v < 0.0 ? 0.0 : v;
          tot += dh_loc[j];
        }
        if (n_ex > 0) {
          survival_one(tot, em, tf);
          for (int j = 0; j < n_ex; ++j) {
            const int e = sd.exits[j];
            const double ex_m = mass * (dh_loc[j] * tf);
            down_in[static_cast<std::size_t>(s.exits[e].target) * N + n] += ex_m;
          }
        }
        if (!c_tasks.empty()) {
          const double mf = n_ex > 0 ? half_survival(tot, em) : 1.0;
          for (int ti : c_tasks) {
            const auto& tk = s.tasks[ti];
            double add = 0.0;
            if (tk.kind == model::STATE_RATE) {
              add = h * (mass * mf) * smkov::detail::eval_table_expr(tk.grid, b, n, k);
            } else if (tk.kind == model::TRANSITION_LUMP) {
              int ej = 0;
              while (ej < n_ex && sd.exits[ej] != tk.exit)
                ++ej;
              add = (mass * (dh_loc[ej] * tf)) * smkov::detail::eval_table_expr(tk.grid, b, n, k);
            } else if (tk.kind == model::SCHEDULED_EVENT && tk.ev_idx[b] == n) {
              add = mass * smkov::detail::eval_table_expr(tk.grid, b, n, k);
            }
            task_series[static_cast<std::size_t>(ti) * N + n] += add;
          }
        }
        mass = n_ex > 0 ? survive_em(mass, em) : mass;
        if (rec_mask != 0 && (n + 1) % rec_every == 0) {
          occ[(n + 1) / rec_every] += mass;
        }
      }
    };

    int c = 0;
#if SM_HAVE_SIMD
    using Pack4 = smkov::simd::pack<4>;
    const Pack4 zero4(0.0), one4(1.0), h4(h);
    // Process 4 consecutive characteristics (c, c+1, c+2, c+3) in one SIMD register!
    for (; c + 4 <= N && n_ex <= 16; c += 4) {
      double m4[4] = {c > 0 ? n0_arr[c - 1] : 0.0, n0_arr[c], n0_arr[c + 1], n0_arr[c + 2]};
      // Ramp-up triangular corner: advance each of the 4 lanes to step n = c + 4.
      const int n_sync = std::min(N, c + 4);
      for (int lane = 0; lane < 4; ++lane) {
        const int cl = c + lane;
        if (cl < n_sync)
          step_scalar_cohort(cl, cl, n_sync, m4[lane]);
      }
      if (n_sync >= N)
        continue;
      // At step n = c + 4, lane 3 (cl = c + 3) still needs n1_arr[c + 3] injected.
      m4[3] += n1_arr[c + 3];
      Pack4 mass = Pack4::load(m4);
      for (int n = n_sync; n < N; ++n) {
        const int k0 = n - c;  // lanes hold k = k0, k0-1, k0-2, k0-3
        Pack4 tot(0.0), em(0.0), tf(1.0);
        Pack4 dh4[16];
        for (int j = 0; j < n_ex; ++j) {
          const int e = sd.exits[j];
          const Pack4 raw_h = h4 * detail::eval_k_rev4(s.exits[e].grid, b, n, k0);
          dh4[j] = smkov::simd::select(raw_h < zero4, zero4, raw_h);
          tot = tot + dh4[j];
        }
        if (n_ex > 0) {
          if (__builtin_expect(smkov::simd::all(tot < kPolyMax), 1)) {
            tf = transfer_poly(tot);
            em = -tot * tf;
          } else {
            double ema[4];
            double tfa[4];
            for (int lane = 0; lane < 4; ++lane)
              survival_one(tot[lane], ema[lane], tfa[lane]);
            em = Pack4::load(ema);
            tf = Pack4::load(tfa);
          }
          for (int j = 0; j < n_ex; ++j) {
            const int e = sd.exits[j];
            const Pack4 ex_m = mass * (dh4[j] * tf);
            down_in[static_cast<std::size_t>(s.exits[e].target) * N + n] +=
                (ex_m[0] + ex_m[1]) + (ex_m[2] + ex_m[3]);
          }
        }
        if (!c_tasks.empty()) {
          Pack4 mf(1.0);
          if (n_ex > 0) {
            const Pack4 s1 = one4 + em;
            mf = smkov::math::sqrt(smkov::simd::select(s1 < zero4, zero4, s1));
          }
          for (int ti : c_tasks) {
            const auto& tk = s.tasks[ti];
            Pack4 add(0.0);
            if (tk.kind == model::STATE_RATE) {
              add = h4 * (mass * mf) * detail::eval_k_rev4(tk.grid, b, n, k0);
            } else if (tk.kind == model::TRANSITION_LUMP) {
              int ej = 0;
              while (ej < n_ex && sd.exits[ej] != tk.exit)
                ++ej;
              add = (mass * (dh4[ej] * tf)) * detail::eval_k_rev4(tk.grid, b, n, k0);
            } else if (tk.kind == model::SCHEDULED_EVENT && tk.ev_idx[b] == n) {
              add = mass * detail::eval_k_rev4(tk.grid, b, n, k0);
            }
            task_series[static_cast<std::size_t>(ti) * N + n] +=
                (add[0] + add[1]) + (add[2] + add[3]);
          }
        }
        if (n_ex > 0) {
          const Pack4 sv = mass + mass * em;
          mass = smkov::simd::select(sv >= zero4, sv, zero4);
        }
        if (rec_mask != 0 && (n + 1) % rec_every == 0) {
          occ[(n + 1) / rec_every] += (mass[0] + mass[1]) + (mass[2] + mass[3]);
        }
      }
    }
#endif
    for (; c < N; ++c) {
      double mass = c > 0 ? n0_arr[c - 1] : 0.0;
      step_scalar_cohort(c, c, N, mass);
    }
    // Add the new cohort entering at the end of step n = r*rec_every - 1 into occ[r].
    if (rec_mask != 0) {
      for (int r = 1; r <= R; ++r) {
        const int n_end = r * rec_every - 1;
        const double total_occ = occ[r] + n0_arr[n_end] + n1_arr[n_end];
        const std::size_t at =
            static_cast<std::size_t>(r) + T_rec * (static_cast<std::size_t>(b) + B_sz * cs);
        if (rec_mask & 1)
          s.rec_ptr[0][at] = total_occ;
        if (rec_mask & 2)
          s.rec_ptr[1][at] = total_occ;
        if (rec_mask & 4)
          s.rec_ptr[2][at] = 0.0;
      }
    }
  }

  // Accumulate downstream absorbing states and fold attachments/views (O(N)).
  if (rec_mask != 0) {
    for (int i = 0; i < S; ++i) {
      if (!topo.is_downstream[i])
        continue;
      double d_acc = 0.0;
      const double* in = down_in.data() + static_cast<std::size_t>(i) * N;
      for (int n = 0; n < N; ++n) {
        d_acc += in[n];
        if ((n + 1) % rec_every == 0) {
          const int r = (n + 1) / rec_every;
          const std::size_t at =
              static_cast<std::size_t>(r) + T_rec * (static_cast<std::size_t>(b) + B_sz * i);
          const double p_tot = s.st[i].has_point ? PI[i] : 0.0;
          if (rec_mask & 1)
            s.rec_ptr[0][at] = d_acc + p_tot;
          if (rec_mask & 2)
            s.rec_ptr[1][at] = d_acc;
          if (rec_mask & 4)
            s.rec_ptr[2][at] = p_tot;
        }
      }
    }
  }

  if (NT > 0) {
    sc.att_c.assign(NA, 0.0);
    sc.strm_buf.assign(s.n_stream, 0.0);
    sc.term_buf.assign(s.n_terminal, 0.0);
    auto& att_c = sc.att_c;
    auto& strm_buf = sc.strm_buf;
    auto& term_buf = sc.term_buf;
    for (int n = 0; n < N; ++n) {
      smkov::detail::fold_views(
          s, [&](int task) { return task_series[static_cast<std::size_t>(task) * N + n]; },
          [&](const auto& weight) { return smkov::detail::eval_table_expr(weight, b, n); },
          att_c.data(), strm_buf.data(), term_buf.data());
      if (s.n_stream > 0 && (n + 1) % rec_every == 0) {
        const int r = (n + 1) / rec_every;
        double* dst =
            s.stream_rec.data() + (static_cast<std::size_t>(b) * R + (r - 1)) * s.n_stream;
        for (int j = 0; j < s.n_stream; ++j) {
          dst[j] = strm_buf[j];
          strm_buf[j] = 0.0;
        }
      }
    }
    if (s.n_terminal > 0) {
      double* te = s.terminal.data() + static_cast<std::size_t>(b) * s.n_terminal;
      for (int j = 0; j < s.n_terminal; ++j)
        te[j] = term_buf[j];
    }
  }
}

}  // namespace cohort_cpu
}  // namespace smkov

#endif  // SMKOV_DETAIL_COHORT_STEP_H
