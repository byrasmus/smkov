// smkov solver: the semi-Markov midpoint scheme on plain arrays.
//
// Midpoint quadrature along characteristics. Each individual is advanced
// independently, which keeps one individual's duration densities in cache and
// lets OpenMP parallelise over the batch. Only duration cells that can carry
// mass at a given step (k <= n, plus an optional tail cell) are touched.
//
// The solver is the engine every language binding shares. A binding describes
// the model in a ModelSpec: dimensions, and for every hazard, payment and
// weight a sum of products of factors. A factor is a strided table of values
// over (individual b, step n, duration cell k), a per-step buffer, or a
// compiled row function (smkov/plugin.h) with its time, duration, data and
// parameter arrays. The spec holds pointers to the binding's own arrays: they
// are read in place, never copied, and must stay alive and unchanged while the
// Solver exists.
//
//   smkov::Solver s(spec);                       // validates every array
//   smkov::solve_whole(s, threads, nullptr, [] {});  // generic kernel
//   ... read s.rec[type], s.stream_rec, s.terminal or use the helpers below
//
// Errors in the spec throw smkov::error; nothing in the hot loops throws.
// Long solves call the binding's interrupt check between blocks of work, on
// the calling thread only (never inside a parallel region), so a binding can
// raise its own interrupt from there. No language runtime is included.

#ifndef SMKOV_CPU_SOLVER_H
#define SMKOV_CPU_SOLVER_H

#include <smkov/base/parallel.h>
#include <smkov/cpu/markov.h>
#include <smkov/cpu/solver_common.h>
#include <smkov/cpu/solver_model.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace smkov {
namespace engine {

class Solver {
 public:
  int B;
  int S;
  int Wt;
  int Kr;
  int N;
  bool has_tail;
  double h;
  std::vector<StateDef> st;
  std::vector<ExitDef> exits;
  std::vector<Task> tasks;
  std::vector<Att> atts;
  std::vector<ViewDef> views;
  std::vector<double> view_coeffs;
  dvec dens;
  dvec pinit;
  dvec logS;
  dvec pval;
  ivec act_lo;
  ivec act_hi;
  cvec act_tail;
  // values per slot in the arrays above
  size_t dens_stride = 0;
  size_t state_stride = 0;
  std::vector<double> stream;
  std::vector<double> terminal;
  int n_stream = 0;
  int n_terminal = 0;
  // Whole-horizon mode: every individual is solved from the first to the
  // last step in one go, so its state stays in the CPU cache. The state
  // arrays then hold one slot per thread instead of one per individual, and
  // probabilities and streamed cashflows are recorded here.
  bool whole = false;
  bool track_active = true;
  int n_slots = 1;
  int rec_every = 1;
  int R = 1;
  int rec_mask = 0;
  std::vector<int> stop_step;
  bool has_stop_step = false;
  std::vector<double> init0;                  // B x S initial point masses
  std::vector<double> rec[5];                 // recorded probabilities by output type
  double* rec_ptr[5] = {};                    // external rec_out[type] or rec[type].data()
  smkov::threading::ZeroedBuffer stream_rec;  // (individual, interval, stream leaf)
  std::vector<Scratch> scratch;
  std::vector<const double*> dyn;
  int dyn_cols = 1;  // cells per individual in the per-step buffers
  int n_cache = 0;
  std::vector<sm_kernel_group> groups;
  std::vector<std::size_t> group_offset;  // first cell of each group in Scratch::gcache
  std::size_t group_cells = 0;
  int group_width = 0;  // the most outputs of a group

  explicit Solver(const ModelSpec& spec) {
    B = spec.B;
    S = spec.S;
    Wt = spec.Wt;
    Kr = spec.Kr;
    N = spec.N;
    has_tail = spec.has_tail;
    h = spec.h;
    const int n_dyn = spec.n_dyn;
    if (B < 1 || S < 1 || N < 1 || Wt < 1 || Kr < 1 || Kr > Wt || n_dyn < 0)
      fail("internal: invalid solver dimensions");
    if (has_tail ? (Wt != Kr + 1) : (Wt != Kr))
      fail("internal: inconsistent duration grid");
    if (!(h > 0) || !std::isfinite(h))
      fail("internal: invalid step size");
    const double cells = static_cast<double>(B) * S * Wt;
    if (cells > 2e9) {
      fail("This batch needs %.0f duration cells; use a smaller `batch_size`.", cells);
    }
    if (static_cast<int>(spec.states.size()) != S)
      fail("internal: one state definition per state expected");
    Bounds g;
    g.B = B;
    g.N = N;
    g.W = Wt;
    g.regular_cells = Kr;
    dyn.assign(n_dyn, nullptr);
    n_cache = spec.n_cache;
    if (n_cache < 0)
      fail("internal: invalid cache size");
    g.n_cache = n_cache;
    for (const RowGroupSpec& group : spec.groups) {
      g.group_outputs.push_back(group.outputs);
      groups.push_back(make_group(group, g));
      group_offset.push_back(group_cells);
      group_cells += static_cast<std::size_t>(group.outputs) * Wt;
      group_width = std::max(group_width, group.outputs);
    }
    const bool need_density = spec.need_density;

    st.resize(S);
    for (int s = 0; s < S; ++s) {
      const StateSpec& sd = spec.states[s];
      st[s].has_point = sd.has_point;
      st[s].incoming = sd.incoming;
      st[s].empty = !st[s].incoming;
      for (const ExitSpec& xe : sd.exits) {
        ExitDef def;
        def.source = s;
        def.target = xe.target;
        if (def.target < 0 || def.target >= S)
          fail("internal: exit target out of range");
        def.grid = make_expr(xe.grid, g);
        def.point = make_expr(xe.point, g);
        if (!st[s].empty && !def.grid.present())
          fail("internal: exit without a duration grid");
        if (st[s].has_point && !def.point.present())
          fail("internal: exit without point values");
        st[s].exits.push_back(static_cast<int>(exits.size()));
        exits.push_back(def);
      }
      bool kc = !st[s].exits.empty() && !st[s].empty;
      bool tc = !st[s].exits.empty() && !st[s].empty;
      for (int e : st[s].exits) {
        kc = kc && exits[e].grid.kconst();
        tc = tc && exits[e].grid.tconst_tables();
      }
      st[s].kconst = kc;
      st[s].tconst = !kc && tc;
    }

    for (const TaskSpec& x : spec.tasks) {
      Task t;
      t.kind = x.kind;
      t.state = x.state;
      t.exit = x.exit;
      t.grid = make_expr(x.grid, g);
      t.point = make_expr(x.point, g);
      t.inflow = make_expr(x.inflow, g);
      t.chain = make_expr(x.chain, g);
      t.value = make_expr(x.value, g);
      t.grid_kconst = t.grid.present() && t.grid.kconst();
      t.ev_idx = x.ev_idx;
      t.dur_cell = x.dur_cell;
      t.dur_trig = x.dur_trig;
      validate_task(t);
      tasks.push_back(t);
    }

    for (const AttachmentSpec& x : spec.atts) {
      Att a;
      a.task = x.task;
      a.event = x.event;
      a.weight = make_expr(x.weight, g);
      if (a.task < 0 || a.task >= static_cast<int>(tasks.size()))
        fail("internal: attachment task out of range");
      atts.push_back(a);
    }

    for (const ViewSpec& x : spec.views) {
      ViewDef v;
      v.w_mid = make_expr(x.w_mid, g);
      v.w_left = make_expr(x.w_left, g);
      v.terminal = x.terminal;
      for (const std::vector<int>& ids : x.sources) {
        for (int id : ids)
          if (id < 0 || id >= static_cast<int>(atts.size()))
            fail("internal: view source out of range");
        v.sources.push_back(ids);
      }
      if (!x.coeffs.empty()) {
        if (x.coeffs.size() != x.sources.size())
          fail("internal: view coefficients outer size must match sources");
        bool non_unit = false;
        for (size_t j = 0; j < x.coeffs.size(); ++j) {
          if (x.coeffs[j].size() != x.sources[j].size())
            fail("internal: view coefficients inner size must match sources");
          for (double c : x.coeffs[j]) {
            if (!std::isfinite(c))
              fail("internal: view coefficient must be finite");
            if (c != 1.0)
              non_unit = true;
          }
        }
        if (non_unit) {
          v.has_coeffs = true;
          v.coeffs = x.coeffs;
          v.coeff_offset = static_cast<int>(view_coeffs.size());
          for (const auto& leaf : v.coeffs)
            view_coeffs.insert(view_coeffs.end(), leaf.begin(), leaf.end());
        }
      }
      if (v.terminal) {
        v.offset = n_terminal;
        n_terminal += static_cast<int>(v.sources.size());
      } else {
        v.offset = n_stream;
        n_stream += static_cast<int>(v.sources.size());
      }
      views.push_back(v);
    }

    if (!spec.stop_step.empty()) {
      if (static_cast<int>(spec.stop_step.size()) != B)
        fail("internal: stop_step length must match batch size");
      bool varies = false;
      for (int b = 0; b < B; ++b) {
        if (spec.stop_step[b] < 1 || spec.stop_step[b] > N)
          fail("internal: stop_step out of range [1, N]");
        if (spec.stop_step[b] < N)
          varies = true;
      }
      if (varies) {
        stop_step = spec.stop_step;
        has_stop_step = true;
      }
    }

    whole = spec.whole;
    track_active = spec.track_active;
    if (whole) {
      if (n_dyn > 0)
        fail("internal: whole-horizon mode cannot use per-step buffers");
      n_slots = spec.slots;
      rec_every = spec.record_every;
      rec_mask = spec.rec_mask;
      if (n_slots < 1 || rec_every < 1 || rec_mask < 0 || rec_mask > 31)
        fail("internal: invalid recording setup");
      R = 1 + (N - 1) / rec_every;
      const double T = static_cast<double>(R) + 1.0;
      for (int type = 0; type < 5; ++type) {
        if (!(rec_mask & (1 << type)))
          continue;
        const double len = T * B * S * (type == 4 ? Kr : 1);
        if (len > 2e9) {
          fail(
              "The requested probability output needs %.0f values per batch; use a smaller "
              "`batch_size` or a larger `record_every`.",
              len);
        }
        if (spec.rec_out[type] != nullptr) {
          rec_ptr[type] = spec.rec_out[type];
        } else {
          rec[type] = smkov::threading::make_zeros(static_cast<size_t>(len), n_slots);
          rec_ptr[type] = rec[type].data();
        }
      }
      const double slen = static_cast<double>(B) * R * n_stream;
      if (slen > 2e9)
        fail("The streamed cashflows need %.0f values per batch; use a smaller `batch_size`.",
             slen);
      stream_rec.reset_zero(static_cast<size_t>(slen), n_slots);
    } else {
      n_slots = B;
    }
    dens_stride = static_cast<size_t>(S) * Wt;
    state_stride = static_cast<size_t>(S);
    if (whole) {
      // one slot per thread: keep the slots on separate cache lines
      dens_stride = (dens_stride + 7) / 8 * 8 + 8;
      state_stride = (state_stride + 7) / 8 * 8 + 8;
    }
    // whole-horizon: one slot per thread, allocated by ensure_generic() when the
    // generic kernel runs (a compiled kernel has its own workspace)
    if (!whole) {
      dens.assign(static_cast<size_t>(n_slots) * dens_stride, 0.0);
      logS.assign(static_cast<size_t>(n_slots) * state_stride, 0.0);
      act_lo.assign(static_cast<size_t>(n_slots) * state_stride, 0);
      act_hi.assign(static_cast<size_t>(n_slots) * state_stride, 0);
      act_tail.assign(static_cast<size_t>(n_slots) * state_stride, 0);
    }
    if (spec.point_init == nullptr ||
        !strided_buffer_fits(spec.point_init_len, {{B, spec.init_sb}, {S, spec.init_ss}})) {
      fail("internal: point_init has wrong dimensions");
    }
    for (int e = 0; e < static_cast<int>(exits.size()); ++e)
      check_dyn(exits[e].grid);
    for (const Task& t : tasks)
      check_dyn(t.grid);
    // A state whose exits and payments do not depend on duration only needs its
    // total mass: every cell is treated identically, so the sum evolves
    // exactly as the density would (Markov states, absorbing states).
    for (int s = 0; s < S; ++s) {
      bool ok = !need_density && !st[s].empty && (st[s].exits.empty() || st[s].kconst);
      for (const Task& t : tasks) {
        if (t.state != s)
          continue;
        if (t.kind == DURATION)
          ok = false;
        else if (!t.grid.kconst())
          ok = false;
      }
      st[s].scalar = ok;
    }
    init0.assign(static_cast<size_t>(B) * S, 0.0);
    for (int b = 0; b < B; ++b)
      for (int s = 0; s < S; ++s) {
        const double v = spec.point_init[b * spec.init_sb + s * spec.init_ss];
        if (!std::isfinite(v) || v < 0)
          fail("internal: invalid initial mass");
        init0[static_cast<size_t>(b) * S + s] = v;
      }
    if (!whole) {
      pinit.assign(init0.begin(), init0.end());
      pval = pinit;
    }
    stream.assign(whole ? 0 : static_cast<size_t>(B) * n_stream, 0.0);
    terminal.assign(static_cast<size_t>(B) * n_terminal, 0.0);
    if (whole)
      prepare_shared_flags();
  }

  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;

  void check_dyn(const Expr& e) const {
    for (const auto& term : e.terms)
      for (const auto& f : term)
        if (f.dyn >= static_cast<int>(dyn.size()))
          fail("internal: dynamic slot out of range");
  }

  void validate_task(const Task& t) const {
    if (t.kind < 0 || t.kind > 3)
      fail("internal: unknown cashflow kind");
    if (t.state < 0 || t.state >= S)
      fail("internal: cashflow state out of range");
    if (t.kind == TRANSITION_LUMP) {
      if (t.exit < 0 || t.exit >= static_cast<int>(exits.size()) || exits[t.exit].source != t.state)
        fail("internal: transition payment does not match an exit");
    }
    if (t.kind != DURATION) {
      if (!st[t.state].empty && !t.grid.present())
        fail("internal: payment without a duration grid");
      if (st[t.state].has_point && !t.point.present())
        fail("internal: payment without point values");
      if (t.kind == STATE_RATE && st[t.state].incoming && !t.inflow.present())
        fail("internal: payment without inflow values");
      if (t.kind == TRANSITION_LUMP && st[t.state].incoming && !t.chain.present())
        fail("internal: payment without chained values");
    } else if (!t.value.present()) {
      fail("internal: duration event without a value");
    }
    if (t.kind == SCHEDULED) {
      if (static_cast<int>(t.ev_idx.size()) != B)
        fail("internal: event index length");
      for (int v : t.ev_idx)
        if (v < -1 || v >= N)
          fail("internal: event index out of range");
    }
    if (t.kind == DURATION) {
      if (static_cast<int>(t.dur_cell.size()) != B || static_cast<int>(t.dur_trig.size()) != B)
        fail("internal: duration event index length");
      for (int v : t.dur_cell)
        if (v < -1 || v >= Kr)
          fail("internal: duration cell out of range");
      for (int v : t.dur_trig)
        if (v < -1 || v >= N)
          fail("internal: duration trigger out of range");
    }
  }

  // ---- expression evaluation ------------------------------------------------
  SM_INLINE double native_at(const Factor& f, long b, long n, long k) const {
    double out;
    const double dv = f.d.at(b, n, k);
    f.fn(f.t.at(b, n, k), &dv, 1, f.x + b * f.nx, f.par, &out);
    return out;
  }

  SM_INLINE double fval(const Factor& f, long b, long n, long k_reg, bool tail) const {
    if (f.fn)
      return native_at(f, b, n, tail ? (Wt - 1) : k_reg);
    if (f.dyn >= 0) {
      long col = tail ? dyn_cols - 1 : k_reg;
      return dyn[f.dyn][b * static_cast<long>(dyn_cols) + col];
    }
    long k = tail ? (Wt - 1) : k_reg;
    return f.p[b * f.sb + n * f.sn + k * f.sk];
  }

  // Scalar evaluation at (b, n, k); k is a regular index or the tail.
  SM_INLINE double eval(const Expr& e, long b, long n, long k, bool tail) const {
    double total = 0.0;
    for (size_t t = 0; t < e.terms.size(); ++t) {
      const std::vector<Factor>& term = e.terms[t];
      double v = fval(term[0], b, n, k, tail);
      for (size_t j = 1; j < term.size(); ++j)
        v *= fval(term[j], b, n, k, tail);
      total = (t == 0) ? v : total + v;
    }
    return total;
  }

  SM_INLINE double eval_point(const Expr& e, long b, long n) const {
    return eval(e, b, n, 0, false);
  }

  // The rows of group `index` for individual b at step n, `Wt` cells apart: every
  // output is evaluated in the call that the first of them needs.
  SM_INLINE const double* group_rows(int index, long b, long n, int A, Scratch& sc) const {
    const auto i = static_cast<std::size_t>(index);
    // Set here rather than once, so that a Scratch moved by a resize stays right.
    sc.gguard[i].rows = sc.gcache.data() + group_offset[i];
    int points = 0;
    return smkov::scheme::group_rows(groups[i], b, n, A, Kr, has_tail ? Wt - 1 : -1, Wt,
                                     sc.gguard[i], sc.dbuf.data(), sc.gpacked.data(), points);
  }

  SM_INLINE const double* grouped_factor(const Factor& f, long b, long n, int A,
                                         Scratch& sc) const {
    return group_rows(f.group, b, n, A, sc) + static_cast<std::size_t>(f.output) * Wt;
  }

  // Values of a compiled factor for individual b at step n: buf[k] for the
  // active regular cells k < A and, with a tail, buf[Wt - 1]. The regular
  // cells and the tail are evaluated in one call (one SIMD row), cells that
  // share a duration are evaluated once, and rows used by several intensities
  // or payments on the same grid are evaluated once per individual and step.
  // Evaluate a compiled row factor into `buf` (uncached) or directly into its
  // per-thread cache slot (cached), returning a pointer to the row values.
  SM_INLINE const double* native_row_ptr(const Factor& f, long b, long n, int A, double* buf,
                                         Scratch& sc) const {
    const int tl = Wt - 1;
    double* slot = f.cache >= 0 ? &sc.ncache[static_cast<size_t>(f.cache) * Wt] : nullptr;
    if (slot != nullptr && sc.ncache_b[f.cache] == b && sc.ncache_n[f.cache] == n &&
        sc.ncache_A[f.cache] >= A) {
      return slot;
    }
    double* target = slot != nullptr ? slot : buf;
    const double* x = f.x + b * f.nx;
    if (f.d.sk == 1 && f.t.sk == 0) {
      const double* dp = f.d.p + b * f.d.sb + n * f.d.sn;
      const double tv = f.t.at(b, n, 0);
      const int Ae = std::min(A, f.d_distinct);
      smkov::scheme::native_duration_row(f.fn, tv, dp, x, f.par, A, Ae, has_tail ? tl : -1, target,
                                         sc.dbuf.data(), sc.vbuf.data());
    } else {
      if (f.d.sk == 0 && f.t.sk == 0) {
        const double v = native_at(f, b, n, 0);
        for (int k = 0; k < A; ++k)
          target[k] = v;
        if (has_tail)
          target[tl] = v;
      } else {
        for (int k = 0; k < A; ++k)
          target[k] = native_at(f, b, n, k);
        if (has_tail)
          target[tl] = native_at(f, b, n, tl);
      }
    }
    if (slot != nullptr) {
      sc.ncache_b[f.cache] = static_cast<int>(b);
      sc.ncache_n[f.cache] = static_cast<int>(n);
      sc.ncache_A[f.cache] = A;
    }
    return target;
  }

  // Fill out[k] = scale * e(b, n, k) for the active regular cells k < A and
  // (if present) the tail cell.
  //  * Terms that are constant over duration are added up to one number first;
  //    together they cost one addition per cell (or none, when it can be
  //    folded into the first varying term) instead of two passes per term.
  //  * Within a term, factors that do not vary over duration are multiplied
  //    into one constant first, so the term costs one pass per factor that
  //    does vary.
  SM_INLINE void fill_row(const Expr& e, long b, long n, int A, double* out, Scratch& sc,
                          double scale = 1.0) const {
    double* tmp = sc.tmp.data();
    double* nbuf = sc.nbuf.data();
    const int tl = Wt - 1;
    double flat = 0.0;
    for (size_t i = 0; i < e.flat.size(); ++i) {
      double c = scale;
      for (const Factor& f : e.terms[e.flat[i]])
        c *= f.p[b * f.sb + n * f.sn];
      flat = (i == 0) ? c : flat + c;
    }
    bool pending = !e.flat.empty();  // `flat` has not been added to out yet
    for (size_t i = 0; i < e.rows.size(); ++i) {
      const std::vector<Factor>& term = e.terms[e.rows[i]];
      double* dst = (i == 0) ? out : tmp;
      // product of all factors that are constant over duration
      double c = scale;
      int varying = 0;
      for (size_t j = 0; j < term.size(); ++j) {
        const Factor& f = term[j];
        if (flat_factor(f))
          c *= f.p[b * f.sb + n * f.sn];
        else
          ++varying;
      }
      double tailv = c;      // value in the tail cell
      double shift = 0.0;    // `flat`, when it is folded into this term
      bool started = false;  // dst holds c times the varying factors so far
      for (size_t j = 0; j < term.size(); ++j) {
        const Factor& f = term[j];
        const double* row;
        if (f.fn) {
          // Compiled factor: one call per row when duration varies over cells.
          if (f.group >= 0) {
            row = grouped_factor(f, b, n, A, sc);
          } else {
            double* buf = (!started && c == 1.0) ? dst : nbuf;
            row = native_row_ptr(f, b, n, A, buf, sc);
          }
          if (has_tail)
            tailv *= row[tl];
        } else if (f.dyn >= 0) {
          row = dyn[f.dyn] + b * static_cast<long>(dyn_cols);
          if (has_tail)
            tailv *= row[dyn_cols - 1];
        } else {
          if (f.sk == 0)
            continue;  // already in c
          const double* p = f.p + b * f.sb + n * f.sn;
          row = p;  // tables are stored with duration fastest (stride one)
          if (has_tail)
            tailv *= p[tl];
        }
        if (!started) {
          if (row != dst) {
            if (pending && i == 0 && varying == 1) {
              // the only varying factor of the first term: add the flat terms here
              shift = flat;
              pending = false;
              SM_SIMD
              for (int k = 0; k < A; ++k)
                dst[k] = c * row[k] + shift;
            } else {
              SM_SIMD
              for (int k = 0; k < A; ++k)
                dst[k] = c * row[k];
            }
          }
          started = true;
        } else {
          SM_SIMD
          for (int k = 0; k < A; ++k)
            dst[k] *= row[k];
        }
      }
      if (has_tail)
        dst[tl] = tailv + shift;
      if (i > 0) {
        SM_SIMD
        for (int k = 0; k < A; ++k)
          out[k] += tmp[k];
        if (has_tail)
          out[tl] += tmp[tl];
      }
    }
    if (e.rows.empty()) {
      SM_SIMD
      for (int k = 0; k < A; ++k)
        out[k] = flat;
      if (has_tail)
        out[tl] = flat;
    } else if (pending) {
      SM_SIMD
      for (int k = 0; k < A; ++k)
        out[k] += flat;
      if (has_tail)
        out[tl] += flat;
    }
  }

  void init_scratch(Scratch& sc) const {
    size_t E = exits.size();
    sc.total.assign(static_cast<size_t>(S) * Wt, 0.0);
    sc.tf.assign(static_cast<size_t>(S) * Wt, 1.0);
    sc.mf.assign(static_cast<size_t>(S) * Wt, 1.0);
    sc.em.assign(static_cast<size_t>(S) * Wt, 0.0);
    sc.dh.assign(E * Wt, 0.0);
    sc.tmp.assign(Wt, 0.0);
    sc.tmp2.assign(Wt, 0.0);
    sc.nbuf.assign(Wt, 0.0);
    sc.dbuf.assign(Wt + 1, 0.0);
    sc.vbuf.assign(Wt + 1, 0.0);
    sc.ptotal.assign(S, 0.0);
    sc.ph.assign(E, 0.0);
    sc.ptf.assign(S, 1.0);
    sc.raw.assign(S, 0.0);
    sc.surv_in.assign(S, 0.0);
    sc.next0.assign(S, 0.0);
    sc.next1.assign(S, 0.0);
    sc.chained.assign(E, 0.0);
    sc.task_c.assign(tasks.size(), 0.0);
    sc.att_c.assign(atts.size(), 0.0);
    sc.mf_done.assign(S, 0);
    sc.mid_done.assign(S, 0);
    sc.tconst_hi.assign(S, 0);
    sc.tconst_tail.assign(S, 0);
    sc.tconst_entry.assign(S, 0);
    sc.tconst_mf_hi.assign(S, 0);
    sc.tconst_mf_tail.assign(S, 0);
    sc.exit_sum.assign(E, 0.0);
    sc.mid_sum.assign(S, 0.0);
    sc.ncache.assign(static_cast<size_t>(n_cache) * Wt, 0.0);
    sc.ncache_b.assign(n_cache, -1);
    sc.ncache_n.assign(n_cache, -1);
    sc.ncache_A.assign(n_cache, 0);
    sc.gcache.assign(group_cells, 0.0);
    sc.gguard.assign(groups.size(), scheme::RowGroupCache{});
    sc.gpacked.assign(static_cast<std::size_t>(group_width) * (Wt + 1), 0.0);
    sc.stream_buf.assign(n_stream, 0.0);
    sc.term_buf.assign(n_terminal, 0.0);
  }

  // Evaluate pure-table time-invariant (sn == 0) expression `e` on cells [k_from, k_to).
  SM_INLINE void fill_row_range_tconst(const Expr& e, long b, int k_from, int k_to, double* out,
                                       double scale = 1.0) const {
    for (int k = k_from; k < k_to; ++k) {
      double acc = 0.0;
      for (const auto& term : e.terms) {
        double p = scale;
        for (const Factor& f : term)
          p *= f.p[b * f.sb + static_cast<long>(k) * f.sk];
        acc += p;
      }
      out[k] = acc;
    }
  }

  SM_INLINE void reset_tconst(Scratch& sc) const {
    std::fill(sc.tconst_hi.begin(), sc.tconst_hi.end(), 0);
    std::fill(sc.tconst_tail.begin(), sc.tconst_tail.end(), 0);
    std::fill(sc.tconst_entry.begin(), sc.tconst_entry.end(), 0);
    std::fill(sc.tconst_mf_hi.begin(), sc.tconst_mf_hi.end(), 0);
    std::fill(sc.tconst_mf_tail.begin(), sc.tconst_mf_tail.end(), 0);
  }

  // ---- one midpoint step for individual b -----------------------------------
  static SM_INLINE double dot2_range(const double* a, const double* b, int lo, int hi) {
    double acc = 0.0;
    int k = lo;
#if SM_HAVE_SIMD
    typedef smkov::simd::pack<4> P;
    P sum(0.0);
    for (; k + 4 <= hi; k += 4)
      sum = sum + P::load(a + k) * P::load(b + k);
    alignas(32) double lanes[4];
    sum.store(lanes);
    acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
    for (; k < hi; ++k)
      acc += a[k] * b[k];
    return acc;
  }

  static SM_INLINE double dot2_scaled_range(const double* a, double scale, const double* b, int lo,
                                            int hi) {
    double acc = 0.0;
    int k = lo;
#if SM_HAVE_SIMD
    typedef smkov::simd::pack<4> P;
    const P sc(scale);
    P sum(0.0);
    for (; k + 4 <= hi; k += 4)
      sum = sum + (P::load(a + k) * sc) * P::load(b + k);
    alignas(32) double lanes[4];
    sum.store(lanes);
    acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
    for (; k < hi; ++k)
      acc += (a[k] * scale) * b[k];
    return acc;
  }

  static SM_INLINE double dot3_range(const double* a, const double* b, const double* c, int lo,
                                     int hi) {
    double acc = 0.0;
    int k = lo;
#if SM_HAVE_SIMD
    typedef smkov::simd::pack<4> P;
    P sum(0.0);
    for (; k + 4 <= hi; k += 4)
      sum = sum + (P::load(a + k) * P::load(b + k)) * P::load(c + k);
    alignas(32) double lanes[4];
    sum.store(lanes);
    acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
    for (; k < hi; ++k)
      acc += (a[k] * b[k]) * c[k];
    return acc;
  }

  static SM_INLINE double dot4_range(const double* a, const double* b, const double* c,
                                     const double* d, int lo, int hi) {
    double acc = 0.0;
    int k = lo;
#if SM_HAVE_SIMD
    typedef smkov::simd::pack<4> P;
    P sum(0.0);
    for (; k + 4 <= hi; k += 4)
      sum = sum + ((P::load(a + k) * P::load(b + k)) * P::load(c + k)) * P::load(d + k);
    alignas(32) double lanes[4];
    sum.store(lanes);
    acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
    for (; k < hi; ++k)
      acc += a[k] * b[k] * c[k] * d[k];
    return acc;
  }

  // A payment consisting of a single group output or contiguous table already
  // has a contiguous buffer. Read it directly instead of staging in tmp2.
  SM_INLINE const double* payment_row(const Expr& e, long b, long n, int A, Scratch& sc) const {
    if (!has_tail && e.terms.size() == 1 && e.terms[0].size() == 1) {
      const auto& f = e.terms[0][0];
      if (f.group >= 0)
        return grouped_factor(f, b, n, A, sc);
      if (!f.fn && f.dyn < 0 && f.sk == 1)
        return f.p + b * f.sb + n * f.sn;
      if (f.fn && f.group < 0) {
        return native_row_ptr(f, b, n, A, sc.tmp2.data(), sc);
      }
    }
    fill_row(e, b, n, A, sc.tmp2.data(), sc);
    return sc.tmp2.data();
  }

  SM_INLINE void step_hazards_and_transfers(int b, int slot, int n, Scratch& sc) {
    double* D = &dens[static_cast<size_t>(slot) * dens_stride];
    double* PV = &pval[static_cast<size_t>(slot) * state_stride];
    int* AL = &act_lo[static_cast<size_t>(slot) * state_stride];
    int* AH = &act_hi[static_cast<size_t>(slot) * state_stride];
    char* AT = &act_tail[static_cast<size_t>(slot) * state_stride];
    const int tl = Wt - 1;

    // 1. hazards per source state
    for (int s = 0; s < S; ++s) {
      sc.mf_done[s] = 0;
      sc.mid_done[s] = 0;
      sc.ptotal[s] = 0.0;
      const StateDef& sd = st[s];
      if (sd.exits.empty())
        continue;
      if (sd.empty) {
        // No density can ever be here: only the point mass leaves the state.
        for (int e : sd.exits) {
          sc.exit_sum[e] = 0.0;
          if (sd.has_point) {
            double pv = h * eval_point(exits[e].point, b, n);
            sc.ph[e] = pv < 0 ? 0.0 : pv;
            sc.ptotal[s] += sc.ph[e];
          }
        }
        sc.ptf[s] = transfer_factor(sc.ptotal[s]);
        continue;
      }
      const int A_all = std::min(n + 1, Kr);
      const int lo = sd.scalar ? 0 : (track_active ? AL[s] : 0);
      const int hi = sd.scalar ? 1 : (track_active ? AH[s] : A_all);
      const bool tail_nz = !sd.scalar && has_tail && (!track_active || AT[s] != 0);
      const bool has_dens = !track_active || sd.scalar || (hi > lo) || tail_nz;
      const int A = sd.scalar ? 1 : (hi > 0 ? hi : 1);
      double* tot = &sc.total[static_cast<size_t>(s) * Wt];
      if (sd.kconst) {
        // Duration-free hazards: keep scalar values in slot 0 without broadcasting arrays.
        double total = 0.0;
        for (int e : sd.exits) {
          double v = h * eval(exits[e].grid, b, n, 0, false);
          v = v < 0 ? 0.0 : v;
          total += v;
          sc.dh[static_cast<size_t>(e) * Wt] = v;
          if (sd.has_point) {
            double pv = h * eval_point(exits[e].point, b, n);
            sc.ph[e] = pv < 0 ? 0.0 : pv;
            sc.ptotal[s] += sc.ph[e];
          }
        }
        double em0;
        double tf0;
        survival_one(total, em0, tf0);
        tot[0] = total;
        sc.em[static_cast<size_t>(s) * Wt] = em0;
        sc.tf[static_cast<size_t>(s) * Wt] = tf0;
        sc.ptf[s] = transfer_factor(sc.ptotal[s]);
        continue;
      }
      if (sd.tconst && !sd.scalar) {
        // Time-invariant pure-table exit hazards: compute each cell once per individual.
        if (!has_dens) {
          if (!sc.tconst_entry[s]) {
            tot[0] = 0.0;
            for (int e : sd.exits) {
              double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
              fill_row_range_tconst(exits[e].grid, b, 0, 1, dh, h);
              const double v = dh[0] < 0 ? 0.0 : dh[0];
              dh[0] = v;
              tot[0] += v;
            }
            sc.tconst_entry[s] = 1;
          }
          if (sd.has_point) {
            for (int e : sd.exits) {
              double pv = h * eval_point(exits[e].point, b, n);
              sc.ph[e] = pv < 0 ? 0.0 : pv;
              sc.ptotal[s] += sc.ph[e];
            }
          }
          sc.ptf[s] = transfer_factor(sc.ptotal[s]);
          continue;
        }
        double* tf = &sc.tf[static_cast<size_t>(s) * Wt];
        double* em = &sc.em[static_cast<size_t>(s) * Wt];
        const int cur = sc.tconst_hi[s];
        if (hi > cur) {
          for (int k = cur; k < hi; ++k)
            tot[k] = 0.0;
          for (int e : sd.exits) {
            double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
            fill_row_range_tconst(exits[e].grid, b, cur, hi, dh, h);
            for (int k = cur; k < hi; ++k) {
              const double v = dh[k] < 0 ? 0.0 : dh[k];
              dh[k] = v;
              tot[k] += v;
            }
          }
          survival_terms(tot + cur, em + cur, tf + cur, hi - cur);
          sc.tconst_hi[s] = hi;
          sc.tconst_entry[s] = 1;
        } else if (!sc.tconst_entry[s]) {
          tot[0] = 0.0;
          for (int e : sd.exits) {
            double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
            fill_row_range_tconst(exits[e].grid, b, 0, 1, dh, h);
            const double v = dh[0] < 0 ? 0.0 : dh[0];
            dh[0] = v;
            tot[0] += v;
          }
          sc.tconst_entry[s] = 1;
        }
        if (tail_nz && !sc.tconst_tail[s]) {
          tot[tl] = 0.0;
          for (int e : sd.exits) {
            double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
            fill_row_range_tconst(exits[e].grid, b, tl, tl + 1, dh, h);
            const double v = dh[tl] < 0 ? 0.0 : dh[tl];
            dh[tl] = v;
            tot[tl] += v;
          }
          survival_terms(tot + tl, em + tl, tf + tl, 1);
          sc.tconst_tail[s] = 1;
        }
        if (sd.has_point) {
          for (int e : sd.exits) {
            double pv = h * eval_point(exits[e].point, b, n);
            sc.ph[e] = pv < 0 ? 0.0 : pv;
            sc.ptotal[s] += sc.ph[e];
          }
        }
        sc.ptf[s] = transfer_factor(sc.ptotal[s]);
        continue;
      }
      if (!has_dens) {
        // Density is identically zero: compute only cell 0 (for half-step inflow)
        // and the initial point mass hazard.
        tot[0] = 0.0;
        for (int e : sd.exits) {
          double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
          fill_row(exits[e].grid, b, n, 1, dh, sc, h);
          const double v = dh[0] < 0 ? 0.0 : dh[0];
          dh[0] = v;
          tot[0] += v;
          if (sd.has_point) {
            double pv = h * eval_point(exits[e].point, b, n);
            sc.ph[e] = pv < 0 ? 0.0 : pv;
            sc.ptotal[s] += sc.ph[e];
          }
        }
        sc.ptf[s] = transfer_factor(sc.ptotal[s]);
        continue;
      }
      tot[0] = 0.0;
      SM_SIMD
      for (int k = lo; k < hi; ++k)
        tot[k] = 0.0;
      if (tail_nz)
        tot[tl] = 0.0;
      for (int e : sd.exits) {
        double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
        fill_row(exits[e].grid, b, n, A, dh, sc, h);
        // The arrivals of this step read cell 0, also when no regular cell is in use
        // and the loop below is empty: after a pause only the last cell can be occupied.
        if (lo > 0 || hi == 0) {
          const double v0 = dh[0] < 0 ? 0.0 : dh[0];
          dh[0] = v0;
          tot[0] += v0;
        }
        SM_SIMD
        for (int k = lo; k < hi; ++k) {
          const double v = dh[k] < 0 ? 0.0 : dh[k];
          dh[k] = v;
          tot[k] += v;
        }
        if (tail_nz) {
          const double v = dh[tl] < 0 ? 0.0 : dh[tl];
          dh[tl] = v;
          tot[tl] += v;
        }
        if (sd.has_point) {
          double v = h * eval_point(exits[e].point, b, n);
          sc.ph[e] = v < 0 ? 0.0 : v;
          sc.ptotal[s] += sc.ph[e];
        }
      }
      double* tf = &sc.tf[static_cast<size_t>(s) * Wt];
      double* em = &sc.em[static_cast<size_t>(s) * Wt];
      if (hi > lo)
        survival_terms(tot + lo, em + lo, tf + lo, hi - lo);
      if (tail_nz)
        survival_terms(tot + tl, em + tl, tf + tl, 1);
      sc.ptf[s] = transfer_factor(sc.ptotal[s]);
    }

    // 2. same-step transfers
    for (int s = 0; s < S; ++s)
      sc.raw[s] = 0.0;
    for (int s = 0; s < S; ++s) {
      const StateDef& sd = st[s];
      if (sd.exits.empty())
        continue;
      const int A_all = std::min(n + 1, Kr);
      const int lo = sd.scalar ? 0 : (track_active ? AL[s] : 0);
      const int hi = sd.scalar ? 1 : (track_active ? AH[s] : A_all);
      const bool tail_nz = !sd.scalar && has_tail && (!track_active || AT[s] != 0);
      const bool has_dens = !track_active || sd.scalar || (hi > lo) || tail_nz;
      const double* Ds = D + static_cast<size_t>(s) * Wt;
      const double* tf = &sc.tf[static_cast<size_t>(s) * Wt];
      if (sd.empty || !has_dens) {
        for (int e : sd.exits)
          sc.exit_sum[e] = 0.0;
      } else if (sd.kconst) {
        double dsum = 0.0;
        SM_SIMD_SUM(dsum)
        for (int k = lo; k < hi; ++k)
          dsum += Ds[k];
        if (tail_nz)
          dsum += Ds[tl];
        for (int e : sd.exits) {
          const double acc = dsum * (sc.dh[static_cast<size_t>(e) * Wt] * tf[0]);
          sc.exit_sum[e] = acc;
          sc.raw[exits[e].target] += acc;
        }
      } else {
        for (int e : sd.exits) {
          const double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
          double acc = dot3_range(Ds, dh, tf, lo, hi);
          if (tail_nz)
            acc += Ds[tl] * (dh[tl] * tf[tl]);
          sc.exit_sum[e] = acc;
          sc.raw[exits[e].target] += acc;
        }
      }
      if (sd.has_point) {
        for (int e : sd.exits)
          sc.raw[exits[e].target] += PV[s] * sc.ph[e] * sc.ptf[s];
      }
    }
    for (int s = 0; s < S; ++s) {
      sc.surv_in[s] = 0.0;
      sc.next0[s] = 0.0;
      sc.next1[s] = 0.0;
    }
    for (int s = 0; s < S; ++s) {
      const StateDef& sd = st[s];
      double inflow = sc.raw[s];
      if (sd.incoming) {
        if (!sd.exits.empty()) {
          double half_total = 0.5 * sc.total[static_cast<size_t>(s) * Wt];
          double half_survival = smkov::math::exp(-half_total);
          double half_tf = transfer_factor(half_total);
          double survived = inflow * half_survival;
          sc.surv_in[s] += survived;
          double zero = 0.5 * survived;
          sc.next0[s] += zero;
          sc.next1[s] += survived - zero;
          for (int e : sd.exits) {
            double chained = inflow * (0.5 * sc.dh[static_cast<size_t>(e) * Wt]) * half_tf;
            sc.next0[exits[e].target] += chained;
            sc.chained[e] = chained;
          }
        } else {
          sc.surv_in[s] += inflow;
          double zero = 0.5 * inflow;
          sc.next0[s] += zero;
          sc.next1[s] += inflow - zero;
        }
      } else {
        for (int e : sd.exits)
          sc.chained[e] = 0.0;
      }
    }
  }

  SM_INLINE double eval_task(size_t i, int b, int slot, int n, Scratch& sc) const {
    const double* D = &dens[static_cast<size_t>(slot) * dens_stride];
    const double* PV = &pval[static_cast<size_t>(slot) * state_stride];
    const double* PI = &pinit[static_cast<size_t>(slot) * state_stride];
    const double* LS = &logS[static_cast<size_t>(slot) * state_stride];
    const int* AL = &act_lo[static_cast<size_t>(slot) * state_stride];
    const int* AH = &act_hi[static_cast<size_t>(slot) * state_stride];
    const char* AT = &act_tail[static_cast<size_t>(slot) * state_stride];
    const int tl = Wt - 1;
    const Task& t = tasks[i];
    double c = 0.0;
    const int s = t.state;
    const int A_all = std::min(n + 1, Kr);
    const int lo = st[s].scalar ? 0 : (track_active ? AL[s] : 0);
    const int hi = st[s].scalar ? 1 : (track_active ? AH[s] : A_all);
    const bool tail_nz = !st[s].scalar && has_tail && (!track_active || AT[s] != 0);
    const bool has_dens = !track_active || st[s].scalar || (hi > lo) || tail_nz;
    const int A = st[s].scalar ? 1 : (hi > 0 ? hi : 1);
    const double* Ds = D + static_cast<size_t>(s) * Wt;
    if (st[s].empty) {
      if (st[s].has_point) {
        if (t.kind == STATE_RATE) {
          double pmid = PI[s] * smkov::math::exp(LS[s] - 0.5 * sc.ptotal[s]);
          c = h * pmid * eval_point(t.point, b, n);
        } else if (t.kind == TRANSITION_LUMP) {
          c = PV[s] * sc.ph[t.exit] * sc.ptf[s] * eval_point(t.point, b, n);
        } else if (t.kind == SCHEDULED) {
          if (t.ev_idx[b] == n)
            c = PV[s] * eval_point(t.point, b, n);
        } else if (t.dur_trig[b] == n) {
          c = PV[s] * eval_point(t.value, b, n);
        }
      }
      return c;
    }
    if (t.kind == STATE_RATE) {
      double acc = 0.0;
      if (has_dens) {
        double* mf = &sc.mf[static_cast<size_t>(s) * Wt];
        const bool kconst = st[s].kconst;
        if (!st[s].exits.empty() && !sc.mf_done[s]) {
          const double* tot = &sc.total[static_cast<size_t>(s) * Wt];
          const double* em = &sc.em[static_cast<size_t>(s) * Wt];
          if (kconst) {
            mf[0] = half_survival(tot[0], em[0]);
          } else if (st[s].tconst && !st[s].scalar) {
            const int mcur = sc.tconst_mf_hi[s];
            if (hi > mcur) {
              half_survival_terms(tot + mcur, em + mcur, mf + mcur, hi - mcur);
              sc.tconst_mf_hi[s] = hi;
            }
            if (tail_nz && !sc.tconst_mf_tail[s]) {
              mf[tl] = half_survival(tot[tl], em[tl]);
              sc.tconst_mf_tail[s] = 1;
            }
          } else {
            if (hi > lo)
              half_survival_terms(tot + lo, em + lo, mf + lo, hi - lo);
            if (tail_nz)
              mf[tl] = half_survival(tot[tl], em[tl]);
          }
          sc.mf_done[s] = 1;
        }
        if (t.grid_kconst) {
          if (!sc.mid_done[s]) {
            double m = 0.0;
            if (st[s].exits.empty() || kconst) {
              SM_SIMD_SUM(m)
              for (int k = lo; k < hi; ++k)
                m += Ds[k];
              if (tail_nz)
                m += Ds[tl];
              if (kconst)
                m *= mf[0];
            } else {
              m = dot2_range(Ds, mf, lo, hi);
              if (tail_nz)
                m += Ds[tl] * mf[tl];
            }
            sc.mid_sum[s] = m;
            sc.mid_done[s] = 1;
          }
          acc = sc.mid_sum[s] * eval(t.grid, b, n, 0, false);
        } else {
          const double* pay = payment_row(t.grid, b, n, A, sc);
          if (st[s].exits.empty() || kconst) {
            acc = dot2_range(Ds, pay, lo, hi);
            if (tail_nz)
              acc += Ds[tl] * pay[tl];
            if (kconst)
              acc *= mf[0];
          } else {
            acc = dot3_range(Ds, mf, pay, lo, hi);
            if (tail_nz)
              acc += (Ds[tl] * mf[tl]) * pay[tl];
          }
        }
      }
      c = h * acc;
      if (st[s].has_point) {
        double pmid = PI[s] * smkov::math::exp(LS[s] - 0.5 * sc.ptotal[s]);
        c += h * pmid * eval_point(t.point, b, n);
      }
      if (st[s].incoming)
        c += 0.5 * h * sc.surv_in[s] * eval_point(t.inflow, b, n);
    } else if (t.kind == TRANSITION_LUMP) {
      const int e = t.exit;
      if (has_dens) {
        if (t.grid_kconst) {
          c = sc.exit_sum[e] * eval(t.grid, b, n, 0, false);
        } else {
          const double* dh = &sc.dh[static_cast<size_t>(e) * Wt];
          const double* tf = &sc.tf[static_cast<size_t>(s) * Wt];
          const double* pay = payment_row(t.grid, b, n, A, sc);
          if (st[s].kconst) {
            const double scale = dh[0] * tf[0];
            double acc = dot2_scaled_range(Ds, scale, pay, lo, hi);
            if (tail_nz)
              acc += (Ds[tl] * scale) * pay[tl];
            c = acc;
          } else {
            double acc = dot4_range(Ds, dh, tf, pay, lo, hi);
            if (tail_nz)
              acc += Ds[tl] * dh[tl] * tf[tl] * pay[tl];
            c = acc;
          }
        }
      }
      if (st[s].has_point)
        c += PV[s] * sc.ph[e] * sc.ptf[s] * eval_point(t.point, b, n);
      if (st[s].incoming)
        c += sc.chained[e] * eval_point(t.chain, b, n);
    } else if (t.kind == SCHEDULED) {
      if (t.ev_idx[b] == n) {
        if (has_dens) {
          const double* pay = payment_row(t.grid, b, n, A, sc);
          double acc = dot2_range(Ds, pay, lo, hi);
          if (tail_nz)
            acc += Ds[tl] * pay[tl];
          c = acc;
        }
        if (st[s].has_point)
          c += PV[s] * eval_point(t.point, b, n);
      }
    } else {  // DURATION
      int cell = t.dur_cell[b];
      bool dens_on = has_dens && cell >= lo && cell < hi;
      bool point_on = st[s].has_point && t.dur_trig[b] == n;
      if (dens_on || point_on) {
        double pay = eval_point(t.value, b, n);
        if (dens_on)
          c = Ds[cell] * pay;
        if (point_on)
          c += PV[s] * pay;
      }
    }
    return c;
  }

  SM_INLINE void step_advance(int slot, Scratch& sc) {
    double* D = &dens[static_cast<size_t>(slot) * dens_stride];
    double* PV = &pval[static_cast<size_t>(slot) * state_stride];
    double* PI = &pinit[static_cast<size_t>(slot) * state_stride];
    double* LS = &logS[static_cast<size_t>(slot) * state_stride];
    int* AL = &act_lo[static_cast<size_t>(slot) * state_stride];
    int* AH = &act_hi[static_cast<size_t>(slot) * state_stride];
    char* AT = &act_tail[static_cast<size_t>(slot) * state_stride];
    const int tl = Wt - 1;

    // 4. advance point masses
    for (int s = 0; s < S; ++s) {
      if (!st[s].has_point)
        continue;
      LS[s] -= sc.ptotal[s];
      PV[s] = PI[s] * smkov::math::exp(LS[s]);
    }

    // 5. advance densities: survive, shift one cell, inject inflow
    auto survive_shift_range = [](double* Ds, const double* em, int lo, int hi, bool kconst)
#if SM_HAVE_SIMD
        __attribute__((always_inline))
#endif
    {
      int k = hi;
      if (kconst) {
        const double em0 = em[0];
#if SM_HAVE_SIMD
        typedef smkov::simd::pack<4> P;
        const P zero(0.0);
        const P emv(em0);
        for (; k - lo >= 4; k -= 4) {
          const int j = k - 4;
          const P d = P::load(Ds + j);
          const P s = d + d * emv;
          smkov::simd::select(s < zero, zero, s).store(Ds + j + 1);
        }
#endif
        for (; k > lo; --k) {
          const int j = k - 1;
          Ds[j + 1] = survive_em(Ds[j], em0);
        }
        return;
      }
#if SM_HAVE_SIMD
      typedef smkov::simd::pack<4> P;
      const P zero(0.0);
      for (; k - lo >= 4; k -= 4) {
        const int j = k - 4;
        const P d = P::load(Ds + j);
        const P s = d + d * P::load(em + j);
        smkov::simd::select(s < zero, zero, s).store(Ds + j + 1);
      }
#endif
      for (; k > lo; --k) {
        const int j = k - 1;
        Ds[j + 1] = survive_em(Ds[j], em[j]);
      }
    };
    for (int s = 0; s < S; ++s) {
      double* Ds = D + static_cast<size_t>(s) * Wt;
      const bool none = st[s].exits.empty();
      const bool kconst = st[s].kconst;
      const double* em = &sc.em[static_cast<size_t>(s) * Wt];
      if (st[s].empty)
        continue;
      if (st[s].scalar) {
        Ds[0] = (none ? Ds[0] : survive_em(Ds[0], em[0])) + sc.next0[s] + sc.next1[s];
        continue;
      }
      const int lo = AL[s];
      const int hi = AH[s];
      const bool tail_nz = has_tail && AT[s] != 0;
      const bool has_dens = (hi > lo) || tail_nz;
      const double n0 = sc.next0[s];
      const double n1 = sc.next1[s];
      if (Wt == 1) {
        Ds[0] = (has_dens ? (none ? Ds[0] : survive_em(Ds[0], em[0])) : 0.0) + n0 + n1;
        AL[s] = 0;
        AH[s] = (Ds[0] != 0.0) ? 1 : 0;
        AT[s] = 0;
        continue;
      }
      int nlo = 0;
      int nhi = 0;
      bool ntail = false;
      if (has_dens) {
        const double tail_sur =
            tail_nz ? (none ? Ds[tl] : survive_em(Ds[tl], em[kconst ? 0 : tl])) : 0.0;
        if (hi >= Wt - 1) {
          const double s_last =
              has_tail
                  ? tail_sur
                  : (hi == Wt ? (none ? Ds[Wt - 1]
                                      : survive_em(Ds[Wt - 1], em[kconst ? 0 : Wt - 1]))
                              : 0.0);
          const double s_prev =
              (lo <= Wt - 2)
                  ? (none ? Ds[Wt - 2] : survive_em(Ds[Wt - 2], em[kconst ? 0 : Wt - 2]))
                  : 0.0;
          const double last = s_last + s_prev;
          const int m_end = Wt - 2;
          if (m_end > lo) {
            if (none)
              std::memmove(Ds + lo + 1, Ds + lo, sizeof(double) * (m_end - lo));
            else
              survive_shift_range(Ds, em, lo, m_end, kconst);
            Ds[lo] = 0.0;
          } else if (lo < hi) {
            Ds[lo] = 0.0;
          }
          Ds[Wt - 1] = last;
          if (has_tail) {
            ntail = (last != 0.0);
            nlo = (m_end > lo) ? (lo + 1) : 0;
            nhi = (m_end > lo) ? (m_end + 1) : 0;
          } else {
            nlo = (m_end > lo) ? (lo + 1) : (Wt - 1);
            nhi = Wt;
          }
        } else {
          if (has_tail) {
            Ds[tl] = tail_sur;
            ntail = (tail_sur != 0.0);
          }
          if (hi > lo) {
            if (none)
              std::memmove(Ds + lo + 1, Ds + lo, sizeof(double) * (hi - lo));
            else
              survive_shift_range(Ds, em, lo, hi, kconst);
            Ds[lo] = 0.0;
            nlo = lo + 1;
            nhi = hi + 1;
          }
        }
      }
      Ds[0] = n0;
      Ds[1] += n1;
      if (n0 != 0.0) {
        if (nhi == nlo) {
          nlo = 0;
          nhi = 1;
        } else
          nlo = 0;
      }
      if (n1 != 0.0) {
        if (has_tail && Kr == 1) {
          ntail = (Ds[1] != 0.0);
        } else {
          if (nhi == nlo) {
            nlo = 1;
            nhi = 2;
          } else {
            if (1 < nlo)
              nlo = 1;
            if (2 > nhi)
              nhi = 2;
          }
        }
      }
      while (nlo < nhi && Ds[nlo] == 0.0)
        ++nlo;
      while (nhi > nlo && Ds[nhi - 1] == 0.0)
        --nhi;
      if (nlo == nhi)
        nlo = nhi = 0;
      AL[s] = nlo;
      AH[s] = nhi;
      AT[s] = ntail ? 1 : 0;
    }
  }

  SM_INLINE void step(int b, int slot, int n, Scratch& sc) {
    step_hazards_and_transfers(b, slot, n, sc);
    if (!tasks.empty()) {
      for (size_t i = 0; i < tasks.size(); ++i)
        sc.task_c[i] = eval_task(i, b, slot, n, sc);
      smkov::detail::fold_views(
          *this, [&](int task) { return sc.task_c[task]; },
          [&](const Expr& weight) { return eval_point(weight, b, n); }, sc.att_c.data(),
          sc.acc_stream, sc.acc_term);
    }
    step_advance(slot, sc);
  }

  // One Scratch per thread, kept between calls.
  void ensure_scratch(int threads) {
    if (static_cast<int>(scratch.size()) >= threads)
      return;
    const size_t old = scratch.size();
    scratch.resize(threads);
    for (size_t i = old; i < scratch.size(); ++i)
      init_scratch(scratch[i]);
  }

  // The generic kernel's state for `threads` slots of a whole-horizon solve.
  void ensure_generic(int threads) {
    ensure_scratch(threads);
    const size_t slots = static_cast<size_t>(threads);
    if (dens.size() >= slots * dens_stride)
      return;
    dens.assign(slots * dens_stride, 0.0);
    pinit.assign(slots * state_stride, 0.0);
    logS.assign(slots * state_stride, 0.0);
    pval = pinit;
    act_lo.assign(slots * state_stride, 0);
    act_hi.assign(slots * state_stride, 0);
    act_tail.assign(slots * state_stride, 0);
  }

  // Step-major: advance every individual over steps [n_from, n_to).
  // Returns false if a compiled function threw a C++ exception.
  bool run(int n_from, int n_to, int threads) {
    if (threads < 1)
      threads = 1;
    const int team = std::max(1, std::min(threads, B));
    ensure_scratch(team);
    std::atomic<int> failed{0};
    smkov::threading::for_static(
        team, B, [this, n_from, n_to, &failed](int tid, int b_beg, int b_end) {
          Scratch& sc = scratch[tid];
          for (int b = b_beg; b < b_end; ++b) {
            sc.acc_stream = stream.data() + static_cast<size_t>(b) * n_stream;
            sc.acc_term = terminal.data() + static_cast<size_t>(b) * n_terminal;
            reset_tconst(sc);
            try {
              const int n_lim = has_stop_step ? std::min(n_to, stop_step[b]) : n_to;
              for (int n = n_from; n < n_lim; ++n)
                step(b, b, n, sc);
            } catch (...) {
              failed.store(1, std::memory_order_relaxed);
            }
          }
        });
    return failed.load(std::memory_order_relaxed) == 0;
  }

  // Probability outputs of individual b at recording time r (0 = start).
  SM_INLINE void record(int b, int slot, int r) {
    if (rec_mask == 0)
      return;
    const double* D = &dens[static_cast<size_t>(slot) * dens_stride];
    const double* PV = &pval[static_cast<size_t>(slot) * state_stride];
    const size_t T = static_cast<size_t>(R) + 1;
    for (int s = 0; s < S; ++s) {
      const double* Ds = D + static_cast<size_t>(s) * Wt;
      const size_t at = static_cast<size_t>(r) + T * (b + static_cast<size_t>(B) * s);
      if (rec_mask & 3) {
        double v = 0.0;
        if (st[s].empty)
          v = 0.0;
        else if (st[s].scalar)
          v = Ds[0];
        else
          for (int k = 0; k < Wt; ++k)
            v += Ds[k];
        if (rec_mask & 2)
          rec_ptr[1][at] = v;
        if (rec_mask & 1)
          rec_ptr[0][at] = st[s].has_point ? v + PV[s] : v;
      }
      if (rec_mask & 4)
        rec_ptr[2][at] = PV[s];
      if (rec_mask & 8)
        rec_ptr[3][at] = has_tail ? Ds[Wt - 1] : 0.0;
      if (rec_mask & 16) {
        const size_t stride = T * B * S;
        for (int k = 0; k < Kr; ++k)
          rec_ptr[4][at + stride * k] = Ds[k];
      }
    }
  }

  // Convenience entry point for fallback callers (e.g., volterra.h).
  void solve_one(int b, int slot) {
    solve_one_impl(b, slot);
  }

  // Reset state buffers for individual `b` into thread-local slot `slot`.
  SM_INLINE void init_slot_state(int b, int slot, Scratch& sc) {
    double* D = &dens[static_cast<size_t>(slot) * dens_stride];
    double* PV = &pval[static_cast<size_t>(slot) * state_stride];
    double* PI = &pinit[static_cast<size_t>(slot) * state_stride];
    double* LS = &logS[static_cast<size_t>(slot) * state_stride];
    int* AL = &act_lo[static_cast<size_t>(slot) * state_stride];
    int* AH = &act_hi[static_cast<size_t>(slot) * state_stride];
    char* AT = &act_tail[static_cast<size_t>(slot) * state_stride];
    // Zero only active density buffers: empty states never touch D, and scalar
    // (Markov/absorbing) states store their total mass in cell 0 only.
    for (int s = 0; s < S; ++s) {
      if (!st[s].empty) {
        if (st[s].scalar)
          D[static_cast<size_t>(s) * Wt] = 0.0;
        else
          std::fill_n(D + static_cast<size_t>(s) * Wt, Wt, 0.0);
      }
      PI[s] = PV[s] = init0[static_cast<size_t>(b) * S + s];
      LS[s] = 0.0;
      AL[s] = 0;
      AH[s] = 0;
      AT[s] = 0;
    }
    reset_tconst(sc);
  }

  SM_INLINE void flush_stream_row(int b, int r_idx, double* buf) {
    double* dst = stream_rec.data() + (static_cast<size_t>(b) * R + r_idx) * n_stream;
    for (int j = 0; j < n_stream; ++j) {
      dst[j] = buf[j];
      buf[j] = 0.0;
    }
  }

  // Solve individual b over the whole horizon in state slot `slot`.
  void solve_one_impl(int b, int slot) {
    Scratch& sc = scratch[slot];
    init_slot_state(b, slot, sc);
    sc.acc_stream = sc.stream_buf.data();
    sc.acc_term = sc.term_buf.data();
    std::fill(sc.stream_buf.begin(), sc.stream_buf.end(), 0.0);
    std::fill(sc.term_buf.begin(), sc.term_buf.end(), 0.0);
    record(b, slot, 0);
    const int n_stop = has_stop_step ? stop_step[b] : N;
    const size_t n_tasks = tasks.size();
    for (int n = 0; n < n_stop; ++n) {
      step_hazards_and_transfers(b, slot, n, sc);
      if (n_tasks > 0) {
        for (size_t i = 0; i < n_tasks; ++i)
          sc.task_c[i] = eval_task(i, b, slot, n, sc);
        smkov::detail::fold_views(
            *this, [&](int task) { return sc.task_c[task]; },
            [&](const Expr& weight) { return eval_point(weight, b, n); }, sc.att_c.data(),
            sc.acc_stream, sc.acc_term);
      }
      step_advance(slot, sc);
      if ((n + 1) % rec_every == 0) {
        const int r = (n + 1) / rec_every;
        record(b, slot, r);
        flush_stream_row(b, r - 1, sc.stream_buf.data());
      }
    }
    if (n_stream > 0 && (n_stop % rec_every) != 0)
      flush_stream_row(b, n_stop / rec_every, sc.stream_buf.data());
    const int r_full = n_stop / rec_every;
    if (rec_mask != 0 && r_full < R) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const size_t T = static_cast<size_t>(R) + 1;
      for (int r = r_full + 1; r <= R; ++r) {
        for (int s = 0; s < S; ++s) {
          const size_t at = r + T * (static_cast<size_t>(b) + static_cast<size_t>(B) * s);
          if (rec_mask & 1)
            rec_ptr[0][at] = qnan;
          if (rec_mask & 2)
            rec_ptr[1][at] = qnan;
          if (rec_mask & 4)
            rec_ptr[2][at] = qnan;
          if (rec_mask & 8)
            rec_ptr[3][at] = qnan;
          if (rec_mask & 16) {
            const size_t stride = T * B * S;
            for (int k = 0; k < Kr; ++k)
              rec_ptr[4][at + stride * k] = qnan;
          }
        }
      }
    }
    double* te = terminal.data() + static_cast<size_t>(b) * n_terminal;
    for (int j = 0; j < n_terminal; ++j)
      te[j] = sc.term_buf[j];
  }

  // Copy recorded probabilities of members[0] to members[1..count-1].
  void copy_prob_outputs(const int* members, int count) const {
    if (rec_mask == 0 || count <= 1)
      return;
    const size_t times = static_cast<size_t>(R) + 1;
    const size_t state_stride = times * static_cast<size_t>(B);
    for (int type = 0; type < 5; ++type) {
      if ((rec_mask & (1 << type)) == 0)
        continue;
      const size_t slices =
          static_cast<size_t>(S) * static_cast<size_t>(type == 4 ? Kr : 1);
      for (size_t slice = 0; slice < slices; ++slice) {
        double* base = rec_ptr[type] + slice * state_stride;
        const double* first = base + times * static_cast<size_t>(members[0]);
        for (int m = 1; m < count; ++m)
          std::memcpy(base + times * static_cast<size_t>(members[m]), first,
                      times * sizeof(double));
      }
    }
  }

  // Solve a group of individuals who share all state transitions and initial
  // masses: advance densities once per step and evaluate only member-varying
  // cashflows and views per member.
  void solve_group_shared_impl(const int* members, int count, int slot) {
    if (count <= 0)
      return;
    if (count == 1) {
      solve_one_impl(members[0], slot);
      return;
    }
    const int b0 = members[0];
    Scratch& sc = scratch[slot];
    init_slot_state(b0, slot, sc);
    const size_t n_tasks = tasks.size();
    std::vector<char> task_shared(n_tasks, 0);
    for (size_t i = 0; i < n_tasks; ++i) {
      if (i < task_b_free.size() && task_b_free[i]) {
        bool same = true;
        const Task& t = tasks[i];
        for (const std::vector<int>* vec : {&t.ev_idx, &t.dur_cell, &t.dur_trig}) {
          if (vec->empty())
            continue;
          const int v0 = (*vec)[b0];
          for (int m = 1; m < count; ++m) {
            if ((*vec)[members[m]] != v0) {
              same = false;
              break;
            }
          }
          if (!same)
            break;
        }
        task_shared[i] = same ? 1 : 0;
      }
    }
    std::vector<double> g_stream(static_cast<size_t>(count) * n_stream, 0.0);
    std::vector<double> g_term(static_cast<size_t>(count) * n_terminal, 0.0);
    record(b0, slot, 0);
    for (int n = 0; n < N; ++n) {
      step_hazards_and_transfers(b0, slot, n, sc);
      if (n_tasks > 0) {
        for (size_t i = 0; i < n_tasks; ++i) {
          if (task_shared[i])
            sc.task_c[i] = eval_task(i, b0, slot, n, sc);
        }
        for (int m = 0; m < count; ++m) {
          const int bm = members[m];
          for (size_t i = 0; i < n_tasks; ++i) {
            if (!task_shared[i])
              sc.task_c[i] = eval_task(i, bm, slot, n, sc);
          }
          double* st_m = n_stream > 0 ? g_stream.data() + static_cast<size_t>(m) * n_stream
                                      : nullptr;
          double* te_m = n_terminal > 0 ? g_term.data() + static_cast<size_t>(m) * n_terminal
                                        : nullptr;
          smkov::detail::fold_views(
              *this, [&](int task) { return sc.task_c[task]; },
              [&](const Expr& weight) { return eval_point(weight, bm, n); }, sc.att_c.data(), st_m,
              te_m);
        }
      }
      step_advance(slot, sc);
      if ((n + 1) % rec_every == 0) {
        const int r = (n + 1) / rec_every;
        record(b0, slot, r);
        if (n_stream > 0) {
          for (int m = 0; m < count; ++m)
            flush_stream_row(members[m], r - 1, g_stream.data() + static_cast<size_t>(m) * n_stream);
        }
      }
    }
    copy_prob_outputs(members, count);
    if (n_terminal > 0) {
      for (int m = 0; m < count; ++m) {
        double* te = terminal.data() + static_cast<size_t>(members[m]) * n_terminal;
        const double* src = g_term.data() + static_cast<size_t>(m) * n_terminal;
        for (int j = 0; j < n_terminal; ++j)
          te[j] = src[j];
      }
    }
  }

  // ---- whole-horizon shared-state metadata ---------------------------------
  std::vector<unsigned char> task_b_free;
  bool weights_b_free = false;
  bool shared_states = false;
  std::vector<int> members;

  void prepare_shared_flags() {
    task_b_free.clear();
    task_b_free.reserve(tasks.size());
    for (const Task& t : tasks) {
      task_b_free.push_back(expr_shared(t.grid) && expr_shared(t.point) && expr_shared(t.inflow) &&
                            expr_shared(t.chain) && expr_shared(t.value));
    }
    weights_b_free = true;
    for (const Att& a : atts)
      weights_b_free = weights_b_free && expr_shared(a.weight);
    for (const ViewDef& v : views)
      weights_b_free = weights_b_free && expr_shared(v.w_mid) && expr_shared(v.w_left);
    find_shared_states();
    if (has_stop_step || (N % rec_every) != 0)
      shared_states = false;
  }

  // Individual-major: solve individuals [b_from, b_to) over the whole horizon.
  bool run_whole(int b_from, int b_to, int threads, bool group);

  static bool factor_shared(const Factor& f) {
    if (f.fn)
      return f.nx == 0 && f.t.sb == 0 && f.d.sb == 0;
    return f.sb == 0;
  }
  bool expr_shared(const Expr& e) const {
    for (const auto& term : e.terms)
      for (const Factor& f : term)
        if (!factor_shared(f))
          return false;
    return true;
  }
  void find_shared_states() {
    bool ok = true;
    for (const ExitDef& x : exits)
      ok = ok && expr_shared(x.grid) && expr_shared(x.point);
    for (int b = 1; ok && b < B; ++b)
      ok = std::memcmp(&init0[static_cast<size_t>(b) * S], init0.data(), sizeof(double) * S) == 0;
    shared_states = ok;
  }
};

}  // namespace engine
}  // namespace smkov

namespace smkov {
namespace engine {

// The unified CPU kernel is compiled for the baseline instruction set and, on
// x86-64, a second time with AVX2 + FMA and full inlining (flatten) of the hot
// step primitives (`step_hazards_and_transfers`, `eval_task`, `step_advance`,
// survival and dot loops).
using UnifiedSolveFn = int (*)(Solver&, const int*, int, int);

SM_INLINE int unified_kernel_body(Solver& s, const int* members, int count, int slot) {
  try {
    if (count > 1) {
      s.solve_group_shared_impl(members, count, slot);
    } else if (count == 1) {
      s.solve_one_impl(members[0], slot);
    }
  } catch (...) {
    return 1;
  }
  return 0;
}

SM_FLATTEN inline int unified_kernel_base(Solver& s, const int* members, int count, int slot) {
  return unified_kernel_body(s, members, count, slot);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline int unified_kernel_avx2(
    Solver& s, const int* members, int count, int slot) {
  return unified_kernel_body(s, members, count, slot);
}
#endif

inline UnifiedSolveFn unified_kernel_fn() {
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma())
    return &unified_kernel_avx2;
#endif
  return &unified_kernel_base;
}

// The caller has already established that the states are shared.
inline bool group_shares_outputs(const Solver& s, const int* members, int count) {
  if (!s.weights_b_free)
    return false;
  for (size_t task = 0; task < s.tasks.size(); ++task) {
    if (s.task_b_free[task] == 0)
      return false;
    const Task& t = s.tasks[task];
    for (const std::vector<int>* values : {&t.ev_idx, &t.dur_cell, &t.dur_trig}) {
      if (values->empty())
        continue;
      const int first = (*values)[members[0]];
      for (int member = 1; member < count; ++member) {
        if ((*values)[members[member]] != first)
          return false;
      }
    }
  }
  return true;
}

inline void copy_group_outputs(Solver& s, const int* members, int count) {
  s.copy_prob_outputs(members, count);
  const auto copy_columns = [&](double* values, std::size_t rows) {
    const double* first = values + rows * static_cast<std::size_t>(members[0]);
    for (int member = 1; member < count; ++member) {
      std::memcpy(values + rows * static_cast<std::size_t>(members[member]), first,
                  rows * sizeof(double));
    }
  };
  if (s.n_stream > 0)
    copy_columns(s.stream_rec.data(), static_cast<std::size_t>(s.R) * s.n_stream);
  if (s.n_terminal > 0)
    copy_columns(s.terminal.data(), static_cast<std::size_t>(s.n_terminal));
}

inline bool Solver::run_whole(int b_from, int b_to, int threads, bool group) {
  if (threads < 1)
    threads = 1;
  if (threads > n_slots)
    threads = n_slots;
  ensure_generic(threads);
  if (static_cast<int>(members.size()) != B) {
    members.resize(B);
    for (int b = 0; b < B; ++b)
      members[b] = b;
  }
  const UnifiedSolveFn kernel = unified_kernel_fn();
  const int n = b_to - b_from;
  const int groups = group ? std::min(threads, n) : n;
  const bool copy_shared = group && n > 1 && group_shares_outputs(*this, members.data() + b_from, n);
  const auto solve_group = [&](int first, int last, int slot) {
    const int count = last - first;
    const int* group_members = members.data() + first;
    const bool copy = copy_shared && count > 1;
    if (kernel(*this, group_members, copy ? 1 : count, slot) != 0)
      return false;
    if (copy)
      copy_group_outputs(*this, group_members, count);
    return true;
  };
  const int team = std::max(1, std::min(threads, groups));
  if (team <= 1) {
    for (int g = 0; g < groups; ++g) {
      const int first = b_from + static_cast<int>(static_cast<long long>(n) * g / groups);
      const int last = b_from + static_cast<int>(static_cast<long long>(n) * (g + 1) / groups);
      if (last > first && !solve_group(first, last, 0))
        return false;
    }
    return true;
  }
  const int chunk = group ? 1 : std::max(1, std::min(16, groups / (team * 4)));
  std::atomic<int> failed_atomic{0};
  smkov::threading::for_dynamic(team, groups, chunk, [&](int slot, int g) {
    const int first = b_from + static_cast<int>(static_cast<long long>(n) * g / groups);
    const int last = b_from + static_cast<int>(static_cast<long long>(n) * (g + 1) / groups);
    if (last > first && !solve_group(first, last, slot))
      failed_atomic.store(1, std::memory_order_relaxed);
  });
  return failed_atomic.load(std::memory_order_relaxed) == 0;
}

}  // namespace engine
}  // namespace smkov

namespace smkov {

using engine::Solver;

// Step-major mode: advance every individual over steps [n_from, n_to). With
// per-step buffers (n_dyn of them, each at least B * (active cells + tail)
// values) the call advances one step. `interrupt()` is called on the calling
// thread between chunks of steps; it may throw to stop the solve.
template <class Interrupt>
void run_steps(Solver& s, int n_from, int n_to, const double* const* dyn,
               const std::size_t* dyn_len, int n_dyn, int threads, Interrupt&& interrupt) {
  if (n_from < 0 || n_to < n_from || n_to > s.N)
    fail("internal: step range out of bounds");
  if (n_dyn != static_cast<int>(s.dyn.size()))
    fail("internal: wrong number of per-step buffers");
  if (n_dyn > 0) {
    if (n_to != n_from + 1)
      fail("internal: per-step buffers need single steps");
    const std::size_t need =
        static_cast<std::size_t>(s.B) * (std::min(n_from + 1, s.Kr) + (s.has_tail ? 1 : 0));
    for (int i = 0; i < n_dyn; ++i) {
      if (dyn[i] == nullptr || dyn_len[i] < need)
        fail("internal: per-step buffer too short");
      s.dyn[i] = dyn[i];
    }
    s.dyn_cols = std::min(n_from + 1, s.Kr) + (s.has_tail ? 1 : 0);
  }
  if (s.whole)
    fail("internal: solver is in whole-horizon mode");
  if (threads < 1)
    threads = 1;
  // Advance in chunks so long solves stay interruptible.
  const int chunk = 16;
  for (int n = n_from; n < n_to; n += chunk) {
    if (!s.run(n, std::min(n_to, n + chunk), threads)) {
      fail("A compiled intensity or payment function threw a C++ exception.");
    }
    interrupt();
  }
}

// Whole-horizon mode: solve every individual of the batch over all steps with
// the unified compiled CPU engine. Individuals are processed in blocks so long
// solves stay interruptible: `interrupt()` runs on the calling thread after
// each block, whose size adapts so that a block takes roughly a fifth of a second.
template <class Interrupt>
double solve_whole(Solver& s, int threads, Interrupt&& interrupt, bool allow_group = true) {
  if (!s.whole)
    fail("internal: solver is not in whole-horizon mode");
  if (threads < 1)
    threads = 1;
  const bool regular_grid = !s.has_stop_step && (s.N % s.rec_every) == 0;
  const bool group = allow_group && s.shared_states && regular_grid && s.B > 1;
  // Parallel-in-time SIMD prefix scan for pure point-mass / competing-risk
  // models when individuals alone do not saturate the available threads.
  if (regular_grid && smkov::time_scan::eligible(s, threads)) {
    const double t0 = smkov::detail::wall_time();
    smkov::time_scan::solve_point_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // General Markov parallel-in-time associative SxS block-matrix prefix scan
  // for cyclic / multi-stage Markov models with small B < threads and long N.
  if (regular_grid && smkov::time_scan::markov_eligible(s, threads)) {
    const double t0 = smkov::detail::wall_time();
    smkov::time_scan::solve_markov_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // Exact O(N log^2 N) divide-and-conquer FFT Volterra solver for
  // time-homogeneous semi-Markov models (cyclic or acyclic).
  if (regular_grid && smkov::fft_volterra::eligible(s)) {
    const double t0 = smkov::detail::wall_time();
    smkov::fft_volterra::solve_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // Data-driven SoA SIMD Markov solver for arbitrary state count S.
  if (regular_grid && smkov::markov_soa::eligible(s)) {
    const double t0 = smkov::detail::wall_time();
    smkov::markov_soa::solve_parallel(s, threads, interrupt);
    return smkov::detail::wall_time() - t0;
  }
  // Register-resident SIMD characteristic sweep for acyclic duration-density models.
  if (regular_grid && !group) {
    const auto ctopo = smkov::cohort_cpu::detect(s);
    if (ctopo.eligible) {
      const double t0 = smkov::detail::wall_time();
      smkov::cohort_cpu::solve_cohort_parallel(s, ctopo, threads, interrupt);
      return smkov::detail::wall_time() - t0;
    }
  }
  const long long unit = static_cast<long long>(threads);
  long long block = unit;
  const double cells = static_cast<double>(s.Kr);
  if (!group && static_cast<double>(s.B) * s.N * (cells + 1.0) <= 2e7)
    block = s.B;
  const double start = smkov::detail::wall_time();
  for (int b = 0; b < s.B;) {
    const int end = static_cast<int>(std::min<long long>(s.B, static_cast<long long>(b) + block));
    const double t0 = smkov::detail::wall_time();
    if (!s.run_whole(b, end, threads, group)) {
      fail("A compiled intensity or payment function threw a C++ exception.");
    }
    const double dt = smkov::detail::wall_time() - t0;
    const double per = dt / (end - b);
    b = end;
    double want = per > 0 ? 0.2 / per : 1e9;
    if (!group && want > 4.0 * block)
      want = 4.0 * block + 64.0 * unit;
    block = static_cast<long long>(std::max<double>(unit, std::min(want, 1e9)));
    interrupt();
  }
  return smkov::detail::wall_time() - start;
}

}  // namespace smkov

namespace smkov {

// ---- results, in column-major layout (R, Fortran, NumPy order "F") -----------

// Recorded probabilities of a whole-horizon solve, type as in probability():
// a (time, individual, state[, cell]) array of (R + 1) x B x S [x Kr] values.
inline const std::vector<double>& recorded(const Solver& s, int type) {
  if (type < 0 || type > 4 || !s.whole || !(s.rec_mask & (1 << type)))
    fail("internal: probability output was not recorded");
  return s.rec[type];
}

// All streamed cashflow leaves in one sequential pass over s.stream_rec:
// outs[j] receives leaf j as an R x B column-major matrix.
// Individuals are split across `threads` workers when the leaves are large, so
// the page faults of freshly allocated output matrices are taken in parallel.
inline void stream_all(const Solver& s, double* const* outs, int threads = 1) {
  const int R = s.R;
  const int B = s.B;
  const int J = s.n_stream;
  if (J == 0 || B == 0 || R == 0)
    return;
  if (s.stream_rec.size() < static_cast<std::size_t>(B) * R * J)
    fail("internal: streamed cashflows were not recorded");
  const std::size_t col_len = static_cast<std::size_t>(R);
  const int team = threading::memory_team(threads, col_len * B * J);
  threading::for_static(team, B, [&](int, int b_begin, int b_end) {
    if (J == 1) {
      std::memcpy(outs[0] + col_len * b_begin, s.stream_rec.data() + col_len * b_begin,
                  col_len * (b_end - b_begin) * sizeof(double));
      return;
    }
    for (int b = b_begin; b < b_end; ++b) {
      const double* src = s.stream_rec.data() + static_cast<std::size_t>(b) * R * J;
      const std::size_t col = col_len * b;
      for (int r = 0; r < R; ++r) {
        const double* row = src + static_cast<std::size_t>(r) * J;
        for (int j = 0; j < J; ++j)
          outs[j][col + r] = row[j];
      }
    }
  });
}

namespace detail {

// Whether data[0..n) is all finite: NaN and +-Inf are the only doubles whose
// exponent bits are all set, so the largest exponent field seen tells. The
// scan reads bits only: floating-point arithmetic on subnormal values, which
// probabilities of unlikely states often are, costs a slow microcode assist
// per value on x86-64. It has no branch per value and cannot overflow; four
// independent maxima keep it limited by memory.
inline bool all_finite_serial(const double* data, std::size_t n) {
  constexpr std::uint64_t kExponent = 0x7FF0000000000000ULL;
  const auto exponent = [&](std::size_t i) {
    std::uint64_t bits;
    std::memcpy(&bits, data + i, sizeof bits);
    return bits & kExponent;
  };
  std::uint64_t max0 = 0;
  std::uint64_t max1 = 0;
  std::uint64_t max2 = 0;
  std::uint64_t max3 = 0;
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    max0 = std::max(max0, exponent(i));
    max1 = std::max(max1, exponent(i + 1));
    max2 = std::max(max2, exponent(i + 2));
    max3 = std::max(max3, exponent(i + 3));
  }
  for (; i < n; ++i)
    max0 = std::max(max0, exponent(i));
  return std::max(std::max(max0, max1), std::max(max2, max3)) != kExponent;
}

}  // namespace detail

// Whether every value in data[0..n) is finite, scanned by up to `threads`
// workers when n is large.
inline bool all_finite(const double* data, std::size_t n, int threads = 1) {
  const int team = threading::memory_team(threads, n);
  if (team <= 1)
    return detail::all_finite_serial(data, n);
  std::atomic<bool> finite{true};
  threading::for_static(team, n, [&](int, std::size_t begin, std::size_t end) {
    if (!detail::all_finite_serial(data + begin, end - begin))
      finite.store(false, std::memory_order_relaxed);
  });
  return finite.load(std::memory_order_relaxed);
}

// Step-major mode, current step. type: 0 state occupancy, 1 density marginal
// (incl. tail), 2 point values, 3 tail mass (each a B x S matrix), 4 regular
// density (a B x S x Kr array).
inline void probability(const Solver& s, int type, double* out) {
  if (s.whole)
    fail("internal: use the recorded probabilities in whole-horizon mode");
  const int B = s.B;
  const int S = s.S;
  const int Wt = s.Wt;
  const int Kreg = s.has_tail ? Wt - 1 : Wt;
  if (type == 4) {
    for (int b = 0; b < B; ++b)
      for (int st = 0; st < S; ++st)
        for (int k = 0; k < Kreg; ++k)
          out[b + static_cast<std::size_t>(B) * (st + static_cast<std::size_t>(S) * k)] =
              s.dens[(static_cast<size_t>(b) * S + st) * Wt + k];
    return;
  }
  for (int b = 0; b < B; ++b) {
    for (int st = 0; st < S; ++st) {
      const double* Ds = &s.dens[(static_cast<size_t>(b) * S + st) * Wt];
      double v = 0.0;
      if (type == 0 || type == 1) {
        for (int k = 0; k < Wt; ++k)
          v += Ds[k];
        if (type == 0 && s.st[st].has_point)
          v += s.pval[static_cast<size_t>(b) * S + st];
      } else if (type == 2) {
        v = s.pval[static_cast<size_t>(b) * S + st];
      } else if (type == 3) {
        v = s.has_tail ? Ds[Wt - 1] : 0.0;
      }
      out[b + static_cast<std::size_t>(B) * st] = v;
    }
  }
}

// The cashflows: streamed (B x n_stream, step-major mode only; none in
// whole-horizon mode) and terminal (B x n_terminal). reset_stream restarts
// the streamed sums for the next recording interval.
inline void cashflows(Solver& s, double* stream, double* terminal, bool reset_stream) {
  const int n_st = (s.whole || stream == nullptr) ? 0 : s.n_stream;
  const int n_term = (terminal == nullptr) ? 0 : s.n_terminal;
  for (int b = 0; b < s.B; ++b) {
    for (int j = 0; j < n_st; ++j)
      stream[b + static_cast<std::size_t>(s.B) * j] =
          s.stream[static_cast<size_t>(b) * s.n_stream + j];
    for (int j = 0; j < n_term; ++j)
      terminal[b + static_cast<std::size_t>(s.B) * j] =
          s.terminal[static_cast<size_t>(b) * s.n_terminal + j];
  }
  if (reset_stream)
    std::fill(s.stream.begin(), s.stream.end(), 0.0);
}

inline int openmp_procs() {
  return smkov::threading::num_procs();
}

inline int openmp_threads() {
  return smkov::threading::max_threads();
}

}  // namespace smkov

#endif  // SMKOV_CPU_SOLVER_H
