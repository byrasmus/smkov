// smkov batch: what a batch of individuals evaluates, and the ModelSpec of it.
//
// Between a planned model (smkov/plan.h) and a Solver (smkov/solver.h) a
// batch of B individuals needs every intensity, payment and weight as
// factors in the layout the kernel reads. Which expression is needed where
// follows from the model and the grid alone: Batch works that out as
// evaluation contexts (the time and duration coordinates of each place an
// expression is evaluated) and an ordered list of requests (which expression
// in which context), places the events on the grid, and assembles the
// ModelSpec from the binding's answers. The binding answers each request
// with an ExprSpec however it evaluates its functions (R tabulates R
// functions; a C++ program can give tables, numbers or row functions).
//
//   Batch b(grid, model, B, reuse);
//   for (const Request& r : b.state_requests()) answer(r, b.contexts()[r.context]);
//   b.place_events(inputs);                 // event times and duration targets
//   for (const Request& r : b.task_requests()) answer(r, b.contexts()[r.context]);
//   ModelSpec m = b.assemble(answers, options);
//
// Requests come in the order the R package has always evaluated them in:
// each state's exits (the grid, then the point masses), then each task's
// expressions, each attachment's weight and each view's two weights. The
// context keys say which coordinates are equal: two contexts with the same
// key of t (or d) have the same values there, and `share` says which
// duration grids a compiled kernel's structure treats as one, which never
// depends on values. No language runtime is included.

#ifndef SMKOV_SOLVE_BATCH_H
#define SMKOV_SOLVE_BATCH_H

#include <smkov/base/error.h>
#include <smkov/cpu/solver.h>
#include <smkov/ir/lowering.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace batch {

// One coordinate of a context: values laid out over `dims` (a subset of
// "b", "n", "k", the last fastest), with a key that identifies the values
// within the batch; `invariant` when the values do not depend on the batch's
// individuals; `share`, when set, the structure-level identity of a
// duration grid.
struct Coordinate {
  bool present = false;
  std::vector<std::string> dims;
  std::vector<double> v;
  std::string key;
  bool invariant = false;
  std::string share;
};

// Where expressions are evaluated: sizes over (b, n, k) and the time and
// duration coordinates.
struct Context {
  std::string id;
  int nb = 0;
  int nn = 0;
  int nk = 0;
  Coordinate t;
  Coordinate d;
  // When positive, the cells of a duration grid that mass enters at step 0: at step n mass
  // can only be in cells k <= min(n, regular_cells - 1), and with `tail` in the last cell
  // from step regular_cells - 1 on. A table need not be evaluated in the other cells.
  int regular_cells = 0;
  bool tail = false;
};

// Whether mass can be in duration cell k at step n of context c.
inline bool holds_mass(const Context& c, int n, int k) {
  if (c.regular_cells <= 0)
    return true;
  if (k <= std::min(n, c.regular_cells - 1))
    return true;
  return c.tail && k == c.nk - 1 && n >= c.regular_cells - 1;
}

// A context's signature: its id, sizes, and the axes and key of t and d.
// Two contexts of one batch with the same signature have the same
// coordinates; a host that keeps how it answered a request in a context
// (a recipe, a template) can find it again by signature in a later batch or
// solve of the same model structure. Coordinate keys identify values only
// within a batch, so whatever is kept must be computed again from the
// coordinates of the batch it is used in.
inline std::string signature(const Context& c) {
  const auto coord = [](const Coordinate& x) {
    if (!x.present)
      return std::string("|:");
    std::string s = "|";
    for (const std::string& d : x.dims)
      s += d;
    return s + ":" + x.key;
  };
  return c.id + "|" + std::to_string(c.nb) + "x" + std::to_string(c.nn) + "x" +
         std::to_string(c.nk) + coord(c.t) + coord(c.d);
}

// The expression slots of a ModelSpec.
enum Slot {
  EXIT_GRID = 0,    // exit hazard on the duration grid
  EXIT_POINT = 1,   // exit hazard along the initial point mass
  TASK_GRID = 2,    // payment on the duration grid (or the event's left grid)
  TASK_POINT = 3,   // payment along the point mass
  TASK_INFLOW = 4,  // payment of mass entering within the step
  TASK_CHAIN = 5,   // lump of mass chained within the step
  TASK_VALUE = 6,   // amount of a duration event
  ATT_WEIGHT = 7,   // weight of an attachment
  VIEW_MID = 8,     // view weight at mid step
  VIEW_LEFT = 9     // view weight at the left time of the step
};

// Whether an answer may defer values that vary over individuals, time and
// duration together to per-step buffers (the kernel's step-major path).
enum Dynamic { DYNAMIC_NONE = -1, DYNAMIC_HAZARD = 0, DYNAMIC_PAYMENT = 1 };

struct Request {
  int slot = 0;
  int owner = 0;  // the state of an exit; the task, attachment or view otherwise
  int index = 0;  // the exit's position among its state's exits; 0 otherwise
  int context = 0;
  int dynamic = DYNAMIC_NONE;
};

// The model of one batch, by index (smkov::plan's reduction and pruning
// already applied).
struct State {
  bool has_point = false;  // carries an initial point mass
  bool incoming = false;   // some kept exit leads into it
  std::vector<int> exit_target;
  // the initial point mass and its duration, one value or one per individual
  std::vector<double> mass;
  std::vector<double> d0;
};

// kind: STATE_RATE, TRANSITION_LUMP, SCHEDULED or DURATION (smkov/fused.h's
// task kinds, ModelSpec's TaskSpec::kind); input: the event input it reads
// (scheduled time or duration target), -1 for none.
struct Task {
  int kind = 0;
  int state = 0;
  int exit = -1;
  int input = -1;
};

struct Attachment {
  int task = 0;
  bool event = false;
  bool weighted = false;
};

struct View {
  bool weighted = false;
  bool terminal = false;
  std::vector<std::vector<int>> sources;
  std::vector<std::vector<double>> coeffs;
};

struct Model {
  std::vector<State> states;
  std::vector<Task> tasks;
  std::vector<Attachment> atts;
  std::vector<View> views;
};

// What assemble() takes besides the answers: the per-step buffers and
// compiled-row caches the binding made while answering, and how the solver
// runs.
struct Options {
  int n_dyn = 0;
  int n_cache = 0;
  int n_slots = 0;
  std::vector<int> slot_cache;
  bool need_density = false;
  bool whole = false;
  bool track_active = true;
  int slots = 1;
  int rec_mask = 0;
};

enum {
  TASK_STATE_RATE = model::STATE_RATE,
  TASK_TRANSITION_LUMP = model::TRANSITION_LUMP,
  TASK_SCHEDULED = model::SCHEDULED_EVENT,
  TASK_DURATION = model::DURATION_EVENT
};

}  // namespace batch
}  // namespace smkov

namespace smkov {
namespace batch {

class Batch {
 public:
  Batch(const plan::Grid& grid, Model model, int B, bool reuse)
      : grid_(grid), model_(std::move(model)), B_(B), reuse_(reuse) {
    if (B < 1)
      fail("internal: a batch needs at least one individual");
    const int S = static_cast<int>(model_.states.size());
    point_source_.resize(S);
    std::unordered_map<std::string_view, int> durations;
    for (int s = 0; s < S; ++s) {
      auto& st = model_.states[s];
      if (!st.has_point)
        continue;
      if (st.mass.size() != 1 && st.mass.size() != static_cast<std::size_t>(B))
        fail("internal: initial masses");
      if (st.d0.size() != 1 && st.d0.size() != static_cast<std::size_t>(B))
        fail("internal: initial durations");
      st.mass = per_individual(st.mass);
      st.d0 = per_individual(st.d0);
      const std::string_view key(reinterpret_cast<const char*>(st.d0.data()),
                                 st.d0.size() * sizeof(double));
      point_source_[s] = reuse_ ? durations.emplace(key, s).first->second : s;
    }
    for (const Task& tk : model_.tasks) {
      if (tk.state < 0 || tk.state >= S)
        fail("internal: task state out of range");
    }
    for (const Attachment& a : model_.atts) {
      if (a.task < 0 || a.task >= static_cast<int>(model_.tasks.size()))
        fail("internal: attachment task");
    }
    const int N = grid_.N;
    t_mid_ = coordinate({"n"}, grid_.t_mid, "tmid", true);
    t_left_ = coordinate({"n"}, grid_.t_left, "tleft", true);
    const auto share = [](const plan::Limit& l, const char* role) {
      return l.set ? std::string("dmid_") + role : std::string("dmid");
    };
    haz_ = add({"haz_mid", B, N, grid_.Wt, t_mid_,
                coordinate({"k"}, grid_.d_mid_haz, "dmid" + limit_key(grid_.intensity), true,
                           share(grid_.intensity, "haz"))});
    pay_ = add({"pay_mid", B, N, grid_.Wt, t_mid_,
                coordinate({"k"}, grid_.d_mid_pay, "dmid" + limit_key(grid_.payment), true,
                           share(grid_.payment, "pay"))});
    for (const int grid_context : {haz_, pay_}) {
      contexts_[grid_context].regular_cells = grid_.Kr;
      contexts_[grid_context].tail = grid_.has_tail;
    }
    inflow_ = add({"pay_inflow", B, N, 1, t_mid_,
                   coordinate({}, {grid_.d_inflow}, "dc" + ir::format17(grid_.d_inflow), true)});
    chain_ = add({"pay_chain", B, N, 1, t_mid_, coordinate({}, {0.0}, "dc0", true)});
    w_mid_ = add({"w_mid", B, N, 1, t_mid_, Coordinate()});
    w_left_ = add({"w_left", B, N, 1, t_left_, Coordinate()});
    point_init_.assign(static_cast<std::size_t>(B) * S, 0.0);
    for (int s = 0; s < S; ++s) {
      const State& st = model_.states[s];
      if (!st.has_point)
        continue;
      for (int b = 0; b < B; ++b)
        point_init_[b + static_cast<std::size_t>(s) * B] = st.mass[b];
    }
    // the exits, in state order: the grid, then the point masses
    for (int s = 0; s < S; ++s) {
      const State& st = model_.states[s];
      for (std::size_t e = 0; e < st.exit_target.size(); ++e) {
        if (st.incoming)
          state_requests_.push_back({EXIT_GRID, s, static_cast<int>(e), haz_, DYNAMIC_HAZARD});
        if (st.has_point) {
          state_requests_.push_back({EXIT_POINT, s, static_cast<int>(e),
                                     point_context(s, t_mid_, grid_.intensity, "hp"),
                                     DYNAMIC_NONE});
        }
      }
    }
  }

  const std::vector<Context>& contexts() const {
    return contexts_;
  }
  const std::vector<Request>& state_requests() const {
    return state_requests_;
  }
  const std::vector<Request>& task_requests() const {
    return task_requests_;
  }
  const std::vector<double>& point_init() const {
    return point_init_;
  }
  int B() const {
    return B_;
  }

  // The event inputs the tasks read, in the order they are first read.
  std::vector<int> event_inputs() const {
    std::vector<int> out;
    for (const Task& tk : model_.tasks) {
      if (tk.input >= 0 && std::find(out.begin(), out.end(), tk.input) == out.end())
        out.push_back(tk.input);
    }
    return out;
  }

  // Place the events (values of each event input, one or one per
  // individual) and plan the requests of the tasks, attachments and views.
  void place_events(const std::map<int, std::vector<double>>& inputs) {
    if (placed_)
      fail("internal: events placed twice");
    placed_ = true;
    const plan::EventGrid eg = plan::event_grid(grid_);
    const int B = B_;
    const int N = grid_.N;
    events_.assign(model_.tasks.size(), TaskEvents());
    for (std::size_t i = 0; i < model_.tasks.size(); ++i) {
      const Task& tk = model_.tasks[i];
      const State& st = model_.states[tk.state];
      const int s = tk.state;
      const bool dens = st.incoming;
      TaskEvents& ev = events_[i];
      const auto request = [&](int slot, int context, int dynamic = DYNAMIC_NONE) {
        task_requests_.push_back({slot, static_cast<int>(i), 0, context, dynamic});
      };
      if (tk.kind == TASK_STATE_RATE) {
        if (dens)
          request(TASK_GRID, pay_, DYNAMIC_PAYMENT);
        if (st.has_point)
          request(TASK_POINT, point_context(s, t_mid_, grid_.payment, "pp"));
        if (dens)
          request(TASK_INFLOW, inflow_);
      } else if (tk.kind == TASK_TRANSITION_LUMP) {
        if (dens)
          request(TASK_GRID, pay_, DYNAMIC_PAYMENT);
        if (st.has_point)
          request(TASK_POINT, point_context(s, t_mid_, grid_.payment, "pp"));
        if (dens)
          request(TASK_CHAIN, chain_);
      } else if (tk.kind == TASK_SCHEDULED) {
        const Schedule& sc = schedule(tk.input, input_of(inputs, tk.input, B), eg, dens);
        ev.ev_idx = sc.step;
        if (dens)
          request(TASK_GRID, sc.grid);
        if (st.has_point) {
          const std::string id = "sp" + std::to_string(s + 1) + ":" + sc.key;
          int ctx = reuse_ ? find(id) : -1;
          if (ctx < 0) {
            std::vector<double> d(B);
            for (int b = 0; b < B; ++b)
              d[b] = clip(st.d0[b] + sc.time.v[b], grid_.payment);
            ctx = add({id, B, 1, 1, sc.time, coordinate({"b"}, d, id + ":d", false)});
          }
          request(TASK_POINT, ctx);
        }
      } else if (tk.kind == TASK_DURATION) {
        const Target& tg = target(tk.input, input_of(inputs, tk.input, B), eg);
        ev.dur_cell = tg.cell;
        ev.dur_trig.assign(B, -1);
        if (st.has_point) {
          plan::duration_triggers(eg, tg.at.data(), tg.at.size(), st.d0.data(), st.d0.size(), B,
                                  "A duration target", ev.dur_trig.data());
        }
        request(TASK_VALUE, tg.context);
      } else {
        fail("internal: unknown task kind %d", tk.kind);
      }
    }
    (void)N;
    for (std::size_t a = 0; a < model_.atts.size(); ++a) {
      const Attachment& at = model_.atts[a];
      if (at.weighted)
        task_requests_.push_back({ATT_WEIGHT, static_cast<int>(a), 0, at.event ? w_left_ : w_mid_});
    }
    for (std::size_t v = 0; v < model_.views.size(); ++v) {
      if (!model_.views[v].weighted)
        continue;
      task_requests_.push_back({VIEW_MID, static_cast<int>(v), 0, w_mid_});
      task_requests_.push_back({VIEW_LEFT, static_cast<int>(v), 0, w_left_});
    }
  }

  // The ModelSpec from one answer per request: state_answers for
  // state_requests(), task_answers for task_requests(), in order (an
  // absent ExprSpec, no terms, where the binding has nothing). The batch must
  // outlive the Solver made from it: the spec points into its initial masses.
  ModelSpec assemble(const std::vector<ExprSpec>& state_answers,
                     const std::vector<ExprSpec>& task_answers, const Options& o) const {
    if (!placed_)
      fail("internal: events not placed");
    if (state_answers.size() != state_requests_.size() ||
        task_answers.size() != task_requests_.size()) {
      fail("internal: one answer per request expected");
    }
    ModelSpec m;
    m.B = B_;
    m.S = static_cast<int>(model_.states.size());
    m.Wt = grid_.Wt;
    m.Kr = grid_.Kr;
    m.N = grid_.N;
    m.has_tail = grid_.has_tail;
    m.h = grid_.h;
    m.n_dyn = o.n_dyn;
    m.n_cache = o.n_cache;
    m.n_slots = o.n_slots;
    m.slot_cache = o.slot_cache;
    m.need_density = o.need_density;
    for (const State& st : model_.states) {
      StateSpec ss;
      ss.has_point = st.has_point;
      ss.incoming = st.incoming;
      ss.exits.resize(st.exit_target.size());
      for (std::size_t e = 0; e < st.exit_target.size(); ++e)
        ss.exits[e].target = st.exit_target[e];
      m.states.push_back(ss);
    }
    for (std::size_t i = 0; i < state_requests_.size(); ++i) {
      const Request& r = state_requests_[i];
      ExitSpec& ex = m.states[r.owner].exits[r.index];
      (r.slot == EXIT_GRID ? ex.grid : ex.point) = state_answers[i];
    }
    m.tasks.resize(model_.tasks.size());
    for (std::size_t i = 0; i < model_.tasks.size(); ++i) {
      const Task& tk = model_.tasks[i];
      TaskSpec& ts = m.tasks[i];
      ts.kind = tk.kind;
      ts.state = tk.state;
      ts.exit = tk.exit;
      ts.ev_idx = events_[i].ev_idx;
      ts.dur_cell = events_[i].dur_cell;
      ts.dur_trig = events_[i].dur_trig;
    }
    m.atts.resize(model_.atts.size());
    for (std::size_t a = 0; a < model_.atts.size(); ++a) {
      m.atts[a].task = model_.atts[a].task;
      m.atts[a].event = model_.atts[a].event;
    }
    m.views.resize(model_.views.size());
    for (std::size_t v = 0; v < model_.views.size(); ++v) {
      m.views[v].terminal = model_.views[v].terminal;
      m.views[v].sources = model_.views[v].sources;
      m.views[v].coeffs = model_.views[v].coeffs;
    }
    for (std::size_t i = 0; i < task_requests_.size(); ++i) {
      const Request& r = task_requests_[i];
      const ExprSpec& x = task_answers[i];
      switch (r.slot) {
        case TASK_GRID:
          m.tasks[r.owner].grid = x;
          break;
        case TASK_POINT:
          m.tasks[r.owner].point = x;
          break;
        case TASK_INFLOW:
          m.tasks[r.owner].inflow = x;
          break;
        case TASK_CHAIN:
          m.tasks[r.owner].chain = x;
          break;
        case TASK_VALUE:
          m.tasks[r.owner].value = x;
          break;
        case ATT_WEIGHT:
          m.atts[r.owner].weight = x;
          break;
        case VIEW_MID:
          m.views[r.owner].w_mid = x;
          break;
        case VIEW_LEFT:
          m.views[r.owner].w_left = x;
          break;
        default:
          fail("internal: request slot %d in the task answers", r.slot);
      }
    }
    m.whole = o.whole;
    m.track_active = o.track_active;
    m.slots = o.slots;
    m.record_every = grid_.record_every;
    m.rec_mask = o.rec_mask;
    m.point_init = point_init_.data();
    m.point_init_len = point_init_.size();
    m.init_sb = 1;
    m.init_ss = B_;
    return m;
  }

 private:
  struct TaskEvents {
    std::vector<int> ev_idx;
    std::vector<int> dur_cell;
    std::vector<int> dur_trig;
  };
  struct Schedule {
    std::string key;
    std::vector<int> step;
    Coordinate time;
    int grid = -1;
  };
  struct Target {
    std::vector<double> at;
    std::vector<int> cell;
    int context = -1;
  };

  static Coordinate coordinate(std::vector<std::string> dims, std::vector<double> v,
                               std::string key, bool invariant, std::string share = std::string()) {
    Coordinate c;
    c.present = true;
    c.dims = std::move(dims);
    c.v = std::move(v);
    c.key = std::move(key);
    c.invariant = invariant;
    c.share = std::move(share);
    return c;
  }

  static std::string limit_key(const plan::Limit& l) {
    return l.set ? ir::format17(l.value) : std::string("inf");
  }
  static double clip(double x, const plan::Limit& l) {
    return l.set ? std::min(x, l.value) : x;
  }

  std::vector<double> per_individual(const std::vector<double>& v) const {
    return v.size() == 1 ? std::vector<double>(B_, v[0]) : v;
  }

  static bool all_equal(const std::vector<double>& v) {
    for (double x : v)
      if (!(x == v[0]))
        return false;
    return true;
  }

  int add(Context c) {
    contexts_.push_back(std::move(c));
    return static_cast<int>(contexts_.size()) - 1;
  }
  int find(const std::string& id) const {
    for (std::size_t i = 0; i < contexts_.size(); ++i)
      if (contexts_[i].id == id)
        return static_cast<int>(i);
    return -1;
  }

  // The coordinates depend on starting durations, time and the limit.
  // Initial masses and the source of each request stay separate.
  int point_context(int s, const Coordinate& tc, const plan::Limit& limit, const char* use) {
    s = point_source_[s];
    if (reuse_ && grid_.intensity.set == grid_.payment.set &&
        (!grid_.intensity.set || scheme::same_duration(grid_.intensity.value, grid_.payment.value)))
      use = "hp";
    const std::string id = std::string(use) + std::to_string(s + 1);
    const int hit = find(id);
    if (hit >= 0)
      return hit;
    const std::vector<double>& dv = model_.states[s].d0;
    const std::string key = "pd" + std::to_string(s + 1) + tc.key + limit_key(limit);
    const int N = static_cast<int>(tc.v.size());
    Coordinate d;
    if (all_equal(dv)) {
      std::vector<double> v(N);
      for (int n = 0; n < N; ++n)
        v[n] = clip(dv[0] + tc.v[n], limit);
      d = coordinate({"n"}, v, key + "c" + ir::format17(dv[0]), true);
    } else {
      // one row of time steps per individual (time is the faster axis)
      std::vector<double> v(static_cast<std::size_t>(B_) * N);
      for (int b = 0; b < B_; ++b)
        for (int n = 0; n < N; ++n)
          v[static_cast<std::size_t>(b) * N + n] = clip(dv[b] + tc.v[n], limit);
      d = coordinate({"b", "n"}, v, key, false);
    }
    return add({id, B_, grid_.N, 1, tc, d});
  }

  static const std::vector<double>& input_of(const std::map<int, std::vector<double>>& inputs,
                                             int id, int individuals) {
    const auto it = inputs.find(id);
    if (it == inputs.end())
      fail("internal: event input %d not given", id);
    if (it->second.size() != 1u && it->second.size() != static_cast<std::size_t>(individuals))
      fail("An event needs one time or one per individual (%d), not %d.", individuals,
           static_cast<int>(it->second.size()));
    return it->second;
  }

  const Schedule& schedule(int input, const std::vector<double>& when, const plan::EventGrid& eg,
                           bool dens) {
    auto it = schedules_.find(input);
    if (it == schedules_.end() || !reuse_) {
      Schedule sc;
      sc.key = "se" + std::to_string(input);
      sc.step.assign(B_, -1);
      std::vector<double> time(B_);
      plan::scheduled_steps(eg, when.data(), when.size(), B_, "`when`", sc.step.data(),
                            time.data());
      sc.time = coordinate({"b"}, time, "tev" + sc.key, false);
      it = schedules_.insert_or_assign(input, std::move(sc)).first;
    }
    Schedule& sc = it->second;
    if (dens && sc.grid < 0) {
      sc.grid =
          add({"sg" + sc.key, B_, 1, grid_.Wt, sc.time,
               coordinate({"k"}, grid_.d_left_pay, "dleft" + limit_key(grid_.payment), true)});
    }
    return sc;
  }

  const Target& target(int input, const std::vector<double>& at, const plan::EventGrid& eg) {
    auto it = targets_.find(input);
    if (it != targets_.end() && reuse_)
      return it->second;
    Target tg;
    tg.at = at;
    tg.cell.assign(B_, -1);
    std::vector<double> dv(B_);
    plan::duration_targets(eg, at.data(), at.size(), B_, "A duration target", tg.cell.data(),
                           dv.data());
    const std::string key = "de" + std::to_string(input);
    Coordinate d = all_equal(dv) ? coordinate({}, {dv[0]}, "dc" + ir::format17(dv[0]), true)
                                 : coordinate({"b"}, dv, "v" + key, false);
    tg.context = add({key, B_, grid_.N, 1, t_left_, d});
    return targets_.insert_or_assign(input, std::move(tg)).first->second;
  }

  plan::Grid grid_;
  Model model_;
  int B_;
  bool reuse_;
  bool placed_ = false;
  Coordinate t_mid_;
  Coordinate t_left_;
  int haz_ = 0;
  int pay_ = 0;
  int inflow_ = 0;
  int chain_ = 0;
  int w_mid_ = 0;
  int w_left_ = 0;
  std::vector<Context> contexts_;
  std::vector<Request> state_requests_;
  std::vector<Request> task_requests_;
  std::vector<double> point_init_;
  std::vector<int> point_source_;
  std::vector<TaskEvents> events_;
  std::map<int, Schedule> schedules_;
  std::map<int, Target> targets_;
};

}  // namespace batch
}  // namespace smkov

#endif  // SMKOV_SOLVE_BATCH_H
