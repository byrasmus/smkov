// High-level model assembly and result collection.

#ifndef SMKOV_DETAIL_MODEL_SOLVE_ENGINE_H
#define SMKOV_DETAIL_MODEL_SOLVE_ENGINE_H

#include <smkov/module/thread_calibration.h>
#include <smkov/solve/native.h>
#include <smkov/solve/row_groups.h>
#include <smkov/solve/types.h>

namespace smkov {
namespace model {
namespace detail {

// The expression a request asks for: a transition's intensity (`transition`,
// in the state space), a payment (`component`, `payment`; for a shared core
// also `core`), a payment's weight (`component`, `payment`, `weight`) or a
// view's weight (`view`).
struct Expression {
  int slot = 0;  // smkov::batch::Slot
  int transition = -1;
  int component = -1;
  int payment = -1;
  int core = -1;
  bool weight = false;
  int view = -1;
};

using Answer = std::function<ExprSpec(const Expression&, const batch::Context&)>;
// The event time of a scheduled payment, or the duration target of a
// duration event, for each individual (one value or one per individual).
using EventValues = std::function<std::vector<double>(int component, int payment)>;

struct Solution {
  std::unique_ptr<batch::Batch> batch;
  runtime::RowGroupStore row_groups;  // before the solver, which reads it
  std::unique_ptr<Solver> solver;
  ExecutionReport report;
};

// The IR graph behind each compiled row, by its function and parameter pointers.
inline void register_rows(const std::vector<RowFunction>& rows, gpu::IrRegistry& functions) {
  for (const RowFunction& row : rows) {
    gpu::GpuIrBinding binding;
    binding.graph = *row.graph;
    binding.out = row.out;
    for (std::size_t i = 0; i < row.data_names.size(); ++i) {
      binding.data_col[row.data_names[i]] = static_cast<int>(i);
    }
    binding.par_off = row.par_offsets;
    binding.par_len_map = row.par_lengths;
    binding.par_len = row.par_len;
    binding.stage = row.stage;
    binding.par_head_base = row.par_head_base;
    functions.register_fn(row.fn, std::move(binding), row.par);
  }
}

// Solve `d` for B individuals. `mass` and `d0` give each initial state's
// point mass and its duration (one value or one per individual); `output`
// is a smkov::plan::Output (or -1 for no probabilities). `interrupt`, if
// given, runs on the calling thread between blocks of individuals and may
// throw to stop a long solve (smkov::solve_whole()). `rows` are the functions
// of the answers that the solver calls, for `execution.device`. `stop_steps` are the last
// steps of the individuals, if they differ.
inline Solution run(const Description& d, const Planned& p, const plan::Grid& grid, int B,
                    const std::vector<InitialState>& initial, const Answer& answer, int output,
                    const EventValues& events, const Execution& execution,
                    const std::vector<RowFunction>& rows = {},
                    const std::vector<int>& stop_steps = {}) {
  Solution s;
  const int S = static_cast<int>(p.states.size());
  batch::Model m;
  m.states.resize(S);
  for (int st = 0; st < S; ++st) {
    m.states[st].incoming = p.incoming[st];
    m.states[st].has_point = p.has_point[st];
    if (p.has_point[st]) {
      const std::string& name = d.ss.states[p.states[st]];
      const auto at = std::find_if(initial.begin(), initial.end(),
                                   [&](const InitialState& x) { return x.state == name; });
      if (at == initial.end())
        fail("No initial mass for the initial state '%s'.", name.c_str());
      m.states[st].mass = at->mass;
      m.states[st].d0 = at->duration;
    }
  }
  for (const PlannedExit& e : p.exits)
    m.states[e.source].exit_target.push_back(e.target);
  for (std::size_t t = 0; t < p.cf.tasks.size(); ++t) {
    const Task& tk = p.cf.tasks[t];
    const bool event = is_event(tk.kind);
    m.tasks.push_back({tk.kind, tk.state, tk.exit, event ? static_cast<int>(t) : -1});
  }
  for (const Attachment& a : p.cf.atts)
    m.atts.push_back({a.task, a.event, a.weighted});
  for (const PlannedView& v : p.views) {
    batch::View bv;
    bv.weighted = v.weighted;
    bv.terminal = v.terminal;
    bv.sources = v.sources;
    bv.coeffs = v.coeffs;
    m.views.push_back(bv);
  }
  s.batch = std::make_unique<batch::Batch>(grid, m, B, true);
  batch::Batch& b = *s.batch;
  // the exits of each state, in solver order
  std::vector<std::vector<int>> state_exits(S);
  for (std::size_t e = 0; e < p.exits.size(); ++e)
    state_exits[p.exits[e].source].push_back(static_cast<int>(e));
  std::vector<ExprSpec> state_answers;
  std::vector<ExprSpec> task_answers;
  for (const batch::Request& r : b.state_requests()) {
    Expression x;
    x.slot = r.slot;
    x.transition = p.exits[state_exits[r.owner][r.index]].transition;
    state_answers.push_back(answer(x, b.contexts()[r.context]));
  }
  std::map<int, std::vector<double>> inputs;
  for (int id : b.event_inputs()) {
    if (!events)
      fail("A scheduled or duration event needs its event times (`events`).");
    const Task& tk = p.cf.tasks[id];
    inputs[id] = events(tk.component, tk.payment);
  }
  b.place_events(inputs);
  for (const batch::Request& r : b.task_requests()) {
    Expression x;
    x.slot = r.slot;
    if (r.slot == batch::ATT_WEIGHT) {
      const Attachment& a = p.cf.atts[r.owner];
      x.component = a.component;
      x.payment = a.payment;
      x.weight = true;
    } else if (r.slot == batch::VIEW_MID || r.slot == batch::VIEW_LEFT) {
      x.view = r.owner;
    } else {
      const Task& tk = p.cf.tasks[r.owner];
      x.component = tk.component;
      x.payment = tk.payment;
      x.core = tk.core;
    }
    task_answers.push_back(answer(x, b.contexts()[r.context]));
  }
  batch::Options o;
  o.whole = true;
  o.slots = std::max(1, std::min(std::max(1, execution.threads), B));
  if (output >= 0) {
    o.rec_mask = plan::record_mask(output, grid.probability.set);
    o.need_density = plan::needs_density(output);
  }
  ModelSpec spec = b.assemble(state_answers, task_answers, o);
  const int effective_threads =
      (B == 1 && spec.N < 2 * threading::kMinStepsPerWorker) ? 1 : std::max(1, execution.threads);
  if (!rows.empty()) {
    gpu::IrRegistry functions;
    register_rows(rows, functions);
    runtime::group_rows(spec, functions, s.row_groups);
  }
  spec.stop_step = stop_steps;
  s.solver = std::make_unique<Solver>(spec);
  s.report.device = "cpu";
  s.report.device_name = "CPU (" + std::to_string(effective_threads) + " threads)";
  s.report.precision = "float64";
  s.report.row_groups = static_cast<int>(s.solver->groups.size());
  const auto run_cpu = [&](int threads) {
    const KernelEntry* resolved = nullptr;
    KernelEntry provided{};
    if (execution.kernel_mode == KernelMode::Auto) {
      resolved = execution.kernel;
      if (resolved == nullptr && execution.kernel_provider && s.solver->io.structure != nullptr) {
        if (const KernelEntry* found = execution.kernel_provider(s.solver->io.structure)) {
          provided = *found;
          provided.group = execution.group;
          resolved = &provided;
        }
      }
    }
    s.report.kernel = resolved != nullptr ? "compiled" : "generic";
    s.report.device_name = "CPU (" + std::to_string(threads) + " threads)";
    const auto solve = [&](int used) {
      return solve_whole(*s.solver, used, resolved, [&execution] {
        if (execution.interrupt)
          execution.interrupt();
      });
    };
    // A group solves its states once, which is often too little work for every thread.
    if (threads > 1 && resolved != nullptr && resolved->group && s.solver->shared_states &&
        s.solver->io.structure != nullptr) {
      const std::string key =
          threading::thread_calibration_key(s.solver->io.structure, s.solver->B, threads);
      return 1e3 * threading::run_calibrated(key, threads, solve);
    }
    return 1e3 * solve(threads);
  };
  if (execution.device) {
    execution.device(*s.solver, rows, run_cpu);
    if (execution.sync_report) {
      execution.sync_report(s.report);
    }
  } else {
    run_cpu(effective_threads);
  }
  return s;
}

inline ExprSpec tabulate(const Function& fn, const batch::Context& ctx, SolveStorage& storage,
                         int threads = 1) {
  if (fn.terms) {
    storage.owners.push_back(fn.terms);
    ExprSpec sum;
    for (const auto& term : *fn.terms) {
      // The product of the parts, multiplied out over the terms that each part has.
      ExprSpec product{{{}}};
      for (const Function& part : term) {
        const ExprSpec factor = tabulate(part, ctx, storage, threads);
        ExprSpec next;
        for (const auto& left : product.terms) {
          for (const auto& right : factor.terms) {
            auto& joined = next.terms.emplace_back(left);
            joined.insert(joined.end(), right.begin(), right.end());
          }
        }
        product = std::move(next);
      }
      sum.terms.insert(sum.terms.end(), product.terms.begin(), product.terms.end());
    }
    return sum;
  }
  if (fn.ir_binding) {
    storage.owners.push_back(fn.ir_binding);
    return evaluate_ir_function(*fn.ir_binding, ctx, threads, storage);
  }
  if (fn.native_binding) {
    const auto& nb = *fn.native_binding;
    storage.owners.push_back(fn.native_binding);
    const NativeCall call{nb.row_fn, nb.points_fn, nullptr, nb.x,
                          nb.x_len,  nb.nx,        nb.par,  nb.par_len};
    auto forest = bind_native_factor(call, fn.axes, 1.0, nb.owner, ctx, threads, storage);
    if (nb.scale != 1.0)
      return {{{constant_factor(nb.scale, storage), forest}}};
    return {{{forest}}};
  }
  FactorSpec factor;
  if (!fn.is_callback()) {
    if (!std::isfinite(fn.value))
      fail("Model expression has a non-finite constant.");
    factor.v = &fn.value;
    factor.len = 1;
    return {{{factor}}};
  }
  const auto layout = resolve_factor_layout(ctx, fn.axes);
  const auto& rows = layout.rows;
  const long count = set_table_strides(factor, rows);
  const ArraySpec zero{&storage.zero, 1};
  const auto time =
      (fn.axes & Function::time) ? context_array(ctx.t, layout.sizes, storage.zero) : zero;
  const auto duration =
      (fn.axes & Function::duration) ? context_array(ctx.d, layout.sizes, storage.zero) : zero;
  // Cells that hold no mass at their step stay 0 and are never evaluated, so a model need
  // not be defined at durations longer than the time elapsed.
  const bool on_grid = layout.used[1] && layout.used[2];
  auto& values = storage.tables.emplace_back(static_cast<std::size_t>(count), 0.0);
  // A block callback gets the points in blocks of this many, so that a host language calls its
  // model a few times per batch while the coordinates stay small next to the table.
  constexpr std::size_t kBlockPoints = 1 << 16;
  std::vector<double> block_t;
  std::vector<double> block_d;
  std::vector<int> block_individual;
  std::vector<int> block_row;
  std::vector<std::size_t> block_cell;
  std::vector<double> block_values;
  const auto flush = [&] {
    if (block_t.empty())
      return;
    block_values.resize(block_t.size());
    fn.evaluate_block(block_t.data(), block_d.data(), block_individual.data(), block_t.size(),
                      block_values.data());
    for (std::size_t j = 0; j < block_t.size(); ++j) {
      if (!std::isfinite(block_values[j]))
        fail_non_finite(storage, block_row[j], block_t[j], block_d[j]);
      values[block_cell[j]] = block_values[j];
    }
    block_t.clear();
    block_d.clear();
    block_individual.clear();
    block_row.clear();
    block_cell.clear();
  };
  // Axis legend: b is the individual, n is the time step, k is the duration cell.
  std::size_t cell = 0;
  for (int b = 0; b < rows[0]; ++b) {
    const int individual = (fn.axes & Function::individual) ? b : 0;
    for (int n = 0; n < rows[1]; ++n) {
      const auto* time_row = time.v + b * time.sb + n * time.sn;
      const auto* duration_row = duration.v + b * duration.sb + n * duration.sn;
      for (int k = 0; k < rows[2]; ++k, ++cell) {
        if (on_grid && !batch::holds_mass(ctx, n, k))
          continue;
        const double t = time_row[k * time.sk];
        const double d = duration_row[k * duration.sk];
        if (!fn.evaluate_block) {
          const double value = fn.evaluate(t, d, individual);
          if (!std::isfinite(value))
            fail_non_finite(storage, b, t, d);
          values[cell] = value;
          continue;
        }
        block_t.push_back(t);
        block_d.push_back(d);
        block_individual.push_back(individual);
        block_row.push_back(b);
        block_cell.push_back(cell);
        if (block_t.size() == kBlockPoints)
          flush();
      }
    }
  }
  flush();
  factor.v = values.data();
  factor.len = values.size();
  return {{{factor}}};
}

inline bool weighted(const Function& weight) {
  return !weight.is_constant() || weight.value != 1;
}

inline void check_weight(const Function& weight, const std::string& name) {
  if ((weight.axes & Function::duration) ||
      (weight.is_constant() && !std::isfinite(weight.value))) {
    fail("Weight for '%s' must be finite and may depend only on time and individual.",
         name.c_str());
  }
}

inline void check_initial(const std::vector<InitialState>& initial, int individuals,
                          bool unit_mass) {
  for (const InitialState& start : initial) {
    for (const auto* values : {&start.mass, &start.duration}) {
      if ((values->size() != 1 && values->size() != static_cast<std::size_t>(individuals)) ||
          std::any_of(values->begin(), values->end(),
                      [](double x) { return !std::isfinite(x) || x < 0; })) {
        fail(
            "Initial %s for '%s' must be finite and non-negative, with one value or one per "
            "individual.",
            values == &start.mass ? "mass" : "duration", start.state.c_str());
      }
    }
  }
  if (!unit_mass)
    return;
  for (int i = 0; i < individuals; ++i) {
    double total = 0;
    for (const InitialState& start : initial)
      total += start.mass[start.mass.size() == 1 ? 0 : i];
    if (std::fabs(total - 1) > 1e-12)
      fail("Initial masses for individual %d must sum to 1.", i);
  }
}

inline void describe_cashflows(Description& description, const Cashflows& cashflows,
                               int individuals) {
  std::map<std::string, int> cores;
  for (const auto& core : cashflows.cores)
    cores.emplace(core.first, static_cast<int>(cores.size()));
  std::set<std::string> names;
  std::map<std::vector<double>, int> event_keys;
  for (const CashflowComponent& component : cashflows.components) {
    if (component.name.empty() || !names.insert(component.name).second ||
        component.payments.empty()) {
      fail("Each cashflow component needs a unique name and at least one payment (component '%s').",
           component.name.c_str());
    }
    NamedComponent named{component.name, component.kind, {}};
    const bool event = is_event(component.kind);
    for (const CashflowPayment& payment : component.payments) {
      NamedPayment p{payment.where, -1, false, ""};
      if (!payment.shared_core.empty()) {
        const auto core = cores.find(payment.shared_core);
        if (core == cores.end())
          fail("Unknown shared core '%s' in '%s'.", payment.shared_core.c_str(),
               component.name.c_str());
        p.core = core->second;
        check_weight(payment.weight, component.name);
        p.weighted = weighted(payment.weight);
      }
      if (event) {
        const auto& at = payment.event;
        if ((at.size() != 1 && at.size() != static_cast<std::size_t>(individuals)) ||
            std::any_of(at.begin(), at.end(), [](double x) { return !std::isfinite(x); })) {
          fail("Event in '%s' needs a finite time or duration, scalar or per individual.",
               component.name.c_str());
        }
        p.event_key = std::to_string(event_keys.try_emplace(at, event_keys.size()).first->second);
      }
      named.payments.push_back(std::move(p));
    }
    description.components.push_back(std::move(named));
  }
}

inline Result collect(Solution& solved, const Description& d, const Planned& planned,
                      const SolveRequest& request, const plan::Grid& grid, int threads) {
  Solver& s = *solved.solver;
  Result result;
  result.report = std::move(solved.report);
  const int intervals = plan::recording_intervals(grid.N, grid.record_every);
  // Probabilities after a horizon are NaN, and so are those of an unfinished interval.
  const bool complete = !s.has_stop_step && grid.N % grid.record_every == 0;
  for (int index : planned.states)
    result.states.push_back(d.ss.states[index]);
  for (int i = 0; i <= intervals; ++i)
    result.times.push_back(i * grid.record_every * grid.h);
  std::vector<double> terminals(static_cast<std::size_t>(s.B) * s.n_terminal);
  smkov::cashflows(s, nullptr, terminals.data(), false);
  std::vector<double*> streams;
  int terminal = 0;
  std::size_t view_index = 0;
  result.outputs.reserve(request.outputs.size());
  for (const Output& output : request.outputs) {
    if (const auto* p = std::get_if<ProbabilityOutput>(&output)) {
      OutputResult values{p->name, {}};
      const char* names[] = {"occupancy", "density_marginal", "point_mass", "tail_mass", "density"};
      for (int type = 0; type < 5; ++type) {
        if (!(s.rec_mask & (1 << type)))
          continue;
        ResultArray array{names[type],
                          {"time", "individual", "state"},
                          {intervals + 1, s.B, s.S},
                          std::move(s.rec[type])};
        if (type == 4) {
          array.axes.push_back("duration");
          array.dimensions.push_back(grid.Kr);
          // The outputs of a solve share one duration axis.
          for (int k = static_cast<int>(result.durations.size()); k < grid.Kr; ++k)
            result.durations.push_back((k + 0.5) * grid.h);
        }
        if (type == 3) {
          values.arrays.push_back(
              {"tail_duration", array.axes, array.dimensions,
               std::vector<double>(array.values.size(), grid.probability.value)});
        }
        values.arrays.push_back(std::move(array));
      }
      result.outputs.push_back(std::move(values));
      continue;
    }
    const PlannedView& view = planned.views[view_index++];
    OutputResult values{view.name, {}};
    values.arrays.reserve(view.leaves.size());
    for (const std::string& name : view.leaves) {
      if (view.terminal) {
        const auto first = terminals.begin() + static_cast<std::size_t>(terminal++) * s.B;
        values.arrays.push_back({name, {"individual"}, {s.B}, {first, first + s.B}});
      } else {
        values.arrays.push_back(
            {name,
             {"interval", "individual"},
             {intervals, s.B},
             threading::make_zeros(static_cast<std::size_t>(intervals) * s.B, threads)});
        streams.push_back(values.arrays.back().values.data());
      }
    }
    result.outputs.push_back(std::move(values));
  }
  stream_all(s, streams.data(), threads);
  for (const auto& output : result.outputs) {
    for (const auto& array : output.arrays) {
      if (!complete && array.axes[0] == "time")
        continue;
      if (!all_finite(array.values.data(), array.values.size(), threads)) {
        fail("Output '%s' contains a non-finite value.", output.name.c_str());
      }
    }
  }
  return result;
}

}  // namespace detail
}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_SOLVE_ENGINE_H
