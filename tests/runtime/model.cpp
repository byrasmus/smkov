// Standalone verification of the named C++ model API.
#include <smkov/model/prob_frame.h>
#include <smkov/model/view_frame.h>
#include <smkov/solve/solve.h>
#include <smkov/solve/split_check.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace model = smkov::model;

SM_POINT_FUNCTION(cpp_inseparable_hazard, 1, 1) {
  SM_USING_MATH;
  return in.par<0>() * exp(0.05 * (in.x<0>() + t - 40.0) - 0.25 * d / (1.0 + 0.01 * in.x<0>()));
}

// The same hazard as a product of a part of age and t and a part of age and d.
SM_POINT_FUNCTION(cpp_hazard_of_time, 1, 1) {
  SM_USING_MATH;
  return in.par<0>() * exp(0.05 * (in.x<0>() + t - 40.0));
}

SM_POINT_FUNCTION(cpp_hazard_of_duration, 1, 0) {
  SM_USING_MATH;
  return exp(-0.25 * d / (1.0 + 0.01 * in.x<0>()));
}

void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

void check_weighted_portfolio() {
  const model::Transition death{"alive", "dead"};
  const double rates[] = {0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1};
  const double offsets[] = {0, 0, 0, 0, 0, 0, 0.03, 0};
  smkov::ir::Graph graph;
  const int rate = graph.add("leaf", {}, 0, "rate");
  const int offset = graph.add("leaf", {}, 0, "offset");
  const int out = graph.add("+", {rate, offset});
  const auto intensity =
      model::Function::from_ir(std::move(graph), out, {"rate", "offset"}, {rates, offsets}, 8);
  const model::Model model({"alive", "dead"}, {death}, {{death, intensity}});
  model::SolveRequest request;
  request.individuals = 8;
  request.grid.steps_per_unit = request.grid.record_every = 4;
  request.grid.probability = {true, 0.5};
  request.horizons = {2.5, 2.5, 1, 2.5, 2.5, 2.5, 2.5, 2.5};
  request.initial = {{"alive", {1}, {0, 0, 0, 0, 0, 0.25, 0, 0}}};
  request.outputs = {model::ProbabilityOutput{"probability", smkov::plan::OUTPUT_FULL},
                     model::CashflowOutput{"stream", model::VIEW_TOTAL, {}, false},
                     model::CashflowOutput{"total", model::VIEW_TOTAL, {}, true}};
  model::CashflowPayment payment;
  payment.where = std::string("alive");
  payment.amount = 10.0;
  payment.event = {0.5, 0.5, 0.5, 0.5, 0.25, 0.5, 0.5, 0.5};
  const model::Cashflows cashflows{{{"bonus", model::SCHEDULED_EVENT, {payment}}}, {}};
  const std::vector<double> weights{1, 2, 3, 0, 5, 6, 7, 8};
  const auto expected = model::solve(model, request, cashflows, model::Execution(1));
  model::Execution execution(1);
  execution.batch_size = 2;
  int solved = 0;
  execution.device = [&](auto& solver, const auto&, const auto& cpu) {
    solved += solver.B;
    cpu(1);
  };
  request.aggregation = model::Aggregation{weights};
  const auto totals = model::solve(model, request, cashflows, execution);
  check(totals.aggregation && totals.aggregation->groups == 6 && solved == 6,
        "solver projects only equivalent rows, respecting both data columns, horizons, events and "
        "durations");
  for (std::size_t oi = 0; oi < totals.outputs.size(); ++oi) {
    for (std::size_t ai = 0; ai < totals.outputs[oi].arrays.size(); ++ai) {
      const auto& sum = totals.outputs[oi].arrays[ai];
      const auto& per_person = expected.outputs[oi].arrays[ai];
      const int width = sum.dimensions.size() == 1 ? 1 : sum.dimensions[0];
      for (std::size_t i = 0; i < sum.values.size(); ++i) {
        double want = 0;
        for (int person = 0; person < request.individuals; ++person) {
          const std::size_t idx = (i / width * request.individuals + person) * width + i % width;
          const double value = per_person.values[idx];
          if (!std::isnan(value))
            want += weights[person] * value;
        }
        if (sum.name == "tail_duration")
          want = 0.5;
        check(std::fabs(sum.values[i] - want) < 1e-12, "weighted output agrees elementwise");
      }
    }
  }
  request.aggregation.reset();
  request.individuals = 9;
  request.initial = {{"alive"}};
  request.horizons.clear();
  request.outputs = {model::ProbabilityOutput{}};
  request.grid.horizon = 1;
  bool short_column_rejected = false;
  try {
    (void)model::solve(model, request, {}, execution);
  } catch (const smkov::error& error) {
    short_column_rejected = std::string(error.what()).find("Bound covariates") != std::string::npos;
  }
  check(short_column_rejected,
        "a batched solve rejects shorter bound columns before selecting rows");
}

// Probability by duration: two recording times, one individual, one state and
// three cells. The point mass starting at 0 sits on a cell and is added to it;
// the one starting at 0.75 sits between cells and has its own row.
void check_probability_frame() {
  const double times[] = {0.0, 0.5};
  const double density[] = {0, 0.1, 0, 0.2, 0, 0.3};
  const double point[] = {1.0, 0.4};
  const double tail[] = {0, 0.05};  // on the duration of the last cell
  for (const double start : {0.0, 0.75}) {
    smkov::prob_frame::Source source;
    source.times = 2;
    source.individuals = 1;
    source.states = 1;
    source.cells = 3;
    source.time = times;
    source.steps_per_unit = 2;
    source.density = density;
    source.tail = tail;
    source.tail_duration = 1.0;
    source.point = {point};
    source.start = {&start};
    source.start_count = {1};
    std::vector<double> durations;
    std::vector<double> values;
    smkov::prob_frame::for_each_row(
        source,
        [&](std::size_t, std::size_t, std::size_t, double duration, double value) {
          durations.push_back(duration);
          values.push_back(value);
        },
        [] {});
    if (start == 0.0) {
      check(durations == std::vector<double>({0, 0, 0.5, 1}), "frame cell durations");
      check(values == std::vector<double>({1.0, 0.1, 0.2 + 0.4, 0.3 + 0.05}), "frame parts added");
    } else {
      check(durations == std::vector<double>({0.75, 0, 0.5, 1, 1.25}), "frame point durations");
      check(values == std::vector<double>({1.0, 0.1, 0.2, 0.3 + 0.05, 0.4}),
            "frame point mass kept");
    }
    check(smkov::prob_frame::count_rows(source, 100, [] {}) == values.size(), "frame row count");

    // Selected rows: the second recording, at the durations 0.5 and 1.25, one
    // of them computed with a rounding error.
    auto selected = source;
    selected.recordings = smkov::prob_frame::recordings_at(times, 2, times + 1, 1, 2);
    selected.durations = {1.25, 0.1 * 3 + 0.2};
    std::vector<double> kept;
    smkov::prob_frame::for_each_row(
        selected,
        [&](std::size_t t, std::size_t, std::size_t, double duration, double) {
          check(t == 1, "frame selected recording");
          kept.push_back(duration);
        },
        [] {});
    check(kept == (start == 0.0 ? std::vector<double>({0.5}) : std::vector<double>({0.5, 1.25})),
          "frame selected durations");
    bool too_long = false;
    try {
      smkov::prob_frame::count_rows(source, 2, [] {});
    } catch (const smkov::error&) {
      too_long = true;
    }
    check(too_long, "probability rows beyond a column");
  }
  const double unrecorded = 0.25;
  bool refused = false;
  try {
    smkov::prob_frame::recordings_at(times, 2, &unrecorded, 1, 2);
  } catch (const smkov::error&) {
    refused = true;
  }
  check(refused, "a time without a recording");

  // Multi-state, multi-individual selection on duration and state frames.
  {
    const double t3[] = {0.0, 0.5, 1.0};
    // 3 times x 2 individuals x 2 states, column-major
    const double occ[] = {
        1.0, 0.8, 0.6,  // b=0, s=0
        1.0, 0.7, 0.5,  // b=1, s=0
        0.0, 0.2, 0.4,  // b=0, s=1
        0.0, 0.3, 0.5   // b=1, s=1
    };
    const double pm_s0[] = {1.0, 0.5, 0.2, 1.0, 0.4, 0.1};
    const double weights[] = {10.0, 20.0};
    smkov::prob_frame::StateSource ss;
    ss.times = 3;
    ss.individuals = 2;
    ss.states = 2;
    ss.time = t3;
    ss.values = occ;
    ss.point = {pm_s0, nullptr};
    ss.recordings = smkov::prob_frame::recordings_at(t3, 3, t3 + 2, 1, 2);
    ss.individuals_sel = {1};
    ss.states_sel = {1};
    check(smkov::prob_frame::state_rows(ss, false, 100) == 1, "selected state rows");
    std::vector<double> t_out(1), v_out(1), p_out(1);
    std::vector<std::size_t> b_out(1), s_out(1);
    smkov::prob_frame::fill_state_frame(
        ss, [&](std::size_t r, std::size_t b) { b_out[r] = b; },
        [&](std::size_t r, std::size_t s) { s_out[r] = s; }, t_out.data(), v_out.data(),
        p_out.data());
    check(t_out[0] == 1.0 && b_out[0] == 1 && s_out[0] == 1, "selected state keys");
    check(v_out[0] == 0.5 && p_out[0] == 0.0, "selected state values");

    // Weighted portfolio over selected state and time.
    ss.individuals_sel.clear();
    ss.weights = weights;
    ss.weight_count = 2;
    check(smkov::prob_frame::state_rows(ss, true, 100) == 1, "portfolio state rows");
    smkov::prob_frame::fill_portfolio_state_frame(
        ss, [&](std::size_t r, std::size_t s) { s_out[r] = s; }, t_out.data(), v_out.data());
    check(std::fabs(v_out[0] - (10.0 * 0.4 + 20.0 * 0.5)) < 1e-12, "portfolio state expected");

    // Duration frame with individuals_sel and states_sel.
    const double dens[] = {
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6,  // s=0, cell=0
        0.0, 0.1, 0.2, 0.0, 0.3, 0.4   // s=1, cell=0
    };
    smkov::prob_frame::Source ds;
    ds.times = 3;
    ds.individuals = 2;
    ds.states = 2;
    ds.cells = 1;
    ds.time = t3;
    ds.steps_per_unit = 2;
    ds.density = dens;
    ds.recordings = {2};
    ds.individuals_sel = {1};
    ds.states_sel = {1};
    ds.durations = {0.0};
    std::vector<double> d_vals;
    smkov::prob_frame::for_each_row(
        ds,
        [&](std::size_t t, std::size_t b, std::size_t s, double d, double v) {
          check(t == 2 && b == 1 && s == 1 && d == 0.0, "duration selected indices");
          d_vals.push_back(v);
        },
        [] {});
    check(d_vals == std::vector<double>({0.4}), "duration selected value");
  }
}

void check_view_frame_selection() {
  const double times[] = {0.0, 1.0, 2.0, 3.0, 4.0};
  const auto win = smkov::view_frame::select_intervals(times, 5, true, 1.0, true, 3.0, 12.0);
  check(win.begin == 1 && win.end == 3 && win.count() == 2, "selected interval window");
  // Grid-snap tolerance: 3 * 0.1 matches 0.3.
  const double tenths[] = {0.0, 0.1, 0.2, 0.3, 0.4};
  const auto snap = smkov::view_frame::select_intervals(tenths, 5, true, 0.1 * 3, true, 0.4, 10.0);
  check(snap.begin == 3 && snap.end == 4, "interval window grid snap");
  // Leaf slice copy for [4 intervals x 3 individuals].
  const double leaf[] = {
      1,   2,   3,   4,   // b=0
      10,  20,  30,  40,  // b=1
      100, 200, 300, 400  // b=2
  };
  const std::size_t sel_b[] = {1};
  std::vector<double> sliced(2);
  smkov::view_frame::copy_selected_streamed_leaf(leaf, 4, win, 3, sel_b, 1, sliced.data());
  check(sliced == std::vector<double>({20.0, 30.0}), "selected streamed leaf copy");

  // Long cashflow extraction: per-individual window + portfolio weighted window.
  smkov::view_frame::CashflowSelection cs;
  cs.times = times;
  cs.time_count = 5;
  const double horizons[] = {4.0};
  cs.horizons = horizons;
  cs.horizon_count = 1;
  cs.individuals = 3;
  cs.has_from = true;
  cs.from_val = 1.0;
  cs.has_to = true;
  cs.to_val = 3.0;
  cs.individuals_sel = {0, 2};
  const double weights[] = {2.0, 5.0, 3.0};
  cs.weights = weights;
  cs.weight_count = 3;
  cs.portfolio = true;
  const std::size_t n_rows = smkov::view_frame::cashflow_leaf_rows(cs, true, win, 1.0, 100);
  check(n_rows == 2, "cashflow portfolio window rows");
  std::vector<double> f_out(2), t_out(2), v_out(2);
  smkov::view_frame::fill_cashflow_leaf(cs, leaf, true, win, 1.0, 0, f_out.data(), t_out.data(),
                                        v_out.data(), [](std::size_t, std::size_t) {});
  check(f_out == std::vector<double>({1.0, 2.0}) && t_out == std::vector<double>({2.0, 3.0}),
        "cashflow window bounds");
  check(v_out == std::vector<double>({2.0 * 2.0 + 3.0 * 200.0, 2.0 * 3.0 + 3.0 * 300.0}),
        "cashflow portfolio weighted sum");

  bool bad_bounds = false;
  try {
    smkov::view_frame::select_intervals(times, 5, true, 3.0, true, 1.0, 1.0);
  } catch (const smkov::error&) {
    bad_bounds = true;
  }
  check(bad_bounds, "reversed interval bounds rejected");
}

// One person and many steps in a model with a cycle are split over time, where the
// blocks are joined as matrix products. Compare with one thread, which steps through
// time, and with the closed form for constant intensities.
void check_cycle_split_over_time() {
  const model::Transition onset{"well", "ill"};
  const model::Transition recovery{"ill", "well"};
  for (const bool varying : {false, true}) {
    const auto rate = [varying](double level) {
      return varying ? model::Function(
                           [level](double t, double, int) { return level * (1.0 + 0.5 * t); },
                           model::Function::time)
                     : model::Function(level);
    };
    const model::Model cycle({"well", "ill"}, {onset, recovery},
                             {{onset, rate(0.3)}, {recovery, rate(0.8)}});
    model::SolveRequest request;
    request.individuals = 1;
    request.grid.steps_per_unit = std::max(512, smkov::threading::kMinStepsPerWorker);
    request.grid.record_every = request.grid.steps_per_unit;
    request.horizons = {4.0};
    request.initial = {{"well", {1.0}, {0.0}}};
    request.outputs = {model::ProbabilityOutput{"p", smkov::plan::OUTPUT_STATE},
                       model::CashflowOutput{"paid", model::VIEW_TOTAL, {}, false}};
    model::CashflowPayment payment;
    payment.where = std::string("ill");
    payment.amount = 10.0;
    const model::Cashflows cashflows{{{"benefit", model::STATE_RATE, {payment}}}, {}};
    const auto stepped = model::solve(cycle, request, cashflows, model::Execution(1));
    bool split = false;
    model::Execution execution(4);
    execution.device = [&](auto& solver, const auto&, const auto& cpu) {
      split = smkov::time_scan::markov_eligible(solver, 4);
      cpu(4);
    };
    const auto joined = model::solve(cycle, request, cashflows, execution);
    check(split, "a cycle with one person and many steps is split over time");
    for (std::size_t o = 0; o < stepped.outputs.size(); ++o) {
      const auto& want = stepped.outputs[o].arrays.at(0).values;
      const auto& got = joined.outputs[o].arrays.at(0).values;
      check(want.size() == got.size(), "split over time returns the same shape");
      for (std::size_t i = 0; i < want.size(); ++i)
        check(std::fabs(got[i] - want[i]) <= 1e-11 * std::fmax(1.0, std::fabs(want[i])),
              "split over time gives the same values as one thread");
    }
    const auto& occupancy = joined.outputs[0].arrays.at(0).values;
    for (int year = 0; year <= 4 && !varying; ++year) {
      const double ill = 0.3 / 1.1 * (1.0 - std::exp(-1.1 * year));
      check(std::fabs(occupancy[static_cast<std::size_t>(5 + year)] - ill) < 1e-5,
            "split over time matches the closed form");
    }
  }
}

int main() {
  const model::Transition death{"alive", "dead"};
  const model::Model survival({"alive", "dead"}, {death}, {{death, 0.1}});
  model::SolveRequest request;
  request.initial = {{"alive"}};
  request.grid.horizon = 10;
  request.grid.steps_per_unit = 12;
  request.grid.record_every = 12;
  const auto survival_result = model::solve(survival, request);
  const auto& occupancy = survival_result.at("occupancy").arrays.at(0);
  check(occupancy.dimensions == std::vector<int>({11, 1, 2}), "occupancy dimensions");
  check(occupancy.axes == std::vector<std::string>({"time", "individual", "state"}),
        "occupancy axes");
  check(std::fabs(occupancy.values.at(10) - std::exp(-1.0)) < 1e-12, "closed-form survival");

  const model::Transition onset{"healthy", "disabled"};
  const model::Transition mortality{"healthy", "dead"};
  const model::Transition disabled_death{"disabled", "dead"};
  const std::vector<double> age{40, 50, 60};
  using F = model::Function;
  const model::Model disability(
      {"healthy", "disabled", "dead"}, {onset, mortality, disabled_death},
      {{onset,
        F([&](double t, double, int i) { return 0.002 * std::exp(0.05 * (age[i] + t - 40)); },
          F::time | F::individual)},
       {mortality,
        F([&](double t, double, int i) { return 0.0005 * std::exp(0.08 * (age[i] + t - 40)); },
          F::time | F::individual)},
       {disabled_death, F([&](double t, double d, int i) {
          return 0.02 + 0.001 * (age[i] + t - 40) + 0.05 * std::exp(-2 * d);
        })}});
  model::Cashflows cashflows;
  cashflows.components = {{"annuity",
                           model::STATE_RATE,
                           {{std::string("disabled"),
                             F([](double, double d, int) { return 1 + 0.1 * d; }, F::duration),
                             {},
                             "",
                             1}}},
                          {"death", model::TRANSITION_LUMP, {{mortality, 1, {}, "", 1}}}};
  request.initial = {{"healthy"}};
  request.individuals = static_cast<int>(age.size());
  request.outputs = {model::present_value("pv", std::expm1(0.03), {"annuity"}),
                     model::ProbabilityOutput{}};
  const auto result = model::solve(disability, request, cashflows);
  check(result.outputs.size() == 2 && result.outputs[0].name == "pv", "request order");
  check(result.states == std::vector<std::string>({"healthy", "disabled", "dead"}),
        "result state names");

  // Independently computed through the R package for the same model.
  const double expected[] = {0.96695004109352922,  0.94192541799452689,  0.89720171205220012,
                             0.022093471673880864, 0.034402680360987044, 0.052975352600787097};
  const double pv[] = {0.11324959855973084, 0.17919792486909064, 0.2818608829124547};
  const auto& probabilities = result.at("occupancy").arrays.at(0);
  const auto& present = result.at("pv").arrays.at(0);
  check(probabilities.dimensions == std::vector<int>({11, 3, 3}),
        "portfolio probability dimensions");
  for (int i = 0; i < request.individuals; ++i) {
    check(std::fabs(probabilities.values.at(10 + 11 * i) - expected[i]) < 1e-12,
          "healthy occupancy");
    const double healthy = probabilities.values.at(10 + 11 * i);
    const double disabled = probabilities.values.at(10 + 11 * (i + 3));
    const double dead = probabilities.values.at(10 + 11 * (i + 6));
    check(std::fabs(disabled - expected[3 + i]) < 1e-12, "disabled occupancy");
    check(std::fabs(healthy + disabled + dead - 1) < 1e-12, "total mass");
    check(std::fabs(present.values.at(i) - pv[i]) < 1e-12, "present value");
  }

  request.outputs = {model::CashflowOutput{"death", model::VIEW_RAW_ONE, {"death"}, false, 1}};
  const auto payments = model::solve(disability, request, cashflows);
  check(payments.outputs.size() == 1, "cashflows-only solve");
  check(payments.at("death").arrays.at(0).dimensions == std::vector<int>({10, 3}),
        "stream dimensions");

  // A table's columns are sums that may share components.
  model::CashflowOutput table{"table", model::VIEW_TABLE, {}, true, 1};
  table.columns = {{"both", {"annuity", "death"}}, {"death", {"death"}}};
  request.outputs = {
      table, model::CashflowOutput{"both", model::VIEW_GROUP, {"annuity", "death"}, true, 1},
      model::CashflowOutput{"death", model::VIEW_RAW_ONE, {"death"}, true, 1}};
  const auto tabled = model::solve(disability, request, cashflows);
  for (int column = 0; column < 2; ++column) {
    const auto& sum = tabled.at("table").arrays.at(column);
    const auto& alone = tabled.at(column == 0 ? "both" : "death").arrays.at(0);
    check(sum.name == table.columns[column].name, "table column name");
    check(sum.values == alone.values && sum.values.at(0) > 0, "table column sum");
  }

  // A view frame: a row per individual and interval, the intervals of an
  // individual together, so a leaf (interval x individual) is a value column
  // as it is and only the keys are written.
  const double times[] = {0.0, 0.5, 1.0};
  const std::size_t rows = smkov::view_frame::streamed_rows(2, 3, 100);
  std::vector<int> ids(rows);
  std::vector<double> from(rows);
  std::vector<double> to(rows);
  smkov::view_frame::fill_streamed_keys(
      2, 3, times, [&](std::size_t row, int b) { ids[row] = b; }, from.data(), to.data());
  check(ids == std::vector<int>({0, 0, 1, 1, 2, 2}), "frame ids");
  check(from == std::vector<double>({0, 0.5, 0, 0.5, 0, 0.5}), "frame interval starts");
  check(to == std::vector<double>({0.5, 1, 0.5, 1, 0.5, 1}), "frame interval ends");
  bool too_many = false;
  try {
    smkov::view_frame::streamed_rows(20, 10, 100);
  } catch (const smkov::error&) {
    too_many = true;
  }
  check(too_many, "frame rows beyond a column");

  // A framed view cannot have a column named like a key; a cumulated frame
  // has only `id`.
  const auto frame_refused = [&](model::CashflowOutput output) {
    output.frame = true;
    request.outputs = {output};
    try {
      model::solve(disability, request, cashflows);
    } catch (const smkov::error&) {
      return true;
    }
    return false;
  };
  check(frame_refused({"to", model::VIEW_GROUP, {"death"}, false, 1}), "streamed key name");
  check(!frame_refused({"to", model::VIEW_GROUP, {"death"}, true, 1}), "cumulated interval name");
  check(frame_refused({"id", model::VIEW_GROUP, {"death"}, true, 1}), "cumulated id name");
  model::CashflowOutput keyed{"t", model::VIEW_TABLE, {}, false, 1};
  keyed.columns = {{"from", {"death"}}};
  check(frame_refused(keyed), "table column key name");

  check_probability_frame();
  check_weighted_portfolio();
  check_view_frame_selection();
  check_cycle_split_over_time();

  // Verify IR (JIT + axis splitting, bytecode + inseparable native) and
  // compile-time specialized SM_POINT_FUNCTION agree with scalar callbacks to 1e-12.
  {
    namespace ir = smkov::ir;
    const double none = ir::missing_value();
    const std::vector<double> ages{35.0, 48.0, 62.0, 71.0};
    const std::vector<double> scale{0.008};
    const int n_ind = static_cast<int>(ages.size());

    // Build IR for separable onset: 0.002 * exp(0.05 * (age + t - 40))
    ir::Graph g_onset;
    const int ot = g_onset.add("leaf", {}, none, "t");
    const int oage = g_onset.add("leaf", {}, none, "age");
    const int o_out = g_onset.add(
        "*", {g_onset.add("const", {}, 0.002),
              g_onset.add("exp", {g_onset.add(
                                     "*", {g_onset.add("const", {}, 0.05),
                                           g_onset.add("-", {g_onset.add("+", {oage, ot}),
                                                             g_onset.add("const", {}, 40.0)})})})});

    // Build IR for inseparable 3-axis disabled death:
    //   scale * exp(0.05 * (age + t - 40) - 0.25 * d / (1 + 0.01 * age))
    ir::Graph g_dd;
    const int dt = g_dd.add("leaf", {}, none, "t");
    const int dd = g_dd.add("leaf", {}, none, "d");
    const int dage = g_dd.add("leaf", {}, none, "age");
    const int dscale = g_dd.add("leaf", {}, none, "scale");
    const int d_term1 =
        g_dd.add("*", {g_dd.add("const", {}, 0.05),
                       g_dd.add("-", {g_dd.add("+", {dage, dt}), g_dd.add("const", {}, 40.0)})});
    const int d_denom = g_dd.add(
        "+", {g_dd.add("const", {}, 1.0), g_dd.add("*", {g_dd.add("const", {}, 0.01), dage})});
    const int d_term2 = g_dd.add("/", {g_dd.add("*", {g_dd.add("const", {}, 0.25), dd}), d_denom});
    const int d_out = g_dd.add("*", {dscale, g_dd.add("exp", {g_dd.add("-", {d_term1, d_term2})})});

    const auto run_with = [&](const model::Function& f_onset, const model::Function& f_dd) {
      const model::Model m({"healthy", "disabled", "dead"}, {onset, mortality, disabled_death},
                           {{onset, f_onset}, {mortality, 0.001}, {disabled_death, f_dd}});
      model::SolveRequest req;
      req.initial = {{"healthy"}};
      req.grid.horizon = 8;
      req.grid.steps_per_unit = 6;
      req.grid.record_every = 12;
      req.individuals = n_ind;
      req.outputs = {model::ProbabilityOutput{"occupancy"}, model::present_value("pv", 0.03)};
      model::Cashflows cf;
      cf.components = {{"benefit", model::STATE_RATE, {{std::string("disabled"), 100.0, {}, ""}}}};
      return model::solve(m, req, cf, model::Execution(2));
    };

    const auto ref = run_with(
        F([&](double t, double, int i) { return 0.002 * std::exp(0.05 * (ages[i] + t - 40.0)); },
          F::time | F::individual),
        F([&](double t, double d, int i) {
          return scale[0] *
                 std::exp(0.05 * (ages[i] + t - 40.0) - 0.25 * d / (1.0 + 0.01 * ages[i]));
        }));

    const auto ir_jit = run_with(
        F::from_ir(g_onset, o_out, {"age"}, {ages.data()}, n_ind, {}, {}, true, true),
        F::from_ir(g_dd, d_out, {"age"}, {ages.data()}, n_ind, {"scale"}, {scale}, true, true));

    const auto ir_bc = run_with(
        F::from_ir(g_onset, o_out, {"age"}, {ages.data()}, n_ind, {}, {}, false, false),
        F::from_ir(g_dd, d_out, {"age"}, {ages.data()}, n_ind, {"scale"}, {scale}, false, false));

    std::vector<double> par_guarded(1u + smkov::runtime::kParGuardSize,
                                    std::numeric_limits<double>::quiet_NaN());
    par_guarded[0] = scale[0];
    const auto cpp_point =
        run_with(F::from_ir(g_onset, o_out, {"age"}, {ages.data()}, n_ind, {}, {}, true, true),
                 F::from_point<cpp_inseparable_hazard>(ages.data(), ages.size(), par_guarded.data(),
                                                       par_guarded.size(), F::all));

    const auto check_close_res = [&](const model::Result& got, const char* label) {
      for (const char* name : {"occupancy", "pv"}) {
        const auto& a = ref.at(name).arrays.at(0).values;
        const auto& b = got.at(name).arrays.at(0).values;
        check(a.size() == b.size(), label);
        for (std::size_t k = 0; k < a.size(); ++k) {
          const double tol = 1e-12 * std::fmax(1.0, std::fabs(a[k]));
          if (std::fabs(a[k] - b[k]) > tol) {
            check(false, label);
            break;
          }
        }
      }
    };
    check_close_res(ir_jit, "IR JIT matches scalar reference");
    check_close_res(ir_bc, "IR bytecode matches scalar reference");
    check_close_res(cpp_point, "SM_POINT_FUNCTION matches scalar reference");

    // A sum of products reads each part on the grid of its own axes and gives the numbers of
    // the function as written; split_mismatch() compares the two at a few points.
    {
      const auto whole = F::from_point<cpp_inseparable_hazard>(
          ages.data(), ages.size(), par_guarded.data(), par_guarded.size(), F::all);
      const auto of_time =
          F::from_point<cpp_hazard_of_time>(ages.data(), ages.size(), par_guarded.data(),
                                            par_guarded.size(), F::time | F::individual);
      const auto of_duration =
          F::from_point<cpp_hazard_of_duration>(ages.data(), ages.size(), par_guarded.data(),
                                                par_guarded.size(), F::duration | F::individual);
      const auto split = F::sum_of_products({{of_time, of_duration}, {F(0.0)}});
      check(split.axes == F::all && !split.is_constant(), "sum of products reads every axis");
      const auto onset =
          F::from_ir(g_onset, o_out, {"age"}, {ages.data()}, n_ind, {}, {}, true, true);
      check_close_res(run_with(onset, split), "sum of products matches scalar reference");
      check(model::split_mismatch(whole, split, n_ind, 8.0, 1.0 / 6).empty(),
            "split parts agree with the whole");
      const auto wrong = F::sum_of_products({{of_time, of_duration}, {F(1e-6)}});
      check(model::split_mismatch(whole, wrong, n_ind, 8.0, 1.0 / 6).find("individual 1") !=
                std::string::npos,
            "a split that differs is found");
      const double inf = std::numeric_limits<double>::infinity();
      const F up(inf);
      check(
          model::split_mismatch(up, F::sum_of_products({{F(inf)}}), n_ind, 8.0, 1.0 / 6).empty() &&
              !model::split_mismatch(up, F::sum_of_products({{F(-inf)}}), n_ind, 8.0, 1.0 / 6)
                   .empty(),
          "a split with the opposite infinity is found");
      bool refused = false;
      try {
        F::sum_of_products({{of_time, F([](double, double, int) { return 1.0; })}});
      } catch (const smkov::error&) {
        refused = true;
      }
      check(refused, "a callback cannot be part of a sum of products");
    }

    // A block callback gets the points of a whole table in few calls and gives the same
    // numbers as the scalar callback, which evaluates one point per call.
    {
      int calls = 0;
      std::size_t points = 0;
      const auto block = F::from_block([&](const double* t, const double* d, const int* individual,
                                           std::size_t count, double* out) {
        ++calls;
        points += count;
        for (std::size_t j = 0; j < count; ++j) {
          const double age_j = ages[static_cast<std::size_t>(individual[j])];
          out[j] = scale[0] *
                   std::exp(0.05 * (age_j + t[j] - 40.0) - 0.25 * d[j] / (1.0 + 0.01 * age_j));
        }
      });
      const auto blocked = run_with(
          F::from_ir(g_onset, o_out, {"age"}, {ages.data()}, n_ind, {}, {}, true, true), block);
      check_close_res(blocked, "block callback matches scalar reference");
      check(calls > 0 && static_cast<std::size_t>(calls) * 4 <= points,
            "block callback evaluates many points per call");
      check(!block.is_constant() && block.is_callback(), "block callback is a callback");

      // A callback is asked only for durations that mass can have: at most the time elapsed,
      // plus one step of 1/6. Outside them both kinds may be undefined.
      const auto hazard = [&](double t, double d, int individual) {
        if (d > t + 1.0 / 6.0 + 1e-12)
          return std::numeric_limits<double>::quiet_NaN();
        const double age_j = ages[static_cast<std::size_t>(individual)];
        return scale[0] * std::exp(0.05 * (age_j + t - 40.0) - 0.25 * d / (1.0 + 0.01 * age_j));
      };
      const auto onset_fn =
          F::from_ir(g_onset, o_out, {"age"}, {ages.data()}, n_ind, {}, {}, true, true);
      check_close_res(run_with(onset_fn, F(hazard)), "per-point callback skips empty cells");
      const auto partial =
          F::from_block([&](const double* t, const double* d, const int* individual,
                            std::size_t count, double* out) {
            for (std::size_t j = 0; j < count; ++j)
              out[j] = hazard(t[j], d[j], individual[j]);
          });
      check_close_res(run_with(onset_fn, partial), "block callback skips empty cells");
    }

    // The message names the individual of the request, also when the people who start in
    // different states are solved apart. log(age - 40) is not finite for age 38 at index 2.
    {
      const int limit = g_onset.add("const", {}, 40.0);
      const int bad =
          g_onset.add("log", {g_onset.add("-", {g_onset.add("leaf", {}, none, "age"), limit})});
      const std::vector<double> ages{45.0, 50.0, 38.0, 55.0};
      const model::Transition onset{"healthy", "ill"};
      const model::Transition death{"ill", "dead"};
      const model::Model m(
          {"healthy", "ill", "dead"}, {onset, death},
          {{onset, 0.1}, {death, F::from_ir(g_onset, bad, {"age"}, {ages.data()}, 4)}});
      model::SolveRequest request;
      request.individuals = 4;
      request.initial = {{"healthy", {1, 0, 0, 1}}, {"ill", {0, 1, 1, 0}}};
      request.grid.horizon = 2;
      request.grid.steps_per_unit = 4;
      std::string message;
      try {
        (void)model::solve(m, request, {}, model::Execution(1));
      } catch (const smkov::error& error) {
        message = error.what();
      }
      check(message.find("individual 2 ") != std::string::npos, "non-finite value names the row");

      // A block callback of people solved apart sees their indices in the request, and a
      // non-finite value names that individual too.
      std::vector<int> seen;
      const auto block = F::from_block(
          [&](const double*, const double*, const int* individual, std::size_t count, double* out) {
            for (std::size_t j = 0; j < count; ++j) {
              seen.push_back(individual[j]);
              out[j] = individual[j] == 2 ? std::nan("") : 0.1;
            }
          });
      const model::Model split({"healthy", "ill", "dead"}, {onset, death},
                               {{onset, 0.1}, {death, block}});
      message.clear();
      try {
        (void)model::solve(split, request, {}, model::Execution(1));
      } catch (const smkov::error& error) {
        message = error.what();
      }
      check(message.find("individual 2 ") != std::string::npos,
            "non-finite block value names the row");
      check(std::all_of(seen.begin(), seen.end(), [](int i) { return i >= 0 && i < 4; }),
            "block callback sees request indices");
    }

    // People share a batch only while a callback's table over their steps and duration cells
    // stays within the memory limit.
    {
      const auto block =
          F::from_block([](const double*, const double*, const int*, std::size_t count,
                           double* out) { std::fill(out, out + count, 0.01); });
      const model::Transition die{"alive", "dead"};
      const model::Model with_block({"alive", "dead"}, {die}, {{die, block}});
      const model::Model with_number({"alive", "dead"}, {die}, {{die, 0.01}});
      smkov::plan::GridInput grid;
      grid.horizon = 100;
      grid.steps_per_unit = 12;
      const int limited = model::detail::callback_batch_size(with_block, {}, grid, 2000);
      const double per_person = 8.0 * 1200.0 * 1200.0;
      check(limited >= 1 && limited < 2000 &&
                limited * per_person <= model::detail::kCallbackTableBytes,
            "callback tables limit the batch");
      check(model::detail::callback_batch_size(with_number, {}, grid, 2000) == 2000,
            "batches without callbacks keep their size");
      const F point([](double, double, int) { return 0.01; });
      const model::Model with_point({"alive", "dead"}, {die}, {{die, point}});
      check(model::detail::callback_batch_size(with_point, {}, grid, 2000) == 2000,
            "per-point callbacks keep their batch size");
    }

    // Non-finite covariate rejected at boundary.
    const std::vector<double> bad_age{35.0, std::numeric_limits<double>::quiet_NaN()};
    bool caught = false;
    try {
      (void)F::from_ir(g_onset, o_out, {"age"}, {bad_age.data()}, 2);
    } catch (const smkov::error&) {
      caught = true;
    }
    check(caught, "IR from_ir rejects non-finite covariate");
  }

  // Weighted/signed views (VIEW_GROUP and VIEW_TABLE with per-source coefficients).
  {
    const model::Transition to_dead{"alive", "dead"};
    const model::Model m({"alive", "dead"}, {to_dead}, {{to_dead, 0.05}});
    model::Cashflows cf;
    cf.components = {
        {"benefit", model::STATE_RATE, {{std::string("alive"), 100.0, {}, ""}}},
        {"premium", model::STATE_RATE, {{std::string("alive"), 40.0, {}, ""}}},
        {"lump", model::TRANSITION_LUMP, {{to_dead, 500.0, {}, ""}}},
    };
    model::CashflowOutput raw;
    raw.name = "raw";
    raw.type = model::VIEW_RAW_ALL;
    raw.terminal = true;

    model::CashflowOutput net_grp;
    net_grp.name = "net";
    net_grp.type = model::VIEW_GROUP;
    net_grp.members = {"benefit", "premium", "lump"};
    net_grp.coeffs = {1.5, -2.0, 0.5};
    net_grp.terminal = true;

    model::CashflowOutput tbl;
    tbl.name = "tbl";
    tbl.type = model::VIEW_TABLE;
    tbl.terminal = true;
    tbl.columns = {
        {"net", {"benefit", "premium"}, {1.0, -1.0}},
        {"scaled", {"benefit", "lump"}, {0.25, -0.5}},
    };

    model::SolveRequest req;
    req.initial = {{"alive"}};
    req.grid.horizon = 5;
    req.grid.steps_per_unit = 12;
    req.grid.record_every = 12;
    req.individuals = 4;
    req.outputs = {raw, net_grp, tbl};

    const auto res = model::solve(m, req, cf, model::Execution(1));
    const auto& r_ben = res.at("raw").arrays.at(0).values;
    const auto& r_pre = res.at("raw").arrays.at(1).values;
    const auto& r_lmp = res.at("raw").arrays.at(2).values;
    const auto& r_net = res.at("net").arrays.at(0).values;
    const auto& t_net = res.at("tbl").arrays.at(0).values;
    const auto& t_scl = res.at("tbl").arrays.at(1).values;
    for (int i = 0; i < 4; ++i) {
      const double exp_net = 1.5 * r_ben[i] - 2.0 * r_pre[i] + 0.5 * r_lmp[i];
      const double exp_tnet = r_ben[i] - r_pre[i];
      const double exp_tscl = 0.25 * r_ben[i] - 0.5 * r_lmp[i];
      check(std::fabs(r_net[i] - exp_net) <= 1e-12 * std::fmax(1.0, std::fabs(exp_net)),
            "weighted VIEW_GROUP matches linear combination of raw");
      check(std::fabs(t_net[i] - exp_tnet) <= 1e-12 * std::fmax(1.0, std::fabs(exp_tnet)),
            "signed VIEW_TABLE net column");
      check(std::fabs(t_scl[i] - exp_tscl) <= 1e-12 * std::fmax(1.0, std::fabs(exp_tscl)),
            "scaled VIEW_TABLE column");
    }
  }

  // An arrow can appear inside a name when the endpoints are supplied separately.
  const model::Transition named{"a -> b", "c"};
  const model::Model typed({"a -> b", "c"}, {named}, {{named, 0.1}});
  request.initial = {{"a -> b"}};
  request.individuals = 3000;
  request.outputs = {model::ProbabilityOutput{}};
  int checks = 0;
  bool on_calling_thread = true;
  bool interrupted = false;
  const auto caller = std::this_thread::get_id();
  try {
    model::solve(typed, request, {}, {2, [&] {
                                        on_calling_thread = on_calling_thread &&
                                                            caller == std::this_thread::get_id();
                                        if (++checks == 2)
                                          throw std::runtime_error("interrupted");
                                      }});
  } catch (const std::runtime_error& e) {
    interrupted = std::string(e.what()) == "interrupted";
  }
  check(interrupted && on_calling_thread && checks == 2, "interrupt between blocks");

  // Default Execution uses all available threads, matches Execution(1), and invalid
  // individuals/threads report the specific offending field.
  {
    const model::Execution def_exec{};
    check(def_exec.threads == smkov::threading::max_threads(),
          "default Execution uses max_threads()");
    model::SolveRequest parity_req = request;
    parity_req.individuals = 16;
    const auto r_def = model::solve(typed, parity_req, {}, def_exec);
    const auto r_one = model::solve(typed, parity_req, {}, model::Execution(1));
    const auto plan = model::prepare_projection(typed, parity_req);
    const model::Model changed_rate({"a -> b", "c"}, {named}, {{named, 0.2}});
    const auto prepared = model::solve_prepared(plan, changed_rate, parity_req, {}, def_exec);
    const auto fresh = model::solve(changed_rate, parity_req, {}, def_exec);
    check(prepared.report.prepared_plan && !fresh.report.prepared_plan, "prepared solve used plan");
    check(prepared.outputs.at(0).arrays.at(0).values == fresh.outputs.at(0).arrays.at(0).values,
          "prepared solve binds a new rate with bit-identical results");
    auto other_start = parity_req;
    other_start.initial = {{"c"}};
    const auto other = model::solve_prepared(plan, changed_rate, other_start, {}, def_exec);
    check(!other.report.prepared_plan && other.states == std::vector<std::string>{"c"},
          "prepared solve replans when starting states change");
    const auto& v_def = r_def.outputs.at(0).arrays.at(0).values;
    const auto& v_one = r_one.outputs.at(0).arrays.at(0).values;
    check(v_def.size() == v_one.size(), "default and 1-thread results have same size");
    for (std::size_t i = 0; i < v_def.size(); ++i) {
      check(v_def[i] == v_one[i], "default Execution matches Execution(1) element-wise");
    }

    auto expect_msg = [&](const model::SolveRequest& r, const model::Execution& e,
                          const char* needle, const char* label) {
      bool saw = false;
      try {
        (void)model::solve(typed, r, {}, e);
      } catch (const std::exception& ex) {
        saw = std::string(ex.what()).find(needle) != std::string::npos;
      }
      check(saw, label);
    };
    model::SolveRequest bad_ind = parity_req;
    bad_ind.individuals = 0;
    expect_msg(bad_ind, model::Execution(1), "individuals",
               "zero individuals error names individuals");
    expect_msg(parity_req, model::Execution(0), "threads", "zero threads error names threads");
    model::Execution bad_batch(1);
    bad_batch.batch_size = 0;
    expect_msg(parity_req, bad_batch, "batch_size", "zero batch_size error names batch_size");

    // Streaming portfolio scatter is bit-identical across batch_size = 3, 17, 2000, INT_MAX
    // on both heterogeneous multi-group portfolios and homogeneous batched portfolios.
    const model::Transition id01{"H", "D"}, id02{"H", "X"}, id12{"D", "X"};
    const model::Model id_model(
        {"H", "D", "X"}, {id01, id02, id12},
        {{id01, 0.04},
         {id02, 0.01},
         {id12, model::Function([](double t, double d, int) { return 0.05 + 0.01 * d + 0.002 * t; },
                                model::Function::time | model::Function::duration)}});
    model::Cashflows id_cf;
    model::CashflowPayment id_pay;
    id_pay.where = std::string("D");
    id_pay.amount = model::Function(50.0);
    id_cf.components.push_back({"ben", model::STATE_RATE, {id_pay}});
    const int nb = 41;
    std::vector<double> mH(nb), mD(nb), horiz(nb);
    for (int i = 0; i < nb; ++i) {
      mH[i] = (i % 3 == 0) ? 0.0 : 1.0;
      mD[i] = (i % 3 == 0) ? 1.0 : 0.0;
      horiz[i] = (i % 2 == 0) ? 2.0 : 3.0;
    }
    model::SolveRequest id_req;
    id_req.individuals = nb;
    id_req.initial = {{"H", mH, {0.0}}, {"D", mD, {0.0}}};
    id_req.grid.steps_per_unit = 4;
    id_req.grid.record_every = 4;
    id_req.horizons = horiz;
    id_req.outputs = {
        model::ProbabilityOutput{"prob", smkov::plan::OUTPUT_FULL},
        model::CashflowOutput{"stream", model::VIEW_TOTAL, {}, false, model::Function(1.0)},
        model::CashflowOutput{"pv", model::VIEW_TOTAL, {}, true, model::Function(1.0)},
    };
    model::Execution ex_ref(2);
    ex_ref.batch_size = std::numeric_limits<int>::max();
    const auto res_ref = model::solve(id_model, id_req, id_cf, ex_ref);
    for (int bs : {3, 17, 2000}) {
      model::Execution ex_b(2);
      ex_b.batch_size = bs;
      const auto res_b = model::solve(id_model, id_req, id_cf, ex_b);
      check(res_b.outputs.size() == res_ref.outputs.size(), "batched output count matches");
      for (std::size_t oi = 0; oi < res_ref.outputs.size(); ++oi) {
        const auto& a_ref = res_ref.outputs[oi].arrays;
        const auto& a_b = res_b.outputs[oi].arrays;
        check(a_b.size() == a_ref.size(), "batched array count matches");
        for (std::size_t ai = 0; ai < a_ref.size(); ++ai) {
          check(a_b[ai].values.size() == a_ref[ai].values.size(), "batched array size matches");
          for (std::size_t k = 0; k < a_ref[ai].values.size(); ++k) {
            const double x = a_ref[ai].values[k];
            const double y = a_b[ai].values[k];
            const bool eq = (std::isnan(x) && std::isnan(y)) || (x == y);
            check(eq, "streaming scatter matches INT_MAX bit-for-bit across batch sizes");
          }
        }
      }
      // describe() must match the exact grid, states, and output byte sizes of solve().
      const auto desc = model::describe(id_model, id_req, id_cf, ex_b);
      check(desc.individuals == nb, "describe individuals");
      check(desc.states == res_b.states, "describe reachable states");
      check(desc.times == res_b.times, "describe recording times");
      check(desc.batches == static_cast<int>(desc.buckets.size()) && desc.batches >= 1,
            "describe portfolio buckets");
      check(res_b.buckets.size() == desc.buckets.size(), "solve buckets match describe count");
      for (std::size_t bi = 0; bi < desc.buckets.size(); ++bi) {
        check(res_b.buckets[bi].individuals == desc.buckets[bi].individuals &&
                  res_b.buckets[bi].initial_states == desc.buckets[bi].initial_states &&
                  res_b.buckets[bi].min_steps == desc.buckets[bi].min_steps &&
                  res_b.buckets[bi].max_steps == desc.buckets[bi].max_steps &&
                  res_b.buckets[bi].uniform_horizon == desc.buckets[bi].uniform_horizon,
              "solve bucket plan matches describe");
      }
      check(desc.outputs.size() == res_b.outputs.size(), "describe output count");
      for (std::size_t oi = 0; oi < desc.outputs.size(); ++oi) {
        check(desc.outputs[oi].name == res_b.outputs[oi].name, "describe output name");
        if (!desc.outputs[oi].is_probability) {
          double actual_bytes = 0.0;
          for (const auto& arr : res_b.outputs[oi].arrays)
            actual_bytes += 8.0 * static_cast<double>(arr.values.size());
          check(desc.outputs[oi].bytes == actual_bytes, "describe view bytes match solve");
        }
      }
    }
    // Overflow-safe byte sizing above INT_MAX without allocating solver buffers.
    model::SolveRequest huge_req;
    huge_req.individuals = 50000;
    huge_req.initial = {{"H"}};
    huge_req.grid.steps = 50000;
    huge_req.grid.steps_per_unit = 1;
    huge_req.grid.record_every = 1;
    huge_req.outputs = {
        model::CashflowOutput{"stream", model::VIEW_TOTAL, {}, false, model::Function(1.0)}};
    const auto huge_desc = model::describe(id_model, huge_req, id_cf);
    check(huge_desc.outputs.size() == 1 &&
              huge_desc.outputs[0].bytes == 8.0 * 50000.0 * 50000.0,
          "describe computes >INT_MAX streamed bytes in double without overflow");
  }
  // End-to-end 1-thread vs multi-thread bit-identical parity across:
  // - cold parallel IR compilation of distinct IrFunctions,
  // - deferred small-table batching (< 16384 elements),
  // - shared row groups + precompute_grid + ungrouped single-row preparation,
  // - heterogeneous multi-group portfolio planning + scatter (individual & aggregated),
  // - parallel state frame extraction.
  {
    const int nb = 256;
    std::vector<double> age(nb), sex(nb), weight(nb), mH(nb), mD1(nb), mD2(nb), horiz(nb);
    for (int i = 0; i < nb; ++i) {
      age[i] = 30.0 + static_cast<double>(i % 25);
      sex[i] = static_cast<double>(i % 2);
      weight[i] = 1.0 + 0.1 * static_cast<double>(i % 5);
      mH[i] = (i % 4 == 0 || i % 4 == 1) ? 1.0 : 0.0;
      mD1[i] = (i % 4 == 2) ? 1.0 : 0.0;
      mD2[i] = (i % 4 == 3) ? 1.0 : 0.0;
      horiz[i] = (i % 3 == 0) ? 2.0 : ((i % 3 == 1) ? 3.0 : 4.0);
    }

    auto make_time_ir = [&](double base, double slope) {
      smkov::ir::Graph g;
      const double none = std::numeric_limits<double>::quiet_NaN();
      const int c_base = g.add("const", {}, base);
      const int c_slope = g.add("const", {}, slope);
      const int c_40 = g.add("const", {}, 40.0);
      const int a = g.add("leaf", {}, none, "age");
      const int t = g.add("leaf", {}, none, "t");
      const int x = g.add("-", {g.add("+", {a, t}), c_40});
      const int out = g.add("*", {c_base, g.add("exp", {g.add("*", {c_slope, x})})});
      return model::Function::from_ir(std::move(g), out, {"age"}, {age.data()}, nb);
    };
    auto make_dur_ir = [&](double base, double t_slope, double d_slope) {
      smkov::ir::Graph g;
      const double none = std::numeric_limits<double>::quiet_NaN();
      const int c_base = g.add("const", {}, base);
      const int c_ts = g.add("const", {}, t_slope);
      const int c_ds = g.add("const", {}, d_slope);
      const int c_40 = g.add("const", {}, 40.0);
      const int a = g.add("leaf", {}, none, "age");
      const int s = g.add("leaf", {}, none, "sex");
      const int t = g.add("leaf", {}, none, "t");
      const int d = g.add("leaf", {}, none, "d");
      const int lin = g.add(
          "+", {g.add("*", {c_ts, g.add("-", {g.add("+", {a, t}), c_40})}),
                g.add("*", {c_ds, g.add("+", {d, s})})});
      const int out = g.add("*", {c_base, g.add("exp", {lin})});
      return model::Function::from_ir(std::move(g), out, {"age", "sex"}, {age.data(), sex.data()},
                                      nb);
    };
    auto make_unique_dur_ir = [&](double base) {
      smkov::ir::Graph g;
      const double none = std::numeric_limits<double>::quiet_NaN();
      const int c_base = g.add("const", {}, base);
      const int c_one = g.add("const", {}, 1.0);
      const int c_half = g.add("const", {}, 0.5);
      const int a = g.add("leaf", {}, none, "age");
      const int d = g.add("leaf", {}, none, "d");
      const int out =
          g.add("/", {c_base, g.add("+", {c_one, g.add("*", {c_half, g.add("+", {d, a})})})});
      return model::Function::from_ir(std::move(g), out, {"age"}, {age.data()}, nb);
    };

    const model::Transition hd1{"H", "D1"}, hd2{"H", "D2"}, hx{"H", "X"}, d1x{"D1", "X"},
        d1h{"D1", "H"}, d2x{"D2", "X"};
    auto build_case = [&]() {
      model::Model m({"H", "D1", "D2", "X"}, {hd1, hd2, hx, d1x, d1h, d2x},
                     {{hd1, make_time_ir(0.03, 0.04)},
                      {hd2, make_time_ir(0.02, 0.03)},
                      {hx, make_time_ir(0.01, 0.05)},
                      {d1x, make_dur_ir(0.08, 0.02, -0.15)},
                      {d1h, make_dur_ir(0.06, 0.01, -0.20)},
                      {d2x, make_unique_dur_ir(0.12)}});
      model::Cashflows cf;
      cf.components = {
          {"ben_d1", model::STATE_RATE, {{std::string("D1"), make_dur_ir(100.0, 0.01, -0.05), {}, ""}}},
          {"lump_x", model::TRANSITION_LUMP, {{hd1, make_time_ir(500.0, 0.005), {}, ""}}},
      };
      return std::make_pair(std::move(m), std::move(cf));
    };

    auto assert_bit_identical = [&](const model::Result& a, const model::Result& b,
                                    const char* label) {
      check(a.outputs.size() == b.outputs.size(), label);
      for (std::size_t oi = 0; oi < a.outputs.size(); ++oi) {
        const auto& aa = a.outputs[oi].arrays;
        const auto& ba = b.outputs[oi].arrays;
        check(aa.size() == ba.size(), label);
        for (std::size_t ai = 0; ai < aa.size(); ++ai) {
          check(aa[ai].values.size() == ba[ai].values.size(), label);
          if (!aa[ai].values.empty()) {
            const bool eq =
                std::memcmp(aa[ai].values.data(), ba[ai].values.data(),
                            aa[ai].values.size() * sizeof(double)) == 0;
            check(eq, label);
          }
        }
      }
    };

    model::SolveRequest mt_req;
    mt_req.individuals = nb;
    mt_req.initial = {{"H", mH, {0.0}}, {"D1", mD1, {0.0}}, {"D2", mD2, {0.0}}};
    mt_req.grid.steps_per_unit = 4;
    mt_req.grid.record_every = 4;
    mt_req.horizons = horiz;
    mt_req.outputs = {
        model::ProbabilityOutput{"prob", smkov::plan::OUTPUT_FULL},
        model::CashflowOutput{"stream", model::VIEW_TOTAL, {}, false, make_time_ir(1.0, -0.02)},
        model::CashflowOutput{"pv", model::VIEW_TOTAL, {}, true, make_time_ir(1.0, -0.02)},
    };

    auto c1 = build_case();
    auto c4 = build_case();
    const auto r1 = model::solve(c1.first, mt_req, c1.second, model::Execution(1));
    const auto r4 = model::solve(c4.first, mt_req, c4.second, model::Execution(4));
    assert_bit_identical(r1, r4, "cold individual solve is bit-identical across 1 vs 4 threads");

    // Aggregated portfolio (exercises keyed grouping + parallel sum scatter).
    model::SolveRequest agg_req = mt_req;
    agg_req.aggregation = model::Aggregation{weight};
    auto a1 = build_case();
    auto a4 = build_case();
    const auto ra1 = model::solve(a1.first, agg_req, a1.second, model::Execution(1));
    const auto ra4 = model::solve(a4.first, agg_req, a4.second, model::Execution(4));
    assert_bit_identical(ra1, ra4, "cold aggregated solve is bit-identical across 1 vs 4 threads");

    // State frame extraction parity across 1 vs 4 threads (individual + portfolio).
    const auto& prob_arr = r1.at("prob").arrays.at(0);
    smkov::prob_frame::StateSource src;
    src.values = prob_arr.values.data();
    src.times = r1.times.size();
    src.individuals = static_cast<std::size_t>(nb);
    src.states = r1.states.size();
    src.time = r1.times.data();
    const std::size_t frame_n = src.times * src.individuals * src.states;
    std::vector<double> ft1(frame_n), fv1(frame_n), ft4(frame_n), fv4(frame_n);
    std::vector<std::size_t> fi1(frame_n), fs1(frame_n), fi4(frame_n), fs4(frame_n);
    smkov::prob_frame::fill_state_frame(
        src, [&](std::size_t r, std::size_t i) { fi1[r] = i; },
        [&](std::size_t r, std::size_t s) { fs1[r] = s; }, ft1.data(), fv1.data(), nullptr, 1);
    smkov::prob_frame::fill_state_frame(
        src, [&](std::size_t r, std::size_t i) { fi4[r] = i; },
        [&](std::size_t r, std::size_t s) { fs4[r] = s; }, ft4.data(), fv4.data(), nullptr, 4);
    check(ft1 == ft4 && fi1 == fi4 && fs1 == fs4 &&
              std::memcmp(fv1.data(), fv4.data(), frame_n * sizeof(double)) == 0,
          "fill_state_frame is bit-identical across 1 vs 4 threads");

    const std::size_t port_n = src.times * src.states;
    std::vector<double> pt1(port_n), pv1(port_n), pt4(port_n), pv4(port_n);
    std::vector<std::size_t> ps1(port_n), ps4(port_n);
    smkov::prob_frame::fill_portfolio_state_frame(
        src, [&](std::size_t r, std::size_t s) { ps1[r] = s; }, pt1.data(), pv1.data(), 1);
    smkov::prob_frame::fill_portfolio_state_frame(
        src, [&](std::size_t r, std::size_t s) { ps4[r] = s; }, pt4.data(), pv4.data(), 4);
    check(pt1 == pt4 && ps1 == ps4 &&
              std::memcmp(pv1.data(), pv4.data(), port_n * sizeof(double)) == 0,
          "fill_portfolio_state_frame is bit-identical across 1 vs 4 threads");

    // Batch progress callback and ExecutionReport::batches on multi-bucket solve.
    std::vector<model::ProgressEvent> events;
    model::Execution prog_exec(2);
    prog_exec.batch_size = 64;
    prog_exec.on_progress = [&](const model::ProgressEvent& ev) { events.push_back(ev); };
    auto cp = build_case();
    const auto rp = model::solve(cp.first, mt_req, cp.second, prog_exec);
    check(events.size() >= 2 && events.size() == rp.report.batches.size(),
          "on_progress fires once per solved bucket and matches report.batches");
    check(events.front().batch == 1 &&
              events.back().batch == static_cast<int>(events.size()) &&
              events.back().total_batches == static_cast<int>(events.size()) &&
              events.back().individuals_done == nb && events.back().individuals_total == nb &&
              events.back().eta_seconds == 0.0 && !events.back().kernel.empty(),
          "ProgressEvent counts and timing invariants hold");
  }
  std::puts("Checked survival, named portfolio outputs and interruption.");
}
