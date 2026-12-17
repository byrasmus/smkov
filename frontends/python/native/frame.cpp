// Long tables of a solve: thin bindings of smkov/model/prob_frame.h and view_frame.h.
//
// Key columns of state and person indices return as bytes of int32, which the Python
// layer reads with numpy.frombuffer() and names with the states and views.

#include <smkov/base/error.h>
#include <smkov/model/prob_frame.h>
#include <smkov/model/view_frame.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "python_support.h"

namespace smkov_python {
namespace {

namespace prob_frame = smkov::prob_frame;
namespace view_frame = smkov::view_frame;

// Python's longest column, in rows.
constexpr std::size_t kMaxRows = static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(double);

Ref to_bytes(const std::vector<std::int32_t>& values) {
  return Ref(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(values.data()),
                                       static_cast<Py_ssize_t>(values.size() * sizeof(values[0]))));
}

// Zero-based indices from an int32 array, each below `limit`.
std::vector<std::size_t> read_indices(PyObject* object, std::size_t limit, const char* what) {
  const ArrayView<std::int32_t> indices(object);
  std::vector<std::size_t> out;
  out.reserve(indices.size());
  for (std::size_t i = 0; i < indices.size(); ++i) {
    const std::int32_t index = indices.data()[i];
    if (index < 0 || static_cast<std::size_t>(index) >= limit)
      smkov::fail("internal: a table %s index is out of range", what);
    out.push_back(static_cast<std::size_t>(index));
  }
  return out;
}

// Optional weights: None, or one weight, or one per person.
struct Weights {
  explicit Weights(PyObject* object) {
    if (!is_none(object))
      view = std::make_unique<ArrayView<double>>(object);
  }
  const double* data() const {
    return view ? view->data() : nullptr;
  }
  std::size_t size() const {
    return view ? view->size() : 0;
  }
  std::unique_ptr<ArrayView<double>> view;
};

std::size_t probability_size(std::size_t left, std::size_t right) {
  return smkov::detail::checked_size_product(left, right, kMaxRows,
                                             "internal: probability table dimensions overflow");
}

const double* probability_values(std::vector<ArrayView<double>>& views, PyObject* object,
                                 std::size_t size) {
  views.emplace_back(object);
  if (views.back().size() != size)
    smkov::fail("internal: recorded probability dimensions disagree");
  return views.back().data();
}

}  // namespace

// state_frame(times, wanted_times, steps_per_unit, individuals, states, values, weights,
//             portfolio, people, state_selection, points)
// `values` is a time x person x state array raveled in Fortran order. Returns
// (time, person or None, state, value, point or None).
PyObject* state_frame(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const ArrayView<double> times(parts[0]);
    const ArrayView<double> wanted(parts[1]);
    const double steps_per_unit = to_double(parts[2]);
    const int individuals = to_int(parts[3]);
    const int states = to_int(parts[4]);
    const ArrayView<double> values(parts[5]);
    const Weights weights(parts[6]);
    const bool portfolio = to_bool(parts[7]);
    if (individuals < 0 || states < 0)
      smkov::fail("internal: negative table dimensions");
    prob_frame::StateSource source;
    source.times = times.size();
    source.individuals = static_cast<std::size_t>(individuals);
    source.states = static_cast<std::size_t>(states);
    source.time = times.data();
    source.values = values.data();
    source.weights = weights.data();
    source.weight_count = weights.size();
    const auto time_people = probability_size(source.times, source.individuals);
    if (values.size() != probability_size(time_people, source.states))
      smkov::fail("internal: the probability array does not match its table dimensions");
    if (wanted.size() != 0) {
      source.recordings = prob_frame::recordings_at(times.data(), times.size(), wanted.data(),
                                                    wanted.size(), steps_per_unit);
    }
    source.individuals_sel = read_indices(parts[8], source.individuals, "person");
    source.states_sel = read_indices(parts[9], source.states, "state");
    const TupleView points(parts[10]);
    std::vector<ArrayView<double>> point_values;
    if (points.size() != 0) {
      if (portfolio || points.size() != source.states)
        smkov::fail("internal: expected one point-mass array per state");
      for (std::size_t s = 0; s < points.size(); ++s) {
        source.point.push_back(is_none(points[s])
                                   ? nullptr
                                   : probability_values(point_values, points[s], time_people));
      }
    }
    const std::size_t rows = prob_frame::state_rows(source, portfolio, kMaxRows);
    std::vector<double> time(rows);
    std::vector<double> value(rows);
    std::vector<std::int32_t> state(rows);
    std::vector<std::int32_t> person(portfolio ? 0 : rows);
    std::vector<double> point(points.size() == 0 ? 0 : rows);
    const auto write_state = [&state](std::size_t row, std::size_t s) {
      state[row] = static_cast<std::int32_t>(s);
    };
    if (portfolio) {
      prob_frame::fill_portfolio_state_frame(source, write_state, time.data(), value.data());
    } else {
      prob_frame::fill_state_frame(
          source,
          [&person](std::size_t row, std::size_t b) { person[row] = static_cast<std::int32_t>(b); },
          write_state, time.data(), value.data(), points.size() == 0 ? nullptr : point.data(),
          smkov::threading::max_threads());
    }
    Ref out(PyTuple_New(5));
    set_item(out.get(), 0, to_python(std::move(time)));
    set_item(out.get(), 1, portfolio ? Ref(Py_NewRef(Py_None)) : to_bytes(person));
    set_item(out.get(), 2, to_bytes(state));
    set_item(out.get(), 3, to_python(std::move(value)));
    set_item(out.get(), 4,
             points.size() == 0 ? Ref(Py_NewRef(Py_None)) : to_python(std::move(point)));
    return out;
  });
}

// Duration columns from the same sparse traversal used by the R frontend.
PyObject* duration_frame(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const ArrayView<double> times(parts[0]);
    const ArrayView<double> wanted(parts[1]);
    const ArrayView<double> durations(parts[2]);
    const int individuals = to_int(parts[4]);
    const int states = to_int(parts[5]);
    const int cells = to_int(parts[6]);
    if (individuals < 0 || states < 0 || cells < 0)
      smkov::fail("internal: negative probability dimensions");
    prob_frame::Source source;
    source.time = times.data();
    source.times = times.size();
    source.steps_per_unit = to_double(parts[3]);
    source.individuals = static_cast<std::size_t>(individuals);
    source.states = static_cast<std::size_t>(states);
    source.cells = static_cast<std::size_t>(cells);
    const auto time_people = probability_size(source.times, source.individuals);
    const auto time_people_states = probability_size(time_people, source.states);
    std::vector<ArrayView<double>> views;
    if (cells > 0)
      source.density =
          probability_values(views, parts[7], probability_size(time_people_states, source.cells));
    if (!is_none(parts[8])) {
      source.tail = probability_values(views, parts[8], time_people_states);
      source.tail_duration = to_double(parts[9]);
    }
    const TupleView points(parts[10]);
    const TupleView starts(parts[11]);
    if (points.size() != starts.size() || (points.size() != 0 && points.size() != source.states))
      smkov::fail("internal: point masses and starting durations must be given per state");
    for (std::size_t s = 0; s < points.size(); ++s) {
      const bool absent = is_none(points[s]);
      source.point.push_back(absent ? nullptr : probability_values(views, points[s], time_people));
      if (!absent)
        views.emplace_back(starts[s]);
      source.start.push_back(absent ? nullptr : views.back().data());
      source.start_count.push_back(absent ? 0 : views.back().size());
    }
    source.individuals_sel = read_indices(parts[12], source.individuals, "person");
    source.states_sel = read_indices(parts[13], source.states, "state");
    if (wanted.size() != 0)
      source.recordings = prob_frame::recordings_at(times.data(), times.size(), wanted.data(),
                                                    wanted.size(), source.steps_per_unit);
    if (durations.size() != 0)
      source.durations = durations.copy();

    std::vector<double> time;
    std::vector<double> duration;
    std::vector<double> value;
    std::vector<std::int32_t> person;
    std::vector<std::int32_t> state;
    {
      AllowThreads released;
      const auto poll = [&] { released.check_signals(); };
      const auto rows = prob_frame::count_rows(source, kMaxRows, poll);
      time.resize(rows);
      duration.resize(rows);
      value.resize(rows);
      person.resize(rows);
      state.resize(rows);
      std::size_t row = 0;
      prob_frame::for_each_row(
          source,
          [&](std::size_t t, std::size_t b, std::size_t s, double d, double v) {
            if (row == rows)
              smkov::fail("Probability values changed while building the table.");
            time[row] = source.time[t];
            person[row] = static_cast<std::int32_t>(b);
            state[row] = static_cast<std::int32_t>(s);
            duration[row] = d;
            value[row++] = v;
          },
          poll);
      if (row != rows)
        smkov::fail("Probability values changed while building the table.");
    }
    Ref out(PyTuple_New(5));
    set_item(out.get(), 0, to_python(std::move(time)));
    set_item(out.get(), 1, to_bytes(person));
    set_item(out.get(), 2, to_bytes(state));
    set_item(out.get(), 3, to_python(std::move(duration)));
    set_item(out.get(), 4, to_python(std::move(value)));
    return out;
  });
}

// cashflow_frame(times, horizons, steps_per_unit, individuals, leaves, streamed, weights,
//                portfolio, from, to, people)
// Each leaf is raveled in Fortran order: interval x person when streamed, else per person.
// Returns (leaf, person or None, from, to, value).
PyObject* cashflow_frame(PyObject*, PyObject* args) noexcept {
  return translate_errors([args] {
    const TupleView parts(args);
    const ArrayView<double> times(parts[0]);
    const ArrayView<double> horizons(parts[1]);
    const int individuals = to_int(parts[3]);
    const TupleView leaves(parts[4]);
    const TupleView streamed(parts[5]);
    const Weights weights(parts[6]);
    if (individuals < 0)
      smkov::fail("internal: negative number of people");
    if (streamed.size() != leaves.size())
      smkov::fail("internal: cashflow leaves and their kinds disagree");
    if (horizons.size() != 1 && horizons.size() != static_cast<std::size_t>(individuals))
      smkov::fail("internal: a cashflow table needs one horizon, or one per person");
    view_frame::CashflowSelection selection;
    selection.times = times.data();
    selection.time_count = times.size();
    selection.horizons = horizons.data();
    selection.horizon_count = horizons.size();
    selection.individuals = static_cast<std::size_t>(individuals);
    selection.weights = weights.data();
    selection.weight_count = weights.size();
    selection.portfolio = to_bool(parts[7]);
    selection.has_from = !is_none(parts[8]);
    selection.from_val = selection.has_from ? to_double(parts[8]) : 0.0;
    selection.has_to = !is_none(parts[9]);
    selection.to_val = selection.has_to ? to_double(parts[9]) : 0.0;
    selection.steps_per_unit = to_double(parts[2]);
    selection.individuals_sel = read_indices(parts[10], selection.individuals, "person");
    const double scale =
        view_frame::detail::infer_scale(times.data(), times.size(), selection.steps_per_unit);
    view_frame::detail::check_bounds(selection.has_from, selection.from_val, selection.has_to,
                                     selection.to_val, scale);
    view_frame::IntervalWindow window{0, 0};
    if (times.size() >= 2) {
      window = view_frame::select_intervals(times.data(), times.size(), selection.has_from,
                                            selection.from_val, selection.has_to, selection.to_val,
                                            selection.steps_per_unit);
    }
    const std::size_t intervals = times.size() > 0 ? times.size() - 1 : 0;
    std::vector<ArrayView<double>> data;
    data.reserve(leaves.size());
    std::vector<bool> kinds;
    std::size_t rows = 0;
    for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf) {
      const bool is_streamed = to_bool(streamed[leaf]);
      data.emplace_back(leaves[leaf]);
      kinds.push_back(is_streamed);
      const std::size_t expected = (is_streamed ? intervals : 1) * selection.individuals;
      if (data.back().size() != expected)
        smkov::fail("internal: a cashflow array does not match its table dimensions");
      const std::size_t add =
          view_frame::cashflow_leaf_rows(selection, is_streamed, window, scale, kMaxRows);
      if (add > kMaxRows - rows)
        smkov::fail("A cashflow table has more rows than a column can hold; select fewer rows.");
      rows += add;
    }
    std::vector<double> from(rows);
    std::vector<double> to(rows);
    std::vector<double> value(rows);
    std::vector<std::int32_t> leaf_column(rows);
    std::vector<std::int32_t> person(selection.portfolio ? 0 : rows);
    std::size_t offset = 0;
    for (std::size_t leaf = 0; leaf < data.size(); ++leaf) {
      offset = view_frame::fill_cashflow_leaf(selection, data[leaf].data(), kinds[leaf], window,
                                              scale, offset, from.data(), to.data(), value.data(),
                                              [&](std::size_t row, std::size_t b) {
                                                leaf_column[row] = static_cast<std::int32_t>(leaf);
                                                if (!selection.portfolio)
                                                  person[row] = static_cast<std::int32_t>(b);
                                              });
    }
    Ref out(PyTuple_New(5));
    set_item(out.get(), 0, to_bytes(leaf_column));
    set_item(out.get(), 1, selection.portfolio ? Ref(Py_NewRef(Py_None)) : to_bytes(person));
    set_item(out.get(), 2, to_python(std::move(from)));
    set_item(out.get(), 3, to_python(std::move(to)));
    set_item(out.get(), 4, to_python(std::move(value)));
    return out;
  });
}

}  // namespace smkov_python
