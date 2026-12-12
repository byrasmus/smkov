// Fused kernel for one model structure.
//
// The host describes a model's structure as a C++ type built from the
// templates below. The source of a generated module contains
//
//   #include <smkov/fused.h>
//   SM_FUSED_KERNEL("<the text>", <the text>)
//
// and the compiler unfolds this header for the model: every loop over
// states, exits, tasks, attachments, views, terms and factors is resolved at
// compile time (`if constexpr` and fold expressions), every flag of the
// model is a constant, and a table factor that does not vary over duration
// is a scalar read. What remains at run time is the arithmetic of the scheme
// on rows of duration cells.
//
// The arithmetic is the generic solver's (`Solver::step`),
// in the same order, with the same elementary functions
// (smkov/kernel.h), so both kernels agree to the last bits up to fused
// multiply-add. Nothing here is specific to a model: it is one kernel for any
// state space, any intensities and any cashflows that the generic kernel
// solves in whole-horizon mode.

#ifndef SMKOV_CPU_FUSED_H
#define SMKOV_CPU_FUSED_H

#include <smkov/cpu/kernel.h>
#include <smkov/model/cashflow_kind.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>

namespace smkov {
namespace fused {

using namespace scheme;

// SIMD-only builds accept the directives without defining _OPENMP.
#if defined(_OPENMP) || defined(SMKOV_OPENMP_SIMD)
#define SM_FUSED_STR(x) #x
#define SM_FUSED_SIMD _Pragma("omp simd")
#define SM_FUSED_SIMD_SUM(...) _Pragma(SM_FUSED_STR(omp simd reduction(+ : __VA_ARGS__)))
#else
#define SM_FUSED_SIMD
#define SM_FUSED_SIMD_SUM(...)
#endif

// ---- the structure ------------------------------------------------------------

// The structure types are compile-time traits read through `T::member`, so
// their members keep standard-library trait names (`size`, `index`, `value`)
// rather than kPascalCase.
template <class... T>
struct list {
  static constexpr int size = sizeof...(T);
};

// Table factor `I` (index into io->factors); SK = 1 if it varies over duration.
template <int I, int SK>
struct tab {
  static constexpr int index = I;
  static constexpr bool native = false;
  static constexpr bool kvar = SK != 0;
  static constexpr bool uncached = false;
};

// Compiled factor `I`: row slot C (-1: none; mapped to a cache slot at run time
// by sm_kernel_io::slot_cache); KV = 1 if it varies
// over duration; ROW = 1 if one call evaluates a whole row (duration varies
// along cells only and time does not).
template <int I, int C, int KV, int ROW>
struct nat {
  static constexpr int index = I;
  static constexpr bool native = true;
  static constexpr int cache = C;
  static constexpr bool kvar = KV != 0;
  static constexpr bool row = ROW != 0;
  static constexpr bool uncached = C < 0;
};

template <class... F>
struct term {
  // made of table factors that are constant over duration only
  static constexpr bool flat = ((!F::native && !F::kvar) && ... && true);
  // factors that are not such tables
  static constexpr int varying = ((F::native || F::kvar ? 1 : 0) + ... + 0);
  static constexpr bool kconst = (!F::kvar && ... && true);
  static constexpr int uncached_native = ((F::uncached ? 1 : 0) + ... + 0);
};

template <class... T>
struct expr {
  static constexpr bool present = sizeof...(T) > 0;
  static constexpr bool kconst = (T::kconst && ... && true);
  static constexpr int n_flat = ((T::flat ? 1 : 0) + ... + 0);
  static constexpr int n_rows = sizeof...(T) - n_flat;
  static constexpr int uncached_native = (T::uncached_native + ... + 0);
  static constexpr int n_ptrs = ((T::flat ? 0 : T::varying) + ... + 0);
};

// Exit E (global index) to state TARGET.
template <int E, int TARGET, class GRID, class POINT>
struct exit_ {
  static constexpr int index = E;
  static constexpr int target = TARGET;
  using grid = GRID;
  using point = POINT;
};

template <int S, int HAS_POINT, int INCOMING, int SCALAR, class EXITS>
struct state;
template <int S, int HAS_POINT, int INCOMING, int SCALAR, class... X>
struct state<S, HAS_POINT, INCOMING, SCALAR, list<X...>> {
  static constexpr int index = S;
  static constexpr bool has_point = HAS_POINT != 0;
  static constexpr bool incoming = INCOMING != 0;
  static constexpr bool scalar = SCALAR != 0;
  static constexpr bool empty = !incoming;  // no density can ever be here
  static constexpr bool none = sizeof...(X) == 0;
  // all exit hazards are constant over duration
  static constexpr bool kconst = !none && !empty && (X::grid::kconst && ... && true);
  static_assert(!scalar || (!empty && (none || kconst)),
                "scalar density requires duration-independent exits");
  using exits = list<X...>;
};

enum {
  STATE_RATE = smkov::model::STATE_RATE,
  TRANSITION_LUMP = smkov::model::TRANSITION_LUMP,
  SCHEDULED = smkov::model::SCHEDULED_EVENT,
  DURATION = smkov::model::DURATION_EVENT
};

template <int KIND, int STATE, int EXIT, class GRID, class POINT, class INFLOW, class CHAIN,
          class VALUE>
struct task {
  static constexpr int kind = KIND;
  static constexpr int state = STATE;
  static constexpr int exit = EXIT;
  using grid = GRID;
  using point = POINT;
  using inflow = INFLOW;
  using chain = CHAIN;
  using value = VALUE;
  static constexpr bool grid_kconst = GRID::present && GRID::kconst;
};

template <int TASK, int EVENT, class WEIGHT>
struct att {
  static constexpr int task = TASK;
  static constexpr bool event = EVENT != 0;
  using weight = WEIGHT;
};

// The attachments summed into one leaf of a view.
template <int... A>
struct src {};

template <int TERMINAL, int OFFSET, class WMID, class WLEFT, class... SRC>
struct view {
  static constexpr bool terminal = TERMINAL != 0;
  static constexpr int offset = OFFSET;
  static constexpr bool has_coeff = false;
  static constexpr int coeff_offset = 0;
  using w_mid = WMID;
  using w_left = WLEFT;
  using sources = list<SRC...>;
};

template <int TERMINAL, int OFFSET, int COEFF_OFF, class WMID, class WLEFT, class... SRC>
struct wview {
  static constexpr bool terminal = TERMINAL != 0;
  static constexpr int offset = OFFSET;
  static constexpr bool has_coeff = true;
  static constexpr int coeff_offset = COEFF_OFF;
  using w_mid = WMID;
  using w_left = WLEFT;
  using sources = list<SRC...>;
};

template <int HAS_TAIL, int REC_MASK, int N_STREAM, int N_TERMINAL, int N_CACHE, class STATES,
          class TASKS, class ATTS, class VIEWS>
struct model {
  static constexpr bool has_tail = HAS_TAIL != 0;
  static constexpr int rec_mask = REC_MASK;
  static constexpr int n_stream = N_STREAM;
  static constexpr int n_terminal = N_TERMINAL;
  static constexpr int n_cache = N_CACHE;
  using states = STATES;
  using tasks = TASKS;
  using atts = ATTS;
  using views = VIEWS;
};

// ---- compile-time iteration ---------------------------------------------------

template <int I>
using ic = std::integral_constant<int, I>;

template <class... T, class Fn, std::size_t... I>
SM_INLINE void each_impl(list<T...>, Fn& fn, std::index_sequence<I...>) {
  (fn(T{}, ic<static_cast<int>(I)>{}), ...);
}
// fn(element, index) for every type of the list, in order
template <class... T, class Fn>
SM_INLINE void each(list<T...> l, Fn&& fn) {
  each_impl(l, fn, std::index_sequence_for<T...>{});
}

// One element's part of a pass as a function of its own, so the optimizer
// sees many small functions instead of one that grows with the model.
template <class Fn, class T, class I>
__attribute__((noinline)) void outlined_part(Fn& fn, T t, I i) {
  fn(t, i);
}
template <bool Outline, class... T, class Fn, std::size_t... I>
SM_INLINE void each_part_impl(list<T...>, Fn& fn, std::index_sequence<I...>) {
  if constexpr (Outline) {
    (outlined_part(fn, T{}, ic<static_cast<int>(I)>{}), ...);
  } else {
    (fn(T{}, ic<static_cast<int>(I)>{}), ...);
  }
}
// fn(element, index) for every type of the list, in order; with Outline each
// call is its own function (smkov::fused_outlined() in smkov/kernel.h).
// The arithmetic and its order are the same either way.
template <bool Outline, class... T, class Fn>
SM_INLINE void each_part(list<T...> l, Fn&& fn) {
  each_part_impl<Outline>(l, fn, std::index_sequence_for<T...>{});
}

template <int... I, class Fn>
SM_INLINE void each_index(std::integer_sequence<int, I...>, Fn&& fn) {
  (fn(ic<I>{}), ...);
}

template <class... T, class Fn>
SM_INLINE void each_term(expr<T...>, Fn&& fn) {
  each(list<T...>{}, fn);
}
template <class... F, class Fn>
SM_INLINE void each_factor(term<F...>, Fn&& fn) {
  each(list<F...>{}, fn);
}
template <int... A, class Fn>
SM_INLINE void each_att(src<A...>, Fn&& fn) {
  (fn(ic<A>{}), ...);
}

template <class L>
struct count_exits;
template <class... S>
struct count_exits<list<S...>> {
  static constexpr int value = (S::exits::size + ... + 0);
};

// The index of the first task whose grid expression is X.
constexpr int first_true(std::initializer_list<bool> v) {
  int i = 0;
  for (bool b : v) {
    if (b)
      return i;
    ++i;
  }
  return -1;
}
template <class X, class L>
struct first_grid;
template <class X, class... TK>
struct first_grid<X, list<TK...>> {
  static constexpr int value = first_true({std::is_same<typename TK::grid, X>::value...});
};

// The kinds of task attached to state S.
template <int S, class L>
struct task_kinds;
template <int S, class... TK>
struct task_kinds<S, list<TK...>> {
  static constexpr bool lump = ((TK::state == S && TK::kind == TRANSITION_LUMP) || ... || false);
  template <int E>
  static constexpr bool lump_row =
      ((TK::state == S && TK::exit == E && TK::kind == TRANSITION_LUMP && !TK::grid_kconst) ||
       ... || false);
  static constexpr bool rate_row =
      ((TK::state == S && TK::kind == STATE_RATE && !TK::grid_kconst) || ... || false);
  static constexpr bool rate_total =
      ((TK::state == S && TK::kind == STATE_RATE && TK::grid_kconst) || ... || false);
  static constexpr bool duration = ((TK::state == S && TK::kind == DURATION) || ... || false);
  static constexpr bool scheduled_total =
      ((TK::state == S && TK::kind == SCHEDULED && TK::grid_kconst) || ... || false);
  // reads the point mass at the start of the step (everything but a rate)
  static constexpr bool at_point = ((TK::state == S && TK::kind != STATE_RATE) || ... || false);
};

// True if two lists of exits have the same hazard expressions on the grid, in
// the same order (the same factors, so the same values in every cell).
template <bool SameSize, class XA, class XB>
struct grids_equal_impl {
  static constexpr bool value = false;
};
template <class... A, class... B>
struct grids_equal_impl<true, list<A...>, list<B...>> {
  static constexpr bool value =
      (std::is_same<typename A::grid, typename B::grid>::value && ... && true);
};
template <class XA, class XB>
struct grids_equal;
template <class... A, class... B>
struct grids_equal<list<A...>, list<B...>>
    : grids_equal_impl<sizeof...(A) == sizeof...(B), list<A...>, list<B...>> {};

template <class X>
struct first_row_single_impl : std::false_type {};
template <class H, class... R>
struct first_row_single_impl<expr<H, R...>>
    : std::conditional_t<H::flat, first_row_single_impl<expr<R...>>,
                         std::integral_constant<bool, H::varying == 1>> {};
template <class X>
inline constexpr bool first_row_single = first_row_single_impl<X>::value;

template <class T, class L>
struct contains_type;
template <class T, class... U>
struct contains_type<T, list<U...>>
    : std::integral_constant<bool, (std::is_same_v<T, U> || ... || false)> {};

template <class T, class L>
struct index_of_type;
template <class T, class... R>
struct index_of_type<T, list<T, R...>> : std::integral_constant<int, 0> {};
template <class T, class H, class... R>
struct index_of_type<T, list<H, R...>>
    : std::integral_constant<int, 1 + index_of_type<T, list<R...>>::value> {};

template <class Acc, class In>
struct unique_types_impl {
  using type = Acc;
};
template <class... A, class H, class... R>
struct unique_types_impl<list<A...>, list<H, R...>>
    : unique_types_impl<
          std::conditional_t<contains_type<H, list<A...>>::value, list<A...>, list<A..., H>>,
          list<R...>> {};
template <class L>
using unique_types = typename unique_types_impl<list<>, L>::type;

template <class L>
struct expr_plan_tuple;
template <class... X>
struct expr_plan_tuple<list<X...>> {
  template <template <class> class Plan>
  using apply = std::tuple<Plan<X>...>;
};

// The states an output depends on: all of them when probabilities are
// recorded; otherwise the states with a task and the states that can reach one.
template <std::size_t N, class... TK>
constexpr void live_mark_tasks(std::array<bool, N>& l, list<TK...>) {
  ((l[TK::state] = true), ...);
}
template <std::size_t N, class... X>
constexpr bool any_live_target(const std::array<bool, N>& l, list<X...>) {
  return (l[X::target] || ... || false);
}
template <std::size_t N, class... SD>
constexpr void live_spread(std::array<bool, N>& l, list<SD...>) {
  ((l[SD::index] = l[SD::index] || any_live_target(l, typename SD::exits{})), ...);
}
template <class M>
constexpr std::array<bool, M::states::size> live_of() {
  std::array<bool, M::states::size> l{};
  for (std::size_t s = 0; s < l.size(); ++s)
    l[s] = M::rec_mask != 0;
  live_mark_tasks(l, typename M::tasks{});
  for (std::size_t i = 0; i < l.size(); ++i)
    live_spread(l, typename M::states{});
  return l;
}

// True if every live state holds point masses only: no state an output
// depends on can be entered, so no density row exists.
template <std::size_t N, class... SD>
constexpr bool all_points(const std::array<bool, N>& l, list<SD...>) {
  return ((!l[SD::index] || SD::empty) && ... && true);
}

}  // namespace fused
}  // namespace smkov

namespace smkov {
namespace fused {

// ---- the kernel ---------------------------------------------------------------

template <class M>
struct kernel {
  static constexpr int S = M::states::size;
  static constexpr int E = count_exits<typename M::states>::value;
  static constexpr int T = M::tasks::size;
  static constexpr int A = M::atts::size;
  static constexpr int NC = M::n_cache;
  static constexpr bool kHasTail = M::has_tail;
  // Large models compile each state's, task's, attachment's and view's part
  // of a pass as a function of its own (smkov/kernel.h). A build can force
  // either layout with -DSMKOV_FUSED_OUTLINE=0 or 1, to compare the two.
#ifdef SMKOV_FUSED_OUTLINE
  static constexpr bool kOutline = SMKOV_FUSED_OUTLINE != 0;
#else
  static constexpr bool kOutline = fused_outlined(S);
#endif

  template <class SD>
  static constexpr bool by_entry = SD::none && !SD::empty && !SD::scalar;

  template <class... SD>
  static constexpr int entry_rows(list<SD...>) {
    return ((by_entry<SD> ? 1 : 0) + ... + 0);
  }
  static constexpr int kEntryRows = entry_rows(typename M::states{});

  template <class... SD>
  static constexpr int duration_rows(list<SD...>) {
    return ((!SD::empty && !by_entry<SD> && task_kinds<SD::index, typename M::tasks>::duration
                 ? 1
                 : 0) +
            ... + 0);
  }
  static constexpr int kDurationRows = duration_rows(typename M::states{});

  template <class SD>
  static constexpr bool needs_schedule = !SD::empty && !SD::none && !SD::kconst &&
                                         task_kinds<SD::index, typename M::tasks>::scheduled_total;

  template <class... SD>
  static constexpr int schedule_rows(list<SD...>) {
    return ((needs_schedule<SD> ? 1 : 0) + ... + 0);
  }
  static constexpr int kScheduleRows = schedule_rows(typename M::states{});
  static constexpr int kScheduleBits = 32;

  static std::size_t schedule_words(int N) {
    return (static_cast<std::size_t>(N) + kScheduleBits - 1) / kScheduleBits;
  }

  template <class... F>
  static constexpr bool term_tables(term<F...>) {
    return ((!F::native) && ... && true);
  }
  template <class... TM>
  static constexpr bool expr_tables(expr<TM...>) {
    return (term_tables(TM{}) && ... && true);
  }
  template <class... VW>
  static constexpr bool views_tables(list<VW...>) {
    return ((expr_tables(typename VW::w_mid{}) && expr_tables(typename VW::w_left{})) && ... &&
            true);
  }
  template <class... VW>
  static constexpr bool views_unit_coeff(list<VW...>) {
    return ((!VW::has_coeff) && ... && true);
  }
  template <class X>
  static constexpr bool single_table_row = X::n_flat == 0 && X::n_rows == 1 && X::n_ptrs == 1 &&
                                           X::uncached_native == 0 && expr_tables(X{});
  template <int... I>
  static constexpr int src_len(src<I...>) {
    return sizeof...(I);
  }
  template <class... SR>
  static constexpr int view_att_count(list<SR...>) {
    return (src_len(SR{}) + ... + 0);
  }
  template <class... VW>
  static constexpr int total_view_atts(list<VW...>) {
    return (view_att_count(typename VW::sources{}) + ... + 0);
  }
  template <class X>
  static constexpr bool expr_single_table_term = (X::n_flat + X::n_rows) <= 1 && expr_tables(X{});
  template <class... AT>
  static constexpr bool atts_scale_eligible(list<AT...>) {
    return (expr_single_table_term<typename AT::weight> && ... && true);
  }
  static constexpr int kMaxScaleSlots = 64;
  static constexpr int kScaleSlots = total_view_atts(typename M::views{});

  template <class... TK>
  static constexpr bool all_duration_tasks(list<TK...>) {
    return T > 0 && ((TK::kind == DURATION) && ... && true);
  }
  template <class... TK>
  static constexpr bool has_scheduled_tasks(list<TK...>) {
    return ((TK::kind == SCHEDULED) || ... || false);
  }
#ifndef SMKOV_COUNTERS
  static constexpr bool kDurGroupEligible = !kOutline && M::n_stream == 0 && M::n_terminal == 1 &&
                                            all_duration_tasks(typename M::tasks{});
  static constexpr bool kSchedGroupEligible = !kOutline && T > 0 &&
                                              has_scheduled_tasks(typename M::tasks{});
  static constexpr bool kScaleGroupEligible =
      !kOutline && T > 0 && A > 0 && M::n_stream == 0 && M::n_terminal > 0 && kScaleSlots > 0 &&
      kScaleSlots <= kMaxScaleSlots&& atts_scale_eligible(typename M::atts{}) &&
      views_tables(typename M::views{}) && views_unit_coeff(typename M::views{});
#else
  static constexpr bool kDurGroupEligible = false;
  static constexpr bool kSchedGroupEligible = false;
  static constexpr bool kScaleGroupEligible = false;
#endif

  static constexpr std::size_t kBaseStreamCap = 65536;
  static std::size_t base_stream_doubles(const sm_kernel_io* io) {
    if constexpr (M::n_stream == 0)
      return 0;
    const std::size_t need = static_cast<std::size_t>(io->R) * M::n_stream;
    return need <= kBaseStreamCap ? need : 0;
  }

  template <class... SD>
  static constexpr std::size_t row_lanes_doubles(list<SD...>, std::size_t w) {
    return ((SD::empty ? std::size_t{0}
                       : (SD::scalar ? static_cast<std::size_t>(kRowLanes)
                                     : 2 * static_cast<std::size_t>(kRowLanes) * (w + 1))) +
            ... + std::size_t{0});
  }

  // Doubles that hold one RowGroupCache in the workspace.
  static constexpr std::size_t kGroupGuardDoubles =
      (sizeof(scheme::RowGroupCache) + sizeof(double) - 1) / sizeof(double);
  static_assert(alignof(scheme::RowGroupCache) <= alignof(double),
                "a row group guard must fit the alignment of the workspace");

  // The rows of every row group (outputs * Wt each), one packed buffer for the
  // widest group and the groups' guards.
  static std::size_t group_doubles(const sm_kernel_io* io) {
    const std::size_t w = static_cast<std::size_t>(io->Wt);
    std::size_t rows = 0;
    std::size_t widest = 0;
    for (int i = 0; i < io->n_groups; ++i) {
      const auto outputs = static_cast<std::size_t>(io->groups[i].outputs);
      rows += outputs * w;
      widest = std::max(widest, outputs);
    }
    return rows + widest * (w + 1) + static_cast<std::size_t>(io->n_groups) * kGroupGuardDoubles;
  }

  // Per-thread workspace, in doubles. Each age-ordered density buffer has one
  // guard slot beyond Wt so row passes can store survivors at k + 1 without
  // boundary branches inside the inner duration loop.
  static std::size_t work_doubles(const sm_kernel_io* io) {
    const std::size_t w = static_cast<std::size_t>(io->Wt);
    const std::size_t dur_group_extra =
        kDurGroupEligible ? static_cast<std::size_t>(T) * (w + static_cast<std::size_t>(io->N)) : 0;
    const std::size_t one_at_a_time =
        (3 * S - kEntryRows + E + NC + 2 * kDurationRows + kShareRows + kStaticKRows + 3) * w +
        2 * (S - kEntryRows) + 2 * (w + 1) + kScheduleRows * schedule_words(io->N) + M::n_stream +
        M::n_terminal + dur_group_extra + base_stream_doubles(io) + group_doubles(io) + 8;
#if SM_HAVE_SIMD
    if constexpr (kUseRowLanes) {
      // a row-lane kernel also solves individuals one at a time (solve())
      return std::max(row_lanes_doubles(typename M::states{}, w) + 8, one_at_a_time);
    }
#endif
    return one_at_a_time;
  }

#ifdef SMKOV_COUNTERS
  static std::size_t marker_doubles(int Wt) {
    return kPointOnly ? 0 : 2 * static_cast<std::size_t>(S) * Wt;
  }

  static std::size_t counter_offset(const sm_kernel_io* io) {
    return work_doubles(io) + marker_doubles(io->Wt);
  }
#endif

  // Diagnostic modules append cell markers and a counter footer. The host
  // reads only the footer, after all workers have finished.
  static std::size_t workspace(const sm_kernel_io* io) {
#ifdef SMKOV_COUNTERS
    return counter_offset(io) + kStateCounterCount * static_cast<std::size_t>(S) +
           2 * static_cast<std::size_t>(io->n_factors);
#else
    return work_doubles(io);
#endif
  }

  static SM_INLINE double* work_counts([[maybe_unused]] const sm_kernel_io* io,
                                       [[maybe_unused]] double* work) {
#ifdef SMKOV_COUNTERS
    return work + counter_offset(io);
#else
    return nullptr;
#endif
  }

  struct density_access {
#ifdef SMKOV_COUNTERS
    double* counts;
    double* last;
    int width;
    int step;
#endif

    SM_INLINE void mark([[maybe_unused]] KernelStateCounter phase, [[maybe_unused]] int state,
                        [[maybe_unused]] int first, [[maybe_unused]] int length) const {
#ifdef SMKOV_COUNTERS
      count_state(counts, phase, state, length);
      const bool write = phase == kDensityWrites;
      const auto repeats = write ? kDensityRepeatWrites : kDensityRepeatReads;
      const auto first_step = write ? kDensityFirstWriteStep : kDensityFirstReadStep;
      const auto first_cell = write ? kDensityFirstWriteCell : kDensityFirstReadCell;
      double* seen = last + (2 * static_cast<std::size_t>(state) + write) * width;
      for (int k = first; k < first + length; ++k) {
        if (seen[k] == step) {
          count_state(counts, repeats, state, 1);
          first_density_repeat(counts[first_step * S + state], counts[first_cell * S + state], step,
                               k + 1);
        }
        seen[k] = step;
      }
#endif
    }

    SM_INLINE void row(KernelStateCounter phase, int state, int regular, int tail) const {
      mark(phase, state, 0, regular);
      if (kHasTail)
        mark(phase, state, tail, 1);
    }
  };

  static SM_INLINE void count_state([[maybe_unused]] double* counts,
                                    [[maybe_unused]] KernelStateCounter field,
                                    [[maybe_unused]] int state, [[maybe_unused]] int visits) {
#ifdef SMKOV_COUNTERS
    counts[static_cast<std::size_t>(field) * S + state] += visits;
#endif
  }

  static SM_INLINE void count_native([[maybe_unused]] const sm_kernel_io* io,
                                     [[maybe_unused]] double* counts, [[maybe_unused]] int index,
                                     [[maybe_unused]] int calls, [[maybe_unused]] int points) {
#ifdef SMKOV_COUNTERS
    const std::size_t at = kStateCounterCount * static_cast<std::size_t>(S) + index;
    counts[at] += calls;
    counts[at + io->n_factors] += points;
#endif
  }

  // Boundary survivors wait for the inflow or for another survivor destined
  // for the same cell. Interior survivors can go straight to the next row.
  struct density_destination {
    double* row;
    const density_access& visits;
    int state;
    int interior_end;
    double first = 0.0;
    double boundary = 0.0;

    SM_INLINE void write(int cell, double value) const {
      visits.mark(kDensityWrites, state, cell, 1);
      row[cell] = value;
    }

    SM_INLINE void save(int k, double value) {
      if (k == 0)
        first = value;
      else if (k < interior_end)
        write(k + 1, value);
      else
        boundary = k == interior_end ? value : value + boundary;
    }

#if SM_HAVE_SIMD
    SM_INLINE void save(int k, const quad& values) {
      if (k > 0 && k + kQuad <= interior_end) {
        visits.mark(kDensityWrites, state, k + 1, kQuad);
        values.store(row + k + 1);
      } else {
        for (int lane = 0; lane < kQuad; ++lane)
          save(k + lane, values[lane]);
      }
    }
#endif
  };

  // The state of one individual's solve: views into the thread's workspace,
  // and the per-state and per-exit numbers, whose sizes are constants.
  struct ctx {
    const sm_kernel_io* io;
    double* counts;
    density_access visits;
    int b;
    int n;
    int Wt;
    int Kr;
    int N;
    int entry_head;
    double h;
    const int* members;  // the individuals solved together; c.b is the one whose cashflows run
    int count;
    double* D;
    double* mid_density;
    double* dh;
    double* tmp;
    double* tmp2;
    double* nbuf;
    double* dbuf;
    double* vbuf;
    double* ncache;
    // The rows of each row group, with their guards, and the packed buffer of the widest group.
    scheme::RowGroupCache* gguard;
    double* gpacked;
    double* acc_stream;
    double* acc_term;
    std::array<double, S> PV;
    std::array<double, S> PI;
    std::array<double, S> LS;
    std::array<double, S> ptotal;
    std::array<double, S> ptf;
    std::array<double, S> raw;
    std::array<double, S> surv_in;
    std::array<double, S> next0;
    std::array<double, S> next1;
    std::array<double, S> mid_sum;
    std::array<double, S> scalar_mass;
    std::array<double, S> first_survivor;
    std::array<double, E> ph;
    std::array<double, E> chained;
    std::array<double, E> exit_sum;
    // The entry cell's total hazard seeds same-step inflow. A state whose
    // exits are constant over duration uses scalar survival and transfer.
    // entry_dh also keeps the entry hazard after an exit row is reused
    // for lump payments.
    std::array<double, S> start_total;
    std::array<double, S> k_em;
    std::array<double, S> k_tf;
    std::array<double, E> entry_dh;
    // Absorbing full densities use one row in entry-step order. The others
    // have two rows in age order: current and next, Wt doubles each.
    std::array<double*, S> Dp;
    std::array<double*, S> Dq;
    // A class leader's rows of hazards and survival terms (states with the same hazards).
    std::array<double*, S> share;
    // For each state with duration events: target flags followed by the
    // pre-step mass at those cells. Targets can differ among group members.
    std::array<double*, kDurationRows == 0 ? 0 : S> duration;
    // One bit per step with a flat scheduled payment that needs a pre-step
    // density sum. Each word is a uint32_t stored exactly in a double.
    std::array<double*, kScheduleRows == 0 ? 0 : S> schedule;
    std::array<double, S> pre_sum;
    std::array<double, kEntryRows == 0 ? 0 : S> entry_roundoff;
    std::array<double, T> task_c;
    std::array<double, T> fused_task;
    std::array<double, A> att_c;
    // the payment expression whose row is in tmp2, and its cells
    int pay_id;
    int pay_A;
    // A group's cashflows (members_share()): tasks whose value is the same for
    // every member, whether everything is, and whether the member whose
    // cashflows run is not the first.
    std::array<char, T> task_shared;
    bool alike;
    bool later;
    bool dur_fast;
    bool sched_fast;
    double* dur_cell_acc;
    double* dur_trig_acc;
    double* base_stream;
    std::array<double, (kScaleGroupEligible ? kScaleSlots : 1)> scale_acc;
    std::array<int, NC> ncache_b;
    std::array<int, NC> ncache_n;
    std::array<int, NC> ncache_A;
    // Exact upper bound on non-zero regular density cells (0 = empty) and tail
    // occupancy per state (monotonic up to Kr, so untouched ping-pong cells stay 0).
    std::array<int, S> act_hi;
    std::array<char, S> act_tail;
    // Precomputed (b, n)-invariant duration hazard sums A(k) and expm1(-A(k))
    // for co-stepped classes whose duration-varying exits depend on k only.
    std::array<double*, S> static_k_A;
    std::array<double*, S> static_k_em;
    std::array<char, S> static_k_ok;
  };

  static SM_INLINE const sm_kernel_factor& fac(const ctx& c, int i) {
    return c.io->factors[i];
  }

  static SM_INLINE std::uint32_t schedule_bit(int step) {
    return std::uint32_t{1} << (step % kScheduleBits);
  }

  static SM_INLINE bool scheduled_sum(const ctx& c, int s) {
    return (static_cast<std::uint32_t>(c.schedule[s][c.n / kScheduleBits]) & schedule_bit(c.n)) !=
           0;
  }

  // ---- expression evaluation (as Solver::eval, native_row, fill_row) ---------

  static SM_INLINE double native_at(const sm_kernel_factor& f, long b, long n, long k) {
    double out;
    const double dv = f.d.p[b * f.d.sb + n * f.d.sn + k * f.d.sk];
    f.fn(f.t.p[b * f.t.sb + n * f.t.sn + k * f.t.sk], &dv, 1, f.x + b * f.nx, f.par, &out);
    return out;
  }

  template <class F>
  static SM_INLINE double fval(const ctx& c, long b, long n, long k_reg, bool tail) {
    const sm_kernel_factor& f = fac(c, F::index);
    const long k = tail ? (c.Wt - 1) : k_reg;
    if constexpr (F::native) {
      count_native(c.io, c.counts, F::index, 1, 1);
      return native_at(f, b, n, k);
    } else {
      return f.p[b * f.sb + n * f.sn + (F::kvar ? k : 0)];
    }
  }

  // The sum over X's terms of the product of their factors, in order, with
  // leaf(F{}) as factor F's value. Every evaluator of a whole expression folds
  // it this way. They differ in where a factor is read and in V: one double, or
  // a pack with one individual in each lane.
  template <class X, class V = double, class Leaf>
  static SM_INLINE V sum_products(Leaf&& leaf) {
    V total(0.0);
    each_term(
        X{}, [&](auto tm, auto ti) __attribute__((always_inline)) {
          V v(1.0);
          each_factor(
              tm, [&](auto f, auto fi) __attribute__((always_inline)) {
                const V x = leaf(f);
                if constexpr (decltype(fi)::value == 0)
                  v = x;
                else
                  v = v * x;
              });
          if constexpr (decltype(ti)::value == 0)
            total = v;
          else
            total = total + v;
        });
    return total;
  }

  // The hazards along the point masses of the exits Exits for one vector of
  // lanes: h times each exit's point expression (eval(X{})), clipped at
  // zero, stored in g.ph and added into `total`. The step variants of every
  // lane shape share it.
  template <class Exits, class P, class G, class Eval>
  static SM_INLINE void point_hazards(G& g, P& total, double h, Eval&& eval) {
    each(
        Exits{}, [&](auto x, auto) __attribute__((always_inline)) {
          using X = decltype(x);
          const P pv = h * eval(typename X::point{});
          g.ph[X::index] = select(pv < 0.0, 0.0, pv);
          total += g.ph[X::index];
        });
  }

  // Scalar value at (b, n, k); k is a regular index or the tail.
  template <class X>
  static SM_INLINE double eval(const ctx& c, long b, long n, long k, bool tail) {
    return sum_products<X>([&](auto f) __attribute__((always_inline)) {
      return fval<decltype(f)>(c, b, n, k, tail);
    });
  }

  template <class X>
  static SM_INLINE double eval_point(const ctx& c) {
    return eval<X>(c, c.b, c.n, 0, false);
  }

  template <class F>
  static SM_INLINE const double* native_row_ptr(ctx& c, long b, long n, int A_, double* buf) {
    const sm_kernel_factor& f = fac(c, F::index);
    const int Wt = c.Wt;
    const int tl = Wt - 1;
    double* dst = buf;
    [[maybe_unused]] int pc = -1;  // the cache slot of this row in this batch
    if constexpr (F::cache >= 0) {
      pc = c.io->slot_cache[F::cache];
      dst = c.ncache + static_cast<std::size_t>(pc) * Wt;
      if (c.ncache_b[pc] == b && c.ncache_n[pc] == n && c.ncache_A[pc] >= A_)
        return dst;
    }
    const double* x = f.x + b * f.nx;
    if constexpr (F::row) {
      if (f.group >= 0) {
        // A row that other rates or payments share: its group evaluates every output in one
        // call per individual and step.
        int points = 0;
        const double* row =
            scheme::group_rows(c.io->groups[f.group], b, n, A_, c.Kr, kHasTail ? tl : -1, Wt,
                               c.gguard[f.group], c.dbuf, c.gpacked, points) +
            static_cast<std::size_t>(f.output) * Wt;
        if (points > 0)
          count_native(c.io, c.counts, F::index, 1, points);
        // The group already owns a stable row for this individual and step.
        // Consumers read it before the next step can overwrite the group.
        return row;
      } else {
        const double* dp = f.d.p + b * f.d.sb + n * f.d.sn;
        const double tv = f.t.p[b * f.t.sb + n * f.t.sn];
        const int Ae = A_ < f.d_distinct ? A_ : f.d_distinct;
        const int points = native_duration_row(f.fn, tv, dp, x, f.par, A_, Ae, kHasTail ? tl : -1,
                                               dst, c.dbuf, c.vbuf);
        count_native(c.io, c.counts, F::index, 1, points);
      }
    } else {
      if constexpr (!F::kvar) {
        const double v = native_at(f, b, n, 0);
        for (int k = 0; k < A_; ++k)
          dst[k] = v;
        if (kHasTail)
          dst[tl] = v;
        count_native(c.io, c.counts, F::index, 1, 1);
      } else {
        for (int k = 0; k < A_; ++k)
          dst[k] = native_at(f, b, n, k);
        if (kHasTail)
          dst[tl] = native_at(f, b, n, tl);
        count_native(c.io, c.counts, F::index, A_ + kHasTail, A_ + kHasTail);
      }
    }
    if constexpr (F::cache >= 0) {
      c.ncache_b[pc] = static_cast<int>(b);
      c.ncache_n[pc] = static_cast<int>(n);
      c.ncache_A[pc] = A_;
    }
    return dst;
  }

  // out[k] = scale * X(b, n, k) for the active regular cells k < A_ and the tail.
  template <class X>
  static SM_INLINE void fill_row(ctx& c, int A_, double* out, double scale = 1.0) {
    const long b = c.b;
    const long n = c.n;
    const int tl = c.Wt - 1;
    double* tmp = c.tmp;
    double* nbuf = c.nbuf;
    double flat = 0.0;
    int fi = 0;
    each_term(
        X{}, [&](auto tm, auto) __attribute__((always_inline)) {
          if constexpr (decltype(tm)::flat) {
            double cc = scale;
            each_factor(
                tm, [&](auto f, auto) __attribute__((always_inline)) {
                  const sm_kernel_factor& g = fac(c, decltype(f)::index);
                  cc *= g.p[b * g.sb + n * g.sn];
                });
            flat = (fi == 0) ? cc : flat + cc;
            ++fi;
          }
        });
    bool pending = X::n_flat > 0;  // `flat` has not been added to out yet
    int ri = 0;
    each_term(
        X{}, [&](auto tm, auto) __attribute__((always_inline)) {
          using TM = decltype(tm);
          if constexpr (!TM::flat) {
            double* dst = (ri == 0) ? out : tmp;
            // product of all factors that are constant over duration
            double cc = scale;
            each_factor(
                tm, [&](auto f, auto) __attribute__((always_inline)) {
                  using F = decltype(f);
                  if constexpr (!F::native && !F::kvar) {
                    const sm_kernel_factor& g = fac(c, F::index);
                    cc *= g.p[b * g.sb + n * g.sn];
                  }
                });
            double tailv = cc;     // value in the tail cell
            double shift = 0.0;    // `flat`, when it is folded into this term
            bool started = false;  // dst holds cc times the varying factors so far
            each_factor(
                tm, [&](auto f, auto) __attribute__((always_inline)) {
                  using F = decltype(f);
                  const double* row = nullptr;
                  if constexpr (F::native) {
                    // compiled factor: one call per row, returning cache slot directly when cached
                    double* buf = (!started && cc == 1.0) ? dst : nbuf;
                    row = native_row_ptr<F>(c, b, n, A_, buf);
                    if (kHasTail)
                      tailv *= row[tl];
                  } else if constexpr (F::kvar) {
                    const sm_kernel_factor& g = fac(c, F::index);
                    row = g.p + b * g.sb + n * g.sn;  // duration fastest (stride one)
                    if (kHasTail)
                      tailv *= row[tl];
                  }
                  if constexpr (F::native || F::kvar) {
                    if (!started) {
                      if (row != dst) {
                        if (pending && ri == 0 && TM::varying == 1) {
                          // the only varying factor of the first row term: add the flat terms here
                          shift = flat;
                          pending = false;
                          SM_FUSED_SIMD
                          for (int k = 0; k < A_; ++k)
                            dst[k] = cc * row[k] + shift;
                        } else {
                          SM_FUSED_SIMD
                          for (int k = 0; k < A_; ++k)
                            dst[k] = cc * row[k];
                        }
                      }
                      started = true;
                    } else {
                      SM_FUSED_SIMD
                      for (int k = 0; k < A_; ++k)
                        dst[k] *= row[k];
                    }
                  }
                });
            if (kHasTail)
              dst[tl] = tailv + shift;
            if (ri > 0) {
              SM_FUSED_SIMD
              for (int k = 0; k < A_; ++k)
                out[k] += tmp[k];
              if (kHasTail)
                out[tl] += tmp[tl];
            }
            ++ri;
          }
        });
    if constexpr (X::n_rows == 0) {
      SM_FUSED_SIMD
      for (int k = 0; k < A_; ++k)
        out[k] = flat;
      if (kHasTail)
        out[tl] = flat;
    } else {
      if (pending) {
        SM_FUSED_SIMD
        for (int k = 0; k < A_; ++k)
          out[k] += flat;
        if (kHasTail)
          out[tl] += flat;
      }
    }
  }

  // Precomputed per-step pointers and scalar products for evaluating an
  // expression directly in registers inside a duration loop, avoiding
  // intermediate row buffers for tables and cached native factors.
  template <class X>
  struct expr_plan {
    static constexpr bool kDirect = X::uncached_native <= 1;
    static constexpr int kNRows = kDirect ? X::n_rows : 1;
    static constexpr int kNPtrs = kDirect ? X::n_ptrs : 1;

    double flat = 0.0;
    double cc[kNRows > 0 ? kNRows : 1]{};
    const double* ptr[kNPtrs > 0 ? kNPtrs : 1]{};

    SM_INLINE void init(ctx& c, long b, long n, int A_, double scale, double* scratch) {
      if constexpr (!kDirect) {
        fill_row<X>(c, A_, scratch, scale);
        ptr[0] = scratch;
      } else {
        flat = 0.0;
        int fi = 0;
        int ri = 0;
        int pi = 0;
        each_term(
            X{}, [&](auto tm, auto) __attribute__((always_inline)) {
              using TM = decltype(tm);
              if constexpr (TM::flat) {
                double v = scale;
                each_factor(
                    tm, [&](auto f, auto) __attribute__((always_inline)) {
                      const sm_kernel_factor& g = fac(c, decltype(f)::index);
                      v *= g.p[b * g.sb + n * g.sn];
                    });
                flat = (fi == 0) ? v : flat + v;
                ++fi;
              } else {
                double v = scale;
                each_factor(
                    tm, [&](auto f, auto) __attribute__((always_inline)) {
                      using F = decltype(f);
                      if constexpr (!F::native && !F::kvar) {
                        const sm_kernel_factor& g = fac(c, F::index);
                        v *= g.p[b * g.sb + n * g.sn];
                      } else if constexpr (F::native) {
                        ptr[pi++] = native_row_ptr<F>(c, b, n, A_, scratch);
                      } else {
                        const sm_kernel_factor& g = fac(c, F::index);
                        ptr[pi++] = g.p + b * g.sb + n * g.sn;
                      }
                    });
                cc[ri++] = v;
              }
            });
      }
    }

    template <class V>
    SM_INLINE V eval_at(int k) const {
      if constexpr (!kDirect) {
        if constexpr (std::is_same_v<V, double>)
          return ptr[0][k];
        else
          return V::load(ptr[0] + k);
      } else if constexpr (X::n_rows == 0) {
        return V(flat);
      } else {
        return plan_rows<X, V>(
            cc, V(flat), [&](int pi) __attribute__((always_inline)) {
              if constexpr (std::is_same_v<V, double>)
                return ptr[pi][k];
              else
                return V::load(ptr[pi] + k);
            });
      }
    }
  };

  // X at one duration cell from a plan of its terms: each term with a factor
  // that varies over duration is coef[r], the product of its other factors,
  // times its varying factors, varying(p) the value of the p-th of these in
  // the expression. The flat terms' sum is `flat`, added inside the first term
  // when that term has one varying factor (as fill_row() adds it).
  template <class X, class V, class C, class Varying>
  static SM_INLINE V plan_rows(const C* coef, const V& flat, Varying&& varying) {
    V total(0.0);
    int ri = 0;
    int pi = 0;
    each_term(
        X{}, [&](auto tm, auto) __attribute__((always_inline)) {
          using TM = decltype(tm);
          if constexpr (!TM::flat) {
            V term_v(coef[ri]);
            int vi = 0;
            each_factor(
                tm, [&](auto f, auto) __attribute__((always_inline)) {
                  using F = decltype(f);
                  if constexpr (F::native || F::kvar) {
                    const V x = varying(pi);
                    ++pi;
                    if constexpr (X::n_flat > 0 && TM::varying == 1) {
                      if (ri == 0 && vi == 0)
                        term_v = term_v * x + flat;
                      else
                        term_v = term_v * x;
                    } else {
                      term_v = term_v * x;
                    }
                    ++vi;
                  }
                });
            total = (ri == 0) ? term_v : total + term_v;
            ++ri;
          }
        });
    if constexpr (X::n_flat > 0 && !first_row_single<X>)
      total = total + flat;
    return total;
  }

  // ---- one midpoint step (as Solver::step) ------------------------------------

  static SM_INLINE double* row_of(double* base, int s, int Wt) {
    return base + static_cast<std::size_t>(s) * Wt;
  }

  template <bool Sum, bool Store, class V>
  static SM_INLINE void mid_mass(const V& weighted, V& sum, double* row) {
    if constexpr (Sum)
      sum += weighted;
    if constexpr (Store)
      store_mass(weighted, row);
  }

  template <class V>
  static SM_INLINE void store_mass(const V& mass, double* row) {
    if constexpr (std::is_same_v<V, double>)
      *row = mass;
    else
      mass.store(row);
  }

  static SM_INLINE void remember_duration(double* targets, int Wt, int k, double mass) {
    if (targets[k] != 0.0)
      (targets + Wt)[k] = mass;
  }

#if SM_HAVE_SIMD
  static SM_INLINE void remember_duration(double* targets, int Wt, int k, const quad& mass) {
    const quad flags = quad::load(targets + k);
    if (simd::any(flags != 0.0)) {
      double* saved = targets + Wt + k;
      for (int lane = 0; lane < kQuad; ++lane) {
        if (flags[lane] != 0.0)
          saved[lane] = mass[lane];
      }
    }
  }
#endif

  // Clip hazards before forming the total. Retain cell zero for inflow
  // chaining before reusing a row for lump payments.
  template <class SD, class V>
  static SM_INLINE V total_hazard(ctx& c, double* const (&rows)[SD::exits::size],
                                  V (&v)[SD::exits::size], int k) {
    V total(0.0);
    each(
        typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
          constexpr int j = decltype(xi)::value;
          if constexpr (std::is_same_v<V, double>) {
            const double raw = rows[j][k];
            v[j] = raw < 0.0 ? 0.0 : raw;
            if (k == 0)
              c.entry_dh[decltype(x)::index] = v[j];
          } else {
            const V raw = V::load(rows[j] + k);
            v[j] = select(raw < 0.0, 0.0, raw);
            if (k == 0)
              c.entry_dh[decltype(x)::index] = v[j][0];
          }
          total += v[j];
        });
    return total;
  }

  template <class SD, class V>
  static SM_INLINE void exit_masses(const V& density, const V& factor,
                                    const V (&v)[SD::exits::size], V (&acc)[SD::exits::size],
                                    double* const (&rows)[SD::exits::size], int k) {
    using Payments = task_kinds<SD::index, typename M::tasks>;
    each(
        typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
          constexpr int j = decltype(xi)::value;
          acc[j] += density * (v[j] * factor);
          if constexpr (Payments::template lump_row<decltype(x)::index>) {
            // Preserve the lump's multiplication order before applying its amount.
            store_mass((density * v[j]) * factor, rows[j] + k);
          }
        });
  }

  static SM_INLINE void finish_density(ctx& c, int A_, density_destination& next, double tail) {
    const int Wt = c.Wt;
    if (kHasTail) {
      if (A_ < Wt - 1)
        next.write(Wt - 1, tail);
      else if (Wt == 2)
        next.first = tail + next.first;
      else
        next.write(Wt - 1, tail + next.boundary);
    } else if (A_ == Wt) {
      if (Wt == 2)
        next.first = next.boundary + next.first;
      else if (Wt > 2)
        next.write(Wt - 1, next.boundary);
    }
    c.first_survivor[next.state] = next.first;
  }

  static SM_INLINE int entry_cell(const ctx& c, int age) {
    const int first_span = c.Kr - c.entry_head;
    return age < first_span ? c.entry_head + age : age - first_span;
  }

  // A cohort keeps its slot as it ages. The head rotates, while the tail
  // (if present) stays in its own slot at Kr.
  template <class SD>
  static SM_INLINE void advance_by_entry(ctx& c, int active, int next_head) {
    constexpr int s = SD::index;
    using Payments = task_kinds<s, typename M::tasks>;
    double* row = c.Dp[s];
    const int last = c.Kr - 1;
    const double in0 = c.next0[s];
    const double in1 = c.next1[s];
    if constexpr ((M::rec_mask & 3) != 0 || Payments::rate_total || Payments::scheduled_total) {
      // Retain small inflows even after this state holds most of the mass.
      const double increment = (in0 + in1) - c.entry_roundoff[s];
      const double total = c.pre_sum[s] + increment;
      c.entry_roundoff[s] = (total - c.pre_sum[s]) - increment;
      c.pre_sum[s] = total;
    }
    c.visits.mark(kDensityAdvanceReads, s, 0, 1);
    double first = row[c.entry_head];
    if (c.Wt == 1) {
      c.visits.mark(kDensityWrites, s, 0, 1);
      row[0] = (first + in0) + in1;
      return;
    }
    if (active == c.Kr) {
      if constexpr (kHasTail) {
        c.visits.mark(kDensityAdvanceReads, s, c.Kr, 1);
        c.visits.mark(kDensityWrites, s, c.Kr, 1);
        if (last == 0) {
          row[c.Kr] = (row[c.Kr] + first) + in1;
        } else {
          c.visits.mark(kDensityAdvanceReads, s, last, 1);
          row[c.Kr] += row[next_head];
        }
      } else {
        c.visits.mark(kDensityAdvanceReads, s, last, 1);
        if (last == 1) {
          first = row[next_head] + first;
        } else {
          const int previous = entry_cell(c, last - 1);
          c.visits.mark(kDensityAdvanceReads, s, last - 1, 1);
          c.visits.mark(kDensityWrites, s, last, 1);
          row[previous] = row[next_head] + row[previous];
        }
      }
    }
    if (last != 0) {
      c.visits.mark(kDensityWrites, s, 1, 1);
      row[c.entry_head] = first + in1;
    }
    c.visits.mark(kDensityWrites, s, 0, 1);
    row[next_head] = in0;
  }

  // Visit the two contiguous spans in age order for duration-dependent
  // amounts. The amount grid and its tail keep their original layout.
  static SM_INLINE double entry_dot(const ctx& c, int s, const double* pay, int A_) {
    const double* row = c.Dp[s];
    const int first = std::min(A_, c.Kr - c.entry_head);
    const double* young = row + c.entry_head;
    double acc = 0.0;
    c.visits.row(kDensityPaymentReads, s, A_, c.Kr);
    SM_FUSED_SIMD_SUM(acc)
    for (int k = 0; k < first; ++k)
      acc += young[k] * pay[k];
    SM_FUSED_SIMD_SUM(acc)
    for (int k = first; k < A_; ++k)
      acc += row[k - first] * pay[k];
    if constexpr (kHasTail)
      acc += row[c.Kr] * pay[c.Kr];
    return acc;
  }

  // With a constant hazard the exit totals need only the row sum. Use the
  // same loads for that sum, rate and lump masses, and the next row.
  template <class SD>
  static SM_INLINE double constant_density(ctx& c, int A_, bool run_tail = kHasTail) {
    constexpr int s = SD::index;
    using Payments = task_kinds<s, typename M::tasks>;
    const int Wt = c.Wt;
    const int merged = A_ == c.Kr ? (kHasTail ? 1 : 2) : 0;
    const int end = std::max(1, A_ - merged);
    density_destination next{c.Dq[s], c.visits, s, end};
    const double* row = c.Dp[s];
    double* midpoint = row_of(c.mid_density, s, Wt);
    double total = 0.0;
    double mid_sum = 0.0;
    const double em = c.k_em[s];
    const double mid =
        Payments::rate_total || Payments::rate_row ? half_survival(c.start_total[s], em) : 1.0;
    const bool dur_bulk = Payments::duration && kDurGroupEligible && c.dur_fast;
    if constexpr (Payments::duration && kDurGroupEligible) {
      if (dur_bulk && A_ > 0)
        std::copy_n(row, A_, c.duration[s] + Wt);
    }
    auto cell = [&](int k, double& mass_sum, double& rate_sum) __attribute__((always_inline)) {
      const double d = row[k];
      if constexpr (Payments::duration) {
        if (!dur_bulk)
          remember_duration(c.duration[s], Wt, k, d);
      }
      mass_sum += d;
      if constexpr (Payments::rate_total || Payments::rate_row) {
        mid_mass<Payments::rate_total, Payments::rate_row>(d * mid, rate_sum, midpoint + k);
      }
      each(
          typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
            constexpr int e = decltype(x)::index;
            if constexpr (Payments::template lump_row<e>) {
              row_of(c.dh, e, Wt)[k] = (d * c.entry_dh[e]) * c.k_tf[s];
            }
          });
      return survive_em(d, em);
    };
    if (A_ > 0) {
      c.visits.row(kDensityFluxReads, s, A_, Wt - 1);
      next.first = cell(0, total, mid_sum);
      const int interior = end - 1;
      c.visits.mark(kDensityWrites, s, 2, interior);
      double* dest = next.row;
      SM_FUSED_SIMD_SUM(total, mid_sum)
      for (int k = 1; k < end; ++k)
        dest[k + 1] = cell(k, total, mid_sum);
      for (int k = end; k < A_; ++k)
        next.save(k, cell(k, total, mid_sum));
    }
    const double tail = (kHasTail && run_tail) ? cell(Wt - 1, total, mid_sum) : 0.0;
    if (A_ == 0 && kHasTail && run_tail && Wt == 2) {
      c.first_survivor[s] = tail;
    } else {
      finish_density(c, A_, next, tail);
    }
    if constexpr (Payments::rate_total)
      c.mid_sum[s] = mid_sum;
    if constexpr (Payments::scheduled_total)
      c.pre_sum[s] = total;
    return total;
  }

#if SM_HAVE_SIMD
  // survival_one() of four cells, and half_survival() with WantMid. When any
  // lane falls outside the polynomial range, evaluate the fallback in SIMD
  // rather than dropping to four scalar expm1()/exp() calls.
  template <bool WantMid>
  static SM_INLINE void quad_survival(const quad& t, quad& e, quad& f, quad& mid) {
    const auto fast = (t >= 0.0) && (t < kPolyMax);
    if (__builtin_expect(simd::all(fast), 1)) {
      f = transfer_poly(t);
      e = -t * f;
      if constexpr (WantMid)
        mid = sqrt_nonneg(1.0 + e);
    } else {
      const quad ts = select(fast, t, 0.0);
      const quad pf = transfer_poly(ts);
      const quad pe = -ts * pf;
      const quad ex_e = math::expm1(-t);
      const quad safe_t = select(t <= 0.0, 1.0, t);
      const quad ex_f = select(t <= 0.0, 1.0, (-ex_e) / safe_t);
      e = select(fast, pe, ex_e);
      f = select(fast, pf, ex_f);
      if constexpr (WantMid) {
        const quad pm = sqrt_nonneg(1.0 + pe);
        const quad ex_m = math::exp(quad(-0.5) * t);
        mid = select(fast, pm, ex_m);
      }
    }
  }
#endif

  // exp(-x) from tf = transfer_factor(x).
  static SM_INLINE double lane_half_surv(double x, double tf) {
    return x >= 0.0 && x < kPolyMax ? 1.0 - x * tf : math::exp(-x);
  }
  static SM_INLINE double lane_transfer_factor(double x) {
    return transfer_factor(x);
  }

  // The mass that entered each state during the step, c.raw: what survives to
  // the end of the step, halved over the first two cells, and what moves on
  // to another state within it. For one individual (double) or row_pack lanes.
  template <bool Outline, class P, class Ctx>
  static SM_INLINE void inject_inflow(Ctx& c) {
    each_part<Outline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          constexpr int s = decltype(sd)::index;
          c.surv_in[s] = P(0.0);
          c.next0[s] = P(0.0);
          c.next1[s] = P(0.0);
        });
    each_part<Outline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          const P inflow = c.raw[s];
          if constexpr (SD::incoming && live<s>) {
            if constexpr (!SD::none) {
              const P half_total = 0.5 * c.start_total[s];
              const P half_tf = lane_transfer_factor(half_total);
              const P half_surv = lane_half_surv(half_total, half_tf);
              const P survived = inflow * half_surv;
              c.surv_in[s] += survived;
              const P zero = 0.5 * survived;
              c.next0[s] += zero;
              c.next1[s] += survived - zero;
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    const P chained = inflow * (0.5 * c.entry_dh[X::index]) * half_tf;
                    c.next0[X::target] += chained;
                    c.chained[X::index] = chained;
                  });
            } else {
              c.surv_in[s] += inflow;
              const P zero = 0.5 * inflow;
              c.next0[s] += zero;
              c.next1[s] += inflow - zero;
            }
          } else {
            each(
                typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                  c.chained[decltype(x)::index] = P(0.0);
                });
          }
        });
  }

  // G: the call solves a group of members (true) or one individual (false);
  // both are compiled, so one individual runs exactly the code it ran before
  // groups existed.
  template <bool G, bool ScaleFast = false>
  static SM_INLINE void step(ctx& c) {
    const int n = c.n;
    const int Wt = c.Wt;
    const int tl = Wt - 1;
    const double h = c.h;
    const int A_all = n + 1 < c.Kr ? n + 1 : c.Kr;

    // 1. hazards per source state
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (!co_step_follower<s>)
            c.ptotal[s] = 0.0;
          if constexpr (!SD::none && live<s>) {
            if constexpr (SD::empty) {
              // no density can ever be here: only the point mass leaves the state
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    c.exit_sum[X::index] = 0.0;
                    if constexpr (SD::has_point) {
                      const double pv = h * eval_point<typename X::point>(c);
                      c.ph[X::index] = pv < 0 ? 0.0 : pv;
                      c.ptotal[s] += c.ph[X::index];
                    }
                  });
              if constexpr (need_ptf<s>)
                c.ptf[s] = transfer_factor(c.ptotal[s]);
            } else {
              const int A_ = A_all;
              if constexpr (SD::kconst) {
                // duration-free hazards: one value per exit, kept as numbers
                double total = 0.0;
                each(
                    typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                      using X = decltype(x);
                      double v = h * eval<typename X::grid>(c, c.b, n, 0, false);
                      v = v < 0 ? 0.0 : v;
                      total += v;
                      c.entry_dh[X::index] = v;
                      if constexpr (SD::has_point) {
                        const double pv = h * eval_point<typename X::point>(c);
                        c.ph[X::index] = pv < 0 ? 0.0 : pv;
                        c.ptotal[s] += c.ph[X::index];
                      }
                    });
                double em0;
                double tf0;
                survival_terms(&total, &em0, &tf0, 1);
                c.start_total[s] = total;
                c.k_em[s] = em0;
                c.k_tf[s] = tf0;
                if constexpr (need_ptf<s>)
                  c.ptf[s] = transfer_factor(c.ptotal[s]);
                (void)A_;
              } else if constexpr (co_step_member<s>) {
                if constexpr (!co_step_follower<s>) {
                  // Cells beyond every member's support hold no mass: the rows are
                  // evaluated where some member has density (cell 0 at least, for
                  // the entry hazards), and the tail only once mass can reach it.
                  int A_class = A_;
                  bool tail_class = kHasTail;
                  if constexpr (track_support<s>)
                    class_support(class_states<s>{}, c, A_class, tail_class);
                  co_step_row_pass<s, G>(c, A_class, tail_class);
                }
              } else {
                // One pass over the row: clip and sum the exit
                // hazards, the survival terms, every exit's mass, and the survivors
                // written one cell up into the row of the next step. Each cell gets
                // the arithmetic of the separate passes; the order of the sums over
                // cells differs.
                constexpr int NX = SD::exits::size;
                using Payments = task_kinds<s, typename M::tasks>;
                constexpr bool kSumRate = Payments::rate_total;
                constexpr bool kStoreRate = Payments::rate_row;
                constexpr bool kRate = kSumRate || kStoreRate;
                // States with the same hazards: a follower reads its class leader's
                // rows of this step (exit hazards, e, f, mid-step survival) instead
                // of filling its hazard rows and computing them.
                constexpr int L = hazard_leader<s>;
                constexpr bool kFollower = follows<s>;
                constexpr bool kLeader = leads_share<s>;
                constexpr bool kWantMid = kRate || (kLeader && class_rate<s>);
                constexpr bool kTrackSup = track_support<s>;
                int class_hi = c.act_hi[s];
                bool class_tail = c.act_tail[s] != 0;
                if constexpr (kLeader && kTrackSup) {
                  each(
                      class_states<s>{}, [&](auto msd, auto) __attribute__((always_inline)) {
                        constexpr int ms = decltype(msd)::index;
                        if (c.act_hi[ms] > class_hi)
                          class_hi = c.act_hi[ms];
                        if (c.act_tail[ms] != 0)
                          class_tail = true;
                      });
                }
                const bool self_empty = kTrackSup && (c.act_hi[s] == 0 && !c.act_tail[s]);
                const bool skip_all =
                    kTrackSup && (kLeader ? (class_hi == 0 && !class_tail) : self_empty);
                if (skip_all) {
                  if constexpr (kFollower) {
                    each(
                        typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                          using X = decltype(x);
                          using LX =
                              typename nth<decltype(xi)::value, typename state_at<L>::exits>::type;
                          c.entry_dh[X::index] = c.entry_dh[LX::index];
                          c.exit_sum[X::index] = 0.0;
                          if constexpr (SD::has_point) {
                            const double pv = h * eval_point<typename X::point>(c);
                            c.ph[X::index] = pv < 0 ? 0.0 : pv;
                            c.ptotal[s] += c.ph[X::index];
                          }
                        });
                    c.start_total[s] = c.start_total[L];
                  } else {
                    double tot0 = 0.0;
                    each(
                        typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                          using X = decltype(x);
                          const double v0 = h * eval<typename X::grid>(c, c.b, n, 0, false);
                          const double cv0 = v0 < 0 ? 0.0 : v0;
                          c.entry_dh[X::index] = cv0;
                          tot0 += cv0;
                          c.exit_sum[X::index] = 0.0;
                          if constexpr (SD::has_point) {
                            const double pv = h * eval_point<typename X::point>(c);
                            c.ph[X::index] = pv < 0 ? 0.0 : pv;
                            c.ptotal[s] += c.ph[X::index];
                          }
                        });
                    c.start_total[s] = tot0;
                  }
                  c.first_survivor[s] = 0.0;
                  if constexpr (kSumRate)
                    c.mid_sum[s] = 0.0;
                  if constexpr (needs_schedule<SD>)
                    c.pre_sum[s] = 0.0;
                  if constexpr (need_ptf<s>)
                    c.ptf[s] = transfer_factor(c.ptotal[s]);
                  return;
                }
                const int A_fill = kTrackSup ? (kLeader ? (class_hi > 0 ? class_hi : 1)
                                                        : (c.act_hi[s] > 0 ? c.act_hi[s] : 1))
                                             : A_;
                const int A_eff =
                    self_empty ? 0 : (kTrackSup ? (c.act_hi[s] > 0 ? c.act_hi[s] : 1) : A_);
                const bool fill_tail =
                    kHasTail && (!kTrackSup || (kLeader ? class_tail : (c.act_tail[s] != 0)));
                const bool run_tail = kHasTail && (!kTrackSup || c.act_tail[s] != 0);
                [[maybe_unused]] double* sh = nullptr;
                if constexpr (kLeader)
                  sh = c.share[s];
                if constexpr (kFollower)
                  sh = c.share[L];
                double* dhp[NX];
                each(
                    typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                      using X = decltype(x);
                      double* dh = row_of(c.dh, X::index, Wt);
                      dhp[decltype(xi)::value] = dh;
                      if constexpr (!kFollower)
                        fill_row<typename X::grid>(c, A_fill, dh, h);
                      if constexpr (SD::has_point) {
                        const double v = h * eval_point<typename X::point>(c);
                        c.ph[X::index] = v < 0 ? 0.0 : v;
                        c.ptotal[s] += c.ph[X::index];
                      }
                    });
                if constexpr (kFollower) {
                  // the leader's pass of this step has set its entry hazards and total
                  each(
                      typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                        using LX =
                            typename nth<decltype(xi)::value, typename state_at<L>::exits>::type;
                        c.entry_dh[decltype(x)::index] = c.entry_dh[LX::index];
                      });
                  c.start_total[s] = c.start_total[L];
                }
                const double* Ds = c.Dp[s];
                const int merged = A_eff == c.Kr ? (kHasTail ? 1 : 2) : 0;
                density_destination next{c.Dq[s], c.visits, s, std::max(1, A_eff - merged)};
                double* mf = row_of(c.mid_density, s, Wt);
                double mid_sum = 0.0;
                const bool sum_event = needs_schedule<SD> && scheduled_sum(c, s);
                double pre_sum = 0.0;
                double accs[NX]{};
                int k = 0;
#if SM_HAVE_SIMD
                if (A_eff >= kQuad) {
                  quad acc[NX];
                  quad v[NX];
                  quad mid_pack(0.0);
                  quad pre_pack(0.0);
                  each(
                      typename SD::exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                        acc[decltype(xi)::value] = quad(0.0);
                      });
                  for (; k + kQuad <= A_eff; k += kQuad) {
                    quad e;
                    quad f;
                    [[maybe_unused]] quad mid;
                    if constexpr (kFollower) {
                      each(
                          typename SD::exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                            constexpr int j = decltype(xi)::value;
                            v[j] = quad::load(sh + j * Wt + k);
                          });
                      e = quad::load(sh + NX * Wt + k);
                      f = quad::load(sh + (NX + 1) * Wt + k);
                      if constexpr (kRate)
                        mid = quad::load(sh + (NX + 2) * Wt + k);
                    } else {
                      const quad t = total_hazard<SD>(c, dhp, v, k);
                      // Settle the survival arithmetic before loading density.
                      quad_survival<kWantMid>(t, e, f, mid);
                      if (k == 0)
                        c.start_total[s] = t[0];
                      if constexpr (kLeader) {
                        each(
                            typename SD::exits{}, [&](auto, auto xi)
                                                      __attribute__((always_inline)) {
                                                        constexpr int j = decltype(xi)::value;
                                                        v[j].store(sh + j * Wt + k);
                                                      });
                        e.store(sh + NX * Wt + k);
                        f.store(sh + (NX + 1) * Wt + k);
                        if constexpr (class_rate<s>)
                          mid.store(sh + (NX + 2) * Wt + k);
                      }
                    }
                    c.visits.mark(kDensityFluxReads, s, k, kQuad);
                    const quad d = quad::load(Ds + k);
                    if (sum_event)
                      pre_pack += d;
                    if constexpr (Payments::duration)
                      remember_duration(c.duration[s], Wt, k, d);
                    if constexpr (kRate)
                      mid_mass<kSumRate, kStoreRate>(d * mid, mid_pack, mf + k);
                    exit_masses<SD>(d, f, v, acc, dhp, k);
                    const quad sv = d + d * e;
                    next.save(k, select(sv < 0.0, 0.0, sv));
                  }
                  each(
                      typename SD::exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                        constexpr int j = decltype(xi)::value;
                        accs[j] = (acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]);
                      });
                  if constexpr (kSumRate)
                    mid_sum = (mid_pack[0] + mid_pack[1]) + (mid_pack[2] + mid_pack[3]);
                  if (sum_event)
                    pre_sum = (pre_pack[0] + pre_pack[1]) + (pre_pack[2] + pre_pack[3]);
                }
#endif
                // The hazards and survival terms of one regular cell, or of the tail
                // (at == tl), computed (and kept for the class) or read from the leader.
                const auto terms_one = [&](int at, double(&v)[NX], double& e, double& f,
                                           double& mid) __attribute__((always_inline)) {
                  if constexpr (kFollower) {
                    each(
                        typename SD::exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                          constexpr int j = decltype(xi)::value;
                          v[j] = sh[j * Wt + at];
                        });
                    e = sh[NX * Wt + at];
                    f = sh[(NX + 1) * Wt + at];
                    if constexpr (kRate)
                      mid = sh[(NX + 2) * Wt + at];
                  } else {
                    const double t = total_hazard<SD>(c, dhp, v, at);
                    survival_one(t, e, f);
                    if constexpr (kWantMid)
                      mid = half_survival(t, e);
                    if (at == 0)
                      c.start_total[s] = t;
                    if constexpr (kLeader) {
                      each(
                          typename SD::exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                            constexpr int j = decltype(xi)::value;
                            sh[j * Wt + at] = v[j];
                          });
                      sh[NX * Wt + at] = e;
                      sh[(NX + 1) * Wt + at] = f;
                      if constexpr (class_rate<s>)
                        sh[(NX + 2) * Wt + at] = mid;
                    }
                  }
                };
                for (; k < A_eff; ++k) {
                  double v[NX];
                  double e;
                  double f;
                  double mid = 0.0;
                  terms_one(k, v, e, f, mid);
                  c.visits.mark(kDensityFluxReads, s, k, 1);
                  const double d = Ds[k];
                  if (sum_event)
                    pre_sum += d;
                  if constexpr (Payments::duration)
                    remember_duration(c.duration[s], Wt, k, d);
                  if constexpr (kRate)
                    mid_mass<kSumRate, kStoreRate>(d * mid, mid_sum, mf + k);
                  exit_masses<SD>(d, f, v, accs, dhp, k);
                  next.save(k, survive_em(d, e));
                }
                if constexpr (kLeader) {
              // Populate remaining shared rows [A_eff, A_fill) for wider followers
              // without touching this leader's inactive density cells.
#if SM_HAVE_SIMD
                  for (; k + kQuad <= A_fill; k += kQuad) {
                    quad v[NX];
                    quad e;
                    quad f;
                    [[maybe_unused]] quad mid;
                    const quad t = total_hazard<SD>(c, dhp, v, k);
                    quad_survival<kWantMid>(t, e, f, mid);
                    if (k == 0)
                      c.start_total[s] = t[0];
                    each(
                        typename SD::exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                          constexpr int j = decltype(xi)::value;
                          v[j].store(sh + j * Wt + k);
                        });
                    e.store(sh + NX * Wt + k);
                    f.store(sh + (NX + 1) * Wt + k);
                    if constexpr (class_rate<s>)
                      mid.store(sh + (NX + 2) * Wt + k);
                  }
#endif
                  for (; k < A_fill; ++k) {
                    double v[NX];
                    double e;
                    double f;
                    double mid = 0.0;
                    terms_one(k, v, e, f, mid);
                  }
                }
                double tail = 0.0;
                if (run_tail) {
                  double v[NX];
                  double e;
                  double f;
                  double mid = 0.0;
                  terms_one(tl, v, e, f, mid);
                  c.visits.mark(kDensityFluxReads, s, tl, 1);
                  const double d = Ds[tl];
                  if (sum_event)
                    pre_sum += d;
                  if constexpr (kRate)
                    mid_mass<kSumRate, kStoreRate>(d * mid, mid_sum, mf + tl);
                  exit_masses<SD>(d, f, v, accs, dhp, tl);
                  tail = survive_em(d, e);
                } else if constexpr (kLeader) {
                  if (fill_tail) {
                    double v[NX];
                    double e;
                    double f;
                    double mid = 0.0;
                    terms_one(tl, v, e, f, mid);
                  }
                }
                if (!self_empty) {
                  finish_density(c, A_eff, next, tail);
                } else {
                  c.first_survivor[s] = 0.0;
                }
                each(
                    typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                      c.exit_sum[decltype(x)::index] = accs[decltype(xi)::value];
                    });
                if constexpr (kSumRate)
                  c.mid_sum[s] = mid_sum;
                if (sum_event)
                  c.pre_sum[s] = pre_sum;
                if constexpr (need_ptf<s>)
                  c.ptf[s] = transfer_factor(c.ptotal[s]);
              }
            }
          }
        });

    // 2. same-step transfers
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          c.raw[decltype(sd)::index] = 0.0;
        });
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          double dsum = 0.0;
          if constexpr (!SD::empty && live<s>) {
            if constexpr (SD::scalar) {
              // A scalar density has no separate tail. Keep its pre-step mass
              // for transfers, cashflows (also for group members), and advance.
              c.visits.mark(kDensityFluxReads, s, 0, 1);
              c.scalar_mass[s] = dsum = c.Dp[s][0];
              if constexpr (task_kinds<s, typename M::tasks>::rate_total) {
                if constexpr (SD::none)
                  c.mid_sum[s] = dsum;
                else
                  c.mid_sum[s] = dsum * half_survival(c.start_total[s], c.k_em[s]);
              }
            } else if constexpr (SD::kconst) {
              if constexpr (track_support<s>) {
                if (c.act_hi[s] == 0 && !c.act_tail[s]) {
                  dsum = 0.0;
                  c.first_survivor[s] = 0.0;
                  if constexpr (task_kinds<s, typename M::tasks>::rate_total)
                    c.mid_sum[s] = 0.0;
                  if constexpr (task_kinds<s, typename M::tasks>::scheduled_total)
                    c.pre_sum[s] = 0.0;
                } else {
                  dsum = constant_density<SD>(c, c.act_hi[s], kHasTail && c.act_tail[s] != 0);
                }
              } else {
                dsum = constant_density<SD>(c, A_all);
              }
            }
          }
          if constexpr (!SD::none && live<s>) {
            if constexpr (SD::empty) {
              // exit_sum is zero (set above); only the point mass transfers
            } else if constexpr (SD::kconst) {
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    const double acc = dsum * (c.entry_dh[X::index] * c.k_tf[s]);
                    c.exit_sum[X::index] = acc;
                    c.raw[X::target] += acc;
                  });
            } else {
              // the row pass of step 1 summed every exit's mass
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    c.raw[X::target] += c.exit_sum[X::index];
                  });
            }
            if constexpr (SD::has_point) {
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    if constexpr (live<X::target>)
                      c.raw[X::target] += c.PV[s] * c.ph[X::index] * c.ptf[s];
                  });
            }
          }
        });
    inject_inflow<kOutline, double>(c);

    // 3. cashflows (pre-step occupancy)
    if constexpr (T > 0) {
      member_cashflows<G, ScaleFast>(c, A_all);
    }

    // 4. advance point masses
    advance_points<false, 1, kOutline>(c, c.n);

    // 5. finish advancing densities with the inflow
    int next_head = 0;
    if constexpr (kEntryRows > 0)
      next_head = c.entry_head == 0 ? c.Kr - 1 : c.entry_head - 1;
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (!SD::empty && live<s>) {
            count_state(c.counts, kDensityCells, s, SD::scalar ? 1 : A_all + kHasTail);
            count_state(c.counts, kDensityOutputCells, s,
                        SD::scalar ? 1 : A_all + (A_all < c.Kr) + kHasTail);
            constexpr bool kNone = SD::none;
            if constexpr (SD::scalar) {
              // total mass only: survive, then add both halves of the inflow
              const double mass = c.scalar_mass[s];
              c.visits.mark(kDensityWrites, s, 0, 1);
              c.Dp[s][0] = (kNone ? mass : survive_em(mass, c.k_em[s])) + c.next0[s] + c.next1[s];
            } else if constexpr (by_entry<SD>) {
              advance_by_entry<SD>(c, A_all, next_head);
            } else {
              // The row pass wrote the interior and tail. Add inflow before
              // storing the first survivors and swapping the two rows.
              double* Dn = c.Dq[s];
              const double first = c.first_survivor[s];
              const double n0 = c.next0[s];
              const double n1 = c.next1[s];
              if (Wt == 1) {
                c.visits.mark(kDensityWrites, s, 0, 1);
                Dn[0] = first + n0 + n1;
              } else {
                c.visits.mark(kDensityWrites, s, 0, 2);
                Dn[0] = n0;
                Dn[1] = first + n1;
              }
              c.Dq[s] = c.Dp[s];
              c.Dp[s] = Dn;
              if constexpr (track_support<s>) {
                int nhi = c.act_hi[s];
                if (nhi > 0) {
                  if (nhi >= c.Kr) {
                    if constexpr (kHasTail) {
                      if (Dn[tl] != 0.0)
                        c.act_tail[s] = 1;
                    }
                  } else {
                    ++nhi;
                  }
                }
                if (n0 != 0.0 || n1 != 0.0) {
                  const int need_hi = (c.Kr > 1 && n1 != 0.0) ? 2 : 1;
                  if (need_hi > nhi)
                    nhi = need_hi;
                  if constexpr (kHasTail) {
                    if (c.Kr == 1 && n1 != 0.0)
                      c.act_tail[s] = 1;
                  }
                }
                c.act_hi[s] = nhi;
              }
            }
          }
        });
    if constexpr (kEntryRows > 0)
      c.entry_head = next_head;
  }

  // A payment's row of amounts is filled once per step and individual when
  // several tasks have the same expression, e.g. a rate and a lump with one
  // amount. The expression is named by the first task
  // that has it.
  template <class X>
  static SM_INLINE void pay_row(ctx& c, int A_, double* pay) {
    constexpr int kId = first_grid<X, typename M::tasks>::value;
    if (c.pay_id == kId && c.pay_A == A_)
      return;
    fill_row<X>(c, A_, pay);
    c.pay_id = kId;
    c.pay_A = A_;
  }

  // Dot product of two duration rows in the same pack-of-four order as
  // co_step_row_pass(), so fused and unfused paths sum in the same order. The
  // compiler generates code for each, which can round the last bit differently.
  static SM_INLINE double simd_dot(const double* a, const double* b, int A_, int tl, double zero,
                                   bool use_tail = kHasTail) {
    double acc = 0.0;
    int k = 0;
#if SM_HAVE_SIMD
    if (A_ >= kQuad) {
      quad pack(0.0);
      for (; k + kQuad <= A_; k += kQuad)
        pack += quad::load(a + k) * quad::load(b + k);
      acc = (pack[0] + pack[1]) + (pack[2] + pack[3]);
    }
#endif
    for (; k < A_; ++k)
      acc += a[k] * b[k] + zero;
    if (use_tail)
      acc += a[tl] * b[tl] + zero;
    return acc;
  }

  template <class X>
  static SM_INLINE const double* scaled_row_ptr(const ctx& c, double& scale) {
    scale = 1.0;
    const double* row = nullptr;
    const int b = c.b;
    const int n = c.n;
    each_term(
        X{}, [&](auto tm, auto) __attribute__((always_inline)) {
          each_factor(
              tm, [&](auto f, auto) __attribute__((always_inline)) {
                using F = decltype(f);
                const sm_kernel_factor& g = fac(c, F::index);
                if constexpr (F::kvar)
                  row = g.p + b * g.sb + n * g.sn;
                else
                  scale *= g.p[b * g.sb + n * g.sn];
              });
        });
    return row;
  }

  // The payment of scheduled task TK at step n to the occupants of its state:
  // the first A_ density cells, the tail cell and the point mass.
  template <class TK>
  static SM_INLINE double scheduled_payment(ctx& c, int A_, bool has_density, bool use_tail) {
    constexpr int s = TK::state;
    using SD = state_at<s>;
    double value = 0.0;
    if constexpr (!SD::empty) {
      if (has_density) {
        if constexpr (TK::grid_kconst) {
          const double pay = eval<typename TK::grid>(c, c.b, c.n, 0, false);
          if constexpr (SD::scalar) {
            value += c.scalar_mass[s] * pay;
            if (kHasTail)
              value += 0.0 * pay;
          } else {
            value += c.pre_sum[s] * pay;
          }
        } else {
          double* pay = c.tmp2;
          pay_row<typename TK::grid>(c, A_, pay);
          if constexpr (by_entry<SD>) {
            value = entry_dot(c, s, pay, A_);
          } else {
            const double* Ds = c.Dp[s];
            const int tl = c.Wt - 1;
            double acc = 0.0;
            c.visits.row(kDensityPaymentReads, s, A_, tl);
            SM_FUSED_SIMD_SUM(acc)
            for (int k = 0; k < A_; ++k)
              acc += Ds[k] * pay[k];
            if (use_tail)
              acc += Ds[tl] * pay[tl];
            value = acc;
          }
        }
      }
    }
    if constexpr (SD::has_point)
      value += c.PV[s] * eval_point<typename TK::point>(c);
    return value;
  }

  // Step 3: every task's cashflow, then attachments, then views. For the
  // later members of a group, a task whose value the members share keeps the
  // value the first member computed in this step.
  template <bool G, bool SharedOnly = false, bool ScaleFast = false>
  static SM_INLINE void cashflows(ctx& c, int A_all) {
    const int n = c.n;
    const int b = c.b;
    const int Wt = c.Wt;
    const int tl = Wt - 1;
    const double h = c.h;
    c.pay_id = -1;
    each_part<kOutline>(
        typename M::tasks{}, [&](auto tk, auto ti) __attribute__((always_inline)) {
          using TK = decltype(tk);
          constexpr int i = decltype(ti)::value;
          constexpr int s = TK::state;
          using SD = state_at<s>;
          if constexpr (SharedOnly) {
            if (!c.task_shared[i]) {
              c.task_c[i] = 0.0;
              return;
            }
          } else if constexpr (G) {
            if (c.later && c.task_shared[i])
              return;
          }
          double cv = 0.0;
          constexpr bool kTrackSup = track_support<s>;
          const bool dens_empty = kTrackSup && (c.act_hi[s] == 0 && !c.act_tail[s]);
          const int A_ = SD::scalar ? 1 : (kTrackSup ? (c.act_hi[s] > 0 ? c.act_hi[s] : 1) : A_all);
          const bool use_tail = kHasTail && (!kTrackSup || c.act_tail[s] != 0);
          const double* Ds = c.Dp[s];
          if constexpr (SD::empty) {
            // point mass only
            if constexpr (SD::has_point) {
              if constexpr (TK::kind == STATE_RATE) {
                const double pmid = c.PI[s] * math::exp(c.LS[s] - 0.5 * c.ptotal[s]);
                cv = h * pmid * eval_point<typename TK::point>(c);
              } else if constexpr (TK::kind == TRANSITION_LUMP) {
                cv = c.PV[s] * c.ph[TK::exit] * c.ptf[s] * eval_point<typename TK::point>(c);
              } else if constexpr (TK::kind == SCHEDULED) {
                if (c.io->ev_idx[i][b] == n)
                  cv = c.PV[s] * eval_point<typename TK::point>(c);
              } else {
                if (c.io->dur_trig[i][b] == n)
                  cv = c.PV[s] * eval_point<typename TK::value>(c);
              }
            }
          } else if constexpr (TK::kind == STATE_RATE) {
            double acc = 0.0;
            if (!dens_empty) {
              if constexpr (TK::grid_kconst) {
                const double mass = by_entry<SD> ? c.pre_sum[s] : c.mid_sum[s];
                acc = mass * eval<typename TK::grid>(c, b, n, 0, false);
              } else if constexpr (task_fused<i, G>) {
                acc = c.fused_task[i];
              } else if constexpr (by_entry<SD> && single_table_row<typename TK::grid>) {
                double scale = 1.0;
                const double* row = scaled_row_ptr<typename TK::grid>(c, scale);
                acc = entry_dot(c, s, row, A_) * scale;
              } else {
                double* pay = c.tmp2;
                pay_row<typename TK::grid>(c, A_, pay);
                if constexpr (by_entry<SD>) {
                  acc = entry_dot(c, s, pay, A_);
                } else {
                  acc = simd_dot(row_of(c.mid_density, s, Wt), pay, A_, tl, h - h, use_tail);
                }
              }
            }
            cv = h * acc;
            if constexpr (SD::has_point) {
              const double pmid = c.PI[s] * math::exp(c.LS[s] - 0.5 * c.ptotal[s]);
              cv += h * pmid * eval_point<typename TK::point>(c);
            }
            if constexpr (SD::incoming)
              cv += 0.5 * h * c.surv_in[s] * eval_point<typename TK::inflow>(c);
          } else if constexpr (TK::kind == TRANSITION_LUMP) {
            constexpr int e = TK::exit;
            if (!dens_empty) {
              if constexpr (TK::grid_kconst) {
                cv = c.exit_sum[e] * eval<typename TK::grid>(c, b, n, 0, false);
              } else if constexpr (task_fused<i, G>) {
                cv = c.fused_task[i];
              } else {
                const double* mass = row_of(c.dh, e, Wt);
                double* pay = c.tmp2;
                pay_row<typename TK::grid>(c, A_, pay);
                cv = simd_dot(mass, pay, A_, tl, h - h, use_tail);
              }
            }
            if constexpr (SD::has_point)
              cv += c.PV[s] * c.ph[e] * c.ptf[s] * eval_point<typename TK::point>(c);
            if constexpr (SD::incoming)
              cv += c.chained[e] * eval_point<typename TK::chain>(c);
          } else if constexpr (TK::kind == SCHEDULED) {
            if (c.io->ev_idx[i][b] == n) {
              cv = scheduled_payment<TK>(c, A_, !dens_empty, use_tail);
            }
          } else {  // DURATION
            const int cell = c.io->dur_cell[i][b];
            const bool dens_on = !dens_empty && cell >= 0 && cell < A_;
            const bool point_on = SD::has_point && c.io->dur_trig[i][b] == n;
            if (dens_on || point_on) {
              const double pay = eval_point<typename TK::value>(c);
              if (dens_on) {
                if constexpr (by_entry<SD>) {
                  c.visits.mark(kDensityPaymentReads, s, cell, 1);
                  cv = Ds[entry_cell(c, cell)] * pay;
                } else {
                  cv = (c.duration[s] + Wt)[cell] * pay;
                }
              }
              if (point_on)
                cv += c.PV[s] * pay;
            }
          }
          c.task_c[i] = cv;
        });
    if constexpr (ScaleFast) {
      scale_group_fold(c);
      return;
    } else {
      each_part<kOutline>(
          typename M::atts{}, [&](auto at, auto ai) __attribute__((always_inline)) {
            using AT = decltype(at);
            double cv = c.task_c[AT::task];
            if constexpr (AT::weight::present)
              cv *= eval_point<typename AT::weight>(c);
            c.att_c[decltype(ai)::value] = cv;
          });
      each_part<kOutline>(
          typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
            using V = decltype(vw);
            double wm = 1.0;
            double wl = 1.0;
            if constexpr (V::w_mid::present)
              wm = eval_point<typename V::w_mid>(c);
            if constexpr (V::w_left::present)
              wl = eval_point<typename V::w_left>(c);
            double* acc = (V::terminal ? c.acc_term : c.acc_stream) + V::offset;
            [[maybe_unused]] int ci = V::coeff_offset;
            each(
                typename V::sources{}, [&](auto sr, auto ji) __attribute__((always_inline)) {
                  double mid = 0.0;
                  double ev = 0.0;
                  each_att(
                      sr, [&](auto a) __attribute__((always_inline)) {
                        constexpr int ai = decltype(a)::value;
                        double val = c.att_c[ai];
                        if constexpr (V::has_coeff)
                          val *= c.io->view_coeff[ci++];
                        if constexpr (att_at<ai>::event)
                          ev += val;
                        else
                          mid += val;
                      });
                  acc[decltype(ji)::value] += mid * wm + ev * wl;
                });
          });
    }
  }

  template <int I, class L>
  struct nth;
  template <int I, class H, class... R>
  struct nth<I, list<H, R...>> : nth<I - 1, list<R...>> {};
  template <class H, class... R>
  struct nth<0, list<H, R...>> {
    using type = H;
  };
  template <int s>
  using state_at = typename nth<s, typename M::states>::type;
  template <int a>
  using att_at = typename nth<a, typename M::atts>::type;

  // Dead work is left out. A state is live if an output
  // depends on its mass: every state when probabilities are recorded, else a
  // state with a payment and every state that can reach one. A dead state is
  // not stepped, and a live state does not compute what only a dead state or
  // nobody would read: its point mass and its transfer factor.
  static constexpr auto kLiveStates = live_of<M>();
  template <int s>
  static constexpr bool live = kLiveStates[s];
  template <int s>
  static constexpr bool feeds_live = any_live_target(kLiveStates, typename state_at<s>::exits{});
  template <int s>
  static constexpr bool need_ptf = feeds_live<s> || task_kinds<s, typename M::tasks>::lump;
  template <int s>
  static constexpr bool need_pv =
      feeds_live<s> || task_kinds<s, typename M::tasks>::at_point || (M::rec_mask & 5) != 0;

  // ---- states with the same hazards ---------------------------------------------
  // States whose exit hazards are the same expressions (the same factors in
  // the same order, so the same structure; an intensity used on several
  // transitions) have the same clipped hazards, total hazard and survival
  // terms in every cell of a step. The first state of such a class, its
  // leader, keeps them in rows of its own as its row pass computes them; a
  // later state of the class reads them instead of filling its hazard rows
  // and computing them again. They are the same numbers, computed by the same
  // code for the same cells, so every result is unchanged.
  template <int s>
  static constexpr bool row_pass =
      !state_at<s>::none && !state_at<s>::empty && !state_at<s>::kconst && live<s>;
  template <int a, int b>
  static constexpr bool same_hazards =
      row_pass<a> && row_pass<b> &&
      grids_equal<typename state_at<a>::exits, typename state_at<b>::exits>::value;
  template <int s, int... I>
  static constexpr int leader_of(std::integer_sequence<int, I...>) {
    int out = s;
    ((out == s && same_hazards<I, s> ? (out = I) : 0), ...);
    return out;
  }
  // The leader of state s's class (s itself if no earlier state has its hazards).
  template <int s>
  static constexpr int hazard_leader = leader_of<s>(std::make_integer_sequence<int, s>{});
  template <int s>
  static constexpr bool follows = row_pass<s> && hazard_leader<s> != s;
  template <int s>
  static constexpr bool rate_of =
      task_kinds<s, typename M::tasks>::rate_total || task_kinds<s, typename M::tasks>::rate_row;
  template <int s, int... J>
  static constexpr bool leads_impl(std::integer_sequence<int, J...>) {
    return ((J > s && follows<J> && hazard_leader<J> == s) || ... || false);
  }
  template <int s>
  static constexpr bool leads = row_pass<s> && leads_impl<s>(std::make_integer_sequence<int, S>{});
  // whether some state of leader s's class pays a rate (and needs the mid-step survival)
  template <int s, int... J>
  static constexpr bool class_rate_impl(std::integer_sequence<int, J...>) {
    return (((J == s || (follows<J> && hazard_leader<J> == s)) && rate_of<J>) || ... || false);
  }
  template <int s>
  static constexpr bool class_rate = class_rate_impl<s>(std::make_integer_sequence<int, S>{});
  // a leader's rows: the clipped hazard of each exit, then e, f and the mid-step survival
  // (allocated only when the class is not co-stepped directly in registers).
  static constexpr int kMaxCoStepStates = 4;
  static constexpr int kMaxFusedTasks = 6;

  template <int i>
  using task_at = typename nth<i, typename M::tasks>::type;

  template <class Exits>
  struct exit_grids;
  template <class... X>
  struct exit_grids<list<X...>> {
    using type = list<typename X::grid...>;
  };

  template <int L, class Acc, class In>
  struct class_states_impl {
    using type = Acc;
  };
  template <int L, class... A, class H, class... R>
  struct class_states_impl<L, list<A...>, list<H, R...>>
      : class_states_impl<
            L,
            std::conditional_t<H::index == L || (follows<H::index> && hazard_leader<H::index> == L),
                               list<A..., H>, list<A...>>,
            list<R...>> {};
  template <int L>
  using class_states = typename class_states_impl<L, list<>, typename M::states>::type;

  template <int L>
  static constexpr bool co_step_class =
      !kOutline && row_pass<L> && !follows<L> && class_states<L>::size <= kMaxCoStepStates;
  template <int s>
  static constexpr bool co_step_member = row_pass<s> && co_step_class<hazard_leader<s>>;
  template <int s>
  static constexpr bool co_step_follower = co_step_member<s> && follows<s>;

  template <int i>
  static constexpr bool task_fusible =
      co_step_member<task_at<i>::state> &&
      (task_at<i>::kind == STATE_RATE || task_at<i>::kind == TRANSITION_LUMP) &&
      !task_at<i>::grid_kconst && task_at<i>::grid::uncached_native == 0;

  template <int L, int Idx, class Acc, class In>
  struct class_fused_tasks_impl {
    using type = Acc;
  };
  template <int L, int Idx, class... A, class H, class... R>
  struct class_fused_tasks_impl<L, Idx, list<A...>, list<H, R...>>
      : class_fused_tasks_impl<L, Idx + 1,
                               std::conditional_t<task_fusible<Idx> && hazard_leader<H::state> == L,
                                                  list<A..., ic<Idx>>, list<A...>>,
                               list<R...>> {};
  template <int L>
  using class_candidate_tasks =
      typename class_fused_tasks_impl<L, 0, list<>, typename M::tasks>::type;

  template <int L, bool G>
  static constexpr bool fuse_class = !G && co_step_class<L> && class_candidate_tasks<L>::size > 0 &&
                                     class_candidate_tasks<L>::size <= kMaxFusedTasks;

  template <int i, bool G>
  static constexpr bool task_fused =
      task_fusible<i> && fuse_class<hazard_leader<task_at<i>::state>, G>;

  template <class TIdxList>
  struct task_grids;
  template <int... I>
  struct task_grids<list<ic<I>...>> {
    using type = unique_types<list<typename task_at<I>::grid...>>;
  };
  template <int L>
  using class_pay_exprs = typename task_grids<class_candidate_tasks<L>>::type;

  template <int s, bool G, int... I>
  static constexpr bool store_rate_impl(std::integer_sequence<int, I...>) {
    return ((task_at<I>::state == s && task_at<I>::kind == STATE_RATE && !task_at<I>::grid_kconst &&
             !task_fused<I, G>) ||
            ... || false);
  }
  template <int s, bool G>
  static constexpr bool store_rate_for =
      store_rate_impl<s, G>(std::make_integer_sequence<int, T>{});

  template <int s, int e, bool G, int... I>
  static constexpr bool lump_row_impl(std::integer_sequence<int, I...>) {
    return ((task_at<I>::state == s && task_at<I>::exit == e &&
             task_at<I>::kind == TRANSITION_LUMP && !task_at<I>::grid_kconst &&
             !task_fused<I, G>) ||
            ... || false);
  }
  template <int s, int e, bool G>
  static constexpr bool lump_row_for = lump_row_impl<s, e, G>(std::make_integer_sequence<int, T>{});

  template <int s>
  static constexpr bool leads_share = leads<s> && !co_step_class<s>;
  // Whether a state's density cells are tracked: act_hi is the number of cells
  // that can be nonzero and act_tail whether the tail cell can. A co-stepped
  // class evaluates its rows over the widest support of its members.
#ifndef SMKOV_COUNTERS
  template <int s>
  static constexpr bool track_support =
      !state_at<s>::empty && !state_at<s>::scalar && !by_entry<state_at<s>> &&
      (state_at<s>::kconst || row_pass<s>);
#else
  template <int s>
  static constexpr bool track_support = false;
#endif

  template <class... SD>
  static constexpr int share_rows(list<SD...>) {
    return ((leads_share<SD::index> ? SD::exits::size + 3 : 0) + ... + 0);
  }
  static constexpr int kShareRows = share_rows(typename M::states{});

  template <class... SD>
  static constexpr int static_k_rows(list<SD...>) {
    return ((co_step_class<SD::index> ? 2 : 0) + ... + 0);
  }
  static constexpr int kStaticKRows = static_k_rows(typename M::states{});

  template <int e, class FTasks>
  struct exit_has_fused_lump : std::false_type {};
  template <int e, int... I>
  struct exit_has_fused_lump<e, list<ic<I>...>>
      : std::bool_constant<((task_at<I>::kind == TRANSITION_LUMP && task_at<I>::exit == e) || ... ||
                            false)> {};

  template <int j, bool G, class FTasks, class... MS>
  static constexpr bool co_class_exit_lump(list<MS...>) {
    return ((lump_row_for<MS::index, nth<j, typename MS::exits>::type::index, G> ||
             exit_has_fused_lump<nth<j, typename MS::exits>::type::index, FTasks>::value) ||
            ... || false);
  }

  template <int L, int j, bool G, class FTasks>
  static constexpr bool co_hoist_exit =
      (nth<j, typename state_at<L>::exits>::type::grid::n_rows == 0) &&
      !co_class_exit_lump<j, G, FTasks>(class_states<L>{});

  template <int L, bool G, class FTasks, int... J>
  static constexpr bool co_any_hoist_impl(std::integer_sequence<int, J...>) {
    return (co_hoist_exit<L, J, G, FTasks> || ... || false);
  }

  template <int L, bool G, class FTasks>
  static constexpr bool co_any_hoist =
      co_any_hoist_impl<L, G, FTasks>(std::make_integer_sequence<int, state_at<L>::exits::size>{});

  template <int L, bool G, class FTasks, int... J>
  static constexpr int co_non_hoist_count_impl(std::integer_sequence<int, J...>) {
    return ((co_hoist_exit<L, J, G, FTasks> ? 0 : 1) + ... + 0);
  }

  template <int L, bool G, class FTasks>
  static constexpr int co_non_hoist_count = co_non_hoist_count_impl<L, G, FTasks>(
      std::make_integer_sequence<int, state_at<L>::exits::size>{});

  template <class... MS>
  static SM_INLINE std::array<density_destination, sizeof...(MS)> make_destinations(list<MS...>,
                                                                                    ctx& c,
                                                                                    int end) {
    return {density_destination{c.Dq[MS::index], c.visits, MS::index, end}...};
  }

  // Co-step all states of hazard class L in one duration pass: evaluate hazards
  // and survival terms once in registers, update every member state's exits and
  // survivors, and accumulate fused duration-varying rate and lump payments
  // without round-tripping through intermediate hazard, mid-step or payment rows.
  template <class... MS>
  static SM_INLINE void class_support(list<MS...>, const ctx& c, int& A_, bool& tail) {
    int hi = 1;
    bool any_tail = false;
    ((hi = std::max(hi, c.act_hi[MS::index]), any_tail = any_tail || c.act_tail[MS::index] != 0),
     ...);
    A_ = hi;
    tail = kHasTail && any_tail;
  }

  template <int L, bool G>
  static SM_INLINE void co_step_row_pass(ctx& c, int A_, bool run_tail) {
    using LeaderSD = state_at<L>;
    using Exits = typename LeaderSD::exits;
    using Members = class_states<L>;
    using FTasks = std::conditional_t<fuse_class<L, G>, class_candidate_tasks<L>, list<>>;
    using PayExprs = std::conditional_t<fuse_class<L, G>, class_pay_exprs<L>, list<>>;
    constexpr int NX = Exits::size;
    constexpr int NM = Members::size;
    constexpr int NF = FTasks::size;
    constexpr int NP = PayExprs::size;
    constexpr int NFt = NF > 0 ? NF : 1;
    constexpr int NPay = NP > 0 ? NP : 1;
    constexpr bool kWantMid = class_rate<L>;
    constexpr bool kAnyHoist = co_any_hoist<L, G, FTasks>;
    constexpr int kNonHoist = co_non_hoist_count<L, G, FTasks>;
    const int n = c.n;
    const int Wt = c.Wt;
    const int tl = Wt - 1;
    const double h = c.h;

    typename expr_plan_tuple<typename exit_grids<Exits>::type>::template apply<expr_plan> haz_plans;
    double flat_v[NX]{};
    double t_flat = 0.0;
    each(
        Exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
          constexpr int j = decltype(xi)::value;
          std::get<j>(haz_plans).init(c, c.b, n, A_, h, row_of(c.dh, decltype(x)::index, Wt));
          if constexpr (co_hoist_exit<L, j, G, FTasks>) {
            const double raw = std::get<j>(haz_plans).flat;
            flat_v[j] = raw < 0.0 ? 0.0 : raw;
            t_flat += flat_v[j];
          }
        });
    typename expr_plan_tuple<PayExprs>::template apply<expr_plan> pay_plans;
    each(
        PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
          constexpr int u = decltype(ui)::value;
          std::get<u>(pay_plans).init(c, c.b, n, A_, 1.0, nullptr);
        });

    const double* Ds[NM];
    double* Dq_m[NM];
    double* mf[NM];
    double* dhp_m[NM][NX];
    bool sum_event[NM];
    each(
        Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
          using MS = decltype(msd);
          constexpr int mi = decltype(msi)::value;
          constexpr int ms = MS::index;
          c.ptotal[ms] = 0.0;
          Ds[mi] = c.Dp[ms];
          Dq_m[mi] = c.Dq[ms];
          mf[mi] = row_of(c.mid_density, ms, Wt);
          sum_event[mi] = needs_schedule<MS> && scheduled_sum(c, ms);
          each(
              typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                using X = decltype(x);
                constexpr int j = decltype(xi)::value;
                dhp_m[mi][j] = row_of(c.dh, X::index, Wt);
                if constexpr (MS::has_point) {
                  const double pv = h * eval_point<typename X::point>(c);
                  c.ph[X::index] = pv < 0 ? 0.0 : pv;
                  c.ptotal[ms] += c.ph[X::index];
                }
              });
        });

#ifdef SMKOV_COUNTERS
    const int merged = A_ == c.Kr ? (kHasTail ? 1 : 2) : 0;
    auto next = make_destinations(Members{}, c, std::max(1, A_ - merged));
#endif
    std::array<double, NM> mid_sum{};
    std::array<double, NM> pre_sum{};
    std::array<double, NM> df_sum{};
    std::array<std::array<double, NX>, NM> accs{};
    std::array<double, NFt> t_acc{};
    int k = 0;

#if SM_HAVE_SIMD
    if (A_ >= kQuad) {
      // Record cell 0 entry hazards once before the SIMD loop so the inner loop
      // has no `if (k == 0)` branch.
      {
        double t0 = t_flat;
        double v0[NX];
        each(
            Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
              constexpr int j = decltype(xi)::value;
              if constexpr (co_hoist_exit<L, j, G, FTasks>) {
                v0[j] = flat_v[j];
              } else {
                const double raw = std::get<j>(haz_plans).template eval_at<double>(0);
                v0[j] = raw < 0.0 ? 0.0 : raw;
                t0 += v0[j];
              }
            });
        each(
            Members{}, [&](auto msd, auto) __attribute__((always_inline)) {
              using MS = decltype(msd);
              c.start_total[MS::index] = t0;
              each(
                  typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                    c.entry_dh[decltype(x)::index] = v0[decltype(xi)::value];
                  });
            });
      }

      std::array<std::array<quad, NX>, NM> acc_pack;
      std::array<quad, NM> mid_pack;
      std::array<quad, NM> pre_pack;
      std::array<quad, NM> df_pack;
      std::array<quad, NFt> t_pack;
      each(
          Members{}, [&](auto, auto msi) __attribute__((always_inline)) {
            constexpr int mi = decltype(msi)::value;
            mid_pack[mi] = quad(0.0);
            pre_pack[mi] = quad(0.0);
            df_pack[mi] = quad(0.0);
            each(
                Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                  acc_pack[mi][decltype(xi)::value] = quad(0.0);
                });
          });
      each(
          FTasks{}, [&](auto, auto fti) __attribute__((always_inline)) {
            t_pack[decltype(fti)::value] = quad(0.0);
          });

      const bool use_static_k = (c.static_k_ok[L] != 0);
      const double* A_k_ptr = c.static_k_A[L];
      const double* em_k_ptr = c.static_k_em[L];
      const double em_flat = use_static_k ? math::expm1(-t_flat) : 0.0;
      const double s_flat = 1.0 + em_flat;

      const auto run_simd_loop = [&](auto static_tag) __attribute__((always_inline)) {
        constexpr bool kStaticK = decltype(static_tag)::value;
        const quad q_tflat(t_flat);
        const quad q_sflat(s_flat);
        const quad q_emflat(em_flat);
        for (; k + kQuad <= A_; k += kQuad) {
          quad v[NX];
          quad t = q_tflat;
          quad e;
          quad f;
          [[maybe_unused]] quad mid;
          if constexpr (kStaticK) {
            const quad ak = quad::load(A_k_ptr + k);
            t = ak + q_tflat;
            e = quad::load(em_k_ptr + k) * q_sflat + q_emflat;
            const quad safe_t = select(t <= 0.0, quad(1.0), t);
            f = select(t <= 0.0, quad(1.0), (-e) / safe_t);
            if constexpr (kWantMid) {
              const auto fast = t < kPolyMax;
              if (__builtin_expect(simd::all(fast), 1))
                mid = sqrt_nonneg(1.0 + e);
              else
                mid = select(fast, sqrt_nonneg(1.0 + select(fast, e, quad(0.0))),
                             math::exp(quad(-0.5) * t));
            }
            if constexpr (kNonHoist == 1) {
              each(
                  Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                    constexpr int j = decltype(xi)::value;
                    if constexpr (!co_hoist_exit<L, j, G, FTasks>)
                      v[j] = ak;
                  });
            } else {
              each(
                  Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                    constexpr int j = decltype(xi)::value;
                    if constexpr (!co_hoist_exit<L, j, G, FTasks>) {
                      const quad raw = std::get<j>(haz_plans).template eval_at<quad>(k);
                      v[j] = select(raw < 0.0, 0.0, raw);
                    }
                  });
            }
          } else {
            each(
                Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                  constexpr int j = decltype(xi)::value;
                  if constexpr (!co_hoist_exit<L, j, G, FTasks>) {
                    const quad raw = std::get<j>(haz_plans).template eval_at<quad>(k);
                    v[j] = select(raw < 0.0, 0.0, raw);
                    t = t + v[j];
                  }
                });
            quad_survival<kWantMid>(t, e, f, mid);
          }
          std::array<quad, NX> vf;
          if constexpr (NX == 1) {
            if constexpr (!co_hoist_exit<L, 0, G, FTasks>)
              vf[0] = -e;
          } else {
            each(
                Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                  constexpr int j = decltype(xi)::value;
                  if constexpr (!co_hoist_exit<L, j, G, FTasks>)
                    vf[j] = v[j] * f;
                });
          }
          std::array<quad, NPay> pay_v;
          each(
              PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
                constexpr int u = decltype(ui)::value;
                pay_v[u] = std::get<u>(pay_plans).template eval_at<quad>(k);
              });

          each(
              Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
                using MS = decltype(msd);
                constexpr int mi = decltype(msi)::value;
                constexpr int ms = MS::index;
                using Payments = task_kinds<ms, typename M::tasks>;
                c.visits.mark(kDensityFluxReads, ms, k, kQuad);
                const quad d = quad::load(Ds[mi] + k);
                if (sum_event[mi])
                  pre_pack[mi] += d;
                if constexpr (Payments::duration)
                  remember_duration(c.duration[ms], Wt, k, d);
                if constexpr (rate_of<ms>) {
                  const quad dm = d * mid;
                  if constexpr (Payments::rate_total)
                    mid_pack[mi] += dm;
                  if constexpr (store_rate_for<ms, G>)
                    store_mass(dm, mf[mi] + k);
                  each(
                      FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                        using TK = task_at<decltype(ti_ic)::value>;
                        if constexpr (TK::state == ms && TK::kind == STATE_RATE) {
                          constexpr int fi = decltype(fti)::value;
                          constexpr int pi = index_of_type<typename TK::grid, PayExprs>::value;
                          t_pack[fi] += dm * pay_v[pi];
                        }
                      });
                }
                if constexpr (kAnyHoist) {
                  df_pack[mi] += d * f;
                }
                each(
                    typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                      constexpr int j = decltype(xi)::value;
                      if constexpr (!co_hoist_exit<L, j, G, FTasks>) {
                        constexpr int kExId = decltype(x)::index;
                        const quad ex = d * vf[j];
                        acc_pack[mi][j] += ex;
                        if constexpr (lump_row_for<ms, kExId, G>)
                          store_mass(ex, dhp_m[mi][j] + k);
                        each(
                            FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                              using TK = task_at<decltype(ti_ic)::value>;
                              if constexpr (TK::state == ms && TK::kind == TRANSITION_LUMP &&
                                            TK::exit == kExId) {
                                constexpr int fi = decltype(fti)::value;
                                constexpr int pi =
                                    index_of_type<typename TK::grid, PayExprs>::value;
                                t_pack[fi] += ex * pay_v[pi];
                              }
                            });
                      }
                    });
                const quad sv = d + d * e;
#ifdef SMKOV_COUNTERS
                next[mi].save(k, select(sv < 0.0, 0.0, sv));
#else
                select(sv < 0.0, 0.0, sv).store(Dq_m[mi] + k + 1);
#endif
              });
        }
      };

      if (use_static_k)
        run_simd_loop(std::true_type{});
      else
        run_simd_loop(std::false_type{});

      each(
          Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
            using MS = decltype(msd);
            constexpr int mi = decltype(msi)::value;
            constexpr int ms = MS::index;
            if constexpr (kAnyHoist) {
              df_sum[mi] = (df_pack[mi][0] + df_pack[mi][1]) + (df_pack[mi][2] + df_pack[mi][3]);
            }
            each(
                Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                  constexpr int j = decltype(xi)::value;
                  if constexpr (co_hoist_exit<L, j, G, FTasks>) {
                    accs[mi][j] = df_sum[mi] * flat_v[j];
                  } else {
                    accs[mi][j] = (acc_pack[mi][j][0] + acc_pack[mi][j][1]) +
                                  (acc_pack[mi][j][2] + acc_pack[mi][j][3]);
                  }
                });
            if constexpr (task_kinds<ms, typename M::tasks>::rate_total) {
              mid_sum[mi] =
                  (mid_pack[mi][0] + mid_pack[mi][1]) + (mid_pack[mi][2] + mid_pack[mi][3]);
            }
            if (sum_event[mi]) {
              pre_sum[mi] =
                  (pre_pack[mi][0] + pre_pack[mi][1]) + (pre_pack[mi][2] + pre_pack[mi][3]);
            }
          });
      each(
          FTasks{}, [&](auto, auto fti) __attribute__((always_inline)) {
            constexpr int fi = decltype(fti)::value;
            t_acc[fi] = (t_pack[fi][0] + t_pack[fi][1]) + (t_pack[fi][2] + t_pack[fi][3]);
          });
    }
#endif

    const double zero = h - h;
    std::array<double, NM> tail_v{};
    const auto scalar_cell = [&](int at, bool is_tail) __attribute__((always_inline)) {
      std::array<double, NX> v;
      double t = 0.0;
      each(
          Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
            constexpr int j = decltype(xi)::value;
            const double raw = std::get<j>(haz_plans).template eval_at<double>(at);
            v[j] = raw < 0.0 ? 0.0 : raw;
            t = (j == 0) ? v[j] : t + v[j];
          });
      if (at == 0) {
        each(
            Members{}, [&](auto msd, auto) __attribute__((always_inline)) {
              using MS = decltype(msd);
              c.start_total[MS::index] = t;
              each(
                  typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                    c.entry_dh[decltype(x)::index] = v[decltype(xi)::value];
                  });
            });
      }
      double e;
      double f;
      double mid = 0.0;
      survival_one(t, e, f);
      if constexpr (kWantMid)
        mid = half_survival(t, e);
      std::array<double, NX> vf;
      if constexpr (NX == 1) {
        vf[0] = -e;
      } else {
        each(
            Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
              constexpr int j = decltype(xi)::value;
              vf[j] = v[j] * f;
            });
      }
      std::array<double, NPay> pay_v;
      each(
          PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
            constexpr int u = decltype(ui)::value;
            pay_v[u] = std::get<u>(pay_plans).template eval_at<double>(at);
          });

      each(
          Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
            using MS = decltype(msd);
            constexpr int mi = decltype(msi)::value;
            constexpr int ms = MS::index;
            using Payments = task_kinds<ms, typename M::tasks>;
            c.visits.mark(kDensityFluxReads, ms, at, 1);
            const double d = Ds[mi][at];
            if (sum_event[mi])
              pre_sum[mi] += d;
            if constexpr (Payments::duration)
              remember_duration(c.duration[ms], Wt, at, d);
            if constexpr (rate_of<ms>) {
              const double dm = d * mid;
              if constexpr (Payments::rate_total)
                mid_sum[mi] += dm;
              if constexpr (store_rate_for<ms, G>)
                mf[mi][at] = dm;
              each(
                  FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                    using TK = task_at<decltype(ti_ic)::value>;
                    if constexpr (TK::state == ms && TK::kind == STATE_RATE) {
                      constexpr int fi = decltype(fti)::value;
                      constexpr int pi = index_of_type<typename TK::grid, PayExprs>::value;
                      t_acc[fi] += dm * pay_v[pi] + zero;
                    }
                  });
            }
            each(
                typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                  constexpr int j = decltype(xi)::value;
                  constexpr int kExId = decltype(x)::index;
                  const double ex = d * vf[j];
                  accs[mi][j] += ex + zero;
                  if constexpr (lump_row_for<ms, kExId, G>)
                    dhp_m[mi][j][at] = ex;
                  each(
                      FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                        using TK = task_at<decltype(ti_ic)::value>;
                        if constexpr (TK::state == ms && TK::kind == TRANSITION_LUMP &&
                                      TK::exit == kExId) {
                          constexpr int fi = decltype(fti)::value;
                          constexpr int pi = index_of_type<typename TK::grid, PayExprs>::value;
                          t_acc[fi] += ex * pay_v[pi] + zero;
                        }
                      });
                });
            const double sv = survive_em(d, e);
            if (is_tail)
              tail_v[mi] = sv;
#ifdef SMKOV_COUNTERS
            else
              next[mi].save(at, sv);
#else
        else Dq_m[mi][at + 1] = sv;
#endif
          });
    };

    for (; k < A_; ++k)
      scalar_cell(k, false);
    if (kHasTail && run_tail)
      scalar_cell(tl, true);

    each(
        Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
          using MS = decltype(msd);
          constexpr int mi = decltype(msi)::value;
          constexpr int ms = MS::index;
#ifdef SMKOV_COUNTERS
          finish_density(c, A_, next[mi], tail_v[mi]);
#else
      double* Dn = Dq_m[mi];
      double first = Dn[1];
      if constexpr (kHasTail) {
        if (A_ < Wt - 1) Dn[Wt - 1] = tail_v[mi];
        else if (Wt == 2) first = tail_v[mi] + first;
        else Dn[Wt - 1] = tail_v[mi] + Dn[Wt - 1];
      } else if (A_ == Wt) {
        if (Wt == 2) first = Dn[2] + first;
        else if (Wt > 2) Dn[Wt - 1] = Dn[Wt] + Dn[Wt - 1];
      }
      c.first_survivor[ms] = first;
#endif
          each(
              typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                c.exit_sum[decltype(x)::index] = accs[mi][decltype(xi)::value];
              });
          if constexpr (task_kinds<ms, typename M::tasks>::rate_total)
            c.mid_sum[ms] = mid_sum[mi];
          if (sum_event[mi])
            c.pre_sum[ms] = pre_sum[mi];
          if constexpr (need_ptf<ms>)
            c.ptf[ms] = transfer_factor(c.ptotal[ms]);
        });
    each(
        FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
          c.fused_task[decltype(ti_ic)::value] = t_acc[decltype(fti)::value];
        });
  }

  // Mark the probability records after an individual's stop step.
  static SM_INLINE void fill_rec_nan_individual(const sm_kernel_io* io, std::size_t b, int r_from) {
    constexpr int kMask = M::rec_mask;
    if constexpr (kMask != 0) {
      if (r_from > io->R)
        return;
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const std::size_t TT = static_cast<std::size_t>(io->R) + 1;
      const std::size_t B = static_cast<std::size_t>(io->B);
      for (int r = r_from; r <= io->R; ++r) {
        for (int s = 0; s < S; ++s) {
          const std::size_t at = static_cast<std::size_t>(r) + TT * (b + B * s);
          if constexpr ((kMask & 1) != 0)
            io->rec[0][at] = qnan;
          if constexpr ((kMask & 2) != 0)
            io->rec[1][at] = qnan;
          if constexpr ((kMask & 4) != 0)
            io->rec[2][at] = qnan;
          if constexpr ((kMask & 8) != 0)
            io->rec[3][at] = qnan;
          if constexpr ((kMask & 16) != 0) {
            const std::size_t stride = TT * B * S;
            for (int k = 0; k < io->Kr; ++k)
              io->rec[4][at + stride * k] = qnan;
          }
        }
      }
    }
  }

  // ---- SIMD across individuals ------------------------------------------------
  // When every live state holds point masses only (all_points()), an
  // individual's step is a few scalar operations per state and exit, with no
  // row to vectorise along duration. Such a kernel solves kLanes individuals
  // at a time, one per SIMD lane, with the per-individual code's arithmetic
  // in every lane, in the same order. Lanes never mix: an individual gets the
  // same numbers whatever block and lane it is in, alone or not, and members
  // who share the states need nothing more. A live state of such a model
  // feeds no live state (a live target would have a density), so there are no
  // transfers, no inflow and no density to advance. Values that are only read
  // on an event step (scheduled and duration events) are evaluated per lane
  // on that step only, as the per-individual code does.
  template <int s, int Idx, class Acc, class In>
  struct state_krow_tasks_impl {
    using type = Acc;
  };
  template <int s, int Idx, class... A, class H, class... R>
  struct state_krow_tasks_impl<s, Idx, list<A...>, list<H, R...>>
      : state_krow_tasks_impl<
            s, Idx + 1,
            std::conditional_t<H::state == s &&
                                   (H::kind == STATE_RATE || H::kind == TRANSITION_LUMP) &&
                                   !H::grid_kconst,
                               list<A..., ic<Idx>>, list<A...>>,
            list<R...>> {};
  template <int s>
  using state_krow_tasks = typename state_krow_tasks_impl<s, 0, list<>, typename M::tasks>::type;

  template <class... X>
  static constexpr bool exits_grid_tables(list<X...>) {
    return (expr_tables(typename X::grid{}) && ... && true);
  }
  template <class... SD>
  static constexpr bool states_row_lanes(list<SD...>) {
    return ((!live<SD::index> ||
             (SD::empty || SD::scalar || SD::none || SD::kconst ||
              (co_step_member<SD::index> && exits_grid_tables(typename SD::exits{})))) &&
            ... && true);
  }
  template <class... TK>
  static constexpr bool tasks_row_lanes(list<TK...>) {
    return (((TK::kind == STATE_RATE || TK::kind == TRANSITION_LUMP || TK::kind == SCHEDULED ||
              TK::kind == DURATION) &&
             (state_at<TK::state>::empty || state_at<TK::state>::scalar || TK::grid_kconst ||
              (TK::kind != STATE_RATE && TK::kind != TRANSITION_LUMP) ||
              expr_tables(typename TK::grid{}))) &&
            ... && true);
  }
  template <class... SD>
  static constexpr bool classes_fit_row_lanes(list<SD...>) {
    return (
        ((!co_step_class<SD::index> || class_candidate_tasks<SD::index>::size <= kMaxFusedTasks) &&
         (SD::empty || SD::scalar || co_step_member<SD::index> ||
          state_krow_tasks<SD::index>::size <= kMaxFusedTasks)) &&
        ... && true);
  }
  template <class... SD>
  static constexpr bool any_dur_row(list<SD...>) {
    return ((!SD::empty && !SD::scalar && live<SD::index>) || ... || false);
  }
  template <class... SD>
  static constexpr int count_dur_rows(list<SD...>) {
    return (((!SD::empty && !SD::scalar && live<SD::index>) ? 1 : 0) + ... + 0);
  }
  template <class... SD>
  static constexpr bool classes_fit_dual(list<SD...>) {
    return (((!co_step_class<SD::index> ||
              (class_states<SD::index>::size == 1 && SD::exits::size <= 2 &&
               class_candidate_tasks<SD::index>::size <= 2)) &&
             (SD::empty || SD::scalar || co_step_member<SD::index> ||
              (SD::exits::size <= 2 && state_krow_tasks<SD::index>::size <= 2))) &&
            ... && true);
  }

#if SM_HAVE_SIMD
  static constexpr bool kPointOnly = all_points(kLiveStates, typename M::states{});
#ifndef SMKOV_COUNTERS
  static constexpr bool kUseRowLanes =
      !kPointOnly && !kOutline && (any_dur_row(typename M::states{}) ? (S <= 8) : (S <= 32)) &&
      states_row_lanes(typename M::states{}) && tasks_row_lanes(typename M::tasks{}) &&
      classes_fit_row_lanes(typename M::states{});
#else
  static constexpr bool kUseRowLanes = false;
#endif
  // Interleaving two quad packs (8 lanes) doubles ILP on pure-scalar Markov
  // models everywhere AVX2/NEON is available, and on duration-row co_step
  // models when the ISA provides 32 vector registers (AVX-512, ARM64) so the
  // inner duration loop does not spill on 16-YMM AVX2.
  static constexpr bool kHwWideScalar =
#if defined(__AVX2__) || defined(__AVX512F__) || defined(__aarch64__) || defined(_M_ARM64) || \
    defined(SMKOV_FUSED_DISPATCH)
      true;
#else
      false;
#endif
  static constexpr bool kHwWideRow =
#if defined(__AVX512F__) || defined(__aarch64__) || defined(_M_ARM64)
      true;
#else
      false;
#endif
  static constexpr bool kRowLanesDual = kUseRowLanes && S <= 4 &&
                                        ((!any_dur_row(typename M::states{}) && kHwWideScalar) ||
                                         (kHwWideRow && classes_fit_dual(typename M::states{})));
  using row_pack = std::conditional_t<kRowLanesDual, simd::dual_pack<kQuad>, quad>;
  static constexpr int kRowLanes = kRowLanesDual ? 2 * kQuad : kQuad;
#else
  static constexpr bool kPointOnly = false;
  static constexpr bool kUseRowLanes = false;
  static constexpr bool kRowLanesDual = false;
  static constexpr int kRowLanes = 1;
#endif
  static constexpr int kVecs = 2;  // vectors interleaved per block
  static constexpr int kLanes = kPointOnly ? 4 * kVecs : (kUseRowLanes ? kRowLanes : 1);

#if SM_HAVE_SIMD
  // A table factor or compiled point value at (b, n, 0), as fval() reads it.
  static SM_INLINE double point_at(const sm_kernel_io* io, double* counts, int index, long b,
                                   long n) {
    const sm_kernel_factor& f = io->factors[index];
    if (f.fn != nullptr) {
      count_native(io, counts, index, 1, 1);
      return native_at(f, b, n, 0);
    }
    return f.p[b * f.sb + n * f.sn];
  }

  // eval<X>(c, b, n, 0, false) for one lane.
  template <class X>
  static SM_INLINE double eval_one(const sm_kernel_io* io, double* counts, long b, long n) {
    return sum_products<X>([&](auto f) __attribute__((always_inline)) {
      return point_at(io, counts, decltype(f)::index, b, n);
    });
  }

  // One vector of four individuals (lanes) of a block.
  struct lanes {
    const sm_kernel_io* io;
    double* counts;
    long b[kQuad];
    bool contiguous;  // b[l] = b[0] + l
    std::array<quad, S> PI;
    std::array<quad, S> PV;
    std::array<quad, S> LS;
    std::array<quad, S> ptotal;
    std::array<quad, S> ptf;
    std::array<quad, S> step_surv;
    std::array<quad, S> half_surv;
    std::array<quad, E> ph;
    std::array<quad, (T > 0 ? T : 1)> task_c;
    std::array<quad, (A > 0 ? A : 1)> att_c;
    std::array<quad, (M::n_stream > 0 ? M::n_stream : 1)> acc_stream;
    std::array<quad, (M::n_terminal > 0 ? M::n_terminal : 1)> acc_term;
  };

  // Four values as one vector, without a round trip through memory.
  static SM_INLINE quad lane_set(double a, double b, double c, double d) {
    return quad(typename quad::vec{a, b, c, d}, 0);
  }

  template <class F>
  static SM_INLINE quad lane_factor(const lanes& g, long n) {
    const sm_kernel_factor& f = g.io->factors[F::index];
    if constexpr (F::native) {
      count_native(g.io, g.counts, F::index, kQuad, kQuad);
      return lane_set(native_at(f, g.b[0], n, 0), native_at(f, g.b[1], n, 0),
                      native_at(f, g.b[2], n, 0), native_at(f, g.b[3], n, 0));
    } else {
      const double* p = f.p + n * f.sn;
      const long sb = f.sb;
      if (sb == 0)
        return quad(p[0]);
      if (sb == 1 && g.contiguous)
        return quad::load(p + g.b[0]);
      return lane_set(p[g.b[0] * sb], p[g.b[1] * sb], p[g.b[2] * sb], p[g.b[3] * sb]);
    }
  }

  // eval_point<X>() for four lanes: the same products and sums, in order.
  template <class X>
  static SM_INLINE quad lane_eval(const lanes& g, long n) {
    return sum_products<X, quad>([&](auto f) __attribute__((always_inline)) {
      return lane_factor<decltype(f)>(g, n);
    });
  }

  // One step's attachments and views for a vector of lanes (lanes or
  // row_lanes_ctx), with eval(X{}) the lanes' value of expression X: each
  // attachment is its task's value times its weight, and each view source
  // adds its in-step attachments times the view's mid weight and its events
  // times its left weight.
  template <bool Outline, class P, class G, class Eval>
  static SM_INLINE void lane_outputs(G& g, Eval&& eval) {
    each_part<Outline>(
        typename M::atts{}, [&](auto at, auto ai) __attribute__((always_inline)) {
          using AT = decltype(at);
          P cv = g.task_c[AT::task];
          if constexpr (AT::weight::present)
            cv = cv * eval(typename AT::weight{});
          g.att_c[decltype(ai)::value] = cv;
        });
    each_part<Outline>(
        typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
          using V = decltype(vw);
          P wm(1.0);
          P wl(1.0);
          if constexpr (V::w_mid::present)
            wm = eval(typename V::w_mid{});
          if constexpr (V::w_left::present)
            wl = eval(typename V::w_left{});
          P* acc = (V::terminal ? g.acc_term.data() : g.acc_stream.data()) + V::offset;
          [[maybe_unused]] int ci = V::coeff_offset;
          each(
              typename V::sources{}, [&](auto sr, auto ji) __attribute__((always_inline)) {
                using SR = decltype(sr);
                P mid(0.0);
                P ev(0.0);
                // the first of a kind is taken as it is (0 + x is x)
                bool m0 = false;
                bool e0 = false;
                const P zero(0.0);
                each_att(
                    sr, [&](auto a) __attribute__((always_inline)) {
                      constexpr int ai = decltype(a)::value;
                      const P val = [&]() __attribute__((always_inline)) {
                        if constexpr (V::has_coeff)
                          return P(g.io->view_coeff[ci++]) * g.att_c[ai];
                        else
                          return g.att_c[ai];
                      }
                      ();
                      if constexpr (att_at<ai>::event) {
                        ev = e0 ? ev + val : val;
                        e0 = true;
                      } else {
                        mid = m0 ? mid + val : val;
                        m0 = true;
                      }
                    });
                if constexpr (src_has_mid(SR{}) && src_has_event(SR{}))
                  acc[decltype(ji)::value] += mid * wm + ev * wl;
                // "+ zero" keeps the product rounded on its own before it is added to the
                // sum, as with the other kind's zero term (no fused multiply-add into acc)
                else if constexpr (src_has_mid(SR{}))
                  acc[decltype(ji)::value] += mid * wm + zero;
                else if constexpr (src_has_event(SR{}))
                  acc[decltype(ji)::value] += ev * wl + zero;
              });
        });
  }

  // True if no factor of a live exit's point expression varies over the steps
  // (tables of the individual only, sn == 0). The hazards, their totals and
  // transfer factors are then the same in every step, and the lanes compute
  // them once per block instead of once per step: the same numbers.
  static bool lane_const_hazards(const sm_kernel_io* io) {
    bool ok = true;
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          if constexpr (!SD::none && live<SD::index> && SD::has_point) {
            each(
                typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                  each_term(
                      typename decltype(x)::point{}, [&](auto tm,
                                                         auto) __attribute__((always_inline)) {
                        each_factor(
                            tm, [&](auto f, auto) __attribute__((always_inline)) {
                              using F = decltype(f);
                              if (F::native || io->factors[F::index].sn != 0)
                                ok = false;
                            });
                      });
                });
          }
        });
    return ok;
  }

  // Whether a view source has attachments of each kind, so that a sum known
  // to be zero is not added (it changes nothing but the sign of a zero, or a
  // non-finite weight of a kind no attachment of the source has).
  template <int... I>
  static constexpr bool src_has_event(src<I...>) {
    return (att_at<I>::event || ... || false);
  }
  template <int... I>
  static constexpr bool src_has_mid(src<I...>) {
    return (!att_at<I>::event || ... || false);
  }

  // Step 1 of step<false>() for four lanes: the hazards along the point masses.
  static SM_INLINE void lane_hazards(lanes& g, int n, double h) {
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          g.ptotal[s] = quad(0.0);
          if constexpr (!SD::none && live<s>) {
            if constexpr (SD::has_point) {
              point_hazards<typename SD::exits>(
                  g, g.ptotal[s], h, [&](auto e) __attribute__((always_inline)) {
                    return lane_eval<decltype(e)>(g, n);
                  });
            }
            if constexpr (need_ptf<s>)
              g.ptf[s] = lane_transfer_factor(g.ptotal[s]);
          }
        });
  }

  // Mid-step point mass using the reference formula `PI * exp(LS - 0.5 * ptotal)`
  // matching generic `step()` (or precomputed `half_surv` when hazards are constant).
  template <int s, bool CONST_HAZ, class G>
  static SM_INLINE auto lane_point_mid(const G& g) {
    if constexpr (CONST_HAZ)
      return g.PV[s] * g.half_surv[s];
    else
      return g.PI[s] * math::exp(g.LS[s] - 0.5 * g.ptotal[s]);
  }

  // Cashflow task value for an empty (point-mass-only) state in SIMD lanes,
  // shared across `lane_step()` (`quad`) and `row_lane_step()` (`row_pack`).
  template <class TK, int i, bool CONST_HAZ, int Lanes, class G, class Eval>
  static SM_INLINE auto lane_point_task(const G& g, int n, double h, double* counts, Eval&& eval) {
    using P = std::decay_t<decltype(g.PV[0])>;
    constexpr int s = TK::state;
    using SD = state_at<s>;
    P cv(0.0);
    if constexpr (SD::has_point) {
      if constexpr (TK::kind == STATE_RATE) {
        cv = h * lane_point_mid<s, CONST_HAZ>(g) * eval(typename TK::point{});
      } else if constexpr (TK::kind == TRANSITION_LUMP) {
        cv = g.PV[s] * g.ph[TK::exit] * g.ptf[s] * eval(typename TK::point{});
      } else {
        const int* trig = TK::kind == SCHEDULED ? g.io->ev_idx[i] : g.io->dur_trig[i];
        double v[Lanes];
        bool any = false;
        each_index(
            std::make_integer_sequence<int, Lanes>{}, [&](auto li) __attribute__((always_inline)) {
              constexpr int l = decltype(li)::value;
              v[l] = 0.0;
              if (trig != nullptr && trig[g.b[l]] == n) {
                using V = std::conditional_t<TK::kind == SCHEDULED, typename TK::point,
                                             typename TK::value>;
                v[l] = g.PV[s][l] * eval_one<V>(g.io, counts, g.b[l], n);
                any = true;
              }
            });
        if (any)
          cv = P::load(v);
      }
    }
    return cv;
  }

  // step<false>() of a model with point masses only, for four lanes. With
  // CONST_HAZ the hazards of step 0 (lane_hazards()) hold for every step.
  template <bool CONST_HAZ>
  static SM_INLINE void lane_step(lanes& g, int n, double h) {
    // 1. hazards along the point masses
    if constexpr (!CONST_HAZ)
      lane_hazards(g, n, h);
    // 3. cashflows, attachments and views (2. has nothing to do: no live inflow)
    if constexpr (T > 0) {
      each_part<kOutline>(
          typename M::tasks{}, [&](auto tk, auto ti) __attribute__((always_inline)) {
            using TK = decltype(tk);
            constexpr int i = decltype(ti)::value;
            static_assert(state_at<TK::state>::empty, "a model with point masses only");
            g.task_c[i] = lane_point_task<TK, i, CONST_HAZ, kQuad>(
                g, n, h, g.counts, [&](auto x) __attribute__((always_inline)) {
                  return lane_eval<decltype(x)>(g, n);
                });
          });
    }
    lane_outputs<kOutline, quad>(
        g, [&](auto x) __attribute__((always_inline)) { return lane_eval<decltype(x)>(g, n); });
    // 4. advance point masses
    advance_points<CONST_HAZ, kQuad, kOutline>(g, n);
  }

  // `g` for state SD's density rows, which `lanes` does not have. The type of
  // the result depends on SD, so a compiler that checks the body of a generic
  // lambda before its `if constexpr` branches are chosen (Clang) waits for SD.
  template <class SD, class G>
  static SM_INLINE const G& with_density(const G& g) {
    return g;
  }

  // record<false>() for the lanes l < active: a state of such a model has no
  // density, so its mass is its point mass.
  // Recording time r of the lanes l < active, a lane skipped once step1 is
  // past its stop step. G is a vector of lanes (lanes, row_lanes_ctx); a
  // model with point masses only (lanes) has no density rows to read.
  template <bool Outline, class G>
  static SM_INLINE void lanes_record(const G& g, int r, int active, const int* stop = nullptr,
                                     int step1 = 0) {
    constexpr int kMask = M::rec_mask;
    if constexpr (kMask != 0) {
      using P = std::decay_t<decltype(g.PV[0])>;
      const sm_kernel_io* io = g.io;
      const std::size_t TT = static_cast<std::size_t>(io->R) + 1;
      const std::size_t B = io->B;
      each_part<Outline>(
          typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
            using SD = decltype(sd);
            constexpr int s = SD::index;
            P v(0.0);
            if constexpr ((kMask & 3) != 0 && !SD::empty) {
              const auto& rows = with_density<SD>(g);
              const double* Ds = rows.Dp[s];
              if constexpr (SD::scalar) {
                v = P::load(Ds);
              } else {
                const int hi = rows.act_hi[s];
                for (int k = 0; k < hi; ++k)
                  v += P::load(Ds + static_cast<std::size_t>(k) * kRowLanes);
                if constexpr (kHasTail) {
                  if (rows.act_tail[s])
                    v += P::load(Ds + static_cast<std::size_t>(rows.Wt - 1) * kRowLanes);
                }
              }
            }
            for (int l = 0; l < active; ++l) {
              if (stop != nullptr && step1 > stop[l])
                continue;
              const double pv = g.PV[s][l];
              const std::size_t at = static_cast<std::size_t>(r) + TT * (g.b[l] + B * s);
              if constexpr ((kMask & 2) != 0)
                io->rec[1][at] = v[l];
              if constexpr ((kMask & 1) != 0)
                io->rec[0][at] = SD::has_point ? v[l] + pv : v[l];
              if constexpr ((kMask & 4) != 0)
                io->rec[2][at] = pv;
              if constexpr ((kMask & 8) != 0) {
                if constexpr (kHasTail && !SD::empty && !SD::scalar) {
                  const auto& rows = with_density<SD>(g);
                  io->rec[3][at] =
                      rows.act_tail[s]
                          ? rows.Dp[s][static_cast<std::size_t>(rows.Wt - 1) * kRowLanes + l]
                          : 0.0;
                } else {
                  io->rec[3][at] = 0.0;
                }
              }
              if constexpr ((kMask & 16) != 0) {
                const std::size_t stride = TT * B * S;
                if constexpr (!SD::empty && !SD::scalar) {
                  const auto& rows = with_density<SD>(g);
                  const int hi = rows.act_hi[s];
                  for (int k = 0; k < hi; ++k)
                    io->rec[4][at + stride * k] =
                        rows.Dp[s][static_cast<std::size_t>(k) * kRowLanes + l];
                  for (int k = hi; k < io->Kr; ++k)
                    io->rec[4][at + stride * k] = 0.0;
                } else {
                  for (int k = 0; k < io->Kr; ++k)
                    io->rec[4][at + stride * k] = 0.0;
                }
              }
            }
          });
    }
  }

  // Lane l's streamed sums into recording slot `slot`, and its terminal sums.
  template <class G>
  static SM_INLINE void lane_stream_slot_one(const G& g, int l, int slot) {
    if constexpr (M::n_stream > 0) {
      const sm_kernel_io* io = g.io;
      double* dst = io->stream + (static_cast<std::size_t>(g.b[l]) * io->R + slot) * M::n_stream;
      each_index(
          std::make_integer_sequence<int, M::n_stream>{}, [&](auto index)
                                                              __attribute__((always_inline)) {
                                                                constexpr int j =
                                                                    decltype(index)::value;
                                                                dst[j] = g.acc_stream[j][l];
                                                              });
    }
  }

  template <class G>
  static SM_INLINE void lane_terminal_one(const G& g, int l) {
    if constexpr (M::n_terminal > 0) {
      double* te = g.io->terminal + static_cast<std::size_t>(g.b[l]) * M::n_terminal;
      each_index(
          std::make_integer_sequence<int, M::n_terminal>{}, [&](auto index)
                                                                __attribute__((always_inline)) {
                                                                  constexpr int j =
                                                                      decltype(index)::value;
                                                                  te[j] = g.acc_term[j][l];
                                                                });
    }
  }

  // Up to kLanes individuals members[0..count) who need not share anything.
  // A block with fewer fills its last lanes with copies of its last member,
  // whose results are thrown away.
  static SM_INLINE void lane_init(lanes& g, const sm_kernel_io* io, const int* members, int first,
                                  int here, int q) {
    g.io = io;
    double pi[S][kQuad];
    for (int l = 0; l < kQuad; ++l) {
      const int m = first + std::min(q * kQuad + l, here - 1);
      g.b[l] = members[m];
      for (int s = 0; s < S; ++s)
        pi[s][l] = io->init[static_cast<std::size_t>(members[m]) * S + s];
    }
    g.contiguous = g.b[1] == g.b[0] + 1 && g.b[2] == g.b[0] + 2 && g.b[3] == g.b[0] + 3;
    for (int s = 0; s < S; ++s) {
      g.PI[s] = g.PV[s] = quad::load(pi[s]);
      g.LS[s] = quad(0.0);
      g.ptotal[s] = quad(0.0);
      g.ptf[s] = quad(0.0);
    }
    for (int e = 0; e < E; ++e)
      g.ph[e] = quad(0.0);
    g.acc_stream.fill(quad(0.0));
    g.acc_term.fill(quad(0.0));
  }

  template <int Width, class G>
  struct LaneBlock {
    G& state;
    int active;
    int stop[Width];
  };

  template <bool Outline, bool Mask, int Width, class G>
  static SM_INLINE void record_lane_block(LaneBlock<Width, G>& block, int r, int step) {
    auto& state = block.state;
    const int* stop = Mask ? block.stop : nullptr;
    lanes_record<Outline>(state, r, block.active, stop, step);
    if constexpr (M::n_stream > 0) {
      for (int lane = 0; lane < block.active; ++lane) {
        if (!Mask || step <= block.stop[lane])
          lane_stream_slot_one(state, lane, r - 1);
      }
      using Pack = std::decay_t<decltype(state.PV[0])>;
      state.acc_stream.fill(Pack(0.0));
    }
  }

  template <bool Mask, int Width, class G>
  static SM_INLINE void finish_lane_block(const LaneBlock<Width, G>& block, int step, int every) {
    if constexpr (M::n_stream > 0 || M::n_terminal > 0) {
      for (int lane = 0; lane < block.active; ++lane) {
        if (!Mask || step == block.stop[lane]) {
          if constexpr (M::n_stream > 0) {
            if (step % every != 0)
              lane_stream_slot_one(block.state, lane, step / every);
          }
          lane_terminal_one(block.state, lane);
        }
      }
    }
  }

  // Point batches have two packs for instruction-level parallelism; row
  // batches have one. The horizon and output masks apply to both layouts.
  template <bool Outline, int Width, class G, int Blocks, class Advance>
  static SM_INLINE void solve_lane_steps(LaneBlock<Width, G> (&blocks)[Blocks],
                                         const Advance& advance) {
    const sm_kernel_io* io = blocks[0].state.io;
    const int every = io->record_every;
    int first_stop = io->N;
    int last_stop = io->N;
    const auto each_block = [&](const auto& action) __attribute__((always_inline)) {
      each_index(
          std::make_integer_sequence<int, Blocks>{}, [&](auto index)
                                                         __attribute__((always_inline)) {
                                                           action(blocks[index]);
                                                         });
    };
    if (io->stop_step != nullptr) {
      last_stop = 0;
      each_block([&](auto& block) __attribute__((always_inline)) {
        for (int lane = 0; lane < block.active; ++lane) {
          const int stop = io->stop_step[block.state.b[lane]];
          block.stop[lane] = stop;
          first_stop = std::min(first_stop, stop);
          last_stop = std::max(last_stop, stop);
        }
      });
    }
    each_block([&](const auto& block) __attribute__((always_inline)) {
      lanes_record<Outline>(block.state, 0, block.active);
    });
    const auto run = [&](auto mixed_tag) __attribute__((always_inline)) {
      constexpr bool kMixed = decltype(mixed_tag)::value;
      for (int n = 0; n < last_stop; ++n) {
        each_block([&](auto& block) __attribute__((always_inline)) { advance(block.state, n); });
        const int step = n + 1;
        if constexpr (M::rec_mask != 0 || M::n_stream > 0) {
          if (step % every == 0) {
            const int r = step / every;
            if (kMixed && step > first_stop) {
              each_block([&](auto& block) __attribute__((always_inline)) {
                record_lane_block<Outline, true>(block, r, step);
              });
            } else {
              each_block([&](auto& block) __attribute__((always_inline)) {
                record_lane_block<Outline, false>(block, r, step);
              });
            }
          }
        }
        if constexpr (kMixed) {
          if (step >= first_stop) {
            each_block([&](const auto& block) __attribute__((always_inline)) {
              finish_lane_block<true>(block, step, every);
            });
          }
        }
      }
      each_block([&](const auto& block) __attribute__((always_inline)) {
        if constexpr (!kMixed)
          finish_lane_block<false>(block, last_stop, every);
        if constexpr (M::rec_mask != 0) {
          for (int lane = 0; lane < block.active; ++lane) {
            const int stop = kMixed ? block.stop[lane] : last_stop;
            fill_rec_nan_individual(io, static_cast<std::size_t>(block.state.b[lane]),
                                    stop / every + 1);
          }
        }
      });
    };
    if (first_stop == last_stop)
      run(std::false_type{});
    else
      run(std::true_type{});
  }

  // Both vectors are stepped even when the block has fewer individuals, so
  // the hot loop has no branch on it; the padded lanes are never written out.
  static void solve_lanes(const sm_kernel_io* io, const int* members, int count, double* counts) {
    if (lane_const_hazards(io))
      solve_lanes_as<true>(io, members, count, counts);
    else
      solve_lanes_as<false>(io, members, count, counts);
  }

  static SM_INLINE void lane_const_surv(lanes& g) {
    each_part<kOutline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (SD::has_point && live<s>) {
            if constexpr (SD::none) {
              g.step_surv[s] = quad(1.0);
              g.half_surv[s] = quad(1.0);
            } else {
              g.step_surv[s] = math::exp(-g.ptotal[s]);
              g.half_surv[s] = math::exp(-0.5 * g.ptotal[s]);
            }
          }
        });
  }

  template <bool CONST_HAZ>
  static void solve_lanes_as(const sm_kernel_io* io, const int* members, int count,
                             double* counts) {
    static_assert(kVecs == 2, "two vectors per block");
    for (int first = 0; first < count; first += kLanes) {
      const int here = std::min(kLanes, count - first);
      const int a0 = std::min(kQuad, here);
      const int a1 = std::max(0, here - kQuad);
      lanes g0;
      lanes g1;
      g0.counts = g1.counts = counts;
      lane_init(g0, io, members, first, here, 0);
      lane_init(g1, io, members, first, here, 1);
      const double h = io->h;
      if constexpr (CONST_HAZ) {
        lane_hazards(g0, 0, h);
        lane_hazards(g1, 0, h);
        lane_const_surv(g0);
        lane_const_surv(g1);
      }
      LaneBlock<kQuad, lanes> blocks[]{{g0, a0, {}}, {g1, a1, {}}};
      solve_lane_steps<kOutline>(
          blocks, [h](lanes & state, int step)
                      __attribute__((always_inline)) { lane_step<CONST_HAZ>(state, step, h); });
    }
  }
  // ---- SIMD across individuals for duration-row and Markov models -------------
  // Solves kRowLanes individuals at a time in SoA layout: every density cell
  // holds kRowLanes individuals contiguously (one quad or dual_pack), eliminating
  // per-cell remainder loops, horizontal reductions and scalar per-step math.
  // Each lane decides polynomial cutoffs independently so no individual depends
  // on its neighbours.
  static SM_INLINE void pack_set(quad& q, int lane, double val) {
    q.v[lane] = val;
  }
  static SM_INLINE void pack_set(simd::dual_pack<kQuad>& q, int lane, double val) {
    if (lane < kQuad)
      q.lo.v[lane] = val;
    else
      q.hi.v[lane - kQuad] = val;
  }

  template <class Pack>
  static SM_INLINE Pack pack_gather(const double* p, const long* b, long sb) {
    if constexpr (std::is_same_v<Pack, quad>) {
      return lane_set(p[b[0] * sb], p[b[1] * sb], p[b[2] * sb], p[b[3] * sb]);
    } else {
      return Pack(lane_set(p[b[0] * sb], p[b[1] * sb], p[b[2] * sb], p[b[3] * sb]),
                  lane_set(p[b[4] * sb], p[b[5] * sb], p[b[6] * sb], p[b[7] * sb]));
    }
  }

  template <class Pack>
  static SM_INLINE Pack pack_gather_ptrs(const double* const* ptrs, int k) {
    if constexpr (std::is_same_v<Pack, quad>) {
      return lane_set(ptrs[0][k], ptrs[1][k], ptrs[2][k], ptrs[3][k]);
    } else {
      return Pack(lane_set(ptrs[0][k], ptrs[1][k], ptrs[2][k], ptrs[3][k]),
                  lane_set(ptrs[4][k], ptrs[5][k], ptrs[6][k], ptrs[7][k]));
    }
  }

  // transfer_factor() of every lane of pack P (quad or row_pack): the
  // polynomial for all lanes at once, the slow path only for lanes outside it.
  template <bool ConstHaz, int CountWeight, bool Outline, class State>
  static SM_INLINE void advance_points(State& st, int n) {
    (void)n;
    each_part<Outline>(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (SD::has_point && live<s>) {
            if constexpr (CountWeight > 0)
              count_state(st.counts, kPointUpdates, s, CountWeight);
            st.LS[s] -= st.ptotal[s];
            // ConstHaz is tested on its own: only that case's State has step_surv, and Clang looks
            // the member up in a branch whose condition also depends on the lambda's parameter.
            if constexpr (ConstHaz) {
              if constexpr (!SD::none) {
                // Re-anchor every 16 steps so multiplicative drift stays < 1e-14 even under finite
                // differences.
                if (__builtin_expect((n & 15) == 15, 0))
                  st.PV[s] = st.PI[s] * math::exp(st.LS[s]);
                else
                  st.PV[s] *= st.step_surv[s];
              }
            }
            if constexpr ((!ConstHaz || SD::none) && need_pv<s>)
              st.PV[s] = st.PI[s] * math::exp(st.LS[s]);
          }
        });
  }

  template <class P>
  static SM_INLINE P lane_transfer_factor(const P& x) {
    const auto fast = (x >= 0.0) && (x < kPolyMax);
    P tf = transfer_poly(select(fast, x, 0.0));
    if (__builtin_expect(!simd::all(fast), 0)) {
      each_index(
          std::make_integer_sequence<int, P::width>{}, [&](auto li) __attribute__((always_inline)) {
            constexpr int l = decltype(li)::value;
            if (!(x[l] >= 0.0 && x[l] < kPolyMax))
              pack_set(tf, l, transfer_factor(x[l]));
          });
    }
    return tf;
  }

  static SM_INLINE row_pack lane_half_surv(const row_pack& x, const row_pack& tf) {
    const auto fast = (x >= 0.0) && (x < kPolyMax);
    row_pack hs = row_pack(1.0) - x * tf;
    if (__builtin_expect(!simd::all(fast), 0)) {
      each_index(
          std::make_integer_sequence<int, kRowLanes>{}, [&](auto li)
                                                            __attribute__((always_inline)) {
                                                              constexpr int l = decltype(li)::value;
                                                              if (!(x[l] >= 0.0 && x[l] < kPolyMax))
                                                                pack_set(hs, l, math::exp(-x[l]));
                                                            });
    }
    return hs;
  }

  struct row_lanes_ctx {
    const sm_kernel_io* io;
    long b[kRowLanes];
    bool contiguous;
    int Wt;
    int Kr;
    int N;
    double h;
    std::array<double*, S> Dp;
    std::array<double*, S> Dq;
    std::array<int, S> act_hi;
    std::array<int, S> act_tail;
    std::array<row_pack, S> PI;
    std::array<row_pack, S> PV;
    std::array<row_pack, S> LS;
    std::array<row_pack, S> ptotal;
    std::array<row_pack, S> ptf;
    std::array<row_pack, S> raw;
    std::array<row_pack, S> surv_in;
    std::array<row_pack, S> next0;
    std::array<row_pack, S> next1;
    std::array<row_pack, S> mid_sum;
    std::array<row_pack, S> scalar_mass;
    std::array<row_pack, S> first_survivor;
    std::array<row_pack, S> start_total;
    std::array<row_pack, E> ph;
    std::array<row_pack, E> chained;
    std::array<row_pack, E> exit_sum;
    std::array<row_pack, E> entry_dh;
    std::array<row_pack, (T > 0 ? T : 1)> task_c, fused_task;
    std::array<row_pack, (A > 0 ? A : 1)> att_c;
    std::array<row_pack, (M::n_stream > 0 ? M::n_stream : 1)> acc_stream;
    std::array<row_pack, (M::n_terminal > 0 ? M::n_terminal : 1)> acc_term;
  };

  template <class F>
  static SM_INLINE row_pack row_lane_tab(const sm_kernel_io* io, const long (&b)[kRowLanes],
                                         bool contiguous, long n) {
    const sm_kernel_factor& f = io->factors[F::index];
    if constexpr (F::native) {
      if (f.nx == 0 && f.t.sb == 0 && f.d.sb == 0)
        return row_pack(native_at(f, b[0], n, 0));
      double v[kRowLanes];
      each_index(
          std::make_integer_sequence<int, kRowLanes>{}, [&](auto li)
                                                            __attribute__((always_inline)) {
                                                              constexpr int l = decltype(li)::value;
                                                              v[l] = native_at(f, b[l], n, 0);
                                                            });
      return row_pack::load(v);
    } else {
      const double* p = f.p + n * f.sn;
      const long sb = f.sb;
      if (sb == 0)
        return row_pack(p[0]);
      if (sb == 1 && contiguous)
        return row_pack::load(p + b[0]);
      return pack_gather<row_pack>(p, b, sb);
    }
  }

  template <class X>
  static SM_INLINE row_pack row_lane_eval(const row_lanes_ctx& g, long n) {
    return sum_products<X, row_pack>([&](auto f) __attribute__((always_inline)) {
      return row_lane_tab<decltype(f)>(g.io, g.b, g.contiguous, n);
    });
  }

  template <class X>
  struct lane_expr_plan {
    static_assert(expr_tables(X{}), "row lanes read tables only");
    static constexpr int kNRows = X::n_rows;
    static constexpr int kNPtrs = X::n_ptrs;
    static constexpr int NR = kNRows > 0 ? kNRows : 1;
    static constexpr int NP = kNPtrs > 0 ? kNPtrs : 1;

    row_pack flat;
    std::array<row_pack, NR> cc;
    const double* ptrs[NP][kRowLanes]{};
    bool b_shared[NP]{};
    bool all_shared = true;

    SM_INLINE void init(const row_lanes_ctx& g, long n, double scale) {
      flat = row_pack(0.0);
      all_shared = true;
      int fi = 0;
      int ri = 0;
      int pi = 0;
      each_term(
          X{}, [&](auto tm, auto) __attribute__((always_inline)) {
            using TM = decltype(tm);
            if constexpr (TM::flat) {
              row_pack v(scale);
              each_factor(
                  tm, [&](auto f, auto) __attribute__((always_inline)) {
                    v = v * row_lane_tab<decltype(f)>(g.io, g.b, g.contiguous, n);
                  });
              flat = (fi == 0) ? v : flat + v;
              ++fi;
            } else {
              row_pack v(scale);
              each_factor(
                  tm, [&](auto f, auto) __attribute__((always_inline)) {
                    using F = decltype(f);
                    if constexpr (!F::kvar) {
                      v = v * row_lane_tab<F>(g.io, g.b, g.contiguous, n);
                    } else {
                      const sm_kernel_factor& fa = g.io->factors[F::index];
                      const double* base = fa.p + n * fa.sn;
                      const long sb = fa.sb;
                      b_shared[pi] = (sb == 0);
                      if (sb == 0) {
                        ptrs[pi][0] = base;
                      } else {
                        all_shared = false;
                        each_index(
                            std::make_integer_sequence<int, kRowLanes>{},
                            [&](auto li) __attribute__((always_inline)) {
                              constexpr int l = decltype(li)::value;
                              ptrs[pi][l] = base + g.b[l] * sb;
                            });
                      }
                      ++pi;
                    }
                  });
              cc[ri++] = v;
            }
          });
    }

    template <bool AllShared>
    SM_INLINE row_pack eval_at(int k) const {
      if constexpr (kNRows == 0) {
        return flat;
      } else {
        // Row lanes read tables only (expr_tables), so every varying factor is kvar.
        return plan_rows<X, row_pack>(
            cc.data(), flat, [&](int pi) __attribute__((always_inline)) {
              return (AllShared || b_shared[pi]) ? row_pack(ptrs[pi][0][k])
                                                 : pack_gather_ptrs<row_pack>(ptrs[pi], k);
            });
      }
    }
  };

  // Survival and transfer factors for one row_pack of total step hazards,
  // shared across row_lane_co_step(), row_lane_kconst_step() and scalar states.
  template <bool WantMid>
  static SM_INLINE void row_lane_survival(const row_pack& t, row_pack& e, row_pack& f,
                                          row_pack& mid) {
    const auto fast = (t >= 0.0) && (t < kPolyMax);
    if (__builtin_expect(simd::all(fast), 1)) {
      f = transfer_poly(t);
      e = -t * f;
      if constexpr (WantMid)
        mid = sqrt_nonneg(1.0 + e);
    } else {
      const row_pack ts = select(fast, t, 0.0);
      const row_pack pf = transfer_poly(ts);
      const row_pack pe = -ts * pf;
      alignas(32) double tv[kRowLanes], ev[kRowLanes], fv[kRowLanes];
      t.store(tv);
      for (int l = 0; l < kRowLanes; ++l) {
        const double tl = tv[l];
        if (tl >= 0.0 && tl < kPolyMax) {
          ev[l] = 0.0;
          fv[l] = 1.0;
        } else {
          ev[l] = std::expm1(-tl);
          fv[l] = tl <= 0.0 ? 1.0 : (-ev[l] / tl);
        }
      }
      e = select(fast, pe, row_pack::load(ev));
      f = select(fast, pf, row_pack::load(fv));
      if constexpr (WantMid) {
        alignas(32) double mv[kRowLanes];
        for (int l = 0; l < kRowLanes; ++l) {
          const double tl = tv[l];
          mv[l] = (tl >= 0.0 && tl < kPolyMax) ? 1.0 : std::exp(-0.5 * tl);
        }
        mid = select(fast, sqrt_nonneg(1.0 + pe), row_pack::load(mv));
      }
    }
  }

  // Point-mass hazards for a state whose duration-free grid hazards `v`, `t`, `f`
  // are already evaluated, reusing them when point and grid expressions match.
  template <int s>
  static SM_INLINE void row_lane_state_point_hazards(row_lanes_ctx& g, int n, double h,
                                                     const row_pack* v, const row_pack& t,
                                                     const row_pack& f) {
    using SD = state_at<s>;
    using Exits = typename SD::exits;
    if constexpr (SD::has_point) {
      if constexpr (exits_point_same_grid(Exits{})) {
        each(
            Exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
              g.ph[decltype(x)::index] = v[decltype(xi)::value];
            });
        g.ptotal[s] = t;
        if constexpr (need_ptf<s>)
          g.ptf[s] = f;
      } else {
        point_hazards<Exits>(
            g, g.ptotal[s], h, [&](auto ex) __attribute__((always_inline)) {
              return row_lane_eval<decltype(ex)>(g, n);
            });
        if constexpr (need_ptf<s>)
          g.ptf[s] = lane_transfer_factor(g.ptotal[s]);
      }
    }
  }

  // Fold the shifted tail/overflow cell of a duration row in row-lane layout
  // and return the first surviving cell for inflow injection.
  static SM_INLINE row_pack row_lane_fold_tail(double* Dn, int Wt, int A_, bool run_tail,
                                               const row_pack& tail_v) {
    row_pack first = A_ > 0 ? row_pack::load(Dn + kRowLanes) : row_pack(0.0);
    if constexpr (kHasTail) {
      if (run_tail) {
        if (A_ < Wt - 1) {
          if (Wt == 2 && A_ == 0)
            first = tail_v;
          else
            tail_v.store(Dn + static_cast<std::size_t>(Wt - 1) * kRowLanes);
        } else if (Wt == 2) {
          first = tail_v + first;
        } else {
          const std::size_t off = static_cast<std::size_t>(Wt - 1) * kRowLanes;
          (tail_v + row_pack::load(Dn + off)).store(Dn + off);
        }
      }
    } else if (A_ == Wt) {
      if (Wt == 2) {
        first = row_pack::load(Dn + 2 * kRowLanes) + first;
      } else if (Wt > 2) {
        const std::size_t last_off = static_cast<std::size_t>(Wt - 1) * kRowLanes;
        (row_pack::load(Dn + static_cast<std::size_t>(Wt) * kRowLanes) +
         row_pack::load(Dn + last_off))
            .store(Dn + last_off);
      }
    }
    return first;
  }

  template <int j, class FTasks, class... MS>
  static constexpr bool class_exit_has_fused_lump(list<MS...>) {
    return (exit_has_fused_lump<nth<j, typename MS::exits>::type::index, FTasks>::value || ... ||
            false);
  }

  template <int L, int j, class FTasks>
  static constexpr bool row_lane_hoist_exit =
      (nth<j, typename state_at<L>::exits>::type::grid::n_rows == 0) &&
      !class_exit_has_fused_lump<j, FTasks>(class_states<L>{});

  template <int L, class FTasks, int... J>
  static constexpr bool row_lane_any_hoist_impl(std::integer_sequence<int, J...>) {
    return (row_lane_hoist_exit<L, J, FTasks> || ... || false);
  }

  template <int L, class FTasks>
  static constexpr bool row_lane_any_hoist = row_lane_any_hoist_impl<L, FTasks>(
      std::make_integer_sequence<int, state_at<L>::exits::size>{});

  template <int L>
  static __attribute__((noinline)) void row_lane_co_step(row_lanes_ctx& g, int n, int A_,
                                                         bool run_tail) {
    using LeaderSD = state_at<L>;
    using Exits = typename LeaderSD::exits;
    using Members = class_states<L>;
    using FTasks = class_candidate_tasks<L>;
    using PayExprs = class_pay_exprs<L>;
    constexpr int NX = Exits::size;
    constexpr int NM = Members::size;
    constexpr int NF = FTasks::size;
    constexpr int NP = PayExprs::size;
    constexpr int NFt = NF > 0 ? NF : 1;
    constexpr int NPay = NP > 0 ? NP : 1;
    constexpr bool kWantMid = class_rate<L>;
    constexpr bool kAnyHoist = row_lane_any_hoist<L, FTasks>;
    const int Wt = g.Wt;
    const int tl = Wt - 1;
    const double h = g.h;

    bool all_shared = true;
    typename expr_plan_tuple<typename exit_grids<Exits>::type>::template apply<lane_expr_plan>
        haz_plans;
    row_pack flat_v[NX];
    row_pack t_flat(0.0);
    each(
        Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
          constexpr int j = decltype(xi)::value;
          auto& pl = std::get<j>(haz_plans);
          pl.init(g, n, h);
          if constexpr (row_lane_hoist_exit<L, j, FTasks>) {
            flat_v[j] = select(pl.flat < 0.0, 0.0, pl.flat);
            t_flat = t_flat + flat_v[j];
          } else {
            all_shared = all_shared && pl.all_shared;
          }
        });
    typename expr_plan_tuple<PayExprs>::template apply<lane_expr_plan> pay_plans;
    each(
        PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
          auto& pl = std::get<decltype(ui)::value>(pay_plans);
          pl.init(g, n, 1.0);
          all_shared = all_shared && pl.all_shared;
        });

    const double* Ds[NM];
    double* Dq_m[NM];
    each(
        Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
          using MS = decltype(msd);
          constexpr int mi = decltype(msi)::value;
          constexpr int ms = MS::index;
          g.ptotal[ms] = row_pack(0.0);
          Ds[mi] = g.Dp[ms];
          Dq_m[mi] = g.Dq[ms];
          if constexpr (MS::has_point) {
            point_hazards<typename MS::exits>(
                g, g.ptotal[ms], h, [&](auto e) __attribute__((always_inline)) {
                  return row_lane_eval<decltype(e)>(g, n);
                });
          }
        });

    std::array<row_pack, NM> mid_sum;
    std::array<row_pack, NM> df_sum;
    std::array<std::array<row_pack, NX>, NM> accs;
    std::array<row_pack, NFt> t_acc;
    std::array<row_pack, NM> tail_v;
    each(
        Members{}, [&](auto, auto msi) __attribute__((always_inline)) {
          constexpr int mi = decltype(msi)::value;
          mid_sum[mi] = row_pack(0.0);
          df_sum[mi] = row_pack(0.0);
          tail_v[mi] = row_pack(0.0);
          each(
              Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                accs[mi][decltype(xi)::value] = row_pack(0.0);
              });
        });
    each(
        FTasks{}, [&](auto, auto fti) __attribute__((always_inline)) {
          t_acc[decltype(fti)::value] = row_pack(0.0);
        });

    const auto set_entry_hazards_at_zero = [&]() __attribute__((always_inline)) {
      row_pack t0 = t_flat;
      row_pack v0[NX];
      each(
          Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
            constexpr int j = decltype(xi)::value;
            if constexpr (row_lane_hoist_exit<L, j, FTasks>) {
              v0[j] = flat_v[j];
            } else {
              const row_pack raw = std::get<j>(haz_plans).template eval_at<false>(0);
              v0[j] = select(raw < 0.0, 0.0, raw);
              t0 = t0 + v0[j];
            }
          });
      each(
          Members{}, [&](auto msd, auto) __attribute__((always_inline)) {
            using MS = decltype(msd);
            g.start_total[MS::index] = t0;
            each(
                typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                  g.entry_dh[decltype(x)::index] = v0[decltype(xi)::value];
                });
          });
    };

    const auto run_cells = [&](auto shared_tag) __attribute__((always_inline)) {
      constexpr bool kAllShared = decltype(shared_tag)::value;
      const auto cell = [&](int at, auto tail_tag, auto first_tag) __attribute__((always_inline)) {
        constexpr bool kIsTail = decltype(tail_tag)::value;
        constexpr bool kIsFirst = decltype(first_tag)::value;
        row_pack v_buf[NX];
        row_pack* const v = v_buf;
        row_pack t = t_flat;
        each(
            Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
              constexpr int j = decltype(xi)::value;
              if constexpr (!row_lane_hoist_exit<L, j, FTasks>) {
                const row_pack raw = std::get<j>(haz_plans).template eval_at<kAllShared>(at);
                v[j] = select(raw < 0.0, 0.0, raw);
                t = t + v[j];
              }
            });
        if constexpr (!kIsTail && kIsFirst) {
          each(
              Members{}, [&](auto msd, auto) __attribute__((always_inline)) {
                using MS = decltype(msd);
                g.start_total[MS::index] = t;
                each(
                    typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                      constexpr int j = decltype(xi)::value;
                      g.entry_dh[decltype(x)::index] =
                          row_lane_hoist_exit<L, j, FTasks> ? flat_v[j] : v[j];
                    });
              });
        }
        row_pack e(0.0);
        row_pack f(1.0);
        row_pack mid(0.0);
        row_lane_survival<kWantMid>(t, e, f, mid);
        row_pack vf_buf[NX];
        row_pack* const vf = vf_buf;
        if constexpr (NX == 1) {
          if constexpr (!row_lane_hoist_exit<L, 0, FTasks>)
            vf[0] = -e;
        } else {
          each(
              Exits{}, [&](auto, auto xi) __attribute__((always_inline)) {
                constexpr int j = decltype(xi)::value;
                if constexpr (!row_lane_hoist_exit<L, j, FTasks>)
                  vf[j] = v[j] * f;
              });
        }
        row_pack pay_buf[NPay];
        row_pack* const pay_v = pay_buf;
        each(
            PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
              constexpr int u = decltype(ui)::value;
              pay_v[u] = std::get<u>(pay_plans).template eval_at<kAllShared>(at);
            });

        each(
            Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
              using MS = decltype(msd);
              constexpr int mi = decltype(msi)::value;
              constexpr int ms = MS::index;
              using Payments = task_kinds<ms, typename M::tasks>;
              const row_pack d = row_pack::load(Ds[mi] + static_cast<std::size_t>(at) * kRowLanes);
              if constexpr (rate_of<ms>) {
                const row_pack dm = d * mid;
                if constexpr (Payments::rate_total)
                  mid_sum[mi] += dm;
                each(
                    FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                      using TK = task_at<decltype(ti_ic)::value>;
                      if constexpr (TK::state == ms && TK::kind == STATE_RATE) {
                        constexpr int fi = decltype(fti)::value;
                        constexpr int pi = index_of_type<typename TK::grid, PayExprs>::value;
                        t_acc[fi] += dm * pay_v[pi];
                      }
                    });
              }
              if constexpr (kAnyHoist) {
                df_sum[mi] += d * f;
              }
              each(
                  typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                    constexpr int j = decltype(xi)::value;
                    if constexpr (!row_lane_hoist_exit<L, j, FTasks>) {
                      constexpr int kExId = decltype(x)::index;
                      const row_pack ex = d * vf[j];
                      accs[mi][j] += ex;
                      each(
                          FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                            using TK = task_at<decltype(ti_ic)::value>;
                            if constexpr (TK::state == ms && TK::kind == TRANSITION_LUMP &&
                                          TK::exit == kExId) {
                              constexpr int fi = decltype(fti)::value;
                              constexpr int pi = index_of_type<typename TK::grid, PayExprs>::value;
                              t_acc[fi] += ex * pay_v[pi];
                            }
                          });
                    }
                  });
              const row_pack sv = d + d * e;
              const row_pack keep = select(sv < 0.0, 0.0, sv);
              if constexpr (kIsTail)
                tail_v[mi] = keep;
              else
                keep.store(Dq_m[mi] + static_cast<std::size_t>(at + 1) * kRowLanes);
            });
      };

      if (A_ > 0) {
        cell(0, std::false_type{}, std::true_type{});
        const int end = A_;
        for (int k = 1; k < end; ++k)
          cell(k, std::false_type{}, std::false_type{});
      } else {
        set_entry_hazards_at_zero();
      }
      if constexpr (kHasTail) {
        if (run_tail)
          cell(tl, std::true_type{}, std::false_type{});
      }
    };

    if (all_shared)
      run_cells(std::true_type{});
    else
      run_cells(std::false_type{});

    each(
        Members{}, [&](auto msd, auto msi) __attribute__((always_inline)) {
          using MS = decltype(msd);
          constexpr int mi = decltype(msi)::value;
          constexpr int ms = MS::index;
          double* Dn = Dq_m[mi];
          g.first_survivor[ms] = row_lane_fold_tail(Dn, Wt, A_, run_tail, tail_v[mi]);
          each(
              typename MS::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                constexpr int j = decltype(xi)::value;
                if constexpr (row_lane_hoist_exit<L, j, FTasks>) {
                  g.exit_sum[decltype(x)::index] = df_sum[mi] * flat_v[j];
                } else {
                  g.exit_sum[decltype(x)::index] = accs[mi][j];
                }
              });
          if constexpr (task_kinds<ms, typename M::tasks>::rate_total)
            g.mid_sum[ms] = mid_sum[mi];
          if constexpr (need_ptf<ms>)
            g.ptf[ms] = lane_transfer_factor(g.ptotal[ms]);
        });
    each(
        FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
          g.fused_task[decltype(ti_ic)::value] = t_acc[decltype(fti)::value];
        });
  }

  template <class X>
  static SM_INLINE double eval_lane_k(const sm_kernel_io* io, long b, long n, long k) {
    return sum_products<X>([&](auto f) __attribute__((always_inline)) {
      using F = decltype(f);
      const sm_kernel_factor& fa = io->factors[F::index];
      if constexpr (F::native)
        return native_at(fa, b, n, F::kvar ? k : 0);
      return fa.p[b * fa.sb + n * fa.sn + k * fa.sk];
    });
  }

  // Single-pass SIMD row evolution for a duration-density state whose exit
  // hazards do not depend on duration (SD::none or SD::kconst): evaluates exits
  // and survival factors once per step and fuses any duration-dependent payments
  // into the density shift pass.
  template <int s>
  static __attribute__((noinline)) void row_lane_kconst_step(row_lanes_ctx& g, int n, int A_,
                                                             bool run_tail) {
    using SD = state_at<s>;
    using Exits = typename SD::exits;
    using FTasks = state_krow_tasks<s>;
    constexpr int NX = Exits::size;
    const int Wt = g.Wt;
    const int tl = Wt - 1;
    const double h = g.h;

    row_pack v_buf[NX > 0 ? NX : 1];
    row_pack* const v = v_buf;
    row_pack t(0.0);
    row_pack e(0.0);
    row_pack f(1.0);
    row_pack mid(1.0);
    if constexpr (!SD::none) {
      each(
          Exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
            using X = decltype(x);
            constexpr int j = decltype(xi)::value;
            const row_pack raw = h * row_lane_eval<typename X::grid>(g, n);
            v[j] = select(raw < 0.0, 0.0, raw);
            t = (j == 0) ? v[j] : t + v[j];
            g.entry_dh[X::index] = v[j];
          });
      g.start_total[s] = t;
      constexpr bool kWantMid = rate_of<s>;
      row_lane_survival<kWantMid>(t, e, f, mid);
      row_lane_state_point_hazards<s>(g, n, h, v, t, f);
    }

    if (A_ == 0 && !run_tail) {
      g.first_survivor[s] = row_pack(0.0);
      if constexpr (!SD::none) {
        each(
            Exits{}, [&](auto x, auto) __attribute__((always_inline)) {
              g.exit_sum[decltype(x)::index] = row_pack(0.0);
            });
      }
      if constexpr (task_kinds<s, typename M::tasks>::rate_total)
        g.mid_sum[s] = row_pack(0.0);
      each(
          FTasks{}, [&](auto ti_ic, auto) __attribute__((always_inline)) {
            g.fused_task[decltype(ti_ic)::value] = row_pack(0.0);
          });
      return;
    }

    using PayExprs = typename task_grids<FTasks>::type;
    bool all_shared = true;
    typename expr_plan_tuple<PayExprs>::template apply<lane_expr_plan> pay_plans;
    each(
        PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
          auto& pl = std::get<decltype(ui)::value>(pay_plans);
          pl.init(g, n, 1.0);
          all_shared = all_shared && pl.all_shared;
        });

    const double* Ds = g.Dp[s];
    double* Dn = g.Dq[s];
    row_pack d_sum(0.0);
    row_pack tail_v(0.0);
    std::array<row_pack, FTasks::size> accumulators;
    row_pack* const t_acc = accumulators.data();
    std::array<row_pack, FTasks::size> task_scales;
    each(
        FTasks{}, [&](auto task_index, auto task_slot) __attribute__((always_inline)) {
          using Task = task_at<decltype(task_index)::value>;
          constexpr int kSlot = decltype(task_slot)::value;
          t_acc[kSlot] = row_pack(0.0);
          if constexpr (!SD::none) {
            if constexpr (Task::kind == STATE_RATE) {
              task_scales[kSlot] = mid;
            } else {
              task_scales[kSlot] = row_pack(0.0);
              each(
                  Exits{}, [&](auto exit, auto exit_slot) __attribute__((always_inline)) {
                    if constexpr (decltype(exit)::index == Task::exit) {
                      task_scales[kSlot] = v[decltype(exit_slot)::value] * f;
                    }
                  });
            }
          }
        });

    const auto run_cells = [&](auto shared_tag) __attribute__((always_inline)) {
      using Shared = decltype(shared_tag);
      const auto cell = [&](int at, auto tail_tag) __attribute__((always_inline)) {
        constexpr bool kIsTail = decltype(tail_tag)::value;
        const row_pack d = row_pack::load(Ds + static_cast<std::size_t>(at) * kRowLanes);
        if constexpr (!SD::none || task_kinds<s, typename M::tasks>::rate_total)
          d_sum += d;
        if constexpr (FTasks::size > 0) {
          std::array<row_pack, PayExprs::size> pay_buf;
          row_pack* const pay_v = pay_buf.data();
          each(
              PayExprs{}, [&](auto, auto ui) __attribute__((always_inline)) {
                constexpr int u = decltype(ui)::value;
                pay_v[u] = std::get<u>(pay_plans).template eval_at<Shared::value>(at);
              });
          each(
              FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
                using TK = task_at<decltype(ti_ic)::value>;
                constexpr int fi = decltype(fti)::value;
                constexpr int pi = index_of_type<typename TK::grid, PayExprs>::value;
                // Scale the density before the amount can overflow the intermediate product.
                if constexpr (SD::none) {
                  t_acc[fi] += d * pay_v[pi];
                } else {
                  t_acc[fi] += (d * task_scales[fi]) * pay_v[pi];
                }
              });
        }
        row_pack keep = d;
        if constexpr (!SD::none) {
          const row_pack sv = d + d * e;
          keep = select(sv < 0.0, 0.0, sv);
        }
        if constexpr (kIsTail)
          tail_v = keep;
        else
          keep.store(Dn + static_cast<std::size_t>(at + 1) * kRowLanes);
      };
      for (int k = 0; k < A_; ++k)
        cell(k, std::false_type{});
      if constexpr (kHasTail) {
        if (run_tail)
          cell(tl, std::true_type{});
      }
    };

    if (all_shared)
      run_cells(std::true_type{});
    else
      run_cells(std::false_type{});

    g.first_survivor[s] = row_lane_fold_tail(Dn, Wt, A_, run_tail, tail_v);

    if constexpr (!SD::none) {
      each(
          Exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
            constexpr int j = decltype(xi)::value;
            g.exit_sum[decltype(x)::index] = d_sum * (v[j] * f);
          });
      if constexpr (task_kinds<s, typename M::tasks>::rate_total)
        g.mid_sum[s] = d_sum * mid;
    } else {
      if constexpr (task_kinds<s, typename M::tasks>::rate_total)
        g.mid_sum[s] = d_sum;
    }
    each(
        FTasks{}, [&](auto ti_ic, auto fti) __attribute__((always_inline)) {
          g.fused_task[decltype(ti_ic)::value] = t_acc[decltype(fti)::value];
        });
  }

  template <class... X>
  static constexpr bool exits_point_same_grid(list<X...>) {
    return (std::is_same_v<typename X::point, typename X::grid> && ... && true);
  }

  static SM_INLINE void row_lane_step(row_lanes_ctx& g, int n) {
    const int Wt = g.Wt;
    const double h = g.h;
    const int A_all = n + 1 < g.Kr ? n + 1 : g.Kr;

    // 1. hazards per source state / hazard class
    each(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (!co_step_follower<s>)
            g.ptotal[s] = row_pack(0.0);
          if constexpr (!SD::none && live<s>) {
            if constexpr (SD::empty) {
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    g.exit_sum[decltype(x)::index] = row_pack(0.0);
                  });
              if constexpr (SD::has_point) {
                point_hazards<typename SD::exits>(
                    g, g.ptotal[s], h, [&](auto e) __attribute__((always_inline)) {
                      return row_lane_eval<decltype(e)>(g, n);
                    });
              }
              if constexpr (need_ptf<s>)
                g.ptf[s] = lane_transfer_factor(g.ptotal[s]);
            } else if constexpr (SD::scalar) {
              constexpr int NX = SD::exits::size;
              const row_pack d = row_pack::load(g.Dp[s]);
              row_pack v_buf[NX];
              row_pack* const v = v_buf;
              row_pack t(0.0);
              each(
                  typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                    using X = decltype(x);
                    constexpr int j = decltype(xi)::value;
                    const row_pack raw = h * row_lane_eval<typename X::grid>(g, n);
                    v[j] = select(raw < 0.0, 0.0, raw);
                    t = (j == 0) ? v[j] : t + v[j];
                    g.entry_dh[X::index] = v[j];
                  });
              g.start_total[s] = t;
              constexpr bool kWantMid = task_kinds<s, typename M::tasks>::rate_total;
              row_pack e(0.0);
              row_pack f(1.0);
              row_pack mid(0.0);
              row_lane_survival<kWantMid>(t, e, f, mid);
              each(
                  typename SD::exits{}, [&](auto x, auto xi) __attribute__((always_inline)) {
                    constexpr int j = decltype(xi)::value;
                    g.exit_sum[decltype(x)::index] = d * (v[j] * f);
                  });
              if constexpr (kWantMid)
                g.mid_sum[s] = d * mid;
              const row_pack sv = d + d * e;
              g.scalar_mass[s] = select(sv < 0.0, 0.0, sv);
              row_lane_state_point_hazards<s>(g, n, h, v, t, f);
            } else if constexpr (SD::kconst) {
              row_lane_kconst_step<s>(g, n, g.act_hi[s], kHasTail && g.act_tail[s] != 0);
            } else if constexpr (!co_step_follower<s>) {
              int A_class = 0;
              bool tail_class = false;
              each(
                  class_states<s>{}, [&](auto msd, auto) __attribute__((always_inline)) {
                    constexpr int ms = decltype(msd)::index;
                    A_class = std::max(A_class, g.act_hi[ms]);
                    tail_class = tail_class || (g.act_tail[ms] != 0);
                  });
              row_lane_co_step<s>(g, n, A_class, kHasTail && tail_class);
            }
          } else if constexpr (SD::none && !SD::empty && !SD::scalar && live<s>) {
            row_lane_kconst_step<s>(g, n, g.act_hi[s], kHasTail && g.act_tail[s] != 0);
          }
        });

    // 2. same-step transfers
    each(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          g.raw[decltype(sd)::index] = row_pack(0.0);
        });
    each(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (!SD::empty && live<s> && SD::scalar && SD::none) {
            g.scalar_mass[s] = row_pack::load(g.Dp[s]);
          }
          if constexpr (!SD::none && live<s>) {
            if constexpr (!SD::empty) {
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    g.raw[X::target] += g.exit_sum[X::index];
                  });
            }
            if constexpr (SD::has_point) {
              each(
                  typename SD::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                    using X = decltype(x);
                    if constexpr (live<X::target>)
                      g.raw[X::target] += g.PV[s] * g.ph[X::index] * g.ptf[s];
                  });
            }
          }
        });
    inject_inflow<false, row_pack>(g);

    // 3. cashflows, attachments and views
    if constexpr (T > 0) {
      each(
          typename M::tasks{}, [&](auto tk, auto ti) __attribute__((always_inline)) {
            using TK = decltype(tk);
            constexpr int i = decltype(ti)::value;
            constexpr int s = TK::state;
            using SD = state_at<s>;
            row_pack cv(0.0);
            if constexpr (SD::empty) {
              cv = lane_point_task<TK, i, false, kRowLanes>(
                  g, n, h, nullptr, [&](auto x) __attribute__((always_inline)) {
                    return row_lane_eval<decltype(x)>(g, n);
                  });
            } else if constexpr (TK::kind == STATE_RATE) {
              row_pack acc(0.0);
              if constexpr (TK::grid_kconst) {
                const row_pack mass = (SD::scalar && SD::none) ? g.scalar_mass[s] : g.mid_sum[s];
                acc = mass * row_lane_eval<typename TK::grid>(g, n);
              } else {
                acc = g.fused_task[i];
              }
              cv = h * acc;
              if constexpr (SD::has_point) {
                cv += h * lane_point_mid<s, false>(g) * row_lane_eval<typename TK::point>(g, n);
              }
              if constexpr (SD::incoming)
                cv += 0.5 * h * g.surv_in[s] * row_lane_eval<typename TK::inflow>(g, n);
            } else if constexpr (TK::kind == TRANSITION_LUMP) {
              constexpr int e = TK::exit;
              if constexpr (TK::grid_kconst) {
                cv = g.exit_sum[e] * row_lane_eval<typename TK::grid>(g, n);
              } else {
                cv = g.fused_task[i];
              }
              if constexpr (SD::has_point)
                cv += g.PV[s] * g.ph[e] * g.ptf[s] * row_lane_eval<typename TK::point>(g, n);
              if constexpr (SD::incoming)
                cv += g.chained[e] * row_lane_eval<typename TK::chain>(g, n);
            } else if constexpr (TK::kind == SCHEDULED) {
              const int* ev = g.io->ev_idx[i];
              bool any_ev = false;
              each_index(
                  std::make_integer_sequence<int, kRowLanes>{}, [&](auto li) __attribute__((
                                                                    always_inline)) {
                    if (ev[g.b[decltype(li)::value]] == n)
                      any_ev = true;
                  });
              if (__builtin_expect(any_ev, 0)) {
                const int tl = Wt - 1;
                double c[kRowLanes];
                each_index(
                    std::make_integer_sequence<int, kRowLanes>{}, [&](auto li) __attribute__((
                                                                      always_inline)) {
                      constexpr int l = decltype(li)::value;
                      double acc = 0.0;
                      if (ev[g.b[l]] == n) {
                        if constexpr (SD::scalar) {
                          acc += g.Dp[s][l] * eval_one<typename TK::grid>(g.io, nullptr, g.b[l], n);
                        } else if constexpr (TK::grid_kconst) {
                          double dm = 0.0;
                          const int hi = g.act_hi[s];
                          for (int k = 0; k < hi; ++k)
                            dm += g.Dp[s][static_cast<std::size_t>(k) * kRowLanes + l];
                          if constexpr (kHasTail) {
                            if (g.act_tail[s])
                              dm += g.Dp[s][static_cast<std::size_t>(tl) * kRowLanes + l];
                          }
                          acc += dm * eval_one<typename TK::grid>(g.io, nullptr, g.b[l], n);
                        } else {
                          const int hi = g.act_hi[s];
                          for (int k = 0; k < hi; ++k) {
                            acc += g.Dp[s][static_cast<std::size_t>(k) * kRowLanes + l] *
                                   eval_lane_k<typename TK::grid>(g.io, g.b[l], n, k);
                          }
                          if constexpr (kHasTail) {
                            if (g.act_tail[s]) {
                              acc += g.Dp[s][static_cast<std::size_t>(tl) * kRowLanes + l] *
                                     eval_lane_k<typename TK::grid>(g.io, g.b[l], n, tl);
                            }
                          }
                        }
                        if constexpr (SD::has_point) {
                          acc +=
                              g.PV[s][l] * eval_one<typename TK::point>(g.io, nullptr, g.b[l], n);
                        }
                      }
                      c[l] = acc;
                    });
                cv = row_pack::load(c);
              }
            } else {  // DURATION
              const int* dcell = g.io->dur_cell[i];
              const int* dtrig = g.io->dur_trig[i];
              double c[kRowLanes];
              each_index(
                  std::make_integer_sequence<int, kRowLanes>{}, [&](auto li) __attribute__((
                                                                    always_inline)) {
                    constexpr int l = decltype(li)::value;
                    const int cell = dcell[g.b[l]];
                    const bool dens_on = cell >= 0 && cell < (SD::scalar ? A_all : g.act_hi[s]);
                    const bool point_on = SD::has_point && dtrig != nullptr && dtrig[g.b[l]] == n;
                    double acc = 0.0;
                    if (dens_on || point_on) {
                      const double pay = eval_one<typename TK::value>(g.io, nullptr, g.b[l], n);
                      if (dens_on) {
                        const double dm =
                            SD::scalar ? g.Dp[s][l]
                                       : g.Dp[s][static_cast<std::size_t>(cell) * kRowLanes + l];
                        acc += dm * pay;
                      }
                      if (point_on)
                        acc += g.PV[s][l] * pay;
                    }
                    c[l] = acc;
                  });
              cv = row_pack::load(c);
            }
            g.task_c[i] = cv;
          });
      lane_outputs<false, row_pack>(
          g, [&](auto x)
                 __attribute__((always_inline)) { return row_lane_eval<decltype(x)>(g, n); });
    }

    // 4. advance point masses
    advance_points<false, 0, false>(g, n);

    // 5. finish advancing densities
    each(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          using SD = decltype(sd);
          constexpr int s = SD::index;
          if constexpr (!SD::empty && live<s>) {
            if constexpr (SD::scalar) {
              (g.scalar_mass[s] + g.next0[s] + g.next1[s]).store(g.Dp[s]);
            } else {
              double* Dn = g.Dq[s];
              if (Wt == 1) {
                (g.first_survivor[s] + g.next0[s] + g.next1[s]).store(Dn);
              } else {
                g.next0[s].store(Dn);
                (g.first_survivor[s] + g.next1[s]).store(Dn + kRowLanes);
              }
              g.Dq[s] = g.Dp[s];
              g.Dp[s] = Dn;
              int nhi = g.act_hi[s];
              if (nhi > 0) {
                if (nhi >= g.Kr) {
                  if constexpr (kHasTail) {
                    if (simd::any(row_pack::load(Dn + static_cast<std::size_t>(Wt - 1) *
                                                          kRowLanes) != 0.0))
                      g.act_tail[s] = 1;
                  }
                } else {
                  ++nhi;
                }
              }
              const bool has_n0 = simd::any(g.next0[s] != 0.0);
              const bool has_n1 = simd::any(g.next1[s] != 0.0);
              if (has_n0 || has_n1) {
                const int need_hi = (g.Kr > 1 && has_n1) ? 2 : 1;
                if (need_hi > nhi)
                  nhi = need_hi;
                if constexpr (kHasTail) {
                  if (g.Kr == 1 && has_n1)
                    g.act_tail[s] = 1;
                }
              }
              g.act_hi[s] = nhi;
            }
          }
        });
  }

  static __attribute__((noinline)) void row_lane_step_outlined(row_lanes_ctx& g, int n) {
    row_lane_step(g, n);
  }

  static SM_INLINE void row_lane_step_dispatch(row_lanes_ctx& g, int n) {
    if constexpr (S > 8)
      row_lane_step_outlined(g, n);
    else
      row_lane_step(g, n);
  }

  static SM_INLINE void solve_row_lanes(const sm_kernel_io* io, const int* members, int count,
                                        double* work) {
    const int Wt = io->Wt;
    const std::size_t stride_s = static_cast<std::size_t>(Wt + 1) * kRowLanes;
    const std::size_t density_doubles =
        row_lanes_doubles(typename M::states{}, static_cast<std::size_t>(Wt));
    for (int first = 0; first < count; first += kLanes) {
      const int active = std::min(kRowLanes, count - first);
      row_lanes_ctx g;
      g.io = io;
      g.Wt = Wt;
      g.Kr = io->Kr;
      g.N = io->N;
      g.h = io->h;
      double pi[S][kRowLanes];
      each_index(
          std::make_integer_sequence<int, kRowLanes>{}, [&](auto li) __attribute__((
                                                            always_inline)) {
            constexpr int l = decltype(li)::value;
            const int m = first + std::min(l, active - 1);
            g.b[l] = members[m];
            each(
                typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
                  constexpr int s = decltype(sd)::index;
                  pi[s][l] = io->init[static_cast<std::size_t>(members[m]) * S + s];
                });
          });
      bool contig = true;
      each_index(
          std::make_integer_sequence<int, kRowLanes - 1>{}, [&](auto li)
                                                                __attribute__((always_inline)) {
                                                                  constexpr int l =
                                                                      decltype(li)::value + 1;
                                                                  if (g.b[l] != g.b[0] + l)
                                                                    contig = false;
                                                                });
      g.contiguous = contig;
      std::fill_n(work, density_doubles, 0.0);
      double* p = work;
      each(
          typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
            using SD = decltype(sd);
            constexpr int s = SD::index;
            if constexpr (SD::empty) {
              g.Dp[s] = nullptr;
              g.Dq[s] = nullptr;
            } else if constexpr (SD::scalar) {
              g.Dp[s] = p;
              g.Dq[s] = nullptr;
              p += kRowLanes;
            } else {
              g.Dp[s] = p;
              p += stride_s;
              g.Dq[s] = p;
              p += stride_s;
            }
            g.PI[s] = g.PV[s] = row_pack::load(pi[s]);
            g.LS[s] = row_pack(0.0);
            g.ptotal[s] = row_pack(0.0);
            g.ptf[s] = row_pack(0.0);
            g.start_total[s] = row_pack(0.0);
            g.act_hi[s] = 0;
            g.act_tail[s] = 0;
          });
      g.acc_stream.fill(row_pack(0.0));
      g.acc_term.fill(row_pack(0.0));
      LaneBlock<kRowLanes, row_lanes_ctx> blocks[]{{g, active, {}}};
      solve_lane_steps<false>(
          blocks, [](row_lanes_ctx & state, int step)
                      __attribute__((always_inline)) { row_lane_step_dispatch(state, step); });
    }
  }
#else
  static void solve_lanes(const sm_kernel_io*, const int*, int, double*) {}  // kPointOnly is false
  static void solve_row_lanes(const sm_kernel_io*, const int*, int, double*) {
  }  // kUseRowLanes is false
#endif

  // ---- recording and the whole horizon (as Solver::record, solve_one) -------

  template <bool G>
  static SM_INLINE void record(ctx& c, int r) {
    constexpr int kMask = M::rec_mask;
    if constexpr (kMask != 0) {
      const sm_kernel_io* io = c.io;
      const int Wt = c.Wt;
      const std::size_t TT = static_cast<std::size_t>(io->R) + 1;
      const std::size_t B = io->B;
      const std::size_t b = static_cast<std::size_t>(G ? c.members[0] : c.b);
      each_part<kOutline>(
          typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
            using SD = decltype(sd);
            constexpr int s = SD::index;
            const double* Ds = c.Dp[s];
            double v = 0.0;
            if constexpr ((kMask & 3) != 0) {
              if constexpr (SD::empty)
                v = 0.0;
              else if constexpr (SD::scalar)
                v = Ds[0];
              else if constexpr (by_entry<SD>)
                v = c.pre_sum[s];
              else if constexpr (track_support<s>) {
                const int hi = c.act_hi[s];
                SM_FUSED_SIMD_SUM(v)
                for (int k = 0; k < hi; ++k)
                  v += Ds[k];
                if constexpr (kHasTail) {
                  if (c.act_tail[s])
                    v += Ds[Wt - 1];
                }
              } else {
                SM_FUSED_SIMD_SUM(v)
                for (int k = 0; k < Wt; ++k)
                  v += Ds[k];
              }
            }
            // For a group, record member 0 sequentially during the time loop and
            // copy its contiguous column to the other members after the loop.
            const std::size_t at = static_cast<std::size_t>(r) + TT * (b + B * s);
            if constexpr ((kMask & 2) != 0)
              io->rec[1][at] = v;
            if constexpr ((kMask & 1) != 0)
              io->rec[0][at] = SD::has_point ? v + c.PV[s] : v;
            if constexpr ((kMask & 4) != 0)
              io->rec[2][at] = c.PV[s];
            if constexpr ((kMask & 8) != 0)
              io->rec[3][at] = (kHasTail && !SD::empty && !SD::scalar) ? Ds[Wt - 1] : 0.0;
            if constexpr ((kMask & 16) != 0) {
              const std::size_t stride = TT * B * S;
              for (int k = 0; k < c.Kr; ++k) {
                const int cell = by_entry<SD> ? entry_cell(c, k) : k;
                io->rec[4][at + stride * k] = (!SD::empty && !SD::scalar) ? Ds[cell] : 0.0;
              }
            }
          });
    }
  }

  // Whether a group's members have the same value of v, such as an event step
  // or cell; true without v.
  static SM_INLINE bool all_same(const int* v, const int* members, int count) {
    if (v == nullptr)
      return true;
    const int first = v[members[0]];
    for (int m = 1; m < count; ++m) {
      if (v[members[m]] != first)
        return false;
    }
    return true;
  }

  // What the members of a group share beyond the states:
  // a task whose amounts and event do not depend on the individual has one
  // value per step for the whole group (task_shared), and when no weight
  // depends on the individual either, so has every output (alike). Which
  // amounts and weights read along individuals is run-time data the host
  // gives (sm_kernel_io::task_b_free, weights_b_free); the events are compared
  // here, for this group's members. A plain loop on purpose: asked of every
  // expression with templates, the question added a third to the compile
  // time of a large model.
  template <class... TK>
  static constexpr std::array<int, sizeof...(TK)> task_kind_table(list<TK...>) {
    return {TK::kind...};
  }

  static SM_INLINE void members_share(ctx& c) {
    const sm_kernel_io* io = c.io;
    constexpr auto kKinds = task_kind_table(typename M::tasks{});
    bool all = io->weights_b_free != 0;
    bool dur_ok = kDurGroupEligible && io->weights_b_free != 0;
    bool sched_ok = kSchedGroupEligible && io->weights_b_free != 0;
    for (int i = 0; i < T; ++i) {
      const bool b_free = io->task_b_free[i] != 0;
      const bool same = b_free && all_same(io->ev_idx[i], c.members, c.count) &&
                        all_same(io->dur_cell[i], c.members, c.count) &&
                        all_same(io->dur_trig[i], c.members, c.count);
      c.task_shared[i] = same;
      all = all && same;
      // dur_group_step() reads one amount for the group; only the events may differ.
      dur_ok = dur_ok && b_free;
      if (!same && !(kKinds[i] == SCHEDULED && b_free))
        sched_ok = false;
    }
    c.alike = all;
    c.dur_fast = dur_ok && !all;
    c.sched_fast = sched_ok && !all && !c.dur_fast;
  }

  static SM_INLINE bool group_scale_fast(const sm_kernel_io* io, const int* members, int count) {
    if (io->weights_b_free != 0)
      return false;
    bool ok = true;
    each(
        typename M::tasks{}, [&](auto, auto ti) __attribute__((always_inline)) {
          constexpr int i = decltype(ti)::value;
          if (!ok)
            return;
          if (io->task_b_free[i] == 0 || !all_same(io->ev_idx[i], members, count) ||
              !all_same(io->dur_cell[i], members, count) ||
              !all_same(io->dur_trig[i], members, count)) {
            ok = false;
          }
        });
    if (!ok)
      return false;
    auto expr_bfree = [&](auto ex) __attribute__((always_inline)) {
      each_term(
          ex, [&](auto tm, auto) __attribute__((always_inline)) {
            each_factor(
                tm, [&](auto f, auto) __attribute__((always_inline)) {
                  if (io->factors[decltype(f)::index].sb != 0)
                    ok = false;
                });
          });
    };
    each(
        typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
          using V = decltype(vw);
          if constexpr (V::w_mid::present)
            expr_bfree(typename V::w_mid{});
          if constexpr (V::w_left::present)
            expr_bfree(typename V::w_left{});
        });
    if (!ok)
      return false;
    each(
        typename M::atts{}, [&](auto at, auto) __attribute__((always_inline)) {
          using AT = decltype(at);
          if constexpr (AT::weight::present) {
            each_term(
                typename AT::weight{}, [&](auto tm, auto) __attribute__((always_inline)) {
                  each_factor(
                      tm, [&](auto f, auto) __attribute__((always_inline)) {
                        const sm_kernel_factor& g = io->factors[decltype(f)::index];
                        if (g.sb != 0 && (g.sn != 0 || g.sk != 0))
                          ok = false;
                      });
                });
          }
        });
    return ok;
  }

  // Fold shared task values into member-free attachment accumulators when all
  // tasks are shared, view weights are member-free, and each attachment weight
  // factors into member-free time terms times a time-constant member scale.
  static SM_INLINE void scale_group_fold(ctx& c) {
    const sm_kernel_io* io = c.io;
    const int n = c.n;
    std::array<double, A> att_bfree;
    each(
        typename M::atts{}, [&](auto at, auto ai) __attribute__((always_inline)) {
          using AT = decltype(at);
          double cv = c.task_c[AT::task];
          if constexpr (AT::weight::present) {
            each_term(
                typename AT::weight{}, [&](auto tm, auto) __attribute__((always_inline)) {
                  each_factor(
                      tm, [&](auto f, auto) __attribute__((always_inline)) {
                        const sm_kernel_factor& g = io->factors[decltype(f)::index];
                        if (g.sb == 0)
                          cv *= g.p[n * g.sn];
                      });
                });
          }
          att_bfree[decltype(ai)::value] = cv;
        });
    int slot = 0;
    each(
        typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
          using V = decltype(vw);
          double wm = 1.0;
          double wl = 1.0;
          if constexpr (V::w_mid::present)
            wm = eval_point<typename V::w_mid>(c);
          if constexpr (V::w_left::present)
            wl = eval_point<typename V::w_left>(c);
          each(
              typename V::sources{}, [&](auto sr, auto) __attribute__((always_inline)) {
                each_att(
                    sr, [&](auto a) __attribute__((always_inline)) {
                      constexpr int ai = decltype(a)::value;
                      using AT = att_at<ai>;
                      c.scale_acc[slot++] += att_bfree[ai] * (AT::event ? wl : wm);
                    });
              });
        });
  }

  // Group fast path when all weights and payment amounts are member-free and
  // the only non-shared tasks are scheduled events with member-specific dates:
  // accumulate the shared base once per step, then add sparse event deltas only
  // for members triggering at step n.
  static SM_INLINE void sched_group_step(ctx& c, int A_all) {
    cashflows<true, true>(c, A_all);
    const sm_kernel_io* io = c.io;
    const int n = c.n;
    const std::size_t interval = static_cast<std::size_t>(n / io->record_every);
    each(
        typename M::tasks{}, [&](auto tk, auto ti) __attribute__((always_inline)) {
          using TK = decltype(tk);
          if constexpr (TK::kind == SCHEDULED) {
            constexpr int i = decltype(ti)::value;
            if (c.task_shared[i])
              return;
            const int* ev = io->ev_idx[i];
            bool computed = false;
            std::array<double, (M::n_stream > 0 ? M::n_stream : 1)> d_stream{};
            std::array<double, (M::n_terminal > 0 ? M::n_terminal : 1)> d_term{};
            const int count = c.count;
            for (int m = 0; m < count; ++m) {
              const int b = c.members[m];
              if (ev[b] != n)
                continue;
              if (!computed) {
                computed = true;
                constexpr int s = TK::state;
                using SD = state_at<s>;
                const double val =
                    scheduled_payment<TK>(c, SD::scalar ? 1 : A_all, !SD::empty, kHasTail);
                each(
                    typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
                      using V = decltype(vw);
                      double wm = 1.0;
                      double wl = 1.0;
                      if constexpr (V::w_mid::present)
                        wm = eval_point<typename V::w_mid>(c);
                      if constexpr (V::w_left::present)
                        wl = eval_point<typename V::w_left>(c);
                      double* dst = (V::terminal ? d_term.data() : d_stream.data()) + V::offset;
                      [[maybe_unused]] int ci = V::coeff_offset;
                      each(
                          typename V::sources{}, [&](auto sr,
                                                     auto ji) __attribute__((always_inline)) {
                            double mid = 0.0;
                            double ev_v = 0.0;
                            bool has_any = false;
                            each_att(
                                sr, [&](auto a) __attribute__((always_inline)) {
                                  constexpr int ai = decltype(a)::value;
                                  using AT = att_at<ai>;
                                  [[maybe_unused]] double coeff = 1.0;
                                  if constexpr (V::has_coeff)
                                    coeff = c.io->view_coeff[ci++];
                                  if constexpr (AT::task == i) {
                                    double cv = val;
                                    if constexpr (AT::weight::present)
                                      cv *= eval_point<typename AT::weight>(c);
                                    if constexpr (V::has_coeff)
                                      cv *= coeff;
                                    if constexpr (AT::event)
                                      ev_v += cv;
                                    else
                                      mid += cv;
                                    has_any = true;
                                  }
                                });
                            if (has_any)
                              dst[decltype(ji)::value] += mid * wm + ev_v * wl;
                          });
                    });
              }
              if constexpr (M::n_stream > 0) {
                double* dst =
                    io->stream + (static_cast<std::size_t>(b) * io->R + interval) * M::n_stream;
                each_index(
                    std::make_integer_sequence<int, M::n_stream>{}, [&](auto ji) __attribute__((
                                                                        always_inline)) {
                      constexpr int j = decltype(ji)::value;
                      dst[j] += d_stream[j];
                    });
              }
              if constexpr (M::n_terminal > 0) {
                double* te = io->terminal + static_cast<std::size_t>(b) * M::n_terminal;
                each_index(
                    std::make_integer_sequence<int, M::n_terminal>{}, [&](auto ji) __attribute__((
                                                                          always_inline)) {
                      constexpr int j = decltype(ji)::value;
                      te[j] += d_term[j];
                    });
              }
            }
          }
        });
  }

  // Group fast path for pure-DURATION terminal models whose payment values and
  // view weights do not depend on the individual: accumulate per-cell and
  // per-step weighted contributions once per step for the whole group, then
  // gather each member's target cell and trigger step in O(1) after the loop.
  static SM_INLINE void dur_group_step(ctx& c, int A_all) {
    const int n = c.n;
    const int Wt = c.Wt;
    std::array<double, A> att_w;
    each(
        typename M::atts{}, [&](auto at, auto ai) __attribute__((always_inline)) {
          using AT = decltype(at);
          att_w[decltype(ai)::value] =
              AT::weight::present ? eval_point<typename AT::weight>(c) : 1.0;
        });
    std::array<double, T> task_w{};
    each(
        typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
          using V = decltype(vw);
          const double wm = V::w_mid::present ? eval_point<typename V::w_mid>(c) : 1.0;
          const double wl = V::w_left::present ? eval_point<typename V::w_left>(c) : 1.0;
          [[maybe_unused]] int ci = V::coeff_offset;
          each(
              typename V::sources{}, [&](auto sr, auto) __attribute__((always_inline)) {
                each_att(
                    sr, [&](auto a) __attribute__((always_inline)) {
                      constexpr int ai = decltype(a)::value;
                      using AT = att_at<ai>;
                      double w = att_w[ai] * (AT::event ? wl : wm);
                      if constexpr (V::has_coeff)
                        w *= c.io->view_coeff[ci++];
                      task_w[AT::task] += w;
                    });
              });
        });
    each(
        typename M::tasks{}, [&](auto tk, auto ti) __attribute__((always_inline)) {
          using TK = decltype(tk);
          constexpr int i = decltype(ti)::value;
          constexpr int s = TK::state;
          using SD = state_at<s>;
          const double pw = eval_point<typename TK::value>(c) * task_w[i];
          if constexpr (!SD::empty) {
            const int A_ = SD::scalar ? 1 : A_all;
            double* acc = c.dur_cell_acc + static_cast<std::size_t>(i) * Wt;
            if constexpr (by_entry<SD>) {
              const double* Ds = c.Dp[s];
              for (int k = 0; k < A_; ++k)
                acc[k] += Ds[entry_cell(c, k)] * pw;
            } else {
              const double* src = c.duration[s] + Wt;
              SM_FUSED_SIMD
              for (int k = 0; k < A_; ++k)
                acc[k] += src[k] * pw;
            }
          }
          if constexpr (SD::has_point) {
            c.dur_trig_acc[static_cast<std::size_t>(i) * c.N + n] = c.PV[s] * pw;
          }
        });
  }

  // Step 3 for every member: the states are shared, the cashflows are not.
  // One individual alone accumulates in the thread's workspace, as before:
  // writing into the shared outputs would make threads that solve neighbouring
  // individuals share cache lines. So does a group whose members are alike in
  // every cashflow: its one set of sums is copied to each member when it is
  // recorded. Any other group (contiguous members, one per thread) adds
  // straight into its members' places in the outputs (set to zero by the
  // host), into the recording interval of step n. Either way each member gets
  // the sums it would get alone, in the same order and up to the last bit.
  template <bool G, bool ScaleFast = false>
  static SM_INLINE void member_cashflows(ctx& c, int A_all) {
    if constexpr (!G) {
      cashflows<false>(c, A_all);
    } else if constexpr (ScaleFast) {
      cashflows<true, false, true>(c, A_all);
    } else {
      if constexpr (kDurGroupEligible) {
        if (c.dur_fast) {
          dur_group_step(c, A_all);
          return;
        }
      }
      if constexpr (kSchedGroupEligible) {
        if (c.sched_fast) {
          sched_group_step(c, A_all);
          return;
        }
      }
      const sm_kernel_io* io = c.io;
      const std::size_t interval = static_cast<std::size_t>(c.n / io->record_every);
      // (one place where the cashflows are unfolded: a group alike in every
      // cashflow is its first member with the thread's own sums)
      const int count = c.alike ? 1 : c.count;
      for (int m = 0; m < count; ++m) {
        const std::size_t b = static_cast<std::size_t>(c.members[m]);
        c.b = static_cast<int>(b);
        c.later = m > 0;
        if (!c.alike) {
          if constexpr (M::n_stream > 0)
            c.acc_stream = io->stream + (b * io->R + interval) * M::n_stream;
          if constexpr (M::n_terminal > 0)
            c.acc_term = io->terminal + b * M::n_terminal;
        }
        cashflows<true>(c, A_all);
      }
      c.later = false;
      c.b = c.members[0];
    }
  }

  static SM_INLINE void solve(const sm_kernel_io* io, const int* members, int count, double* work) {
    if constexpr (kPointOnly) {
      solve_lanes(io, members, count, work_counts(io, work));
    } else if constexpr (kUseRowLanes) {
      // When no exit hazard reads along individuals, members alike in their
      // initial masses share the states, which are then solved once for all of
      // them, and a lone member is solved as by a kernel without lanes, so a
      // group gives the same sums whatever its size (the thread count).
      // Members with different initial masses keep the lanes. The lanes have
      // one call site: the solver is inlined, and a second copy costs time.
      if (exits_member_free(io)) {
        if (count == 1) {
          solve_as<false>(io, members, count, work);
          return;
        }
        if (io->stop_step == nullptr && io->N % io->record_every == 0 &&
            same_initial(io, members, count)) {
          solve_group(io, members, count, work);
          return;
        }
      }
      solve_row_lanes(io, members, count, work);
    } else if (count == 1) {
      solve_as<false>(io, members, count, work);
    } else {
      solve_group(io, members, count, work);
    }
  }

  // No exit hazard, on the grid or along the point masses, reads along
  // individuals: the host's test for shared states (find_shared_states())
  // without the initial masses, so it holds for a model, not a batch (a table
  // of one individual keeps a non-zero stride along individuals).
  static SM_INLINE bool exits_member_free(const sm_kernel_io* io) {
    bool member_free = true;
    auto expr_free = [&](auto ex) __attribute__((always_inline)) {
      using EX = decltype(ex);
      if constexpr (EX::present) {
        each_term(
            ex, [&](auto tm, auto) __attribute__((always_inline)) {
              each_factor(
                  tm, [&](auto f, auto) __attribute__((always_inline)) {
                    const sm_kernel_factor& g = io->factors[decltype(f)::index];
                    member_free =
                        member_free &&
                        (g.fn != nullptr ? g.nx == 0 && g.t.sb == 0 && g.d.sb == 0 : g.sb == 0);
                  });
            });
      }
    };
    each(
        typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
          each(
              typename decltype(sd)::exits{}, [&](auto x, auto) __attribute__((always_inline)) {
                using X = decltype(x);
                expr_free(typename X::grid{});
                expr_free(typename X::point{});
              });
        });
    return member_free;
  }

  static bool same_initial(const sm_kernel_io* io, const int* members, int count) {
    const double* first = io->init + static_cast<std::size_t>(members[0]) * S;
    for (int m = 1; m < count; ++m) {
      if (std::memcmp(io->init + static_cast<std::size_t>(members[m]) * S, first,
                      sizeof(double) * S) != 0)
        return false;
    }
    return true;
  }

  // Several members who share the states.
  static SM_INLINE void solve_group(const sm_kernel_io* io, const int* members, int count,
                                    double* work) {
    if constexpr (kScaleGroupEligible) {
      if (group_scale_fast(io, members, count))
        solve_as<true, true>(io, members, count, work);
      else
        solve_as<true, false>(io, members, count, work);
    } else {
      solve_as<true>(io, members, count, work);
    }
  }

  template <bool G, bool ScaleFast = false>
  static void solve_as(const sm_kernel_io* io, const int* members, int count, double* work) {
    ctx c;
    c.io = io;
    c.counts = work_counts(io, work);
    c.members = members;
    c.count = count;
    c.b = members[0];
    c.Wt = io->Wt;
    c.Kr = io->Kr;
    c.N = io->N;
    c.h = io->h;
    c.acc_stream = nullptr;
    c.acc_term = nullptr;
    if constexpr (kEntryRows > 0) {
      c.entry_head = 0;
      c.pre_sum.fill(0.0);
      c.entry_roundoff.fill(0.0);
    }
#ifdef SMKOV_COUNTERS
    c.visits = {c.counts, work + work_doubles(io), c.Wt, 0};
    std::fill_n(c.visits.last, marker_doubles(c.Wt), 0.0);
#endif
    const std::size_t w = static_cast<std::size_t>(c.Wt);
    double* p = work;
    auto take = [&p](std::size_t len) {
      double* q = p;
      p += len;
      return q;
    };
    const std::size_t density_size = (2 * S - kEntryRows) * w + 2 * (S - kEntryRows);
    c.D = p;
    each(typename M::states{}, [&](auto sd, auto) {
      using SD = decltype(sd);
      constexpr int s = SD::index;
      if constexpr (by_entry<SD>) {
        c.Dp[s] = take(w);
      } else {
        c.Dp[s] = take(w + 1);
        c.Dq[s] = take(w + 1);
      }
    });
    c.mid_density = take(S * w);
    c.dh = take(E * w);
    c.tmp = take(w);
    c.tmp2 = take(w);
    c.nbuf = take(w);
    c.dbuf = take(w + 1);
    c.vbuf = take(w + 1);
    c.ncache = take(NC * w);
    c.gguard = nullptr;
    c.gpacked = nullptr;
    if (io->n_groups > 0) {
      // Fresh guards for each solve: no group row is valid yet.
      c.gguard = reinterpret_cast<scheme::RowGroupCache*>(
          take(static_cast<std::size_t>(io->n_groups) * kGroupGuardDoubles));
      std::size_t widest = 0;
      for (int i = 0; i < io->n_groups; ++i) {
        const auto outputs = static_cast<std::size_t>(io->groups[i].outputs);
        new (static_cast<void*>(c.gguard + i)) scheme::RowGroupCache{};
        widest = std::max(widest, outputs);
      }
      for (int i = 0; i < io->n_groups; ++i)
        c.gguard[i].rows = take(static_cast<std::size_t>(io->groups[i].outputs) * w);
      c.gpacked = take(widest * (w + 1));
    }
    each(typename M::states{}, [&](auto sd, auto) {
      using SD = decltype(sd);
      constexpr int s = SD::index;
      if constexpr (leads_share<s>)
        c.share[s] = take((SD::exits::size + 3) * w);
      c.static_k_A[s] = nullptr;
      c.static_k_em[s] = nullptr;
      c.static_k_ok[s] = 0;
      if constexpr (co_step_class<s>) {
        c.static_k_A[s] = take(w);
        c.static_k_em[s] = take(w);
        using FTasks = std::conditional_t<fuse_class<s, G>, class_candidate_tasks<s>, list<>>;
        bool all_k_only = true;
        int n_var = 0;
        each(typename SD::exits{}, [&](auto x, auto xi) {
          constexpr int j = decltype(xi)::value;
          if constexpr (!co_hoist_exit<s, j, G, FTasks>) {
            ++n_var;
            using Grid = typename decltype(x)::grid;
            if constexpr (!expr_tables(Grid{})) {
              all_k_only = false;
            } else {
              each_term(Grid{}, [&](auto tm, auto) {
                each_factor(tm, [&](auto f, auto) {
                  const sm_kernel_factor& fa = io->factors[decltype(f)::index];
                  if (fa.sn != 0)
                    all_k_only = false;
                });
              });
            }
          }
        });
        if (all_k_only && n_var > 0) {
          double* ak = c.static_k_A[s];
          double* ek = c.static_k_em[s];
          for (int k = 0; k < c.Wt; ++k) {
            double sum = 0.0;
            each(typename SD::exits{}, [&](auto x, auto xi) {
              constexpr int j = decltype(xi)::value;
              if constexpr (!co_hoist_exit<s, j, G, FTasks>) {
                const double raw = c.h * eval<typename decltype(x)::grid>(c, c.b, 0, k, false);
                sum += raw < 0.0 ? 0.0 : raw;
              }
            });
            ak[k] = sum;
            ek[k] = math::expm1(-sum);
          }
          c.static_k_ok[s] = 1;
        }
      }
    });
    if constexpr (kDurationRows > 0 || kScheduleRows > 0) {
      const std::size_t words = schedule_words(c.N);
      each(typename M::states{}, [&](auto sd, auto) {
        using SD = decltype(sd);
        constexpr int s = SD::index;
        if constexpr (!SD::empty && !by_entry<SD> && task_kinds<s, typename M::tasks>::duration) {
          c.duration[s] = take(2 * w);
          std::fill_n(c.duration[s], 2 * w, 0.0);
        }
        if constexpr (needs_schedule<SD>) {
          c.schedule[s] = take(words);
          std::fill_n(c.schedule[s], words, 0.0);
        }
      });
      each(typename M::tasks{}, [&](auto tk, auto ti) {
        using TK = decltype(tk);
        constexpr int i = decltype(ti)::value;
        constexpr int s = TK::state;
        using SD = state_at<s>;
        if constexpr (TK::kind == DURATION && !SD::empty && !by_entry<SD>) {
          const int* cells = io->dur_cell[i];
          for (int m = 0; m < count; ++m) {
            const int cell = cells[members[m]];
            if (cell >= 0)
              c.duration[s][cell] = 1.0;
          }
        } else if constexpr (TK::kind == SCHEDULED && TK::grid_kconst && needs_schedule<SD>) {
          const int* events = io->ev_idx[i];
          for (int m = 0; m < count; ++m) {
            const int step = events[members[m]];
            if (step >= 0) {
              double& word = c.schedule[s][step / kScheduleBits];
              word = static_cast<std::uint32_t>(word) | schedule_bit(step);
            }
          }
        }
      });
    }
    double* local_stream = take(M::n_stream);
    double* local_term = take(M::n_terminal);
    c.dur_cell_acc = nullptr;
    c.dur_trig_acc = nullptr;
    if constexpr (kDurGroupEligible) {
      c.dur_cell_acc = take(static_cast<std::size_t>(T) * w);
      c.dur_trig_acc = take(static_cast<std::size_t>(T) * c.N);
    }
    const std::size_t base_stream_len = base_stream_doubles(io);
    c.base_stream = base_stream_len > 0 ? take(base_stream_len) : nullptr;
    // Only the densities and the local accumulators start at zero. Every other
    // array is written in a step before it is read in that step (rows for the
    // active cells and the tail; row-cache slots are guarded by their (b, n, A)
    // tags), so it is not cleared per individual.
    std::fill_n(c.D, density_size, 0.0);
    std::fill(local_stream, local_stream + M::n_stream, 0.0);
    std::fill(local_term, local_term + M::n_terminal, 0.0);
    c.alike = false;
    c.later = false;
    c.dur_fast = false;
    c.sched_fast = false;
    c.task_shared.fill(0);
    if constexpr (!ScaleFast && G && T > 0)
      members_share(c);
    if constexpr (!ScaleFast && G && kDurGroupEligible) {
      if (c.dur_fast) {
        std::fill_n(c.dur_cell_acc, static_cast<std::size_t>(T) * w, 0.0);
        std::fill_n(c.dur_trig_acc, static_cast<std::size_t>(T) * c.N, 0.0);
      }
    }
    if constexpr (ScaleFast) {
      c.scale_acc.fill(0.0);
    }
    // one set of sums: an individual alone, a group alike in every cashflow,
    // or a group with shared base cashflows plus sparse scheduled events
    const bool local = !G || c.alike;
    const bool use_base_stream =
        G && M::n_stream > 0 && (c.alike || c.sched_fast) && count > 1 && c.base_stream != nullptr;
    if (local || c.sched_fast) {
      c.acc_stream = local_stream;
      c.acc_term = local_term;
    }
    for (int i = 0; i < NC; ++i) {
      c.ncache_b[i] = -1;
      c.ncache_n[i] = -1;
      c.ncache_A[i] = 0;
    }
    for (int s = 0; s < S; ++s) {
      c.PI[s] = c.PV[s] = io->init[static_cast<std::size_t>(c.b) * S + s];
      c.LS[s] = 0.0;
      c.act_hi[s] = 0;
      c.act_tail[s] = 0;
    }
    const int rec_every = io->record_every;
    const int n_stop = (!G && io->stop_step != nullptr) ? io->stop_step[c.b] : c.N;
    record<G>(c, 0);
    for (int n = 0; n < n_stop; ++n) {
      c.n = n;
#ifdef SMKOV_COUNTERS
      c.visits.step = n + 1;
#endif
      step<G, ScaleFast>(c);
      if ((n + 1) % rec_every == 0) {
        const int r = (n + 1) / rec_every;
        record<G>(c, r);
        if constexpr (M::n_stream > 0) {
          if (use_base_stream) {
            std::copy_n(local_stream, M::n_stream,
                        c.base_stream + static_cast<std::size_t>(r - 1) * M::n_stream);
            std::fill_n(local_stream, M::n_stream, 0.0);
          } else if (local) {
            for (int m = 0; m < count; ++m) {
              double* dst = io->stream +
                            (static_cast<std::size_t>(members[m]) * io->R + (r - 1)) * M::n_stream;
              std::copy_n(local_stream, M::n_stream, dst);
            }
            std::fill_n(local_stream, M::n_stream, 0.0);
          } else if (c.sched_fast) {
            for (int m = 0; m < count; ++m) {
              double* dst = io->stream +
                            (static_cast<std::size_t>(members[m]) * io->R + (r - 1)) * M::n_stream;
              each_index(
                  std::make_integer_sequence<int, M::n_stream>{}, [&](auto ji) __attribute__((
                                                                      always_inline)) {
                    constexpr int j = decltype(ji)::value;
                    dst[j] += local_stream[j];
                  });
            }
            std::fill_n(local_stream, M::n_stream, 0.0);
          }
        }
      }
    }
    if constexpr (!G) {
      if constexpr (M::n_stream > 0) {
        if ((n_stop % rec_every) != 0) {
          const int r_last = n_stop / rec_every;
          double* dst = io->stream + (static_cast<std::size_t>(c.b) * io->R + r_last) * M::n_stream;
          std::copy_n(local_stream, M::n_stream, dst);
          std::fill_n(local_stream, M::n_stream, 0.0);
        }
      }
      fill_rec_nan_individual(io, static_cast<std::size_t>(c.b), n_stop / rec_every + 1);
    }
    if constexpr (G && M::rec_mask != 0) {
      if (count > 1) {
        constexpr int kMask = M::rec_mask;
        const std::size_t TT = static_cast<std::size_t>(io->R) + 1;
        const std::size_t B = static_cast<std::size_t>(io->B);
        const std::size_t b0 = static_cast<std::size_t>(members[0]);
        each(
            typename M::states{}, [&](auto sd, auto) __attribute__((always_inline)) {
              constexpr int s = decltype(sd)::index;
              const std::size_t base_s = B * static_cast<std::size_t>(s);
              auto copy_rec = [&](double* arr) {
                const double* src = arr + TT * (b0 + base_s);
                for (int m = 1; m < c.count; ++m) {
                  std::memcpy(arr + TT * (static_cast<std::size_t>(members[m]) + base_s), src,
                              TT * sizeof(double));
                }
              };
              if constexpr ((kMask & 1) != 0)
                copy_rec(io->rec[0]);
              if constexpr ((kMask & 2) != 0)
                copy_rec(io->rec[1]);
              if constexpr ((kMask & 4) != 0)
                copy_rec(io->rec[2]);
              if constexpr ((kMask & 8) != 0)
                copy_rec(io->rec[3]);
              if constexpr ((kMask & 16) != 0) {
                const std::size_t stride = TT * B * S;
                for (int k = 0; k < c.Kr; ++k)
                  copy_rec(io->rec[4] + stride * static_cast<std::size_t>(k));
              }
            });
      }
    }
    if constexpr (G && M::n_stream > 0) {
      if (use_base_stream) {
        const std::size_t stride = static_cast<std::size_t>(io->R) * M::n_stream;
        if (c.alike) {
          for (int m = 0; m < count; ++m) {
            std::memcpy(io->stream + static_cast<std::size_t>(members[m]) * stride, c.base_stream,
                        stride * sizeof(double));
          }
        } else {
          for (int m = 0; m < count; ++m) {
            double* dst = io->stream + static_cast<std::size_t>(members[m]) * stride;
            std::transform(dst, dst + stride, c.base_stream, dst, std::plus<double>{});
          }
        }
      }
    }
    if constexpr (M::n_terminal > 0) {
      if constexpr (ScaleFast) {
        for (int m = 0; m < count; ++m) {
          const int b = members[m];
          double* te = io->terminal + static_cast<std::size_t>(b) * M::n_terminal;
          int slot = 0;
          each(
              typename M::views{}, [&](auto vw, auto) __attribute__((always_inline)) {
                using V = decltype(vw);
                double* dst = te + V::offset;
                each(
                    typename V::sources{}, [&](auto sr, auto ji) __attribute__((always_inline)) {
                      double acc = 0.0;
                      each_att(
                          sr, [&](auto a) __attribute__((always_inline)) {
                            constexpr int ai = decltype(a)::value;
                            using AT = att_at<ai>;
                            double sc = 1.0;
                            if constexpr (AT::weight::present) {
                              each_term(
                                  typename AT::weight{}, [&](auto tm,
                                                             auto) __attribute__((always_inline)) {
                                    each_factor(
                                        tm, [&](auto f, auto) __attribute__((always_inline)) {
                                          const sm_kernel_factor& g =
                                              io->factors[decltype(f)::index];
                                          if (g.sb != 0)
                                            sc *= g.p[static_cast<std::size_t>(b) * g.sb];
                                        });
                                  });
                            }
                            acc += c.scale_acc[slot++] * sc;
                          });
                      dst[decltype(ji)::value] += acc;
                    });
              });
        }
      } else {
        if (local) {
          for (int m = 0; m < count; ++m) {
            double* te = io->terminal + static_cast<std::size_t>(members[m]) * M::n_terminal;
            std::copy_n(local_term, M::n_terminal, te);
          }
        } else if constexpr (G && kSchedGroupEligible) {
          if (c.sched_fast) {
            for (int m = 0; m < count; ++m) {
              double* te = io->terminal + static_cast<std::size_t>(members[m]) * M::n_terminal;
              each_index(
                  std::make_integer_sequence<int, M::n_terminal>{}, [&](auto ji) __attribute__((
                                                                        always_inline)) {
                    constexpr int j = decltype(ji)::value;
                    te[j] += local_term[j];
                  });
            }
          }
        }
        if constexpr (G && kDurGroupEligible) {
          if (c.dur_fast) {
            for (int m = 0; m < count; ++m) {
              const int b = members[m];
              double sum = 0.0;
              each(
                  typename M::tasks{}, [&](auto tk, auto ti) __attribute__((always_inline)) {
                    using TK = decltype(tk);
                    using SD = state_at<TK::state>;
                    constexpr int i = decltype(ti)::value;
                    if constexpr (!SD::empty) {
                      const int cell = io->dur_cell[i][b];
                      if (cell >= 0 && cell < c.Kr) {
                        sum += c.dur_cell_acc[static_cast<std::size_t>(i) * w + cell];
                      }
                    }
                    if constexpr (SD::has_point) {
                      if (io->dur_trig[i] != nullptr) {
                        const int trig = io->dur_trig[i][b];
                        if (trig >= 0 && trig < c.N) {
                          sum += c.dur_trig_acc[static_cast<std::size_t>(i) * c.N + trig];
                        }
                      }
                    }
                  });
              io->terminal[static_cast<std::size_t>(b)] += sum;
            }
          }
        }
      }
    }
  }
};

}  // namespace fused
}  // namespace smkov

// A kernel built with R's default flags, in a package's src/ (sm_precompile()
// defines SMKOV_FUSED_DISPATCH), also gets an AVX2 + FMA copy chosen at
// run time. The compiler flattens the kernel into the AVX2 function, as for
// the generic solver's solve_one_avx2(). Runtime modules can target the host
// CPU directly.
// On Windows the copy needs unaligned 256-bit moves from the assembler
// (SMKOV_WIN_AVX2, see sm_package_flags()).
#if defined(SMKOV_FUSED_DISPATCH) && SM_HAVE_SIMD && defined(__GNUC__) && defined(__x86_64__) && \
    !defined(__AVX2__) && (!defined(_WIN32) || defined(SMKOV_WIN_AVX2)) &&                       \
    !defined(SMKOV_NO_DISPATCH)
#define SM_FUSED_AVX2_COPY                                                    \
  __attribute__((target("avx2,fma"), flatten)) void sm_solve_avx2(            \
      const sm_kernel_io* io, const int* members, int count, double* work) {  \
    sm_k::solve(io, members, count, work);                                    \
  }                                                                           \
  bool sm_use_avx2() {                                                        \
    static const bool yes = [] {                                              \
      __builtin_cpu_init();                                                   \
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); \
    }();                                                                      \
    return yes;                                                               \
  }
#define SM_FUSED_SOLVE(io, members, count, work) \
  (sm_use_avx2() ? sm_solve_avx2(io, members, count, work) : sm_k::solve(io, members, count, work))
#else
#define SM_FUSED_AVX2_COPY
#define SM_FUSED_SOLVE(io, members, count, work) sm_k::solve(io, members, count, work)
#endif

#ifdef SMKOV_COUNTERS
#define SM_FUSED_COUNTER_EXPORT(NAME)                                    \
  extern "C" std::size_t NAME##_counter_offset(const sm_kernel_io* io) { \
    return sm_k::counter_offset(io);                                     \
  }
#else
#define SM_FUSED_COUNTER_EXPORT(NAME)
#endif

// Export the kernel interface for model type MODEL, whose text is KEY, as the
// C functions NAME_solve, NAME_work, NAME_lanes and NAME_check (one translation unit per
// kernel: the model's names live in an anonymous namespace).
#define SM_FUSED_KERNEL_AS(NAME, KEY, ...)                                                \
  namespace {                                                                             \
  using namespace smkov::fused;                                                           \
  /* A named class, not an alias: the name of every function instantiated  */             \
  /* for the kernel then holds `sm_model` instead of the whole structure,  */             \
  /* which keeps compile time and memory linear in the number of states.   */             \
  struct sm_model : smkov::fused::model<__VA_ARGS__> {};                                  \
  using sm_k = smkov::fused::kernel<sm_model>;                                            \
  SM_FUSED_AVX2_COPY                                                                      \
  }                                                                                       \
  extern "C" int NAME##_solve(const sm_kernel_io* io, const int* members, int count, int, \
                              void* work) {                                               \
    try {                                                                                 \
      SM_FUSED_SOLVE(io, members, count, static_cast<double*>(work));                     \
    } catch (...) {                                                                       \
      return 1;                                                                           \
    }                                                                                     \
    return 0;                                                                             \
  }                                                                                       \
  extern "C" std::size_t NAME##_work(const sm_kernel_io* io) {                            \
    return sizeof(double) * sm_k::workspace(io);                                          \
  }                                                                                       \
  SM_FUSED_COUNTER_EXPORT(NAME)                                                           \
  extern "C" int NAME##_lanes(void) {                                                     \
    return sm_k::kLanes;                                                                  \
  }                                                                                       \
  extern "C" int NAME##_check(const sm_kernel_io* io) {                                   \
    if (io->abi != SM_KERNEL_ABI || io->structure == nullptr)                             \
      return 1;                                                                           \
    return std::strcmp(io->structure, KEY) == 0 ? 0 : 1;                                  \
  }

// The kernel of a module compiled at run time: sm_fused_solve, _work, _lanes, _check.
#define SM_FUSED_KERNEL(KEY, ...) SM_FUSED_KERNEL_AS(sm_fused, KEY, __VA_ARGS__)

#endif  // SMKOV_CPU_FUSED_H
