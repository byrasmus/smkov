// Compile-time model descriptions and traversal for fused kernels.

#ifndef SMKOV_DETAIL_FUSED_MODEL_H
#define SMKOV_DETAIL_FUSED_MODEL_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <tuple>
#include <type_traits>
#include <utility>

#include <smkov/cpu/kernel.h>
#include <smkov/model/cashflow_kind.h>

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

#endif  // SMKOV_DETAIL_FUSED_MODEL_H
