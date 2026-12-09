// smkov plugin interface.
//
// Put compiled intensities or payments in your own package and hand them to
// smkov with sm_native(). They are compiled once, when your package is
// installed. A complete example package ships with smkov:
//   system.file("examples", "disabilityhazards", package = "smkov")
//
// 1. DESCRIPTION:  LinkingTo: Rcpp, smkov   Imports: Rcpp, smkov
// 2. src/*.cpp (typed interface, checked by the compiler):
//
//   #include <Rcpp.h>
//   #include <smkov_plugin.h>
//
//   using In = smkov::Inputs<1, 2>;   // 1 data column, 2 parameters
//
//   // out[k] = value at clock time t and duration d[k], k = 0 .. n - 1.
//   void my_mortality(double t, const double* d, int n, const In& in, double* out) {
//     const double base = in.par<0>() * smkov::exp(in.par<1>() * (in.x<0>() + t));
//     for (int k = 0; k < n; ++k) out[k] = base * (1.0 + 0.5 * smkov::exp(-d[k]));
//   }
//
//   // [[Rcpp::export]]
//   SEXP my_mortality_pointer() {
//     return smkov::sm_pointer<1, 2, &my_mortality>("age", "a", "b");
//   }
//
// 3. R: sm_native(my_mortality_pointer())   # names come from the pointer
//
// Safety: the pointer carries a magic number, the interface version and the
// declared numbers of data columns and parameters. smkov rejects
// pointers from other sources or versions, mismatching declarations, and
// functions that return NaN when probed before the solve.

#ifndef SMKOV_PLUGIN_H
#define SMKOV_PLUGIN_H

// The row-function interface itself (Inputs, SM_POINT_FUNCTION, SIMD
// evaluation, CPU dispatch) is the language-neutral smkov/plugin.h; this
// header adds the R external pointers that carry the functions into R.

#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif
#include <R_ext/Rdynload.h>
#include <Rinternals.h>

#include <smkov/cpu/plugin.h>

namespace smkov {

// R keeps native functions as DL_FUNC. Convert through void (*)(), the one
// function type that -Wcast-function-type accepts to and from any other; the
// address is unchanged, and the caller restores the exact type before a call.
template <class Fn>
inline DL_FUNC sm_dl_func(Fn* fn) {
  return reinterpret_cast<DL_FUNC>(reinterpret_cast<void (*)()>(fn));
}

template <class Fn>
inline Fn sm_from_dl_func(DL_FUNC fn) {
  return reinterpret_cast<Fn>(reinterpret_cast<void (*)()>(fn));
}

// Wrap a row function for smkov::sm_native(). `n_data` and `n_params`
// are the numbers of data columns (x) and parameter values (par) the function
// reads; smkov checks them against the R declaration.
inline SEXP sm_row_pointer(sm_row_fn fn, int n_data, int n_params) {
  SEXP tag = PROTECT(Rf_allocVector(INTSXP, 4));
  INTEGER(tag)[0] = kPluginMagic;
  INTEGER(tag)[1] = kPluginAbi;
  INTEGER(tag)[2] = n_data;
  INTEGER(tag)[3] = n_params;
  SEXP ptr = PROTECT(R_MakeExternalPtrFn(sm_dl_func(fn), tag, R_NilValue));
  UNPROTECT(2);
  return ptr;
}

// ---------------------------------------------------------------------------
// Typed interface (recommended): sizes are part of the type and checked at
// compile time.
//
//   using In = smkov::Inputs<1, 3>;          // 1 data column, 3 parameters
//   void mortality(double t, const double* d, int n, const In& in, double* out) {
//     const double age = in.x<0>();                // in.x<1>() would not compile
//     const double a = in.par<0>();                // in.par<3>() would not compile
//     ...
//   }
//   // [[Rcpp::export]]
//   SEXP mortality_pointer() {
//     return smkov::sm_pointer<1, 3, &mortality>("age", "a", "b", "c");
//   }
//
// A function whose signature does not match Inputs<N_DATA, N_PARAMS> is
// rejected by the compiler, so the package fails to install instead of
// producing wrong numbers.
// ---------------------------------------------------------------------------

// Pointer for sm_native(); the declared sizes come from the type. Optionally
// name the data columns and parameters (data columns first); the compiler
// checks that exactly N_DATA + N_PARAMS names are given, and sm_native() then
// takes the names from the pointer, so they are written in one place only.
template <int N_DATA, int N_PARAMS, typed_row_fn<N_DATA, N_PARAMS> F, typename... Names>
inline SEXP sm_pointer(Names... names) {
  static_assert(sizeof...(Names) == 0 || sizeof...(Names) == N_DATA + N_PARAMS,
                "smkov: give one name per data column and per parameter "
                "(data columns first), or no names at all");
  static_assert((std::is_convertible<Names, const char*>::value && ...),
                "smkov: names must be string literals");
  SEXP ptr =
      PROTECT(sm_row_pointer(&detail::typed_trampoline<N_DATA, N_PARAMS, F>, N_DATA, N_PARAMS));
  if (sizeof...(Names) > 0) {
    const char* given[sizeof...(Names) + 1] = {names..., nullptr};
    SEXP nm = PROTECT(Rf_allocVector(STRSXP, sizeof...(Names)));
    for (R_xlen_t i = 0; i < static_cast<R_xlen_t>(sizeof...(Names)); ++i) {
      SET_STRING_ELT(nm, i, Rf_mkChar(given[i]));
    }
    R_SetExternalPtrProtected(ptr, nm);
    UNPROTECT(1);
  }
  UNPROTECT(1);
  return ptr;
}

// ---------------------------------------------------------------------------
// Point interface (fastest and simplest): write the value at ONE point
// (t, d) as a function template over the number type `real`, and let
// smkov evaluate it for several durations at a time with SIMD.
//
//   // 1 data column (age), 3 parameters (a, b, c); the body sees `t`, `d`
//   // (both of type `real`) and `in`.
//   SM_POINT_FUNCTION(disabled_mortality, 1, 3) {
//     SM_USING_MATH;                             // fast exp, log, tanh, ...
//     const double level = in.par<0>() * exp(in.par<1>() * (in.x<0>() - 20.0));
//     return level * exp(in.par<1>() * t) * (1.0 + in.par<2>() * exp(-d));
//   }
//
//   // [[Rcpp::export]]
//   SEXP disabled_mortality_pointer() {
//     return smkov::sm_point<disabled_mortality>("age", "a", "b", "c");
//   }
//
// The rules for the body are in smkov/plugin.h.
// ---------------------------------------------------------------------------

namespace detail {

inline void set_pointer_names(SEXP ptr, const char* const* given, R_xlen_t n) {
  SEXP nm = PROTECT(Rf_allocVector(STRSXP, n));
  for (R_xlen_t i = 0; i < n; ++i)
    SET_STRING_ELT(nm, i, Rf_mkChar(given[i]));
  R_SetExternalPtrProtected(ptr, nm);
  UNPROTECT(1);
}

}  // namespace detail

// Pointer for sm_native() from a point function object `F` (see above).
// `F::In` is smkov::Inputs<N_DATA, N_PARAMS>; optionally give one name
// per data column and parameter (data columns first).
template <class F, typename... Names>
inline SEXP sm_point(Names... names) {
  static_assert(sizeof...(Names) == 0 || sizeof...(Names) == F::In::n_data + F::In::n_params,
                "smkov: give one name per data column and per parameter "
                "(data columns first), or no names at all");
  static_assert((std::is_convertible<Names, const char*>::value && ...),
                "smkov: names must be string literals");
  const point_fns fns = point_functions<F>();
  SEXP ptr = PROTECT(sm_row_pointer(fns.row, F::In::n_data, F::In::n_params));
  // the companion for (t, d) point lists travels as an attribute
  SEXP pp = PROTECT(R_MakeExternalPtrFn(sm_dl_func(fns.points), R_NilValue, R_NilValue));
  Rf_setAttrib(ptr, Rf_install("sm_points"), pp);
  UNPROTECT(1);
  if (const char* src = detail::point_source_of<F>::value()) {
    SEXP s = PROTECT(Rf_mkString(src));
    Rf_setAttrib(ptr, Rf_install("sm_source"), s);
    UNPROTECT(1);
  }
  if (sizeof...(Names) > 0) {
    const char* given[sizeof...(Names) + 1] = {names..., nullptr};
    detail::set_pointer_names(ptr, given, static_cast<R_xlen_t>(sizeof...(Names)));
  }
  UNPROTECT(1);
  return ptr;
}

}  // namespace smkov

#endif  // SMKOV_PLUGIN_H
