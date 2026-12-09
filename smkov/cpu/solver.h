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

#ifndef SMKOV_SOLVER_H
#define SMKOV_SOLVER_H

#include <smkov/cpu/solver_results.h>

#endif  // SMKOV_SOLVER_H
