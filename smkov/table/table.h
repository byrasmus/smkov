// smkov grouped 1D/2D interpolation tables (sm_table).
//
// Packs per-group knot vectors and rectangular value grids into a single flat
// double buffer evaluated in-place with zero heap allocations and zero
// language-runtime callbacks:
//   * O(1) regular-grid indexing with exact IEEE-754 boundary knot checks;
//   * amortized O(1) monotone-cursor search for irregular knots;
//   * 1D (t or d) and 2D (t, d) linear, constant (right/left continuous),
//     mixed-axis interpolation, optional per-individual time offset, and
//     clamp / zero / linear / error extrapolation;
//   * group-deduplicated tabulation (tabulate_grouped()) so portfolios with
//     many individuals sharing a few strata evaluate each unique group once.

#ifndef SMKOV_TABLE_H
#define SMKOV_TABLE_H

#include <smkov/table/eval.h>
#include <smkov/table/groups.h>

#endif  // SMKOV_TABLE_H
