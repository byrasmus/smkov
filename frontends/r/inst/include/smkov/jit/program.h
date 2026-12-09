// smkov IR lowering for in-process row/points evaluation and JIT compilation.
//
// Lowers any smkov::ir::Graph (IR contract v2) into a flat, hoisted 3-address
// SSA program (IrProgram):
//   * prologue instructions compute duration-independent (row mode) or
//     time+duration-independent (points mode) subexpressions once in scalar
//     FP64;
//   * loop instructions compute varying subexpressions in SIMD packs with
//     peephole FMA fusion, whole-power lowering, mixed-axis dot splitting and
//     contiguous parameter-span dot/lookup/interp descriptors;
//   * linear-scan liveness assigns compact physical vector slots for both the
//     portable SIMD interpreter and the machine-code JIT.
//
// Also encodes/decodes an IrProgram pair (row + points) into finite IEEE-754
// doubles so the stateless pure-C++ sm_row_fn / sm_points_fn fallback can read
// its program directly from `par` with zero global state.

#ifndef SMKOV_JIT_PROGRAM_H
#define SMKOV_JIT_PROGRAM_H

#include <smkov/jit/program_bytecode.h>
#include <smkov/jit/lowering.h>

#endif  // SMKOV_JIT_PROGRAM_H
