// In-process x86-64 AVX2+FMA machine-code JIT for smkov::jit::IrProgram.
//
// Emits standalone sm_row_fn and sm_points_fn native functions directly in
// memory (W^X: allocated RW, switched to RX before execution; returns empty on
// failure so callers fall back to the portable SIMD evaluator).
//
// Supports both Windows x64 and System V AMD64 calling conventions. Transcendental
// operations and table lookups call the host binary's AVX2+FMA C-ABI helpers in
// eval.h via pointer arguments, avoiding cross-ABI YMM call differences.

#ifndef SMKOV_JIT_X86_64_H
#define SMKOV_JIT_X86_64_H

#include <smkov/jit/x86_64_emit.h>

#endif  // SMKOV_JIT_X86_64_H
