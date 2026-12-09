// smkov IR: the intermediate representation of an intensity, payment or
// weight, and the passes over it.
//
// A function is a graph of nodes. Each node has an operation, ordered
// arguments (ids of earlier nodes), a number for `const` and a name for
// leaves (`t`, `d`, a data column, `name[i]` for element i of a parameter
// vector) and for `ext` numbers read from a function's environment
// (`name[i]`). Nodes are hash-consed: the same operation on the same
// arguments is one node. The operations and their meaning are the IR
// contract (version kIrVersion): + - * / ^ %% %/% neg not & | < <= > >= ==
// != ifelse pmin pmax min max sum prod dot exp expm1 log log1p sqrt sin cos
// tanh abs floor ceiling trunc sm_lookup sm_interp.
//
// A binding builds a Graph however it likes (the R package traces R
// functions into one; a C++ program can add nodes directly) and then uses
// the passes: the text form and its key, axis sets, the split into a sum of
// products by axes, the cuts into smaller tables and staged rows, and the C++
// source of a compiled row function (to_cpp(), lower()). The source uses the
// helpers of smkov/r_ops.h and is compiled with smkov/plugin.h.
//
// Node ids are zero-based here. The text form and the emitted C++ number
// nodes from one, as the R package always has, so that keys and generated
// sources do not depend on the binding. No language runtime is included.

#ifndef SMKOV_IR_H
#define SMKOV_IR_H

#include <smkov/ir/lowering.h>

#endif  // SMKOV_IR_H
