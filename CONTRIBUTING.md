# Contributing to smkov

Thank you for your interest in contributing to **smkov**. This guide defines
the repository layout, user-experience principles, language code standards
(readability, formatting, and zero-overhead performance), and testing standard.

## 1. Ways to contribute

- **Questions and bug reports:** Use [GitHub Issues](https://github.com/byrasmus/smkov/issues).
  For a bug, include a minimal reproducible example (reprex),
  your Python, R, or compiler version, and the expected vs. actual result.
- **Documentation & examples:** Clarifications, vignettes, and worked
  multi-state examples (biostatistics, health economics, insurance,
  reliability, credit/LTV) are always welcome.
- **Features & performance work:** Open an issue first for substantial changes
  so we can agree on the API contract, numerical tolerance, and placement
  across the native layers and language bindings.

Use a branch and a pull request for changes. See the [release process](docs/releasing.md)
for review, required checks, and tagging.

## 2. Repository layout

`smkov` has **one shared C++17 engine**, an R package, a Python package, and an
optional C ABI shared library.

| Path | Role |
|---|---|
| `smkov/` | Header-only C++17 engine organized in flat topic folders (`base/`, `model/`, `cpu/`, `ir/`, `jit/`, `module/`, `table/`, `xgboost/`, `gpu/`, `glm/`, `solve/`) plus the `smkov/smkov.h` umbrella header and `smkov` CMake target. |
| `frontends/c/` | Optional versioned C ABI shared library (`smkov_c`, `<smkov/c_api.h>`), C examples, and C agent skill. |
| `frontends/cpp/` | C++ quickstarts, standalone examples, engine README, and C++ agent skill. |
| `frontends/r/` | Standalone CRAN package with R APIs, thin native adapters, and package tests. |
| `frontends/python/` | Python package that runs JAX multi-state models on the engine, with its extension module and tests. |
| `tests/` | Native contract tests, layer checks, cross-language integration checks, and documentation rendering. |
| `benchmarks/` | Runner, scenarios, and evidence for the README benchmark. |
| `docs/` | Public mathematical method ([`docs/method.md`](docs/method.md)) and architecture ([`docs/architecture.md`](docs/architecture.md)). |

The R package owns the R API, `data.frame` and S3 types, plotting, and
user-facing errors. It evaluates R functions and traces them into
`smkov::ir`, adapts buffer views, manages R object lifetimes and interrupts,
and handles CRAN packaging and `sm_precompile()`. Put reusable code in the
native layer that owns its contract. See the [dependency rules](docs/architecture.md#4-dependency-direction).

The Python package owns the JACT adapter, JAX expression translation,
Python data conversion and wheel assembly. Validate the package from its
source archive and test the installed wheel against reference results.
The [release guide](docs/releasing.md#python-distribution) gives the commands.
Each interface has an [agent skill and shared example](README.md#choose-your-interface).

The R package ships a byte-identical copy of `smkov/` under
`frontends/r/inst/include/smkov/` for CRAN source builds. Edit each header
under `smkov/`. Synchronize the mirror after every header change.

```sh
Rscript frontends/r/tools/sync-core.R
```

CI runs `Rscript frontends/r/tools/sync-core.R --check` and fails on drift.

## 3. User experience and API design

- **Safe, fast defaults out of the box:** Common workflows should work without
  manual tuning (`device = "auto"`, automatic axis splitting, transparent CPU
  fallback when no GPU or C++ toolchain is available).
- **One obvious entry point per job:** Keep public APIs small, orthogonal, and
  consistent across languages (`horizon`, `steps_per_unit`, `data`,
  `cashflows`, `outputs`, `duration_limits`).
- **Actionable errors:** User-facing errors (in R via `sm_abort()`, in C++ via
  `smkov::error`) must state **what** went wrong, **where** (argument, state,
  or transition name), and **how** to fix it. Unreachable internal bugs start
  with `"internal: ..."`.
- **Clean changes, no dead paths:** Remove replaced internal code paths, unused
  helpers, and temporary instrumentation in the same change.

## 4. Code standard: readability and performance

Readability and maximum speed are complementary: clear names, `constexpr`
constants, flat control flow, early returns, and clean formatting cost **zero
nanoseconds** at run time.

### Hard rules: one implementation, measured speed

These rules are not preferences. A change that breaks one is not finished. The
only exception is a concrete technical reason, stated in the commit message and
at the code.

**Shared code**

1. **One concept, one implementation.** A second copy of an algorithm, formula,
   loop, buffer layout, tolerance or enum value is a defect, whatever its
   language or backend. Search for the existing implementation before you write
   one, and extend it.
2. **Make the difference a parameter.** When two pieces of code differ only in
   where a value comes from, whether a result is stored, a guard, a lane width
   or a launch mode, write one template over that difference: an accessor, a
   `bool` template flag with `if constexpr`, a pack type, or a `coop` flag in an
   emitter. Never keep two hand-synchronised copies.
3. **Use the smallest abstraction that removes the copy:** a function before a
   class, a lambda before a function object, a template parameter before a
   policy hierarchy. A helper earns its name by having two callers or by naming
   a real concept. Hot paths have no virtual calls, `std::function`, type
   erasure or callbacks through pointers.
4. **Generated code is code.** Emitted C++, OpenCL and machine code come from
   shared emitter functions with meaningful names. They are never assembled
   from string blocks copied per backend or per mode.

**Speed**

5. **Choose the data layout first, then write the loop.** Use SoA, contiguous
   rows, explicit strides and aligned per-thread workspaces. Hoist every
   invariant (row pointers, offsets, scalar products, dispatch decisions) out
   of the innermost loop into a plan computed once.
6. **Do no work that no output needs.** States, factors, rows and outputs that
   nothing reads are not computed. Inner loops have no allocation, lock,
   exception, call through a pointer or branch on a loop-invariant value.
7. **Measure, or it is not a speed-up.** Every hot-path change gets a paired
   before/after timing on identical input, with elementwise parity, on CPU and
   on GPU where it applies. Time compilation, the first call and warm calls
   separately. Keep a change only with a documented gain, and put the numbers
   in the commit message.
8. **Prove a refactor neutral.** A refactor must produce byte-identical
   generated output (machine code or kernel source, up to whitespace) or
   bit-identical numerical output, and a paired timing within noise. If you
   cannot show either, it is a behaviour change and is reviewed as one.
9. **Treat code generation as fragile.** Lambda captures, pass-by-value versus
   reference, `__restrict__` and inlining can move a hot loop by several
   percent. Where such a choice was measured, say so at the code, naming the
   compiler and the workload.
10. **Reuse structure, never results.** Plans, layouts, compiled code and
    hardware calibration may be cached. Numbers from one solve are never
    reused in another.

**Readable code**

11. **Validate at the boundary and trust the inside.** Check dimensions,
    strides, lengths, `NA`/`NaN`/`Inf`, pointers and allocation overflow once,
    before the hot loop. Inside, check nothing twice.
12. **Keep functions short and flat.** Aim for at most about 60 lines, three
    levels of nesting and one level of abstraction per function, with early
    returns. A function that needs a comment above every block is several
    functions.
13. **Name the meaning.** Names give units, axes and roles. Limits and
    thresholds are named constants (`kPolyMax`, `kBlockSize`). Single-letter
    names are reserved for the declared axis legend of a mathematical loop.
14. **Code says what, comments say why.** Comments record invariants, numerical
    reasons, layouts, hardware assumptions and measured choices. A comment that
    restates syntax, describes removed code or tells history is deleted.
15. **Delete what a change replaces, in the same change:** old paths, unused
    helpers, options, compatibility layers, commented-out code and temporary
    instrumentation. No `_v2`, no "legacy".
16. **One file, one responsibility.** Split a file when a reader must jump
    between unrelated concerns. There are no catch-all `misc` or `helpers`
    files.

**Review red flags.** Each of these means the change is not ready:

- a loop, constant or formula that also exists elsewhere;
- two functions that differ in one line or one value;
- the same `if (mode == ...)` switch in more than one place;
- a speed claim without a paired measurement;
- a refactor without a byte- or bit-identical oracle;
- a helper with one call site that names no concept.

### Shared principles across languages

- Write all code, comments, error messages, and documentation in English.

### R (`frontends/r/R/`, `frontends/r/tests/`)

`frontends/r/` follows the [Tidyverse Style Guide](https://style.tidyverse.org/),
enforced by [`frontends/r/air.toml`](frontends/r/air.toml) and [`frontends/r/.lintr`](frontends/r/.lintr). Run
`air format .` and `lintr::lint_package()` from `frontends/r/`. Vignette chunks follow
the same layout. air owns comma spacing (it writes `x[,, j]`), so lintr's
comma linter is off.

- **Formatting:** 2-space block indentation, max 100 columns, `<-` for
  assignment (`=` only for named arguments), spaces around operators and after
  commas. Indent wrapped calls by 2 spaces (one argument per line); never align
  continuations to opening parentheses. Always wrap `if` / `for` bodies in
  `{ ... }` on their own lines, with blank lines between logical phases.
- **Naming:** `snake_case`. Follow family prefixes for related exports (`sm_`,
  `cf_`, `view_`, `prob_`, `ss_`, `initial_`). Internal C++ exports use
  `.sm_*`; helpers use `verb_object()` (`build_plan()`, `validate_rates()`).
- **File & function size:** Aim for 200–600 lines per file and ≤60–80 lines per
  function. Split files past ~600 lines along natural responsibilities.
- **Zero-bloat R performance:**
  - Use `sprintf()` for fixed-format keys/strings; `paste0()` for simple
    concatenation.
  - Prefer `anyNA(x)` over `any(is.na(x))` and `anyDuplicated(x) > 0L` over
    `any(duplicated(x))` to avoid temporary logical vectors.
  - Use `vapply()` with explicit prototypes when output type/length is known;
    hoist `match()` out of loops; avoid repeated R-level bookkeeping per leaf.
  - Keep package dependencies minimal (`Rcpp`, `graphics`, `stats`) and global
    state limited to `.sm_env` (compiled modules only, never numerical results).
- **Example of expected R style:**

```r
validate_rates <- function(rates) {
  if (!is.numeric(rates) || !is.null(dim(rates))) {
    sm_abort("`rates` must be a numeric vector.")
  }
  if (any(!is.finite(rates) | rates < 0)) {
    sm_abort("`rates` must contain finite, non-negative values.")
  }

  invisible(rates)
}
```

### Python (`frontends/python/`)

Python follows PEP 8 with 4 spaces and at most 100 columns, and the public API has type
annotations. `ruff` formats and checks it with the settings in `pyproject.toml`. Use the
objects and names of the modelling library for models, and NumPy arrays for results.
Numerics, planning and caches belong in the native layers, as for R. A function that
cannot be translated exactly must raise `UnsupportedFunctionError`, never return an
approximation.

### C++17 (native layers, `frontends/r/src/` and `frontends/python/native/`)

C++ formatting is configured in [`.clang-format`](.clang-format) (Google-based,
2 spaces, 100 columns, left-aligned pointers). Format with clang-format 18:
later releases lay out lambdas with attributes differently and would reformat
the fused kernel.

- **Formatting:** 2-space indentation, max 100 columns, `{` on the same line,
  `const double* ptr` (pointer/reference attached to type), **one variable
  declaration per line**, clear section dividers (`// ---- section ----`).
- **Naming:**
  - `PascalCase` for public types/structs (`ModelSpec`, `Solver`, `Inputs`).
  - `snake_case` for functions, variables, namespaces (`smkov`, `smkov::simd`,
    `smkov::math`), and internal helper structs.
  - `kPascalCase` for `constexpr` constants (`kPolyMax`, `kWarpSize`).
  - `SM_*` / `SMKOV_*` for macros (prefer `constexpr` and `inline`).
  - Give struct fields and API parameters descriptive names
    (`stride_individual`, `cell_count`). Reserve single-letter axis names (`b`,
    `n`, `k`, `s`, `t`, `d`, `h`) for local variables inside mathematical loops,
    with a one-line axis legend at the top of the function. The same holds for
    compile-time loop indices and model sizes in template code
    (`constexpr int j = ...`, `B`, `S`, `N`, `W`).
  - Compile-time traits keep standard-library names: members read as
    `T::member` (`value`, `size`, `index`) and predicates written as variable
    templates (`follows<s>`, like `std::is_same_v`) are `snake_case`.
  - In GPU code, prefix memory spaces to prevent host/device confusion:
    `d_` (device), `h_` (pinned host), `s_` (shared/local), `*_kernel` (kernels).
- **Modularity & zero-overhead header layout:**
  - Organize engine headers at most two levels deep under `smkov/<topic>/<file>.h`
    with one cohesive concept per file (no `include/` or `detail/` subdirectories,
    no facade wrappers, and no arbitrary line limit).
  - Use `<smkov/<topic>/<file>.h>` angle-bracket includes and respect the acyclic
    topic dependency order enforced by `tests/release/check-layers.R`.
  - Never split a hot SIMD/GPU inner loop across separate `.cpp` translation
    units if it breaks `SM_INLINE` or introduces call overhead.
- **Hot-path performance & safety:**
  - Compile cleanly with `-std=c++17 -Wall -Wextra -pedantic`.
  - No raw `new`/`delete` (use RAII / `std::vector`), no heap allocations in hot
    loops, no undefined behavior, no type-punning without `std::memcpy`, and no
    false sharing (per-thread workspaces aligned to cache lines).
  - Mark SIMD/kernel helpers `SM_INLINE`, pass SIMD packs by `const&`, use
    `__restrict__` on non-overlapping outputs, prefer branchless `select()`,
    SoA layout, and short dependency chains (Estrin over deep Horner).
  - Never invoke R API calls inside OpenMP regions; never let exceptions cross
    OpenMP or `extern "C"` boundaries.
  - Preserve strict IEEE-754 float64 semantics (`NaN`, `±Inf`, `-0.0`); never
    enable `-ffast-math`.
  - **Cross-platform portability:** Every change must build and pass on
    Windows, Linux, and macOS (both x86-64 and ARM64 / Apple Silicon), with
    `-DSMKOV_NO_DISPATCH` and without requiring OpenMP or a build-time GPU SDK.
  - **Equal CPU and GPU citizenship:** CPU and OpenCL GPU are equally important
    for both correctness and performance. Evaluate every new feature, numerical
    rule, and performance change for both CPU and GPU (IR lowering, kernel
    layout, planner crossover, float64 parity, and transparent fallback).
- **Example of expected C++17 style:**

```cpp
// Caller validates that both arrays hold cell_count finite entries.
SM_INLINE double weighted_mass(const double* __restrict__ density,
                               const double* __restrict__ weights,
                               std::size_t cell_count) {
  double total = 0.0;
  for (std::size_t cell = 0; cell < cell_count; ++cell) {
    total += density[cell] * weights[cell];
  }
  return total;
}
```

## 5. Testing standard — every test must earn its place

Tests are production code, not a dumping ground. **Every test must justify why
it exists — if it cannot defend its value, delete or merge it.**

- **One clear reason per test:** Each test must guard a concrete public contract
  or real regression, with a descriptive name (e.g.
  `scheduled payments occur only on the specified date`). Delete duplicate
  tests, tautologies that test themselves, trivial wrapper checks, and tests
  that lock internal call patterns without a user contract.
- **Test at the smallest layer that catches the bug:**
  - Shared contracts → the owning layer in `tests/`. Cross-layer checks go in `tests/integration/`.
  - File exchange between frontends → [cross-language integration tests](tests/integration/cross_language/README.md).
    Drive the public examples with trained model artifacts and compare with an independent oracle.
  - Documented user behavior → public API of the relevant frontend.
  - Internal tests → *only* for invariants invisible in the final result (ABI
    safety, IR layout, cache reuse, work counters).
  - Expensive package-building / toolchain integration → guarded slow test tier.
- **Independent truth first:** Choose the reference before implementing:
  - Closed-form formula or slow independent oracle (`helper-oracle.R`) for
    numerics.
  - Golden snapshots for whole-contract stability (update a golden *only* after
    explaining and independently verifying an intentional change).
  - Cross-path parity in `test-engine.R` for every new solver path, kernel, or
    backend (generic vs. fused, SIMD vs. scalar, R vs. compiled, 1 vs. many
    threads, batching, duration limits, CPU vs. OpenCL GPU).
- **Check elementwise, not just totals:** Compare aligned arrays element by
  element with an explicit, justified tolerance (e.g. `1e-12` relative across
  exact paths). A scalar sum alone can hide cancelling errors.
- **Cover real boundaries and error contracts:** Single individual, single step,
  empty/absorbing states, duration cutoff on a grid point, partial trailing SIMD
  lane, `NA`/`NaN`/`Inf` rejection, wrong function return type/length.
- **Write a failing regression test before fixing a bug.** [Checks against silent
  errors](AGENTS.md#checks-against-silent-errors) lists where wrong numbers have
  come from and the checks that find them.
- **Fast, deterministic, machine-independent:** Fixed seeds, small fixtures,
  no assumptions about CPU cores/ISA/OS, max 2 threads on CRAN, skip compiler
  tests when no toolchain is present, and write only inside temporary
  directories.

## 6. Verification before opening a PR

For a rewrite or a change that spans runtime layers, follow the
[large-change workflow](docs/large-changes.md) from the baseline through review.

Run the checks for the batch of changes locally before pushing or requesting
review. Keep related fixes together so that each verified revision needs
one round of CI. See the [CI and release process](docs/releasing.md) for when
to request the extended GitHub checks. Run `actionlint` from the repository
root when changing Actions workflows.

### Documentation checks

From the repository root, install the current R package and make Quarto and
Pandoc available. Then run:

```sh
Rscript --vanilla tests/docs/render.R
```

Run this check before pushing. It executes the R quickstarts and the
installed R skill's example. It renders every tracked
or unignored `.qmd` and `.Rmd` in temporary directories and checks for
visible results. Vignettes assert
model properties such as mass conservation, fitted rates, or totals.
The benchmark notebook runs the installed package and must show both
fitting and projection timings. It checks CPU/GPU agreement when a usable
OpenCL float64 GPU is present. Timing values are output, so hardware
variation does not determine test success.

Use `--workers=1` for serial diagnosis, `--kind=quarto` or
`--kind=rmarkdown` to render just one format, or `--compile` to exercise
runtime C++ examples. Set `SMKOV_QUARTO` if Quarto is outside `PATH`.
R CMD check also runs the vignette assertions when it builds them.

Update the [relevant frontend skill](README.md#choose-your-interface) when
public workflows, options, or documentation paths change. The R documentation
check verifies the installed skill, its guide routes, and its example. The
Python distribution check verifies the installed skill and runs a bundled
example against the installed extension.

Keep the README examples runnable in the documented environment. When
changing the R fit-and-project example, regenerate its figure from the actual output.

```sh
Rscript --vanilla tests/docs/readmes.R --figure .github/assets/smkov-quickstart-output.png
```

### Package and native checks

1. **Core C++ examples (no R required):**
   ```sh
   cmake -S . -B build-cpp -DSMKOV_BUILD_C_API=ON
   cmake --build build-cpp
   ctest --test-dir build-cpp --output-on-failure
   ```
2. **Core header mirror check:**
   ```sh
   Rscript frontends/r/tools/sync-core.R --check
   ```
3. **Formatting & docs:** Run `air format frontends/r/` and `clang-format` on touched files;
   run `roxygen2::roxygenise("frontends/r")` and `Rcpp::compileAttributes("frontends/r")` when
   relevant; update `frontends/r/NEWS.md` for user-visible changes in R.
4. **R package tests & CRAN check:**
   ```sh
   R CMD INSTALL frontends/r
   Rscript -e "testthat::test_local('frontends/r')"
   R CMD build frontends/r && R CMD check --as-cran smkov_*.tar.gz
   ```
5. **Python package:**
   ```sh
   pip install --editable "frontends/python[test]"
   pytest frontends/python
   ruff format --check frontends/python && ruff check frontends/python
   ```
   For packaging changes, also run the [installed wheel checks](docs/releasing.md#python-distribution).
6. **Published timings:** Refresh the [paired benchmark](docs/benchmark.md)
   after changes that could affect a workload shown in the README. Run
   `Rscript --vanilla benchmarks/benchmark.R --check` to verify the evidence and table.

## Code of conduct

By participating in this project, you agree to abide by the
[Code of Conduct](CODE_OF_CONDUCT.md).
