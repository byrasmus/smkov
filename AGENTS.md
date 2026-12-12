# Working on smkov

Follow [CONTRIBUTING.md](CONTRIBUTING.md) for layer boundaries, numerical
parity, formatting, and testing. [The release process](docs/releasing.md)
defines the Git workflow for people and agents.

- Work from the public repository's `main` on a named branch. Sync with
  `origin/main` before opening a pull request. Never push directly to
  `main` or change protection rules to get a pull request merged.
- Agents may merge the maintainer's own pull requests when they judge that the
  change adds value and breaks nothing. Every check must be green on the commit
  that is merged. Use squash merge, so a pull request adds one commit to `main`.
- Never merge a pull request from another contributor, or enable auto-merge on
  it, before the maintainer (`byrasmus`) has approved the merge.
- Add a regression test for bug fixes. Use the smallest relevant native or
  frontend contract test while developing. Run the required checks before requesting
  review. Attach exact commands, results, and any unverified platforms.
- Keep shared algorithms in their owning native layer. Sync the R header
  mirror with `Rscript frontends/r/tools/sync-core.R`. For hot-path changes,
  measure against the base on identical inputs and check numerical parity.
- Update executable examples, help pages, and the relevant frontend skill with
  public behavior changes. Add user-visible changes under
  `# smkov (development version)` in the NEWS of each frontend whose users
  notice them: `frontends/r/NEWS.md` for R and `frontends/python/NEWS.md` for
  Python. A frontend's NEWS describes only that frontend and the shared engine,
  with its own API names. A change to the engine goes in every frontend's NEWS
  that it reaches.
- Use a separate reviewer agent for release pull requests. Give it the diff
  and evidence, ask for findings against the release checklist, and record
  its verdict in the pull request. Do not review your own work or post
  a GitHub approval on behalf of the reviewer.
- Bump the common project and shipping frontend versions together in a
  release pull request, finalize NEWS, and verify the tag. Publish only
  from the merged, verified commit.

## Large changes

Follow the [large-change workflow](docs/large-changes.md) for rewrites, changes
across runtime layers, and changes to shared numerical or execution behavior.
Pin a baseline, write down the contracts and evidence needed, and exercise the
riskiest path before replacing it. Keep intermediate commits testable. Before
review, compare the exact candidate with the baseline and an independent
reference, verify the paths that ran, and publish the evidence in the pull
request. Measure the baseline and candidate on identical inputs whenever a
change can affect performance. Include the relevant
[stress cases](docs/large-changes.md#stress-cases), especially large state
spaces and numerically difficult GLM designs when those paths change.

## Equal frontends on one engine

All frontends are equally important. R, Python, C++ and C are equal: none is the main
frontend, and none is a port that may lag behind another. Each gets the same care for
features, speed, error messages, examples, documentation and tests.

- **Same functionality is required.** A feature is finished when every frontend supports the
  same user workflow through its public API, with the usual names, types and libraries of its
  language. This includes behavior provided by a frontend's dependencies. If one frontend has
  to wait, add the gap and the reason to the [coverage table](docs/architecture.md#frontend-coverage)
  in the same change. Close a gap before you add a feature that makes it wider.
- **Independent packages.** Each frontend builds, installs, and runs with its own
  runtime and dependencies. Use the idioms and types of each language. Share algorithms
  through the native engine and exchange fitted models through documented file formats.
  R and Python fit and project models with their own public APIs and dependencies.
  Frontends may read each other's exchange artifacts without loading the producing runtime.
  Keep frontend documentation and skills focused on their own APIs. Document other
  runtimes where users exchange artifacts, and keep comparisons in shared project docs.
- **Native to its language.** Every frontend's API and code read as if the language's best
  libraries had written them, never as a port of another frontend. Python accepts formulas and
  Polars tables, returns dataclasses, NumPy arrays and Polars tables where appropriate, and has
  typed keyword arguments. R has formulas, data frames, S3 methods and `print()`/`summary()`.
  C++ has RAII types and the standard library; C has an explicit, versioned ABI. Reach
  the same functionality through each language's own idioms, and review a new API against
  the most used libraries of that language before it lands. An API that is correct but
  awkward in its language is unfinished.
- **Same documentation.** Every frontend's documentation is as complete and as polished
  as the best one: a getting-started guide, task guides with executed examples and their
  output, a reference grouped by topic with every public function, argument, return value
  and error, and the changes of each version. A guide added for one frontend gets its
  counterpart in the others, or the coverage table names the gap.
- **One skill per frontend.** Maintain a distinct `SKILL.md` for R, Python,
  C++ and C with that frontend's APIs, executable examples and diagnostics.
  Link all four from the project README. Ship the R and Python skills in
  their packages and verify their runnable examples against installed artifacts.
- **Portable fitted models.** Train a supported model once and load it in every frontend with
  the same input schema and numeric behavior. Share the format, native reader and evaluator.
  Reuse a stable standard format when it preserves the fit, as XGBoost model JSON does. Test
  exchange in both directions for frontends that train models and measure imported models on
  every supported backend.
- **Cross-language integration.** Keep producer-to-consumer contracts in
  `tests/integration/cross_language/`. Exercise the public examples with files produced by
  real training runs. Compare imported predictions with the training library and projections
  with an independent oracle. Extend this check when adding an exchange format or a supported
  model family, and test that an incompatible file is rejected by every reader.
- **One way to run a function.** A frontend translates the functions of its language to a
  `smkov::ir::Graph` and hands it to the runtime with its data and parameters.
  `smkov/` (`smkov/ir/`, `smkov/jit/`, `smkov/module/`, `smkov/gpu/`) owns the passes,
  the machine code, the bytecode, the OpenCL source and their caches. A frontend has no
  optimizer, code generator or evaluator of its own.
  If an operation or a speed-up is missing, add it to the IR, so that every frontend gets it.
- **Same numbers.** The same model and inputs give the same results in every frontend.
  Shared workflows have an example per language with the same model, inputs and
  expected values, and a change updates all of them.
- **Same speed on every supported platform.** Give every frontend equal priority on
  Windows, Linux and macOS with both CPU and OpenCL GPU. Compare end-to-end timings
  on the same hardware, operating system and backend with identical model, inputs,
  precision, threads and execution settings. Measure startup and warm calls separately.
  Treat reproducible frontend slowdowns outside measurement noise as regressions.
- **The compiled kernel is never slower.** The default switches from the generic kernel to
  the kernel compiled for the model as soon as that is ready. It never times the two against
  each other while it runs. So the compiled kernel must be at least as fast as the generic one
  for every state space and every input (rates, payments, grids, duration limits and data),
  size, thread count, platform and backend, so that the default is always the fastest choice.
  Check it with paired timings over generated models that vary all of these, not only over
  the benchmark scenarios. Its results may differ from the generic kernel's in the last
  digits (about 1e-16). A model where it is slower is a
  regression: fix the kernel, not the choice, and add the model to the paired timings. The
  rule lives in `smkov/` and is the same in every frontend.
- **One kernel choice.** Users never pick a kernel to get speed. The kernel choice has two
  values: `auto`, the default, which switches to the compiled kernel when it is ready, and
  `generic`, which never compiles. `generic` serves places that may not compile, such as
  help-page examples, results identical to the last digit for a whole session, and
  debugging. No mode forces compilation: tests and timings wait for the kernel and read from
  the report which kernel ran.
- **Same modes.** The kernel choice, the device choice and every other mode have the same
  values, default and meaning in R, Python, C++ and C, expressed the usual way of the
  language (an argument, an option or an enum). A new mode or a changed default reaches every
  frontend in the same change, or the coverage table names the gap.
- **Same evidence.** Test the shared behavior once in the native layer, and test in each
  frontend that its own path reaches it: the graph ran as machine code where the
  platform has it, and the kernel or GPU was used when it was requested.

## Checks against silent errors

The costly errors in this repository return a plausible number. No test fails,
no message appears, and the generic path hides a broken fast one. They sit where
the same quantity can be computed in two ways: machine code and bytecode, SIMD
and scalar, compiled and generic kernels, batches and single people, CPU and GPU.

### Where they come from

| Cause | What it looked like | What exposes it |
|---|---|---|
| A value removed while something still reads it | The compiler folded a product into one sum, and the duration loop read an empty register | Random programs with shared values, compared with a reference that evaluates one node at a time |
| Code that only runs under pressure | `&` and `\|` were wrong once their operands were spilled to the stack | More live values than registers, not only small examples |
| Two versions of one operation | SIMD `ceiling(0)` gave `-0`, so `x / ceiling(0)` gave `-Inf` | The same inputs in every lane width, with signed zeros, NaN and infinities |
| Silent fallback | Every kernel build failed on Ubuntu, and models used the slower kernel | A test that requires the fast path, and the recorded reason when it is missing |
| A green check that skipped the test | Kernels that did not compile with Apple Clang, while the checks skipped every test that compiles | Reading the list of skipped tests, and running them on each compiler before merging |
| A copied rule that drifted | Grouped solves lost a sign, and an option was ignored for portfolios | Every fast path against the general one, for every option |
| Input checked by a comparison | NaN passes `x < 0`, and a missing integer became a large index | Missing, NaN, infinite, negative and overflowing input at each public function |
| Shared mutable state | Two fits at once mixed each other's GPU arguments | Two callers at the same time, and one against several threads |
| Memory that is right by luck | Working arrays had 16-byte alignment, and AVX code needed 32. It crashed only where the allocator returned another address | The native tests under ASan and UBSan, and more than one platform |
| A number rounded twice | A table built from memory differed from one built from the file | Computing published values from the stored file |

### How to look for them

1. **Find the independent answer first.** Use a closed form, R's own function, or
   a naive loop that shares no code with the path under test. Two fast paths that
   share a planner or a lowering can agree on a wrong number.
2. **Prove that the intended path ran.** Assert the kernel, the device or
   `is_jit()`. A test that falls back checks the fallback.
3. **Compare element by element** and treat NaN, infinity and the sign of zero as
   part of the answer. Never compare sums or hashes alone.
4. **Generate inputs.** Use fixed seeds and print the seed and a failing case.
   Vary sharing, live values, lengths on both sides of the lane width (1, 3, 5,
   19), tile and batch boundaries, and empty or single rows.
5. **Separate rounding from errors.** When a comparison of nearly equal numbers
   decides the result, perturb the reference. Skip the point only if the
   reference moves too. Do not raise the tolerance to make a case pass.
6. **See the test fail.** Put the bug back, or run the test on the old source. A
   test that passes both ways is missing the path, the build flag or the size.
7. **Read the cause before the fix.** Reduce the case to its first wrong node or
   element, then search for the same mistake in sibling code: the scalar and wide
   emitters, the grouped and single solvers, and the OpenCL source.

### Before you open a pull request

- [ ] Every documentation file is checked against the code and is accurate: READMEs,
      `docs/`, the R and Python sites (articles, reference, landing page), help pages,
      the skills of every frontend, examples and NEWS. Fix or remove anything that no
      longer describes the code.
- [ ] R, Python, C++ and C have the new feature, or the coverage table names the gap.
- [ ] Each fixed bug has a regression test that fails without the fix.
- [ ] A refactor gives byte-identical generated code or bit-identical results.
- [ ] Changes to IR passes, lowering, emitters, the evaluator or `fastmath` pass
      `smkov_random_programs 20000` from the CMake build, besides `ctest`.
      Changes to the solvers or the planning pass `smkov_random_portfolios 1000`.
- [ ] The same numbers come from AVX2 dispatch and `-DSMKOV_NO_DISPATCH`, from
      the generic and the compiled kernel, from one and several threads, and from
      CPU and OpenCL. List the combinations you could not run.
- [ ] A new fast path has a test against the general path that also asserts that
      the fast path was used.
- [ ] A fallback records its reason, and at least one test in CI fails if the
      fallback is taken where the fast path should work.
- [ ] New public input is tested with missing, NaN, infinite, wrong-length and
      overflowing values.
- [ ] New constants, formulas and option checks have one definition. Search for a
      second one before adding yours.
- [ ] Hot-path changes have paired timings with a second copy of the base build,
      which shows the noise.
- [ ] Paired timings show the compiled kernel at least as fast as the generic one on
      the models that the change touches.
- [ ] Checks that run on one platform only are named in the pull request, with
      the platforms still unverified.
