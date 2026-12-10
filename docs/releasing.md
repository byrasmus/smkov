# Changes and releases

## Routine changes

Start a short-lived branch from `origin/main`. Group related changes in one
pull request and keep unrelated work on separate branches. Use focused local
commits. Finish iteration and run the [local checks](../CONTRIBUTING.md#6-verification-before-opening-a-pr)
before pushing a batch or marking a draft ready. Push review fixes together
after verifying them on the current base.

For a ready pull request, GitHub runs the native tests, R package check and
benchmark evidence check in one Ubuntu job. The Python check builds from a
source archive and tests the installed wheel when Python or its native
dependencies change. The documentation check executes the R quickstarts and
skill and renders the notebooks and vignettes when their inputs change.
The release review check validates version bumps.
The latest revision must pass the required checks. Drafts use no automatic
build jobs. A merge to `main` builds and deploys the documentation site.

Routine and extended R checks run independent test files in separate workers.
Python wheel builds reuse compiled objects across source archive builds on each
runner. Kernel compilation tests and the rest of the Python suite run in
parallel with separate temporary directories and caches. Documentation and
pkgdown reuse the installed package when the package
inputs, R installation and compiler match. Documentation checks still run on
every selected change.

Run the extended checks on the final locally verified revision. Use
`gh workflow run R-CMD-check.yaml --ref BRANCH -f which=compiled` to test
runtime compilation on Ubuntu, macOS and Windows for compiler, kernel or
toolchain changes. Choose `compiled-linux`, `compiled-macos` or
`compiled-windows` to diagnose one runner. Use `-f which=sanitize-native` after
changes to the solvers or planning. It runs the tests that need no R with
AddressSanitizer and UndefinedBehaviorSanitizer.
The `platforms` and `sanitize` runs remain available for release and changes
that need their coverage. In `platforms`, the standalone portable C and C++
suite runs once per operating system and compiler. Every R version in the
matrix still runs its own source package check. The R sanitizer jobs share one
instrumented package build and run each test file in its own job. Select one
file with `-f which=sanitize -f sanitizer_file=FILE` for diagnosis. On the same commit,
use `gh run rerun RUN_ID --failed` to retry failed jobs. Run the pkgdown
workflow on the feature branch when changing the site setup.

GitHub requires a pull request, passing checks on the current base, and
resolved conversations. The rules also apply to administrators. The
maintainer can merge their own pull request once these conditions are met.
Agents may merge the maintainer's pull requests under the same conditions.
The maintainer approves the merge of every pull request from another
contributor. See [AGENTS.md](../AGENTS.md).
Land every pull request with squash merge, so it adds exactly one commit to
`main`. The repository allows no other merge method. The pull request title and
description become the commit message. Start the next change from the updated
`origin/main`.

## Prepare a release

When a coherent set of user-facing changes is ready for distribution, use a
`release/vX.Y.Z` branch and a dedicated pull request.

1. Choose a version based on the public API change. Use a patch for compatible
   fixes, a minor for compatible additions, and document any breaking change
   explicitly. Update the CMake project version, `CITATION.cff`, the R package
   `DESCRIPTION`, and the versions of any other shipping frontends together.
   The versioned C interface has a separate ABI contract. The teaching
   package `disabilityhazards` has its own example version.
2. Rename the development sections of `frontends/r/NEWS.md` and
   `frontends/python/NEWS.md` to the new version and describe user-visible
   changes and migration steps. Review the
   install path, executable examples, documentation links, and screenshots.
3. Check version alignment with
   `Rscript --vanilla tests/release/check-version.R vX.Y.Z`. Run the native
   tests and C/C++ examples, build a clean R tarball, and run
   `R CMD check --as-cran` on it. Build and verify the
   [Python distribution](#python-distribution). Run the documentation workflow and the
   platform matrix, and run the compiled tests on Ubuntu and macOS. Build
   the pkgdown site locally with
   `pkgdown::build_site("frontends/r", install = FALSE)` and run
   `Rscript --vanilla tests/docs/check-site.R frontends/r/docs`. Include
   the sanitizer job for changes to native code.
   For performance changes, record paired measurements and numerical parity
   as described in the [benchmark protocol](benchmark.md).
4. Have a separate agent review the exact release diff and test evidence.
   Record its findings in the pull request. Fill the `Agent reviewer`,
   `Reviewed commit`, and `Agent verdict` fields in the description after
   the review passes. CI checks the review record against the current
   commit. The maintainer verifies the review came from a separate agent,
   resolves findings, and requests a fresh review after changes.
5. Verify the resulting commit on `main` and that its documentation site was
   deployed.
   Create the annotated `vX.Y.Z` tag on that commit and publish a GitHub
   release using the matching sections of the R and Python NEWS. Verify the tag, release notes,
   source download, and documentation in the public repository. Keep
   published tags fixed.

## Python distribution

Run the following from the repository root with CPython 3.12 or later and
a C++17 compiler available. Use a fresh virtual environment for package tests.

```sh
python -m pip install build twine
python -m build --outdir frontends/python/dist frontends/python
python -m twine check --strict frontends/python/dist/*
```

The default build creates a self-contained source archive and builds the
wheel from the unpacked archive. Dependency resolution can read the package
metadata before compilation. Set `CXX` if GCC or Clang is outside `PATH`.
Set `SMKOV_BUILD_JOBS` to adjust the parallel compiler limit, which defaults
to two. Install the resulting wheel with its `[test]` extra and run
`python -m pip check`. Set `SMKOV_TEST_WHEEL=1` and run
`python -m pytest /path/to/checkout/frontends/python -rs` from outside the
checkout. The suite compares native results against independent references
and runs a bundled example from the installed wheel.
For bidirectional model exchange tests, set `SMKOV_TEST_RSCRIPT` to an
`Rscript` executable with smkov and XGBoost installed in its R library.
The Ubuntu job also runs the [cross-language suite](../tests/integration/cross_language/README.md)
with actual GLM and neural network training. Its consumers include R, Python,
JACT, C++, and C. Run it with `--gpu` on a machine with compatible OpenCL hardware
when changing fitted-model execution on that backend.

Dispatch the [Python wheels workflow](../.github/workflows/python-wheels.yaml)
on the reviewed revision. It builds one stable-ABI wheel per platform with
cibuildwheel: manylinux for x86-64 and ARM64, macOS 11 and later for Intel and
Apple silicon, and Windows x86-64. Each wheel is repaired for portability,
audited for the stable ABI and tested after installation, also on the newest
CPython. These wheels need no compiler. Without one, solves use the generic
kernel, and a compiler on `PATH` or in `SMKOV_CXX` enables compiled kernels.
Published wheels are built with `--config-settings=record-compiler=false`, so
they contain no path of the build machine.

Uploading to PyPI is a maintainer decision. It needs a PyPI trusted publisher
for this repository and workflow, and a `pypi` environment with required
reviewers in the repository settings. Then dispatch the workflow with
`publish` on the merged, verified release commit. The source archive builds
with GCC or Clang on the target system.
