# Benchmarking smkov

## Run the live notebook

The benchmark notebook and published CPU runner currently measure the R package.
Install the current R package, Quarto, `knitr`, and `rmarkdown`. Render
the notebook from the repository root.

```sh
quarto render docs/benchmark.qmd
```

The notebook runs the installed package on deterministic inputs. It fits a
Poisson GLM, projects a small and a larger portfolio with the fitted rate, and
shows first-call and warm timings from your machine. It uses the CPU and adds
an OpenCL float64 comparison when a usable GPU is present. It checks the fit
against `stats::glm()` and checks the requested projection outputs and device
agreement while rendering.

## Refresh published CPU timings

The first public release serves as the starting revision for paired measurements.
Use the live notebook to measure this release on your machine. Once there are
two public revisions to compare, the [README table](../README.md#performance-at-a-glance)
uses four fixed workloads and four paired rounds on a quiet machine. The
[scenario definitions](../benchmarks/benchmark-cases.R) give the models and
outputs. The runner records both revisions, software and hardware, build
times, first solves, warm solves, and elementwise agreement.

```sh
Rscript --vanilla benchmarks/benchmark.R BASELINE CANDIDATE "CPU model" 4
```

Use the latest release or another commit on `main` as the baseline, and the
committed revision you want to publish as the candidate.
The runner builds both with the same R, dependencies, and toolchain. It
alternates their order, requires at most 15%
system CPU load before each pass, and forces the float64 CPU solver. Each
warm pass measures at least two solves over at least half a second. Round
one runs with an empty module cache (`cache_state = "cold"`) and compares all
named outputs element by element with absolute and relative tolerances of
`1e-12`; rounds two through four reuse the per-build cache
(`cache_state = "warm"`), keeping compile-cold first solves separated from
cache-warm first solves in the log.

The README table reports both the 4-round median and the observed min–max
range for each workload. Treat a paired change as a real speedup or regression
only when the median ratio exceeds the quiet-host jitter band (at least 5% on
a 4-round paired run) and the baseline and candidate min–max ranges do not
overlap.

The runner updates the measurement log and README table. Commit both together.
Refresh the measurements when packaged R or C++ code, runtime package
metadata, or the benchmark runner or scenarios change.

```sh
Rscript --vanilla benchmarks/benchmark.R --check
```

This check verifies the recorded sources and scenarios and checks that the
README table agrees with the log. It compares file contents, so the evidence
stays valid when a squash merge replaces the measured commit.
The [documentation check](../CONTRIBUTING.md#documentation-checks) executes the
live notebook before a push.

## Check Python CPU kernels

Install the Python build under test and make a C++17 compiler available. Run
the sweep on a quiet machine from the repository root.

```sh
python benchmarks/kernel_sweep.py --targeted --models 12 --strict --out timing.jsonl
```

The sweep alternates the order of warm calls through `generic` and `auto`,
waits for the compiled kernel, and checks the execution report on each timed
call. It fails on different output structures, numerical mismatches, or
fallbacks. With `--strict`, it also fails on slowdowns that exceed both the
median ratio and the minimum-time ratio (10% by default) and the median
absolute margin (0.2 ms by default). CI tests those decisions with fixed
timings. Use a quiet host for the wall-clock results.

`--out` records each model specification and separates first-call, kernel
readiness, and warm timings. Each warm pair records the generic and compiled
times in milliseconds. Use `--replay timing.jsonl --only=-1` to rerun the fixed
acyclic duration model on either build. A slowdown shared by both kernels
requires timing the same model on the baseline and candidate builds. Use the
paired R runner above for the published R workloads.
