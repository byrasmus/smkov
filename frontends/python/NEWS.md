# smkov (development version)

First release of the Python package.

- The shared native IR and JIT/OpenCL engine now support runtime-bound O(1)
  table references (`table`/`ext_table`, `sm_table_len`), native O(log M)
  binary-search `sm_find_interval`, dynamic parameter-group lengths, and
  automatic staging of reusable `(profile, duration)` lookup subexpressions.
- `smkov.solve()` projects JACT models on the native C++ engine of smkov. It takes the
  arguments of `jact.solve()` and returns the same results within 1e-12. A function
  that the engine cannot run exactly runs in JACT, with a `smkov.FallbackWarning`
  that names the function and the reason.
- `threads=` and `device=` select CPU threads and a supported OpenCL GPU, with CPU
  fallback. `kernel=` chooses between the generic solver and a kernel compiled for
  the model with GCC or Clang. `smkov.kernels()` reports the compilations.
- Rates and payments that compute the same expression of time, duration and person
  evaluate it once per person and step in compiled and generic CPU kernels (both
  machine code and portable SIMD bytecode on ARM64 / non-JIT builds) and in OpenCL
  GPU kernels (`1D`, `2D`, and `cohort`).
- `smkov.glm()` fits generalised linear models for intensities, with `Factor`, `Bins`
  and `Spline` terms, weights and offsets, exact power-of-2 column scaling for extreme
  predictor magnitudes (including sparse extremes and multi-way interactions),
  left-to-right QR aliasing (`dqrdc2_cholesky` and TSQR), Björck iterative refinement on
  moderately ill-conditioned normal equations, and `aic = inf` for non-integer
  Poisson responses.
- `smkov.export_rate()` and `smkov.read_rate()` exchange fitted GLMs and single-output
  networks with R, C++ and C. `smkov.export_torch_rate()` writes a PyTorch network.
  `smkov.read_xgboost()` reads the JSON model file of an XGBoost booster.
- The shared C++17 engine now uses a flat `smkov/` header layout and a single
  `smkov` CMake target (replacing `smkov::core`, `smkov::compiler`,
  `smkov::runtime`, and `smkov::gpu`), with C and C++ frontends under
  `frontends/c/` and `frontends/cpp/`. Upgrading invalidates existing on-disk
  compiled-kernel and OpenCL binary caches once because the header fingerprint
  includes the new paths.
- Wheels for Linux (x86-64 and ARM64), macOS 11 and later, and Windows x86-64 serve
  CPython 3.12 and later and install without a compiler. Without one, solves use the
  generic kernel. The package ships type information for its public API.
- The [Python documentation site](https://byrasmus.github.io/smkov/python/) now has
  executed guides (from data, getting started, cashflows and views, GLMs, writing
  intensities, fitted model exchange, performance, and validation) alongside the topic-grouped
  API reference.
