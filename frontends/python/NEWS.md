# smkov (development version)

First release of the Python package.

- `smkov.solve()` projects JACT models on the native C++ engine of smkov. It takes the
  arguments of `jact.solve()` and returns the same results within 1e-12. A function
  that the engine cannot run exactly runs in JACT, with a `smkov.FallbackWarning`
  that names the function and the reason.
- `threads=` and `device=` select CPU threads and a supported OpenCL GPU, with CPU
  fallback. `kernel=` chooses between the generic solver and a kernel compiled for
  the model with GCC or Clang. `smkov.kernels()` reports the compilations.
- Rates and payments that compute the same expression of time, duration and person
  evaluate it once per person and step, in the compiled and the generic kernel.
- `smkov.glm()` fits generalised linear models for intensities, with `Factor`, `Bins`
  and `Spline` terms, weights and offsets, exact power-of-2 column scaling for extreme
  predictor magnitudes, left-to-right QR aliasing, and `aic = inf` for non-integer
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
