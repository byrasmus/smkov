# Cross-language integration tests

Run the [fitted mortality example](../../../docs/fitted-models.md#project-one-fit-in-every-frontend)
from each training frontend. Python fits a Poisson GLM and a PyTorch network.
R fits a Poisson GLM and an `nnet` network. Each fit writes a scalar model
file and predictions from its training library on the same held-out ages.
The Python, JACT, R, C++, and C projections consume those files.

The suite checks fitting, file exchange, and projection separately.

1. The fitted annual rates agree with held-out mortality counts within the
   documented tolerance for this synthetic dataset. The R and Python GLMs
   also agree with each other when fitted on the same observations.
2. The loaded rates give the training library's predictions. Every projection
   then agrees with closed-form survival and death probabilities at every
   quarterly recording. An unsupported model version must fail in all four
   readers.
3. The four programs print the same two-year survival table. Use `--gpu` to
   require real OpenCL execution in R and Python and compare those runs too.

Use the CMake targets `smkov_project_rate` and `smkov_project_rate_c` with the
installed Python and R packages and PyTorch. From the repository root on Linux:

```sh
cmake -S . -B build-cpp -DSMKOV_BUILD_C_API=ON -DBUILD_TESTING=OFF
cmake --build build-cpp --target smkov_project_rate smkov_project_rate_c
python tests/integration/cross_language/verify_fitted_rates.py \
  --cpp build-cpp/examples/smkov_project_rate --c build-cpp/smkov_project_rate_c
```

Use the full executable paths on Windows or with a multi-configuration
generator. The [Python workflow](../../../.github/workflows/python-check.yaml)
runs the CPU exchange check on Ubuntu with `--jobs 2` to fit and check two
models at a time. The driver requires each consumer to run successfully and
stages each fit and its cache in a separate temporary directory.
Layer-specific tests remain responsible for malformed file structures,
float32 tree semantics, solver edge cases, and kernel selection.
