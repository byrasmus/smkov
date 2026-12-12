# Cross-language integration tests

Run the [fitted mortality example](../../../docs/fitted-models.md#project-one-fit-in-every-frontend)
from each training frontend. R, Python, C++ and C fit the same Poisson GLM.
R and Python also fit XGBoost models. R fits an `nnet` network, and Python
fits a PyTorch network.
Each fit writes a portable model file and predictions from its training
library on the same held-out ages. The R, Python, C++, and C projections
consume those files, and the Python example also checks JACT.

The suite checks fitting, file exchange, and projection separately.

1. The fitted annual rates agree with held-out mortality counts within the
   documented tolerance for this synthetic dataset. The GLMs from all four
   frontends also agree when fitted on the same observations.
2. The loaded rates give the training library's predictions. Every projection
   then agrees with closed-form survival and death probabilities at every
   quarterly recording. An unsupported model version must fail in all four
   readers.
3. The four programs print the same two-year survival table. Use `--gpu` to
   require real OpenCL execution in all four frontends and compare those runs too.
   It also fits the GLM with OpenCL from C and C++.

Use the CMake fit and projection targets with the installed Python and R packages
and PyTorch. Run these commands from the repository root on Linux.

```sh
cmake -S . -B build-cpp -DSMKOV_BUILD_C_API=ON -DBUILD_TESTING=OFF
cmake --build build-cpp --target smkov_project_rate smkov_project_rate_c smkov_fit_rate smkov_fit_rate_c
python tests/integration/cross_language/verify_fitted_rates.py \
  --cpp build-cpp/smkov_project_rate --c build-cpp/smkov_project_rate_c
```

Use the full executable paths on Windows or with a multi-configuration
generator. The [Python workflow](../../../.github/workflows/python-check.yaml)
runs the CPU exchange check on Ubuntu with `--jobs 2` to fit and check two
models at a time. The driver requires each consumer to run successfully and
stages each fit and its cache in a separate temporary directory.
Layer-specific tests remain responsible for malformed file structures,
float32 tree semantics, solver edge cases, and kernel selection.

## State-space JSON

`python tests/integration/cross_language/verify_state_spaces.py` runs with JACT,
the installed smkov packages and R's `jsonlite` available. Set `--rscript` or
`SMKOV_TEST_RSCRIPT` if Rscript is outside `PATH`. It writes real topology files
with `StateSpace.to_json()` and `ss_to_json()`, then checks state order, Unicode
names, transitions and a single absorbing state in the other frontend.
