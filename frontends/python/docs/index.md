# smkov for Python

<p class="hero">Fit transition rates with native GLMs and project state probabilities,
durations and expected cashflows of semi-Markov models on CPU or an OpenCL float64 GPU.</p>

smkov runs [JACT](https://github.com/stojl/jact) models on its native C++ engine. You write
the model with JACT's `StateSpace`, `Model` and `cashflows`, and replace `jact.solve()` by
`smkov.solve()`. The results are those of JACT, to 1e-12. The same engine serves the
[R package](https://byrasmus.github.io/smkov/r/) and the C++ and C libraries, so a model gives
the same numbers in every language.

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } **Get started**

    ---

    Fit two rates from counts and exposure, and project a portfolio for ten years.

    [:octicons-arrow-right-24: From data to projections](articles/from-data.md)

-   :material-chart-bell-curve:{ .lg .middle } **Fit GLMs**

    ---

    Factors, bins, splines, interactions, nine families and predictions with standard
    errors.

    [:octicons-arrow-right-24: Fitting GLMs](articles/glm.md)

-   :material-cash-multiple:{ .lg .middle } **Value cashflows**

    ---

    Payments in states and on transitions, discounted views and per-state splits.

    [:octicons-arrow-right-24: Cashflows and views](articles/valuation.md)

-   :material-swap-horizontal:{ .lg .middle } **Share fitted models**

    ---

    Exchange GLMs, PyTorch networks and XGBoost boosters with R, C++ and C.

    [:octicons-arrow-right-24: Fitted models across languages](articles/fitted-models.md)

-   :material-speedometer:{ .lg .middle } **Run fast**

    ---

    Threads, kernels compiled for the model, OpenCL GPUs and duration limits.

    [:octicons-arrow-right-24: Performance](articles/performance.md)

-   :material-book-open-variant:{ .lg .middle } **Reference**

    ---

    Every public function and class, with its arguments, results and errors.

    [:octicons-arrow-right-24: API reference](reference/index.md)

</div>

## Install

The released wheels for Linux (x86-64 and ARM64), macOS 11 and later, and Windows x86-64
need no compiler. They include the native CPU extension and the headers for optional
runtime kernel compilation.

```sh
python -m pip install path/to/smkov-0.2.0-cp312-abi3-<platform>.whl
```

A source install needs CPython 3.12 or later and GCC or Clang on `PATH` (on Windows from
[Rtools](https://cran.r-project.org/bin/windows/Rtools/) or MSYS2):

```sh
pip install "git+https://github.com/byrasmus/smkov#subdirectory=frontends/python"
```

smkov depends on one exact version of JACT and on JAX 0.12.0. Install the `torch` extra to
export PyTorch networks, and `xgboost` to train boosters; reading a saved booster needs only
smkov.

## A first projection

```python exec="on" source="above" result="text" session="home"
import jact
import jax.numpy as jnp
from jact import cashflows as cf

import smkov

space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): lambda t, d, *, age: (
            0.0004 * jnp.exp(0.06 * (age[:, None] + t - 20))
        ),
        ("healthy", "dead"): lambda t, d, *, age: 0.00005 * jnp.exp(0.09 * (age[:, None] + t - 20)),
        ("disabled", "healthy"): lambda t, d, **_: 0.8 * jnp.exp(-0.7 * d) + 0.05,
        ("disabled", "dead"): lambda t, d, *, age: 0.0002 * jnp.exp(0.08 * (age[:, None] + t - 20)),
    }
)
benefit = space.cashflows({"benefit": cf.StateRate({"disabled": lambda t, d, **_: 10000.0})})

result = smkov.solve(
    model,
    initial="healthy",
    horizon=20,
    steps_per_unit=12,
    record_every=12,
    cashflows=benefit,
    cashflow_views={"pv": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True)},
    age=[40.0, 55.0],
)
print("states:", result.states)
print("after 20 years:\n", result.probability[-1].round(4))
print("present value of the benefit:", result.cashflows["pv"].round(2))
```

## What you can rely on

- **Same numbers as JACT.** The equations, the grid and the results are those of
  `jact.solve()`. The tests compare every probability output, cashflow type, view and
  duration limit element by element in float64.
- **Same numbers as R, C++ and C.** The [shared portfolio](articles/validation.md#the-shared-portfolio)
  gives the same probabilities and present values in every frontend.
- **float64 everywhere.** The engine computes in float64, also when JAX is set to float32.
- **No silent approximation.** A function that the engine cannot run exactly runs in JACT,
  with a [`FallbackWarning`][smkov.FallbackWarning] that names the function and the reason.
- **`jax.jit`, `jax.grad` and `jax.vmap` work.** Derivatives come from `jact.solve()`.

## Other languages

| Frontend | Documentation |
|---|---|
| R | [Reference, articles and examples](https://byrasmus.github.io/smkov/r/) |
| C++ | [Quickstart and examples](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/README.md) |
| C | [ABI and examples](https://github.com/byrasmus/smkov/blob/main/frontends/c/SKILL.md) |
| Python agent skill | [`SKILL.md`](https://github.com/byrasmus/smkov/blob/main/frontends/python/src/smkov/agents/smkov-python/SKILL.md), shipped in the wheel |
