# Validation

The costly errors in numerical software return a plausible number. This page checks smkov
against answers that share no code with it: closed forms, JACT, and the other frontends. The
[R version](https://byrasmus.github.io/smkov/r/articles/validation.html) runs the same
closed-form checks.

```python exec="on" source="above" session="validation"
import jact
import jax
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf

import smkov
```

## Constant mortality and a life annuity

With a constant force of mortality $\mu$, the probability of being alive at time $t$ is
$e^{-\mu t}$. An annuity paying 1 a year while alive, discounted with force $r$, has the
present value

$$
\int_0^T e^{-(\mu + r) s} \, ds = \frac{1 - e^{-(\mu + r) T}}{\mu + r}.
$$

```python exec="on" source="above" result="text" session="validation"
mu, r, horizon = 0.03, 0.02, 30
space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
model = space.build(transitions={("alive", "dead"): lambda t, d, **_: mu})
annuity = space.cashflows({"annuity": cf.StateRate({"alive": lambda t, d, **_: 1.0})})

result = smkov.solve(
    model,
    "alive",
    horizon,
    12,
    record_every=12,
    cashflows=annuity,
    cashflow_views={"pv": cf.Total(weight=lambda t, **_: jnp.exp(-r * t), terminal=True)},
)
times = np.arange(horizon + 1)
survival_error = np.max(np.abs(result.probability[:, 0, 0] - np.exp(-mu * times)))
exact = (1 - np.exp(-(mu + r) * horizon)) / (mu + r)
print(f"survival, largest error:    {survival_error:.1e}")
print(f"annuity {result.cashflows['pv'][0]:.10f}, exact {exact:.10f}")
```

## Second-order convergence

The solver is of second order: halving the step divides the error by about four.

```python exec="on" source="above" result="text" session="validation"
previous = None
for steps in (2, 4, 8, 16, 32):
    value = smkov.solve(
        model,
        "alive",
        horizon,
        steps,
        probability=None,
        cashflows=annuity,
        cashflow_views={"pv": cf.Total(weight=lambda t, **_: jnp.exp(-r * t), terminal=True)},
    ).cashflows["pv"][0]
    error = abs(value - exact)
    ratio = "" if previous is None else f"  ratio {previous / error:.2f}"
    print(f"{steps:>3} steps per year: error {error:.3e}{ratio}")
    previous = error
```

## A semi-Markov model against JACT

`smkov.solve()` gives the results of `jact.solve()` element by element. The test suite
compares every probability output, cashflow type, view and duration limit; here is one
model with duration-dependent recovery.

```python exec="on" source="above" result="text" session="validation"
illness = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
semi_markov = illness.build(
    transitions={
        ("healthy", "disabled"): lambda t, d, *, age: (
            0.0004 * jnp.exp(0.06 * (age[:, None] + t - 20))
        ),
        ("healthy", "dead"): lambda t, d, *, age: 0.00005 * jnp.exp(0.09 * (age[:, None] + t - 20)),
        ("disabled", "healthy"): lambda t, d, **_: 0.8 * jnp.exp(-0.7 * d) + 0.05,
        ("disabled", "dead"): lambda t, d, *, age: 0.0002 * jnp.exp(0.08 * (age[:, None] + t - 20)),
    }
)
age = jnp.asarray([30.0, 45.0, 60.0])
ours = smkov.solve(semi_markov, "healthy", 30, 12, record_every=12, age=age)
with jax.enable_x64(True):  # JACT solves in float64 too
    theirs = jact.solve(
        semi_markov, "healthy", 30, 12, record_every=12, age=jnp.asarray([30.0, 45.0, 60.0])
    )
difference = np.abs(ours.probability - np.asarray(theirs.probability))
print(f"largest difference: {difference.max():.1e} over {difference.size} probabilities")
```

## The shared portfolio

The [portfolio example](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/portfolio.py)
has a version in every frontend, with the same model, inputs and expected values. The
tests of each frontend check these numbers to 1e-12.

```python exec="on" source="above" result="text" session="validation"
import runpy
from importlib.resources import files

portfolio = runpy.run_path(str(files("smkov.examples") / "portfolio.py"))["result"]
expected = {
    "probability": [
        [0.96640269748309082, 0.014457886499728527, 0.019139416017180708],
        [0.89482629252263568, 0.032181150510158262, 0.07299255696720619],
        [0.684028166243697, 0.056547958674546699, 0.25942387508175596],
    ],
    "present value": [-411210.40723285219, -423575.41655188246, -226535.14978543884],
}
np.testing.assert_allclose(portfolio.probability[-1], expected["probability"], rtol=1e-12)
np.testing.assert_allclose(
    portfolio.cashflows["present_value"], expected["present value"], rtol=1e-12
)
print("probabilities after 30 years:\n", portfolio.probability[-1].round(6))
print("present values:", portfolio.cashflows["present_value"].round(2))
print("equal to the R, C++ and C results to 1e-12")
```

| Frontend | The same portfolio |
|---|---|
| R | [`portfolio.R`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/portfolio.R) |
| C++ | [`portfolio.cpp`](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/portfolio.cpp) |
| C | [`portfolio.c`](https://github.com/byrasmus/smkov/blob/main/frontends/c/examples/portfolio.c) |

## Sensitivities

`jax.grad` differentiates through `smkov.solve()`, with the derivative from `jact.solve()`.
The derivative of the annuity in $\mu$ has the closed form
$\partial_\mu \frac{1 - e^{-kT}}{k} = \frac{T e^{-kT}}{k} - \frac{1 - e^{-kT}}{k^2}$ with
$k = \mu + r$.

```python exec="on" source="above" result="text" session="validation"
def annuity_value(force):
    constant = space.build(transitions={("alive", "dead"): lambda t, d, **_: force})
    return smkov.solve(
        constant,
        "alive",
        horizon,
        12,
        probability=None,
        cashflows=annuity,
        cashflow_views={"pv": cf.Total(weight=lambda t, **_: jnp.exp(-r * t), terminal=True)},
    ).cashflows["pv"][0]


with jax.enable_x64(True):
    derivative = float(jax.grad(annuity_value)(mu))
k = mu + r
closed = horizon * np.exp(-k * horizon) / k - (1 - np.exp(-k * horizon)) / k**2
print(f"jax.grad {derivative:.8f}, closed form {closed:.8f}")
```
