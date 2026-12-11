# Fitting GLMs

[`smkov.glm()`][smkov.glm] fits generalised linear models from a response and one array per
term. It returns a [`GLMFit`][smkov.GLMFit] with a coefficient table, prediction methods
with standard errors, and a method to create a JACT intensity. Fits use all CPU threads by
default or an OpenCL float64 GPU when that is faster.

```python exec="on" source="above" session="glm"
import numpy as np

import smkov

rng = np.random.default_rng(1)
rows = 5000
age = rng.uniform(30, 70, rows)
sex = rng.choice(["female", "male"], rows)
duration = rng.uniform(0, 8, rows)
exposure = rng.uniform(0.5, 1.0, rows)
level = exposure * np.exp(0.06 * (age - 50) + 0.4 * (sex == "male"))
events = rng.poisson(0.02 * level)
```

## Formulas on a table

With a Polars `DataFrame`, write the model as a formula such as `events ~ age + sex`. `exposure=` adds the log of a column to the offset, so a Poisson fit of counts gives
rates per year at risk. Text columns become factors. Use a Polars `Enum` to set the order of levels.

```python exec="on" source="above" result="text" session="glm"
import polars as pl

table = pl.DataFrame(
    {
        "events": events,
        "age": age,
        "sex": pl.Series(sex, dtype=pl.Enum(["male", "female"])),
        "duration": duration,
        "years": exposure,
    }
)
fit = smkov.glm(
    "events ~ cr(age, df=4) + bins(duration, [0, 1, 3, 25]) + sex",
    data=table,
    family="poisson",
    exposure="years",
)
print(fit.to_frame().with_columns(pl.col(pl.Float64).round(4)))
print(fit.predict(table.head(3)).round(5))
```

| In a formula | Meaning |
|---|---|
| `a + b` | both terms |
| `a:b` | the product of `a` and `b`, which must also be terms |
| `a*b` | `a + b + a:b` |
| `- 1` or `+ 0` | no intercept |
| `C(x, reference=..., levels=[...])` | `x` as a factor |
| `bs(x, df=..., knots=[...], degree=3, boundary=(lo, hi))` | a B-spline of `x` |
| `cr(x, df=..., knots=[...], boundary=(lo, hi))` | a natural cubic spline of `x` |
| `bins(x, [edges], right=True)` | intervals of `x` |

`fit.to_frame(level=0.95)` gives the coefficients with standard errors, p-values and
confidence intervals as a table; `print(fit)` shows the same with the deviance.

Options are literal numbers, text and lists, and a formula runs no code. Compute other
expressions, such as `age - 50`, as a column of the table. The same terms are also
available without a table, as below.

## Terms

A term is an array with one value per observation. Its type decides its columns:

| Term | Columns |
|---|---|
| numbers | one column |
| text, or `smkov.Factor(values, levels=, reference=)` | one column per level other than the reference |
| `smkov.Bins(values, edges, right=True)` | one column per interval other than the first |
| `smkov.Spline(values, df=, knots=, degree=3, natural=False, boundary=)` | a B-spline basis, or a natural cubic spline basis with `natural=True` |
| an array with two axes | one column per second index |

```python exec="on" source="above" result="text" session="glm"
fit = smkov.glm(
    events,
    {
        "age": smkov.Spline(age, df=4, natural=True),
        "duration": smkov.Bins(duration, [0, 1, 3, 25]),
        "sex": smkov.Factor(sex, reference="male"),
    },
    "poisson",
    offset=np.log(exposure),
)
print(fit)
```

Coefficients are named after the term and, for factors and bins, the level, as in
`sex[female]` and `duration[(1, 3]]`. Text becomes a factor with sorted levels and the first
level as reference.

## Interactions

An interaction is the product of two or more terms, given by their names. Without an
intercept, the first factor has a coefficient for every level.

```python exec="on" source="above" result="text" session="glm"
with_interaction = smkov.glm(
    events,
    {"age": age - 50, "sex": sex},
    "poisson",
    interactions=[("age", "sex")],
    offset=np.log(exposure),
)
print(with_interaction.coefficients)

no_intercept = smkov.glm(
    events, {"sex": sex, "age": age - 50}, "poisson", intercept=False, offset=np.log(exposure)
)
print(no_intercept.coefficients)
```

## Families and links

| Family | Default link | Notes |
|---|---|---|
| `"gaussian"` | identity | dispersion estimated |
| `"binomial"` | logit | `y` is the observed share, `weights` the number of trials |
| `"poisson"` | log | `aic` is infinite for a non-integer response |
| `"gamma"` | inverse | dispersion estimated |
| `"inverse.gaussian"` | `1/mu^2` | dispersion estimated |
| `"tweedie"` | log | `var_power=`, 1.5 by default |
| `"negbin"` | log | `theta=`, estimated when `None` |
| `"quasi"` | identity | `quasi_variance=`, constant variance by default |
| `"quasibinomial"`, `"quasipoisson"` | logit, log | dispersion estimated, no likelihood |

Give another link by name, such as `"log"`, `"logit"`, `"probit"`, `"cloglog"`, `"identity"`,
`"sqrt"`, `"inverse"`, or a power such as `"mu^0.3"`.

For `"quasi"`, choose `"constant"`, `"mu(1-mu)"`, `"mu"`, `"mu^2"` or `"mu^3"`
as `quasi_variance`. The fit estimates dispersion and has no likelihood criterion.

```python exec="on" source="above" result="text" session="glm"
claims = rng.gamma(2.0, 500 * np.exp(0.01 * (age - 50)))
severity = smkov.glm(claims, {"age": age - 50}, "gamma", link="log")
print(
    "gamma:",
    {k: round(v, 5) for k, v in severity.coefficients.items()},
    "dispersion",
    round(severity.dispersion, 4),
)

counts = rng.negative_binomial(2.0, 2.0 / (2.0 + 3 * level))
overdispersed = smkov.glm(counts, {"age": age - 50}, "negbin")
print("negative binomial theta:", round(overdispersed.theta, 3))
```

## Weights, offsets and penalties

`weights` are prior weights per observation, and `offset` is a known part of the linear
predictor such as the log of the exposure. `penalty` and `alpha` give an elastic net:
`alpha=0` is ridge and `alpha=1` is lasso. A penalised fit has no standard errors.
`penalty_factor` gives one multiplier per fitted coefficient, including the intercept
if present. By default the intercept has multiplier zero and the remaining coefficients
have multiplier one. The penalty scales with total prior weight by default. Pass
`scale_penalty_by_weight=False` to apply the given strength directly.

```python exec="on" source="above" result="text" session="glm"
ridge = smkov.glm(
    events,
    {"age": age - 50, "sex": sex},
    "poisson",
    offset=np.log(exposure),
    penalty=0.01,
    penalty_factor=[0, 1, 0],  # shrink age, leave the intercept and sex contrast unpenalised
)
print({name: round(value, 4) for name, value in ridge.coefficients.items()})
```

## What a fit holds

| Attribute | Meaning |
|---|---|
| `coefficients`, `standard_errors` | Estimates and standard errors per column; NaN for an aliased column |
| `covariance` | Covariance matrix of the estimates |
| `deviance`, `null_deviance`, `df_residual`, `df_null` | Goodness of fit |
| `aic`, `bic`, `log_likelihood` | Information criteria; NaN for a quasi family |
| `dispersion`, `theta` | Estimated dispersion and negative binomial parameter |
| `family`, `link`, `observations`, `iterations`, `converged`, `device` | About the fit |

```python exec="on" source="above" result="text" session="glm"
print(f"AIC {fit.aic:.2f}, BIC {fit.bic:.2f}, log-likelihood {fit.log_likelihood:.2f}")
print(f"{fit.iterations} iterations, converged: {fit.converged}, device: {fit.device}")
print("covariance:", fit.covariance.shape)
```

A column that is a linear combination of earlier columns is aliased. The fit reports its
coefficient as NaN and uses zero for that column in predictions.

## Predictions

`predict()` takes the terms by name. `scale="response"` gives the mean, `"link"` the linear
predictor, and `"terms"` the part of each term, centred on its mean in the data of the fit.
`standard_errors=True` adds standard errors.

```python exec="on" source="above" result="text" session="glm"
new = {
    "age": np.asarray([40.0, 60.0]),
    "duration": np.asarray([0.5, 5.0]),
    "sex": np.asarray(["female", "male"]),
}
mean, error = fit.predict(new, standard_errors=True)
print("rate per year:", mean.round(5), "+/-", error.round(5))
print("linear predictor:", fit.predict(new, scale="link").round(4))
print("parts:", {k: v.round(3) for k, v in fit.predict(new, scale="terms").items()})
```

## From a fit to a rate

`fit.intensity(terms)` turns the fit into an intensity or payment of a JACT model.
`terms(t, d, **inputs)` returns the value of each term, shaped like any other intensity.
Numbers, bins and splines take the numbers themselves; a factor takes the codes from
`fit.encode()`. The offset is not part of the intensity, so a model of events with the log
of the exposure as offset gives the rate per unit of exposure.

```python exec="on" source="above" result="text" session="glm"
import jact
import jax.numpy as jnp


def terms(t, d, *, age, sex):
    return {"age": age[:, None] + t, "duration": d, "sex": sex[:, None]}


space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
model = space.build(transitions={("alive", "dead"): fit.intensity(terms)})
result = smkov.solve(
    model,
    "alive",
    10,
    12,
    record_every=60,
    age=jnp.asarray([40.0, 60.0]),
    sex=jnp.asarray(fit.encode("sex", ["female", "male"])),
)
print(result.probability[:, :, 0].round(4))
```

The engine translates the fitted formula, splines and bins included, to native code. To
use the fit in R, C++ or C, export it; see
[Fitted models across languages](fitted-models.md).

## Starting values and working quantities

Pass `start` in coefficient order, or one initial linear predictor (`etastart`) or
mean (`mustart`) per observation. The fitter uses coefficient starts first, then
linear predictors, then means. `compress="auto"` looks for repeated rows,
`"on"` attempts exact compression when available, and `"off"` keeps the original
rows. An observation start requires the original rows. Use `keep_fitted=True`
to retain the final values, linear predictors, working weights and working
residuals in input order. `"auto"` retains them for up to 10,000 rows.

```python exec="on" source="above" result="text" session="glm"
level = np.tile([0.0, 0.0, 1.0, 1.0, 2.0, 2.0], 48)
counts = np.tile([2.0, 4.0, 4.0, 8.0, 8.0, 16.0], 48)
offset = np.tile([0, np.log(2.0)], level.size // 2)
known = smkov.glm(
    counts,
    {"level": level},
    "poisson",
    offset=offset,
    start=[np.log(2.0), np.log(2.0)],
    compress="on",
    keep_fitted=True,
    threads=1,
)
print("rows used by the fitter", known.effective_rows)
print("first six fitted values", known.fitted_values[:6].round(6))
```

## Devices

`device="auto"` fits on an OpenCL GPU with float64 when that should be faster, `"cpu"` and
`"gpu"` choose the device. Pass a zero-based `gpu_device` index from `smkov.devices()`.
An explicit GPU request warns if the fit falls back to CPU. Set `gpu_fallback=False`
to raise an error instead. The fitted object's `device_reason` explains the decision, and
`fit.device` names the device that ran it. `threads=` sets the CPU threads.
