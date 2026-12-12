"""smkov.glm() against a dense Newton solver and the equations of the estimates."""

import itertools
import math

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import smkov

RNG = np.random.default_rng(1)
ROWS = 400
AGE = RNG.uniform(20, 70, ROWS)
INCOME = RNG.normal(size=ROWS)
SEX = RNG.choice(["female", "male"], ROWS)
REGION = RNG.choice(["east", "north", "west"], ROWS)
EXPOSURE = RNG.uniform(0.5, 2.0, ROWS)
TERMS = {
    "age": AGE,
    "income": INCOME,
    "sex": SEX,
    "region": smkov.Factor(REGION, reference="north"),
}
INTERACTIONS = [("age", "sex"), ("sex", "region"), ("age", "income"), ("region", "income")]


def dense_design(age, income, sex, region):
    """The design matrix of TERMS and INTERACTIONS, written out by hand."""
    male = sex == "male"
    east, west = region == "east", region == "west"
    return np.column_stack(
        [
            np.ones(len(age)),
            age,
            income,
            male,
            east,
            west,
            age * male,
            male * east,
            male * west,
            age * income,
            income * east,
            income * west,
        ]
    ).astype(float)


X = dense_design(AGE, INCOME, SEX, REGION)
NAMES = (
    "(Intercept) age income sex[male] region[east] region[west] age:sex[male]".split(),
    "sex[male]:region[east] sex[male]:region[west] age:income".split(),
    "region[east]:income region[west]:income".split(),
)
ETA = -0.5 + 0.02 * (AGE - 45) + 0.3 * (SEX == "male") + 0.2 * INCOME

# family, link, response, variance of the mean, mean of eta
CASES = {
    "gaussian": ("gaussian", "identity", ETA + RNG.normal(size=ROWS), lambda m: 1 + 0 * m),
    "poisson": ("poisson", "log", RNG.poisson(np.exp(ETA)), lambda m: m),
    "binomial": ("binomial", "logit", RNG.uniform(size=ROWS) < 0.4, lambda m: m * (1 - m)),
    "cloglog": ("binomial", "cloglog", RNG.uniform(size=ROWS) < 0.3, lambda m: m * (1 - m)),
    "gamma": ("gamma", "log", RNG.gamma(3, np.exp(ETA) / 3), lambda m: m**2),
    "tweedie": ("tweedie", "log", RNG.poisson(np.exp(ETA)) * 1.7, lambda m: m**1.5),
    "inverse gaussian": ("inverse.gaussian", "log", RNG.wald(np.exp(ETA), 4), lambda m: m**3),
    "quasipoisson": ("quasipoisson", "log", 2 * RNG.poisson(np.exp(ETA) / 2), lambda m: m),
    "quasibinomial": (
        "quasibinomial",
        "logit",
        RNG.binomial(5, 0.4, ROWS) / 5,
        lambda m: m * (1 - m),
    ),
    "negbin": ("negbin", "log", RNG.poisson(np.exp(ETA)), lambda m: m + m**2 / 2.5),
}


def fit_case(name, **arguments):
    family, link, response, variance = CASES[name]
    theta = 2.5 if family == "negbin" else None
    fit = smkov.glm(
        response, TERMS, family, link, interactions=INTERACTIONS, theta=theta, **arguments
    )
    return fit, np.asarray(response, dtype=float), variance, smkov._glm.INVERSE_LINKS[link]


@pytest.mark.parametrize("name", CASES)
def test_estimates_solve_the_score_equations(name):
    weights = RNG.uniform(0.5, 2, ROWS) if name in ("gaussian", "gamma") else np.ones(ROWS)
    offset = 0.1 * np.log(EXPOSURE)
    fit, response, variance, mean = fit_case(
        name, weights=weights, offset=offset, tolerance=1e-17, max_iterations=100
    )
    assert fit.converged
    assert tuple(fit.coefficients) == tuple(itertools.chain(*NAMES))
    beta = np.asarray(list(fit.coefficients.values()))
    eta = X @ beta + offset
    mu = np.asarray(mean(eta))
    slope = np.asarray(jax.vmap(jax.grad(mean))(eta))
    residual = weights * slope * (response - mu) / variance(mu)
    size = np.abs(X * (weights * slope * (response + mu) / variance(mu))[:, None]).sum(axis=0)
    np.testing.assert_allclose(X.T @ residual / size, 0, atol=1e-9)

    information = (X * (weights * slope**2 / variance(mu))[:, None]).T @ X
    dispersion = 1.0
    if name not in ("poisson", "binomial", "cloglog", "negbin"):
        dispersion = (weights * (response - mu) ** 2 / variance(mu)).sum() / (ROWS - X.shape[1])
    np.testing.assert_allclose(fit.dispersion, dispersion, rtol=1e-8)
    covariance = dispersion * np.linalg.inv(information)
    scale = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(
        fit.covariance / np.outer(scale, scale), covariance / np.outer(scale, scale), atol=1e-7
    )
    np.testing.assert_allclose(list(fit.standard_errors.values()), scale, rtol=1e-7)


@pytest.mark.parametrize("name", CASES)
def test_predictions_use_new_values(name):
    fit, _, _, mean = fit_case(name)
    new = {
        "age": np.asarray([25.0, 40, 66]),
        "income": np.asarray([0.5, -1, 0]),
        "sex": np.asarray(["male", "female", "male"]),
        "region": ["west", "north", "east"],
    }
    design = dense_design(*(np.asarray(values) for values in new.values()))
    eta = design @ list(fit.coefficients.values()) + 0.25
    linear, errors = fit.predict(new, offset=np.full(3, 0.25), scale="link", standard_errors=True)
    np.testing.assert_allclose(linear, eta, rtol=1e-12)
    np.testing.assert_allclose(
        errors, np.sqrt(np.einsum("ij,jk,ik->i", design, fit.covariance, design)), rtol=1e-8
    )
    np.testing.assert_allclose(fit.predict(new, offset=np.full(3, 0.25)), mean(eta), rtol=1e-12)


def test_saturated_rates_are_events_per_exposure():
    cells = list(itertools.product(["a", "b", "c"], ["x", "y"]))
    events = np.asarray([3, 8, 2, 9, 4, 7])
    exposure = np.asarray([10.0, 20, 5, 30, 8, 9])
    first, second = zip(*cells, strict=True)
    terms = {"first": first, "second": second}
    fit = smkov.glm(
        events,
        terms,
        "poisson",
        offset=np.log(exposure),
        interactions=[("first", "second")],
        tolerance=1e-14,
        max_iterations=50,
    )
    np.testing.assert_allclose(fit.predict(terms), events / exposure, rtol=1e-10)
    assert abs(fit.deviance) < 1e-10


def test_redundant_column_gets_no_estimate():
    terms = {"age": AGE, "twice": 2 * AGE, "income": INCOME}
    fit = smkov.glm(ETA, terms)
    assert [name for name, value in fit.coefficients.items() if math.isnan(value)] == ["twice"]
    expected = smkov.glm(ETA, {"age": AGE, "income": INCOME}).predict(terms)
    np.testing.assert_allclose(fit.predict(terms), expected, rtol=1e-9)
    assert math.isnan(fit.standard_errors["twice"])
    assert not math.isnan(fit.standard_errors["age"])
    rate = fit.intensity(lambda t, d: {name: jnp.asarray(v) for name, v in terms.items()})
    np.testing.assert_allclose(rate(0.0, 0.0), expected, rtol=1e-9)


@pytest.mark.parametrize("keep_fitted", [False, True])
def test_weighted_binomial_aic_is_the_log_likelihood(keep_fitted):
    trials = 1.0 + np.arange(40) % 19
    events = np.floor(trials * (0.3 + 0.2 * np.sin(np.arange(40))))
    x = np.cos(np.arange(40.0))
    fit = smkov.glm(
        events / trials, {"x": x}, family="binomial", weights=trials, keep_fitted=keep_fitted
    )
    intercept, slope = fit.coefficients.values()
    share = 1 / (1 + np.exp(-intercept - slope * x))
    log_likelihood = sum(
        math.log(math.comb(int(n), int(k))) + k * math.log(p) + (n - k) * math.log1p(-p)
        for n, k, p in zip(trials, events, share, strict=True)
    )
    assert fit.aic == pytest.approx(4 - 2 * log_likelihood, rel=1e-10)


def test_ridge_equals_its_closed_form():
    design = np.column_stack([np.ones(ROWS), AGE / 50, INCOME])
    fit = smkov.glm(ETA, {"age": AGE / 50, "income": INCOME}, penalty=0.3)
    expected = np.linalg.solve(
        design.T @ design + ROWS * 0.3 * np.diag([0.0, 1, 1]), design.T @ ETA
    )
    np.testing.assert_allclose(list(fit.coefficients.values()), expected, rtol=1e-8)
    with pytest.raises(ValueError, match="no standard errors"):
        _ = fit.covariance


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_weighted_ridge_penalties_match_the_closed_form(scale, device):
    if device == "gpu" and not any(
        info.supports_float64 for info in smkov.devices() if info.index is not None
    ):
        pytest.skip("No OpenCL float64 GPU")
    terms = {"age": AGE / 50, "income": INCOME}
    design = np.column_stack([np.ones(ROWS), *terms.values()])
    weights = np.linspace(0.5, 2.0, ROWS)
    factors = np.array([0.25, 0.0, 3.0])
    penalty = 0.3
    target = np.linalg.solve(
        design.T @ (weights[:, None] * design)
        + penalty * (weights.sum() if scale else 1) * np.diag(factors),
        design.T @ (weights * ETA),
    )
    fit = smkov.glm(
        ETA,
        terms,
        weights=weights,
        penalty=penalty,
        penalty_factor=factors,
        scale_penalty_by_weight=scale,
        device=device,
        threads=1,
    )
    assert (fit.device == "cpu") == (device == "cpu")
    np.testing.assert_allclose(list(fit.coefficients.values()), target, rtol=1e-8)


@pytest.mark.parametrize("factors", [[], [1], [1, np.nan], [1, np.inf], [1, -1], [[0, 1]]])
def test_glm_rejects_invalid_penalty_factors(factors):
    with pytest.raises(ValueError, match="penalty_factor"):
        smkov.glm(ETA, {"age": AGE}, penalty=0.3, penalty_factor=factors, threads=1)


def test_glm_requires_a_boolean_penalty_scale_option():
    with pytest.raises(ValueError, match="scale_penalty_by_weight"):
        smkov.glm(ETA, {"age": AGE}, scale_penalty_by_weight="false", threads=1)


def test_lasso_satisfies_its_optimality_conditions():
    noise = np.random.default_rng(2).normal(size=(2, ROWS))
    columns = np.stack([AGE / 50, INCOME, *noise])
    terms = dict(zip("abcd", columns, strict=True))
    fit = smkov.glm(ETA, terms, alpha=1.0, penalty=0.05, tolerance=1e-14, max_iterations=1000)
    intercept, *slopes = fit.coefficients.values()
    residual = ETA - intercept - np.asarray(slopes) @ columns
    gradient = columns @ residual / ROWS
    active = np.asarray(slopes) != 0
    assert active.any() and not active.all()
    np.testing.assert_allclose(residual.mean(), 0, atol=1e-7)
    np.testing.assert_allclose(gradient[active], 0.05 * np.sign(slopes)[active], atol=1e-7)
    assert (np.abs(gradient[~active]) <= 0.05 + 1e-7).all()


def test_fit_without_intercept():
    fit = smkov.glm(ETA, {"age": AGE, "income": INCOME}, intercept=False)
    expected = np.linalg.lstsq(np.column_stack([AGE, INCOME]), ETA, rcond=None)[0]
    np.testing.assert_allclose(list(fit.coefficients.values()), expected, rtol=1e-10)


def test_without_intercept_the_first_factor_has_every_level():
    region = np.where(np.arange(ROWS) % 3 == 0, "north", "south")
    terms = {"age": AGE, "sex": SEX, "region": region}
    pairs = [("sex", "region"), ("sex", "age")]
    without = smkov.glm(ETA, terms, interactions=pairs, intercept=False)
    female, male, south = SEX == "female", SEX == "male", region == "south"
    columns = {
        "age": AGE,
        "sex[female]": female,
        "sex[male]": male,
        "region[south]": south,
        "sex[male]:region[south]": male & south,
        "sex[male]:age": male * AGE,
    }
    expected = np.linalg.lstsq(np.column_stack(list(columns.values())), ETA, rcond=None)[0]
    assert list(without.coefficients) == list(columns)
    np.testing.assert_allclose(list(without.coefficients.values()), expected, rtol=1e-9)
    # An intercept is another basis of the same columns.
    fitted = smkov.glm(ETA, terms, interactions=pairs).predict(terms)
    np.testing.assert_allclose(without.predict(terms), fitted, rtol=1e-9)
    codes = {name: without.encode(name, terms[name]) for name in ("sex", "region")}
    intensity = without.intensity(lambda t, d: {"age": AGE, **codes})
    np.testing.assert_allclose(intensity(0.0, 0.0), fitted, rtol=1e-9)


def test_estimated_theta_maximises_the_likelihood():
    counts = RNG.negative_binomial(2, 0.4, 2000)
    fit = smkov.glm(counts, {}, "negbin", tolerance=1e-12, max_iterations=100)

    def log_likelihood(theta):
        gamma = jax.scipy.special.gammaln
        mu = counts.mean()
        return jnp.sum(
            gamma(counts + theta)
            - gamma(theta)
            + theta * jnp.log(theta / (theta + mu))
            + counts * jnp.log(mu / (theta + mu))
        )

    curvature = abs(jax.grad(jax.grad(log_likelihood))(fit.theta))
    assert abs(jax.grad(log_likelihood)(fit.theta)) / curvature < 1e-4 * fit.theta


@pytest.mark.parametrize(
    "link",
    ["identity", "log", "logit", "probit", "cauchit", "cloglog", "inverse", "sqrt"]
    + ["1/mu^2", "mu^0.3"],
)
def test_intensity_equals_predictions_for_every_link(link):
    mean = 0.3 + 0.2 * RNG.uniform(size=ROWS)
    family = "binomial" if link in ("logit", "probit", "cauchit", "cloglog") else "gaussian"
    fit = smkov.glm(mean, TERMS, family, link, interactions=INTERACTIONS, max_iterations=100)
    codes = {name: jnp.asarray(fit.encode(name, TERMS[name])) for name in ("sex", "region")}
    rate = fit.intensity(lambda t, d: {"age": AGE, "income": INCOME, **codes})
    np.testing.assert_allclose(rate(0.0, 0.0), fit.predict(TERMS), rtol=1e-11)


def test_fitted_rates_run_in_the_engine():
    """From data to a projection: the death rate per person-year, then survival."""
    events = RNG.poisson(0.01 * np.exp(0.05 * (AGE - 45)) * EXPOSURE * 20)
    fit = smkov.glm(
        events,
        {"age": AGE, "sex": SEX},
        "poisson",
        offset=np.log(20 * EXPOSURE),
        interactions=[("age", "sex")],
    )
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    rate = fit.intensity(lambda t, d, *, age, sex: {"age": age[:, None] + t, "sex": sex[:, None]})
    model = space.build(transitions={("alive", "dead"): rate})
    sexes = np.asarray(["male", "female"])
    result = smkov.solve(
        model,
        "alive",
        10,
        12,
        engine="smkov",
        age=jnp.asarray([40.0, 60.0]),
        sex=jnp.asarray(fit.encode("sex", sexes)),
    )
    midpoints = (np.arange(120) + 0.5) / 12
    for person, age in enumerate([40.0, 60.0]):
        rates = fit.predict({"age": age + midpoints, "sex": np.repeat(sexes[person], 120)})
        np.testing.assert_allclose(
            result.probability[-1, person, 0], np.exp(-rates.sum() / 12), rtol=1e-12
        )


def test_thread_count_and_device():
    one = smkov.glm(ETA, TERMS, threads=1, device="cpu")
    two = smkov.glm(ETA, TERMS, threads=2, device="cpu")
    assert one.device == two.device == "cpu"
    np.testing.assert_allclose(
        list(one.coefficients.values()), list(two.coefficients.values()), rtol=1e-12
    )


def test_glm_gpu_fallback_reports_its_reason():
    options = dict(threads=1, device="gpu", gpu_device=2**31 - 1)
    with pytest.warns(RuntimeWarning, match="The GLM ran on the CPU"):
        fallback = smkov.glm(ETA, TERMS, **options)
    cpu = smkov.glm(ETA, TERMS, threads=1, device="cpu")
    assert fallback.device == "cpu" and fallback.fell_back_to_cpu and fallback.device_reason
    assert fallback.coefficients == cpu.coefficients
    with pytest.raises(ValueError, match="The GPU cannot fit this GLM"):
        smkov.glm(ETA, TERMS, gpu_fallback=False, **options)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_glm_starts_and_working_quantities(device):
    if device == "gpu" and not any(
        candidate.index is not None and candidate.supports_float64 for candidate in smkov.devices()
    ):
        pytest.skip("No OpenCL GPU with float64 support.")
    x = np.tile(np.arange(3.0).repeat(2), 48)
    design = np.column_stack((np.ones(x.size), x))
    y = np.tile([3.0, 5.0, 4.0, 8.0, 7.0, 17.0], 48)
    offset = np.tile([0.0, np.log(2.0)], x.size // 2)
    start = np.array([np.log(2.0), 0.5])
    eta = design @ start + offset
    mean = np.exp(eta)
    expected = start + np.linalg.solve(design.T @ (mean[:, None] * design), design.T @ (y - mean))
    fitted_eta = design @ expected + offset
    fitted_mean = np.exp(fitted_eta)
    options = dict(
        offset=offset,
        threads=1,
        max_iterations=1,
        device=device,
        gpu_fallback=False,
        compress="on",
        keep_fitted=True,
    )
    for initial in (
        {"start": start, "etastart": eta - 1},
        {"etastart": eta, "mustart": mean + 1},
        {"mustart": mean},
    ):
        fit = smkov.glm(y, {"x": x}, "poisson", **options, **initial)
        assert fit.iterations == 1 and (fit.device == "cpu") == (device == "cpu")
        assert fit.was_compressed == ("start" in initial)
        assert fit.effective_rows == (3 if fit.was_compressed else x.size)
        np.testing.assert_allclose(list(fit.coefficients.values()), expected, rtol=1e-10)
        np.testing.assert_allclose(fit.linear_predictors, fitted_eta, rtol=1e-10)
        np.testing.assert_allclose(fit.fitted_values, fitted_mean, rtol=1e-10)
        np.testing.assert_allclose(fit.working_weights, fitted_mean, rtol=1e-10)
        np.testing.assert_allclose(
            fit.working_residuals, (y - fitted_mean) / fitted_mean, atol=1e-10
        )


def test_quasi_mean_variance_matches_poisson_coefficients_and_estimates_dispersion():
    x = np.arange(5.0).repeat(2)
    y = np.array([1.0, 4.0, 3.0, 2.0, 7.0, 5.0, 8.0, 7.0, 8.0, 12.0])
    poisson = smkov.glm(y, {"x": x}, "poisson", threads=1, device="cpu")
    quasi = smkov.glm(
        y, {"x": x}, "quasi", link="log", quasi_variance="mu", threads=1, device="cpu"
    )
    prediction = poisson.predict({"x": x})
    assert quasi.quasi_variance == "mu" and np.isnan(quasi.aic)
    np.testing.assert_allclose(
        list(quasi.coefficients.values()), list(poisson.coefficients.values())
    )
    np.testing.assert_allclose(quasi.predict({"x": x}), prediction)
    np.testing.assert_allclose(quasi.dispersion, np.sum((y - prediction) ** 2 / prediction) / 8)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("compress", "sometimes", "compress"),
        ("keep_fitted", 2, "keep_fitted"),
        ("start", [], "one value per design column"),
        ("start", [0.0], "one value per design column"),
        ("etastart", [0.0], "observations"),
        ("mustart", [1.0, np.inf, 2.0], "finite"),
        ("rank_tolerance", np.nan, "rank_tol"),
        ("quasi_variance", "anything", "Unsupported quasi variance"),
    ],
)
def test_glm_controls_reject_invalid_values(name, value, message):
    with pytest.raises(ValueError, match=message):
        smkov.glm([2, 4, 7], {"x": [0.0, 1.0, 2.0]}, "quasi", **{name: value})


def test_glm_uses_the_selected_gpu():
    device = next((d for d in smkov.devices() if d.index is not None and d.supports_float64), None)
    if device is None:
        pytest.skip("No OpenCL GPU with float64 support.")
    x = np.arange(6.0).repeat(2)
    offset = np.tile([0.0, np.log(2.0)], 6)
    y = np.exp2(1 + x) * np.tile([1, 2], 6)
    fit = smkov.glm(
        y,
        {"x": x},
        "poisson",
        offset=offset,
        threads=1,
        device="gpu",
        gpu_device=device.index,
        gpu_fallback=False,
    )
    assert fit.device == device.name and not fit.fell_back_to_cpu
    assert fit.converged
    np.testing.assert_allclose(list(fit.coefficients.values()), np.log([2.0, 2.0]), rtol=1e-11)


def test_input_is_checked():
    with pytest.raises(ValueError, match="cannot estimate theta"):
        smkov.glm(EXPOSURE.round(), {"age": AGE}, "negbin", device="gpu", gpu_fallback=False)
    with pytest.raises(ValueError, match="'age' must be finite"):
        smkov.glm(ETA, {"age": np.where(AGE > 69, np.nan, AGE)})
    with pytest.raises(ValueError, match="'y' must be finite"):
        smkov.glm(np.where(AGE > 69, np.nan, ETA), {"age": AGE})
    with pytest.raises(ValueError, match="400 observations"):
        smkov.glm(ETA, {"age": AGE[1:]})
    with pytest.raises(ValueError, match="missing values"):
        smkov.glm(ETA, {"sex": [None, *SEX[1:]]})
    with pytest.raises(ValueError, match="at least two"):
        smkov.glm(ETA, {"sex": ["male"] * ROWS})
    with pytest.raises(ValueError, match="family must be one of"):
        smkov.glm(ETA, TERMS, "normal")
    with pytest.raises(ValueError, match="var_power is only used with family='tweedie'"):
        smkov.glm(ETA, {"age": AGE}, "gaussian", var_power=2.0)
    with pytest.raises(ValueError, match="theta is only used with family='negbin'"):
        smkov.glm(EXPOSURE.round(), {"age": AGE}, "poisson", theta=2.0)
    with pytest.raises(ValueError, match="two or more different terms"):
        smkov.glm(ETA, TERMS, interactions=["age"])
    with pytest.raises(ValueError, match="'height'"):
        smkov.glm(ETA, TERMS, interactions=[("age", "height")])
    with pytest.raises(ValueError):
        smkov.glm(ETA - 10, {"age": AGE}, "poisson")
    with pytest.raises(ValueError):
        smkov.glm(ETA, {"age": AGE}, weights=-EXPOSURE)
    fit = smkov.glm(ETA, {"age": AGE, "sex": SEX})
    with pytest.raises(ValueError, match="'other', which is not one of its levels"):
        fit.predict({"age": [1.0], "sex": ["other"]})
    with pytest.raises(ValueError, match="needs a value for the term 'sex'"):
        fit.predict({"age": [1.0]})
    with pytest.raises(ValueError, match="same number of values"):
        fit.predict({"age": [1.0, 2.0], "sex": ["male"]})


def test_extreme_scales_fractional_poisson_and_rank_deficient_polynomials():
    rng = np.random.default_rng(20261207)
    n = 200
    large_value = np.linspace(5e4, 15e5, n)
    large_pow9 = large_value**9
    predictor = rng.uniform(-1.0, 1.0, n)
    response = rng.poisson(np.exp(0.5 + 0.4 * predictor))

    # 1. Extreme predictor scale (~3.8e55) without reparameterisation matches unit-scaled fit.
    unit_scale = 1e55
    ref_ext = smkov.glm(
        response,
        {"scaled": large_pow9 / unit_scale, "predictor": predictor},
        "poisson",
        threads=2,
        device="cpu",
    )
    fit_ext = smkov.glm(
        response,
        {"large_pow9": large_pow9, "predictor": predictor},
        "poisson",
        threads=2,
        device="cpu",
    )
    assert fit_ext.converged
    assert all(math.isfinite(v) for v in fit_ext.coefficients.values())
    np.testing.assert_allclose(
        fit_ext.coefficients["(Intercept)"], ref_ext.coefficients["(Intercept)"], rtol=1e-11
    )
    np.testing.assert_allclose(
        fit_ext.coefficients["large_pow9"] * unit_scale,
        ref_ext.coefficients["scaled"],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        fit_ext.coefficients["predictor"], ref_ext.coefficients["predictor"], rtol=1e-11
    )
    np.testing.assert_allclose(fit_ext.deviance, ref_ext.deviance, rtol=1e-11)
    np.testing.assert_allclose(fit_ext.aic, ref_ext.aic, rtol=1e-11)
    pred_ext, se_ext = fit_ext.predict(
        {"large_pow9": large_pow9, "predictor": predictor}, standard_errors=True
    )
    pred_ref, se_ref = ref_ext.predict(
        {"scaled": large_pow9 / unit_scale, "predictor": predictor}, standard_errors=True
    )
    np.testing.assert_allclose(pred_ext, pred_ref, rtol=1e-10)
    np.testing.assert_allclose(se_ext, se_ref, rtol=1e-9)

    # 2. Fractional Poisson counts match shifted intercept, halved deviance, and AIC = +inf.
    fit_frac = smkov.glm(
        response / 2.0,
        {"large_pow9": large_pow9, "predictor": predictor},
        "poisson",
        threads=2,
        device="cpu",
    )
    assert fit_frac.converged
    assert all(math.isfinite(v) for v in fit_frac.coefficients.values())
    np.testing.assert_allclose(
        fit_frac.coefficients["(Intercept)"],
        ref_ext.coefficients["(Intercept)"] - math.log(2.0),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        fit_frac.coefficients["large_pow9"] * unit_scale,
        ref_ext.coefficients["scaled"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        fit_frac.coefficients["predictor"], ref_ext.coefficients["predictor"], rtol=1e-9
    )
    np.testing.assert_allclose(fit_frac.deviance, ref_ext.deviance / 2.0, rtol=1e-10)
    assert math.isinf(fit_frac.aic) and fit_frac.aic > 0.0

    # 3. Raw cubic polynomial + factor interactions + empty=0 + duplicate=age across seeds:
    #    exact left-to-right aliasing (empty & duplicate NaN, age kept) and no deviance blow-up.
    interactions = [
        ("age", "group"),
        ("age", "segment"),
        ("age2", "group"),
        ("age2", "segment"),
        ("age3", "group"),
        ("age3", "segment"),
        ("group", "segment"),
    ]
    for seed in (20261207, 4, 5, 6):
        prng = np.random.default_rng(seed)
        m = 1500
        age = prng.uniform(20.0, 75.0, m)
        group = prng.choice(list("abcdefghij"), m)
        segment = prng.choice(["A", "B", "C"], m)
        y_pol = prng.poisson(np.exp(-0.5 + 0.01 * age))
        base_terms = {
            "age": age,
            "age2": age**2,
            "age3": age**3,
            "group": group,
            "segment": segment,
        }
        full_terms = {
            **base_terms,
            "empty": np.zeros(m),
            "duplicate": age.copy(),
        }
        ref_pol = smkov.glm(
            y_pol, base_terms, "poisson", interactions=interactions, threads=2, device="cpu"
        )
        fit_pol = smkov.glm(
            y_pol, full_terms, "poisson", interactions=interactions, threads=2, device="cpu"
        )
        assert ref_pol.converged and fit_pol.converged
        assert [name for name, val in fit_pol.coefficients.items() if math.isnan(val)] == [
            "empty",
            "duplicate",
        ]
        np.testing.assert_allclose(fit_pol.deviance, ref_pol.deviance, rtol=1e-10)
        np.testing.assert_allclose(fit_pol.aic, ref_pol.aic, rtol=1e-10)
        for name, ref_val in ref_pol.coefficients.items():
            np.testing.assert_allclose(fit_pol.coefficients[name], ref_val, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(
            fit_pol.predict(full_terms, scale="link"),
            ref_pol.predict(base_terms, scale="link"),
            rtol=1e-8,
        )


def test_extreme_poly9_interactions_near_collinearity_and_sparse_extreme():
    rng = np.random.default_rng(20261209)
    n = 1200
    large_value = np.linspace(5e4, 15e5, n)
    lv_s = large_value * 1e-6
    predictor = rng.uniform(-1.0, 1.0, n)
    tiny_pred = rng.normal(0.0, 1e-18, n)
    noise = rng.uniform(-1.0, 1.0, n)
    near_col = predictor + 1e-6 * noise
    group = rng.choice(["G1", "G2", "G3", "G4"], n)
    segment = rng.choice(["A", "B", "C"], n)
    seg_code = np.where(segment == "A", 0.0, np.where(segment == "B", 1.0, 2.0))
    eta = (
        -0.3
        + 0.35 * lv_s
        - 0.12 * lv_s**2
        + 0.04 * lv_s**9
        + 0.25 * predictor
        + 0.08 * (group == "G2")
        - 0.05 * (lv_s**2) * predictor * seg_code
    )
    response = rng.poisson(np.exp(eta))

    ref = smkov.glm(
        response,
        {
            "lv1": lv_s,
            "lv2": lv_s**2,
            "lv3": lv_s**3,
            "lv6": lv_s**6,
            "lv9": lv_s**9,
            "predictor": predictor,
            "tiny": tiny_pred * 1e18,
            "group": group,
            "segment": segment,
            "noise": noise,
        },
        "poisson",
        interactions=[
            ("lv9", "group"),
            ("lv3", "predictor"),
            ("group", "segment"),
            ("lv2", "predictor", "segment"),
        ],
        threads=1,
        device="cpu",
        max_iterations=50,
        tolerance=1e-11,
    )
    full_terms = {
        "lv1": large_value,
        "lv2": large_value**2,
        "lv3": large_value**3,
        "lv6": large_value**6,
        "lv9": large_value**9,
        "predictor": predictor,
        "tiny": tiny_pred,
        "group": group,
        "segment": segment,
        "empty": np.zeros(n),
        "duplicate": predictor.copy(),
        "near_col": near_col,
    }
    full_ints = [
        ("lv9", "group"),
        ("lv3", "predictor"),
        ("group", "segment"),
        ("lv2", "predictor", "segment"),
    ]
    fit1 = smkov.glm(
        response,
        full_terms,
        "poisson",
        interactions=full_ints,
        threads=1,
        device="cpu",
        max_iterations=50,
        tolerance=1e-11,
    )
    fit4 = smkov.glm(
        response,
        full_terms,
        "poisson",
        interactions=full_ints,
        threads=4,
        device="cpu",
        max_iterations=50,
        tolerance=1e-11,
    )
    assert fit1.converged and fit4.converged
    assert fit1.df_residual == ref.df_residual and fit4.df_residual == ref.df_residual
    assert [name for name, val in fit1.coefficients.items() if math.isnan(val)] == [
        "empty",
        "duplicate",
    ]
    np.testing.assert_allclose(fit1.deviance, ref.deviance, rtol=1e-8)
    np.testing.assert_allclose(fit1.aic, ref.aic, rtol=1e-8)
    np.testing.assert_allclose(fit4.deviance, fit1.deviance, rtol=1e-11)

    p1, se1 = fit1.predict(full_terms, standard_errors=True)
    p4, se4 = fit4.predict(full_terms, standard_errors=True)
    np.testing.assert_allclose(p1, p4, rtol=1e-11)
    np.testing.assert_allclose(se1, se4, rtol=1e-9)

    # Sparse extreme 1e200 missed by 256-row probe
    n_sp = 4096
    x1_sp = rng.normal(0.0, 1.0, n_sp)
    x_sp = np.zeros(n_sp)
    x_sp[[2049, 2051, 2053]] = [1e200, 2e200, 1.5e200]
    x_sp_unit = x_sp * 1e-200
    y_sp = rng.poisson(np.exp(-0.4 + 0.3 * x1_sp + 0.2 * x_sp_unit))
    ref_sp = smkov.glm(y_sp, {"x1": x1_sp, "sp": x_sp_unit}, "poisson", threads=2, device="cpu")
    fit_sp = smkov.glm(y_sp, {"x1": x1_sp, "sp": x_sp}, "poisson", threads=2, device="cpu")
    assert fit_sp.converged and fit_sp.df_residual == ref_sp.df_residual
    np.testing.assert_allclose(fit_sp.deviance, ref_sp.deviance, rtol=1e-11)
    np.testing.assert_allclose(
        fit_sp.coefficients["sp"] * 1e200, ref_sp.coefficients["sp"], rtol=1e-10
    )


def test_coefficient_table_matches_the_printed_inference_and_wald_intervals():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    counts = rng.poisson(np.exp(0.2 + 0.5 * x)).astype(float)
    fit = smkov.glm(counts, {"x": x}, "poisson", threads=1)
    table = fit.to_frame(level=0.9)
    assert isinstance(table, pl.DataFrame)
    assert table["term"].to_list() == list(fit.coefficients)
    errors = np.sqrt(np.diag(fit.covariance))
    np.testing.assert_array_equal(table["std_error"], errors)
    estimate = np.asarray(list(fit.coefficients.values()))
    z = 1.6448536269514722  # the 95% quantile of the standard normal
    np.testing.assert_allclose(table["lower"], estimate - z * errors, rtol=1e-14)
    np.testing.assert_allclose(table["upper"], estimate + z * errors, rtol=1e-14)
    for row in table.iter_rows(named=True):
        assert f"{row['p_value']:.4g}" in str(fit).split(row["term"], 1)[1].splitlines()[0]
    with pytest.raises(ValueError, match="between 0 and 1"):
        fit.to_frame(level=1.0)
