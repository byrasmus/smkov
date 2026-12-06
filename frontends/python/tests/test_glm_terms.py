"""Splines, bins, terms with several columns and larger interactions of smkov.glm().

The numbers of R are from stats::glm(), splines::bs(), splines::ns() and cut() on the same data.
"""

import itertools

import jact
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.interpolate

import smkov
from smkov._lowering import InputLayout, lower_function

AGE = np.asarray([21.0, 25, 32, 38, 41, 47, 52, 58, 63, 70])
DURATION = np.asarray([0.5, 3, 1, 4, 2.5, 0.2, 6, 1.5, 5, 2])
SEX = np.asarray(list("fmmffmfmmf"))
EVENTS = np.asarray([2.0, 4, 1, 6, 3, 7, 5, 9, 12, 10])
EXPOSURE = np.asarray([10.0, 12, 9, 14, 10, 15, 9, 13, 14, 11])
# Below, between and above the fitted ages.
NEW = {"age": np.asarray([15.0, 30, 60, 80]), "sex": list("fmmf"), "duration": np.ones(4)}


def estimates(fit):
    return list(fit.coefficients.values())


@pytest.fixture(scope="module")
def natural():
    return smkov.glm(
        EVENTS,
        {"age": smkov.Spline(AGE, df=3, natural=True), "sex": SEX, "duration": DURATION},
        "poisson",
        interactions=[("sex", "duration")],
        offset=np.log(EXPOSURE),
        tolerance=1e-15,
        max_iterations=50,
    )


@pytest.fixture(scope="module")
def cubic():
    return smkov.glm(EVENTS / EXPOSURE, {"age": smkov.Spline(AGE, df=4), "sex": SEX})


def test_natural_spline_fit_equals_r(natural):
    expected = [
        -1.5301567668705,
        0.871231441200006,
        1.33085096871196,
        1.24967018159122,
        0.0466894797694185,
        0.0408086119938735,
        -0.00171440629651416,
    ]
    names = "(Intercept) age[0] age[1] age[2] sex[m] duration sex[m]:duration".split()
    assert list(natural.coefficients) == names
    np.testing.assert_allclose(estimates(natural), expected, rtol=1e-9)
    np.testing.assert_allclose(
        list(natural.standard_errors.values())[:4],
        [0.67009918706807, 0.820936602142041, 1.27671529958014, 0.449577913380996],
        rtol=1e-8,
    )
    np.testing.assert_allclose(natural.log_likelihood, -18.1114666014825, rtol=1e-12)
    np.testing.assert_allclose(natural.bic, 52.3410288539234, rtol=1e-12)
    np.testing.assert_allclose(natural.aic, 50.222933202965, rtol=1e-12)
    assert natural.observations == 10
    np.testing.assert_allclose(
        natural.predict(NEW, scale="link"),
        [-1.55129521225696, -1.3348456137225, -0.367397817001188, 0.101518805771671],
        rtol=1e-9,
    )


def test_term_predictions_equal_r(natural):
    parts, errors = natural.predict(
        {"age": AGE[:3], "sex": SEX[:3], "duration": DURATION[:3]},
        scale="terms",
        standard_errors=True,
    )
    expected = {
        "age": (
            [-0.581666491652828, -0.538910510432075, -0.437776228809646],
            [0.512478214584876, 0.323260616559029, 0.231485222718863],
        ),
        "sex": (
            [-0.0233447398847093, 0.0233447398847093, 0.0233447398847093],
            [0.433029072385607, 0.433029072385607, 0.433029072385607],
        ),
        "duration": (
            [-0.0844738268273181, 0.0175477031573656, -0.0640695208303813],
            [0.363303989273854, 0.0754689446317669, 0.27554940249273],
        ),
        "sex:duration": (
            [0.00183441473727016, -0.00330880415227234, 0.000120008440755992],
            [0.254288967403018, 0.458670754287686, 0.0166357268394498],
        ),
    }
    assert list(parts) == list(errors) == list(expected)
    for name, (values, uncertainty) in expected.items():
        np.testing.assert_allclose(parts[name], values, atol=1e-9, err_msg=name)
        np.testing.assert_allclose(errors[name], uncertainty, rtol=1e-7, err_msg=name)
    # Without an intercept nothing takes up the means, so the parts are the linear predictor.
    plain = smkov.glm(EVENTS, {"age": AGE, "duration": DURATION}, intercept=False)
    terms = {"age": AGE, "duration": DURATION}
    parts = plain.predict(terms, scale="terms")
    np.testing.assert_allclose(sum(parts.values()), plain.predict(terms), rtol=1e-12)


def test_b_spline_fit_equals_r(cubic):
    np.testing.assert_allclose(
        estimates(cubic),
        [
            0.240944138049033,
            0.00715228028390496,
            0.0165265463898968,
            0.652713546249168,
            0.676642324096423,
            -0.0156436082327747,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(cubic.log_likelihood, 12.2195769100398, rtol=1e-12)
    np.testing.assert_allclose(cubic.bic, -8.32105816912133, rtol=1e-12)
    np.testing.assert_allclose(
        cubic.predict(NEW),
        [0.232284250877798, 0.240871945491773, 0.763029121118061, 0.778121643765841],
        rtol=1e-9,
    )


@pytest.mark.parametrize("degree", [1, 2, 3, 5])
def test_spline_columns_equal_scipy(degree):
    knots = [30.0, 45.0, 52.0]
    term = smkov._terms.make_term(
        "x", smkov.Spline(AGE, knots=knots, degree=degree, boundary=(20, 71)), len(AGE)
    )
    padded = np.concatenate([[20.0] * (degree + 1), knots, [71.0] * (degree + 1)])
    expected = scipy.interpolate.BSpline.design_matrix(AGE, padded, degree).toarray()[:, 1:]
    np.testing.assert_allclose(np.stack(term.data, axis=1), expected, atol=1e-14)


def test_bins_equal_cut_in_r():
    terms = {"age": smkov.Bins(AGE, [20, 35, 50, 70])}
    options = {"offset": np.log(EXPOSURE), "tolerance": 1e-15, "max_iterations": 50}
    fit = smkov.glm(EVENTS, terms, "poisson", **options)
    assert list(fit.coefficients) == ["(Intercept)", "age[(35, 50]]", "age[(50, 70]]"]
    np.testing.assert_allclose(
        estimates(fit), [-1.48807705542983, 0.597104131539968, 1.22144839217588], rtol=1e-10
    )
    closed = smkov.glm(EVENTS, {"age": smkov.Bins(AGE, [21, 38, 71], right=False)})
    expected = [EVENTS[AGE < 38].mean(), EVENTS[AGE >= 38].mean()]
    np.testing.assert_allclose(closed.predict({"age": [21.0, 38.0]}), expected, rtol=1e-12)


RNG = np.random.default_rng(3)
ROWS = 300
DATA = {
    "x": RNG.normal(size=ROWS),
    "pair": RNG.normal(size=(ROWS, 2)),
    "sex": RNG.choice(["f", "m"], ROWS),
    "region": RNG.choice(["a", "b", "c"], ROWS),
}


def columns_of(name):
    values = DATA[name]
    if name in ("x", "pair"):
        return values.reshape(ROWS, -1).T
    return np.stack([values == level for level in sorted(set(values))[1:]]).astype(float)


@pytest.mark.parametrize(
    "interactions",
    [
        [("x", "pair")],
        [("pair", "region")],
        [("region", "pair"), ("sex", "region", "x")],
        [("sex", "region"), ("pair", "sex", "region")],
        [("pair", "x", "region", "sex")],
    ],
    ids=str,
)
def test_interactions_equal_least_squares(interactions):
    response = RNG.normal(size=ROWS)
    columns = [np.ones((1, ROWS)), *map(columns_of, DATA)]
    for names in interactions:
        cells = itertools.product(*(columns_of(name) for name in names))
        columns.append(np.stack([np.prod(cell, axis=0) for cell in cells]))
    design = np.concatenate(columns).T
    expected = design @ np.linalg.lstsq(design, response, rcond=None)[0]
    fit = smkov.glm(response, DATA, interactions=interactions)
    assert len(fit.coefficients) == design.shape[1]
    np.testing.assert_allclose(fit.predict(DATA), expected, atol=1e-10)
    # Each estimate belongs to the column that its name describes.
    by_name = dict(zip(fit.coefficients, estimates(fit), strict=True))
    solution = np.linalg.lstsq(design, response, rcond=None)[0]
    np.testing.assert_allclose(sorted(by_name.values()), sorted(solution), atol=1e-9)
    codes = {name: fit.encode(name, DATA[name]) for name in ("sex", "region")}
    rate = fit.intensity(lambda t, d: {**DATA, **codes})
    np.testing.assert_allclose(rate(0.0, 0.0), expected, atol=1e-10)


def test_names_of_an_interaction_follow_its_columns():
    response = (DATA["sex"] == "m") * (DATA["region"] == "c") * DATA["pair"][:, 1]
    fit = smkov.glm(response, DATA, interactions=[("pair", "sex", "region"), ("pair", "region")])
    largest = max(fit.coefficients, key=lambda name: abs(fit.coefficients[name]))
    assert largest == "pair[1]:sex[m]:region[c]"
    np.testing.assert_allclose(fit.coefficients[largest], 1.0, rtol=1e-12)


@pytest.mark.parametrize(
    "spline",
    [
        {"df": 4},
        {"df": 5, "degree": 2},
        {"knots": [40.0], "degree": 1},
        {"df": 3, "natural": True},
        {"df": 1, "natural": True},
        {"knots": [], "boundary": (30, 60)},
    ],
    ids=str,
)
def test_spline_rates_equal_predictions_also_outside_the_data(spline):
    terms = {"age": smkov.Spline(AGE, **spline), "sex": SEX}
    fit = smkov.glm(EVENTS, terms, interactions=[("sex", "age")] if len(spline) == 1 else ())
    ages = np.concatenate([np.linspace(5, 90, 171), AGE])
    sexes = np.resize(["f", "m"], len(ages))
    rate = fit.intensity(lambda t, d, *, age, sex: {"age": age + t, "sex": sex})
    np.testing.assert_allclose(
        rate(0.0, 0.0, age=jnp.asarray(ages), sex=jnp.asarray(fit.encode("sex", sexes))),
        fit.predict({"age": ages, "sex": sexes}),
        rtol=1e-9,
        atol=1e-9,
    )


def test_splines_and_bins_run_in_the_engine(has_machine_code):
    """A rate with a spline in age and bins of duration against the predictions of the fit."""
    terms = {"age": smkov.Spline(AGE, df=4), "duration": smkov.Bins(DURATION, [0, 2, 7])}
    fit = smkov.glm(EVENTS, terms, "poisson", offset=np.log(EXPOSURE * 20))

    def features(t, d, *, age):
        return {"age": age[:, None] + t, "duration": d}

    rate = fit.intensity(features)
    layout = InputLayout(((2,),), (np.float64,), 2, 61)
    (lowered,) = lower_function(
        lambda t, d, age: rate(t, d, age=age)[None], layout, uses_duration=True
    )
    assert lowered.is_machine_code or not has_machine_code
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    ages = jnp.asarray([30.0, 55.0])
    options = {"initial": "alive", "horizon": 5, "steps_per_unit": 12, "age": ages}
    model = space.build(transitions={("alive", "dead"): rate})
    result = smkov.solve(model, engine="smkov", **options)
    midpoints = (np.arange(60) + 0.5) / 12
    for person, age in enumerate([30.0, 55.0]):
        rates = fit.predict({"age": age + midpoints, "duration": midpoints})
        np.testing.assert_allclose(
            result.probability[-1, person, 0], np.exp(-rates.sum() / 12), rtol=1e-11
        )


def test_numbers_outside_the_bins_have_no_rate():
    fit = smkov.glm(EVENTS, {"age": smkov.Bins(AGE, [20, 35, 50, 70])})
    rate = fit.intensity(lambda t, d, *, age: {"age": age[:, None] + t})
    with pytest.raises(ValueError, match="outside its bins"):
        fit.predict({"age": [71.0]})
    assert jnp.isnan(rate(0.0, 0.0, age=jnp.asarray([20.0, 71.0]))).all()
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): rate})
    with pytest.raises(ValueError, match="finite"):
        smkov.solve(model, "alive", 5, 12, engine="smkov", age=jnp.asarray([68.0]))


def test_printed_fit_has_the_p_values_of_r(natural, cubic):
    text = str(natural).splitlines()
    assert text[0] == "poisson family, log link, 10 observations"
    assert text[1].split() == ["estimate", "std.", "error", "z", "p-value"]
    for line, p_value in zip(
        text[2:],
        [0.0224022259629575, 0.28856939946908, 0.297225199158181, 0.00544171664437118]
        + [0.956997006, 0.816137611100825, 0.994244191884496],
        strict=False,
    ):
        assert float(line.split()[-1]) == pytest.approx(p_value, rel=1e-3)
    # An estimated dispersion gives the t distribution.
    assert float(str(cubic).splitlines()[2].split()[-1]) == pytest.approx(0.08565178, rel=1e-3)
    penalised = smkov.glm(EVENTS, {"age": AGE}, penalty=0.1)
    assert "p-value" not in str(penalised)


def test_terms_are_checked():
    def fit(values, **arguments):
        smkov.glm(EVENTS, {"age": values, "sex": SEX}, **arguments)

    for spline, message in [
        (smkov.Spline(AGE), "either df or knots"),
        (smkov.Spline(AGE, df=4, knots=[40]), "either df or knots"),
        (smkov.Spline(AGE, df=2), "df of at least 3"),
        (smkov.Spline(AGE, df=4, degree=0), "degree of at least 1"),
        (smkov.Spline(AGE, df=4, degree=2, natural=True), "3 if it is natural"),
        (smkov.Spline(AGE, knots=[80]), "between its boundaries"),
        (smkov.Spline(np.array([0.0] * 8 + [0.5, 1.0]), df=5), "coincide with its boundaries"),
        (smkov.Spline(np.array([0.0, 0.5] + [1.0] * 8), df=5), "coincide with its boundaries"),
        (smkov.Spline(AGE, df=4, boundary=(60, 30)), "lower boundary below"),
        (smkov.Spline(AGE, df=4, boundary=(0, float("inf"))), "lower boundary below"),
        (smkov.Spline(AGE, df=4, boundary=(0, 10)), "no values between"),
        (smkov.Spline(np.ones(10), df=4), "lower boundary below"),
        (smkov.Spline(np.where(AGE > 60, np.nan, AGE), df=4), "must be finite"),
        (smkov.Spline(AGE, knots=[40], degree=40), "not supported"),
        (smkov.Bins(AGE, [20, 70]), "at least three increasing edges"),
        (smkov.Bins(AGE, [20, 70, 40]), "at least three increasing edges"),
        (smkov.Bins(AGE, [20, 40, 60]), "outside its bins"),
        (smkov.Bins(AGE, [0, 10, 40, 70]), "has no observations"),
        (smkov.Factor(SEX, levels=["f", "m", "x"]), "has no observations"),
        (np.ones((10, 2, 2)), "one value per observation"),
        (np.ones((10, 0)), "one value per observation"),
        (np.full((10, 2), np.inf), "must be finite"),
        (smkov.Spline(AGE[1:], df=4), "10 observations"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit(spline)
    with pytest.raises(ValueError, match="two or more different terms"):
        fit(AGE, interactions=[("age", "age", "sex")])
    with pytest.raises(ValueError, match="same terms twice"):
        fit(AGE, interactions=[("age", "sex"), ("sex", "age")])
    two = smkov.glm(EVENTS, {"pair": np.stack([AGE, DURATION], axis=1)})
    with pytest.raises(ValueError, match="must have 2 columns"):
        two.predict({"pair": np.ones((3, 3))})
    with pytest.raises(ValueError, match="scale must be"):
        two.predict({"pair": np.ones((3, 2))}, scale="mean")
    with pytest.raises(ValueError, match="offset is not part"):
        two.predict({"pair": np.ones((3, 2))}, scale="terms", offset=np.ones(3))


def test_spline_threads_forwarded_to_core_in_fit_and_predict(monkeypatch):
    seen: list[int] = []
    real_spline_basis = smkov._terms._core.spline_basis

    def spy_spline_basis(*args, **kwargs):
        seen.append(args[-1] if len(args) >= 6 else kwargs["threads"])
        return real_spline_basis(*args, **kwargs)

    monkeypatch.setattr(smkov._terms._core, "spline_basis", spy_spline_basis)
    fit = smkov.glm(EVENTS, {"age": smkov.Spline(AGE, df=4)}, threads=1)
    fit.predict({"age": AGE}, threads=1)
    assert seen == [1, 1]


def test_factor_codes_vectorized_edge_cases():
    # String factor: exact codes, unknown string longer than any level, object array with None.
    fit = smkov.glm(EVENTS, {"sex": SEX})
    np.testing.assert_array_equal(fit.encode("sex", SEX), np.where(SEX == "f", 0, 1))
    with pytest.raises(ValueError, match="one value per observation"):
        fit.encode("sex", [])
    with pytest.raises(ValueError, match="much_longer_unknown_level"):
        fit.encode("sex", np.array(["f", "much_longer_unknown_level", "m"]))
    with pytest.raises(ValueError, match="None"):
        fit.encode("sex", np.array(["f", None], dtype=object))

    # Integer and float factors: NaN rejection and cross-kind fallback.
    int_codes = np.array([10, 20, 30, 10, 20, 30, 10, 20, 30, 10])
    fit_int = smkov.glm(EVENTS, {"grp": smkov.Factor(int_codes)})
    np.testing.assert_array_equal(fit_int.encode("grp", np.array([30, 10, 20])), [2, 0, 1])
    with pytest.raises(ValueError, match="99"):
        fit_int.encode("grp", np.array([10, 99]))
    with pytest.raises(ValueError, match="nan"):
        fit_int.encode("grp", np.array([10.0, float("nan")]))
