"""Formulas and tables in smkov.glm(): the same fit as the explicit terms, element by element."""

import numpy as np
import polars as pl
import pytest

import smkov

RNG = np.random.default_rng(11)
ROWS = 400
TABLE = pl.DataFrame(
    {
        "age": RNG.uniform(30, 80, ROWS),
        "duration": RNG.uniform(0, 6, ROWS),
        "sex": pl.Series(RNG.choice(["male", "female"], ROWS), dtype=pl.Enum(["male", "female"])),
        "region": RNG.choice(["north", "south", "east"], ROWS),
        "years": RNG.uniform(0.2, 1.0, ROWS),
    }
)
TABLE = TABLE.with_columns(
    pl.Series("deaths", RNG.poisson(TABLE["years"] * np.exp(-4 + 0.04 * (TABLE["age"] - 50))))
)


def fit_terms(terms, **options):
    return smkov.glm(
        TABLE["deaths"].to_numpy(),
        terms,
        "poisson",
        offset=np.log(TABLE["years"].to_numpy()),
        threads=1,
        **options,
    )


def fit_formula(formula, **options):
    return smkov.glm(formula, data=TABLE, family="poisson", exposure="years", threads=1, **options)


def same_fit(actual, expected):
    assert list(actual.coefficients) == list(expected.coefficients)
    np.testing.assert_array_equal(
        list(actual.coefficients.values()), list(expected.coefficients.values())
    )
    assert actual.deviance == expected.deviance


@pytest.mark.parametrize(
    ("formula", "terms", "interactions", "intercept"),
    [
        ("deaths ~ age", {"age": TABLE["age"].to_numpy()}, (), True),
        (
            "deaths ~ bs(age, df=4) + bins(duration, [0, 1, 3, 6])",
            {
                "age": smkov.Spline(TABLE["age"].to_numpy(), df=4),
                "duration": smkov.Bins(TABLE["duration"].to_numpy(), [0, 1, 3, 6]),
            },
            (),
            True,
        ),
        (
            "deaths ~ cr(age, df=3) + C(region, reference='south') - 1",
            {
                "age": smkov.Spline(TABLE["age"].to_numpy(), df=3, natural=True),
                "region": smkov.Factor(TABLE["region"].to_numpy(), reference="south"),
            },
            (),
            False,
        ),
        (
            "deaths ~ age*region",
            {"age": TABLE["age"].to_numpy(), "region": TABLE["region"].to_numpy()},
            (("age", "region"),),
            True,
        ),
    ],
)
def test_a_formula_fits_as_its_explicit_terms(formula, terms, interactions, intercept):
    expected = fit_terms(terms, interactions=interactions, intercept=intercept)
    same_fit(fit_formula(formula), expected)


@pytest.mark.parametrize("term", ["sex", "C(sex)"])
def test_an_enum_keeps_the_order_of_its_categories(term):
    fit = fit_formula(f"deaths ~ {term}")
    assert list(fit.coefficients) == ["(Intercept)", "sex[female]"]
    expected = fit_terms({"sex": smkov.Factor(TABLE["sex"].to_numpy(), ["male", "female"])})
    same_fit(fit, expected)


def test_exposure_is_the_log_offset_and_adds_to_an_offset():
    offset = np.full(ROWS, 0.25)
    fit = smkov.glm(
        "deaths ~ age", data=TABLE, family="poisson", exposure="years", offset=offset, threads=1
    )
    expected = smkov.glm(
        TABLE["deaths"].to_numpy(),
        {"age": TABLE["age"].to_numpy()},
        "poisson",
        offset=np.log(TABLE["years"].to_numpy()) + offset,
        threads=1,
    )
    same_fit(fit, expected)


def test_a_formula_fit_predicts_from_a_table():
    fit = fit_formula("deaths ~ bs(age, df=3) + sex")
    new = TABLE.head(5)
    explicit = fit.predict({"age": new["age"].to_numpy(), "sex": new["sex"].to_numpy()})
    np.testing.assert_array_equal(fit.predict(new), explicit)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: smkov.glm("deaths ~ age", family="poisson"), "needs data="),
        (lambda: smkov.glm("deaths ~ age", {"age": [1.0]}, data=TABLE), "not as terms"),
        (lambda: smkov.glm([1.0], data=TABLE), "needs terms"),
        (lambda: fit_formula("deaths ~ height"), "no column 'height'"),
        (lambda: fit_formula("deaths ~ age:region"), "Add age \\+ region"),
        (lambda: fit_formula("deaths ~ age +"), "A term is missing"),
        (lambda: fit_formula("deaths ~ log(age)"), "Unknown function log"),
        (lambda: fit_formula("deaths ~ bs(age, df=__import__('os'))"), "must be literals"),
        (lambda: fit_formula("deaths ~ age", interactions=[("age", "age")]), "in the formula"),
        (
            lambda: smkov.glm(
                "deaths ~ age", data=TABLE, family="poisson", exposure=-TABLE["years"]
            ),
            "exposure must be positive",
        ),
    ],
)
def test_formula_mistakes_are_explained(call, message):
    with pytest.raises((ValueError, TypeError), match=message):
        call()


def test_an_intercept_only_fit_predicts_a_value_for_each_row():
    fit = fit_formula("deaths ~ 1")
    expected = np.exp(fit.coefficients["(Intercept)"])
    np.testing.assert_allclose(fit.predict(TABLE), np.full(TABLE.height, expected), rtol=1e-12)
    np.testing.assert_allclose(fit.predict({"age": [1.0, 2.0]}), [expected] * 2, rtol=1e-12)
    with pytest.raises(ValueError, match="only an intercept"):
        fit.predict({})


def test_an_empty_quasi_variance_is_not_the_default():
    with pytest.raises(ValueError, match="variance"):
        smkov.glm("deaths ~ age", data=TABLE, family="quasi", quasi_variance="")
