"""The examples run, and the portfolio gives the numbers of the R, C++ and C versions."""

import re
import runpy
import warnings
from pathlib import Path

import jact
import jax.numpy as jnp
import numpy as np
import pytest

import smkov

EXAMPLES = Path(__file__).parents[1] / "examples"


def run(name):
    """The variables of an example, whose model must run in the smkov engine."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", smkov.FallbackWarning)
        return runpy.run_path(str(EXAMPLES / name))


def test_portfolio_example():
    result = run("portfolio.py")["result"]
    expected = [
        [0.96640269748309082, 0.014457886499728527, 0.019139416017180708],
        [0.89482629252263568, 0.032181150510158262, 0.07299255696720619],
        [0.684028166243697, 0.056547958674546699, 0.25942387508175596],
    ]
    np.testing.assert_allclose(result.probability[-1], expected, rtol=1e-12)
    np.testing.assert_allclose(
        result.cashflows["yearly"][-1],
        [-14854.078969953487, -7631.3321108711043, 19543.962888331189],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result.cashflows["present_value"],
        [-411210.40723285219, -423575.41655188246, -226535.14978543884],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("name", "horizon", "age"),
    [
        ("glm.py", 20, [35.0, 50.0, 65.0]),
        ("gpu.py", 20, np.linspace(30, 60, 2000)),
        ("neural_net.py", 20, [35.0, 50.0, 65.0]),
        ("rate_tables.py", 15, [35.0, 50.0, 62.0]),
        ("xgboost_cox.py", 10, [45.0, 60.0, 65.0]),
    ],
)
def test_example_gives_the_numbers_of_jact(name, horizon, age):
    scope = run(name)
    space = scope["space"]
    expected = jact.solve(
        scope["model"], space.states[0], horizon, 12, record_every=12, age=jnp.asarray(age)
    )
    every = horizon // (len(scope["result"].probability) - 1)
    np.testing.assert_allclose(
        scope["result"].probability, expected.probability[::every], rtol=1e-11, atol=1e-12
    )


def test_glm_example_recovers_the_rates():
    scope = run("glm.py")
    onset = scope["onset_fit"]
    truth = {"(Intercept)": -5.6 - 0.045 * 30, "age": 0.045}
    for name, value in truth.items():
        assert abs(onset.coefficients[name] - value) < 4 * onset.standard_errors[name]
    mortality = scope["mortality_fit"]
    for name, value in {"duration[(1, 3]]": -0.9, "duration[(3, 25]]": -1.3}.items():
        assert abs(mortality.coefficients[name] - value) < 4 * mortality.standard_errors[name]


def test_neural_net_example_learns_the_rate():
    scope = run("neural_net.py")
    rate = scope["rate_of"](scope["network"], scope["attained_age"], scope["duration"])
    assert np.mean(np.abs(np.log(rate / scope["true_rate"]))) < 0.1


def test_rate_table_example_clamps_and_interpolates_healthy_mortality():
    scope = run("rate_tables.py")
    age = np.array([18.0, 20.0, 22.5, 65.0, 100.0, 105.0])
    expected = np.interp(age, scope["AGES"], scope["healthy_rates"])
    actual = scope["healthy_death"](0.0, 0.0, age=jnp.asarray(age))
    np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-14)


def test_xgboost_example_gives_the_numbers_of_r():
    result = run("xgboost_cox.py")["result"]
    # From inst/examples/xgboost.R, which adds the scores in single precision.
    np.testing.assert_allclose(
        result.probability[-1, :, 0], [0.9218506, 0.8789459, 0.6192760], atol=1e-7
    )
    np.testing.assert_allclose(result.cashflows["pv"], [7099.318, 11005.538, 34812.039], atol=2e-3)


def test_readme_example():
    readme = (EXAMPLES.parent / "README.md").read_text(encoding="utf-8")
    code = "".join(re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL))
    scope = {}
    exec(compile(code, "README.md", "exec"), scope)
    probability = scope["result"].probability
    np.testing.assert_allclose(probability.sum(axis=-1), 1, rtol=1e-12)
    # The rates that generated the data.
    for fit, rate in (("onset", 0.02), ("death", 0.01)):
        coefficients = scope[fit].coefficients
        errors = scope[fit].standard_errors
        truth = {"(Intercept)": np.log(rate) - 3.0, "age": 0.06, "sex[male]": 0.4}
        for name, value in truth.items():
            assert abs(coefficients[name] - value) < 4 * errors[name]


def test_the_skill_is_shipped_and_set_up_for_agents(tmp_path):
    shipped = smkov.agent_skill()
    assert shipped.read_text(encoding="utf-8").startswith("---\nname: smkov-python\n")
    copy = smkov.setup_skill(tmp_path / ".agents")
    assert copy == tmp_path / ".agents" / "skills" / "smkov-python" / "SKILL.md"
    assert copy.read_bytes() == shipped.read_bytes()
    assert smkov.setup_skill(tmp_path / ".agents") == copy  # an up-to-date copy stays
    copy.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        smkov.setup_skill(tmp_path / ".agents")
    smkov.setup_skill(tmp_path / ".agents", overwrite=True)
    assert copy.read_bytes() == shipped.read_bytes()
