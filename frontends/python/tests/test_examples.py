"""The examples run, and the portfolio gives the numbers of the R, C++ and C versions."""

import re
import runpy
from pathlib import Path

import numpy as np

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_portfolio_example():
    result = runpy.run_path(str(EXAMPLES / "portfolio.py"))["result"]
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


def test_readme_example():
    readme = (EXAMPLES.parent / "README.md").read_text(encoding="utf-8")
    (code,) = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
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
