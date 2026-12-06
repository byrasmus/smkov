"""Check that an installed wheel is independently usable as a distribution."""

import os
import runpy
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pytest

import smkov


@pytest.mark.skipif(os.environ.get("SMKOV_TEST_WHEEL") != "1", reason="requires an installed wheel")
def test_installed_wheel_uses_its_own_extension_skill_example_and_model(capsys):
    package = Path(smkov.__file__).resolve().parent
    installed = distribution("smkov")
    assert Path(installed.locate_file("smkov")).resolve() == package
    assert Path(smkov._core.__file__).resolve().parent == package
    skill = Path("agents/smkov-python/SKILL.md")
    source = Path(__file__).parents[1] / "src" / "smkov" / skill
    assert (package / skill).read_bytes() == source.read_bytes()

    example = runpy.run_module("smkov.examples.xgboost_cox", run_name="__main__")
    result = example["result"]
    assert result.probability.shape == (3, 3, 2)
    # Independent XGBoost hazard ratios for the bundled booster at ages 45, 60 and 65.
    hazard = 0.02 * np.array([0.4068605601787567, 0.6451597809791565, 2.3960206508636475])
    np.testing.assert_allclose(result.probability[-1, :, 0], np.exp(-10 * hazard), rtol=2e-8)
    assert "Present value of the death benefit" in capsys.readouterr().out
