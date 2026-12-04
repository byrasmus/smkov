"""A saved XGBoost model as a transition rate. The file is a small Cox model in one feature.

With your own booster, save it as JSON and read it without the xgboost package:

    booster = xgboost.train({"objective": "survival:cox", "max_depth": 3}, data, 100)
    booster.save_model("mortality.json")
"""

from pathlib import Path

import jact
import numpy as np
from jact import cashflows as cf

import smkov

booster = smkov.read_xgboost(Path(__file__).with_name("xgboost-cox.json"))

# A Cox model predicts hazard ratios, so it needs the baseline hazard.
mortality = booster.intensity(lambda t, d, *, age: {"age": age[:, None]}, baseline=0.02)

space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
model = space.build(transitions={("alive", "dead"): mortality})
result = smkov.solve(
    model,
    initial="alive",
    horizon=10,
    steps_per_unit=12,
    record_every=60,
    cashflows=space.cashflows(
        {"death": cf.TransitionLump({("alive", "dead"): lambda t, d, **_: 100000.0})}
    ),
    cashflow_views={"pv": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True)},
    age=[45.0, 60.0, 65.0],
)

if __name__ == "__main__":
    print("Alive after 10 years:", np.round(result.probability[-1, :, 0], 4))
    print("Present value of the death benefit:", np.round(result.cashflows["pv"], 2))
