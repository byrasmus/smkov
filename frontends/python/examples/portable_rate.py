"""Fit an annual mortality rate in Python, or project a rate fitted in Python or R."""

import argparse
import sys
from pathlib import Path

import jact
import jax
import numpy as np

import smkov


def train_torch(score, exposure, deaths, target, file):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    x, years, events = [torch.as_tensor(v, dtype=torch.float64) for v in (score, exposure, deaths)]
    model = nn.Sequential(
        nn.Linear(1, 4, dtype=torch.float64), nn.Tanh(), nn.Linear(4, 1, dtype=torch.float64)
    )
    with torch.no_grad():
        model[-1].bias.fill_(np.log(deaths.sum() / exposure.sum()))
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=80, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        log_rate = model(x[:, None])[:, 0]
        objective = (years * log_rate.exp() - events * log_rate).mean()
        objective.backward()
        return objective

    optimizer.step(loss)
    model.eval()
    with torch.no_grad():
        rate = model(torch.as_tensor(target[:, None], dtype=torch.float64))[:, 0].exp().numpy()
    smkov.export_rate(model, file, inputs=["age_score"], log_rate=True)
    return rate


def train_xgboost(score, exposure, deaths, target, file):
    import xgboost as xgb

    dtrain = xgb.DMatrix(
        score[:, None],
        label=deaths / exposure,
        weight=exposure,
        feature_names=["age_score"],
        nthread=1,
    )
    booster = xgb.train(
        {"objective": "count:poisson", "max_depth": 2, "eta": 0.3, "nthread": 1, "seed": 42},
        dtrain,
        num_boost_round=16,
    )
    margin = booster.predict(
        xgb.DMatrix(target[:, None], feature_names=["age_score"], nthread=1),
        output_margin=True,
    )
    smkov.export_rate(booster, file)
    return np.exp(margin.astype(float))


def train(family, observations, output):
    data = np.genfromtxt(observations, delimiter=",", names=True, dtype=None, encoding="utf-8")
    training = data[data["split"] == "train"]
    held_out = data[data["split"] == "validation"]
    score = (training["age"] - 55) / 15
    target = (held_out["age"] - 55) / 15
    exposure, deaths = training["exposure"], training["deaths"]
    output.mkdir(parents=True, exist_ok=True)
    file = output / ("mortality.json" if family == "xgboost" else "mortality.smrate")
    if family == "glm":
        fit = smkov.glm(
            deaths,
            {"age_score": score},
            "poisson",
            offset=np.log(exposure),
            threads=1,
            device="cpu",
        )
        rate = fit.predict({"age_score": target}, threads=1)
        smkov.export_rate(fit, file)
    elif family == "xgboost":
        rate = train_xgboost(score, exposure, deaths, target, file)
    else:
        rate = train_torch(score, exposure, deaths, target, file)

    # Record predictions from the fitted training object before reading the model file.
    observed = held_out["deaths"] / held_out["exposure"]
    np.testing.assert_allclose(rate, observed, rtol=0.15)
    np.savetxt(
        output / "reference.csv",
        np.column_stack((target, rate)),
        header="age_score,rate",
        delimiter=",",
        comments="",
        fmt="%.17g",
    )


def project(file, reference, device):
    score, expected_rate = np.loadtxt(reference, delimiter=",", skiprows=1, unpack=True)
    rate = smkov.read_rate(file)
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    if isinstance(rate, smkov.XGBoostModel):
        intensity = rate.intensity()
    else:
        intensity = rate.intensity(lambda t, d, *, age_score: {"age_score": age_score[:, None]})
    model = space.build(transitions={("alive", "dead"): intensity})
    with jax.enable_x64(True):
        if isinstance(rate, smkov.FittedRate):
            np.testing.assert_allclose(rate.predict(age_score=score), expected_rate, rtol=1e-12)
        result = smkov.solve(
            model,
            "alive",
            2,
            4,
            age_score=score,
            record_every=1,
            threads=1,
            engine="smkov",
            kernel="generic",
            device=device,
            gpu_fallback=False,
        )
        log_alive = -np.linspace(0, 2, 9)[:, None] * expected_rate
        expected = np.stack((np.exp(log_alive), -np.expm1(log_alive)), -1)
        np.testing.assert_allclose(result.probability, expected, rtol=1e-12, atol=1e-14)
        jact_result = jact.solve(model, "alive", 2, 4, age_score=score, record_every=1)
        np.testing.assert_allclose(jact_result.probability, expected, rtol=1e-12, atol=1e-14)
    print("age_score,alive_at_2,dead_at_2")
    np.savetxt(
        sys.stdout, np.column_stack((score, result.probability[-1])), delimiter=",", fmt="%.17g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_command = commands.add_parser("train")
    fit_command.add_argument("family", choices=("glm", "torch", "xgboost"))
    fit_command.add_argument("observations", type=Path)
    fit_command.add_argument("output", type=Path)
    solve_command = commands.add_parser("project")
    solve_command.add_argument("file", type=Path)
    solve_command.add_argument("reference", type=Path)
    solve_command.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    if args.command == "train":
        train(args.family, args.observations, args.output)
    else:
        project(args.file, args.reference, args.device)
