import os
import subprocess
from textwrap import dedent

import jact
import jax.numpy as jnp
import numpy as np
import pytest

import smkov


def _r(code, *paths):
    executable = os.environ.get("SMKOV_TEST_RSCRIPT")
    if not executable:
        pytest.skip("Set SMKOV_TEST_RSCRIPT to run with an installed smkov R package.")
    script = paths[0].parent / "exchange.R"
    script.write_text(dedent(code), encoding="utf-8")
    run = subprocess.run(
        [executable, "--vanilla", str(script), *map(str, paths)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stderr


def _projection(rate):
    def features(t, d, *, age):
        return {"age": age[:, None] + t, "d": d}

    space = jact.StateSpace(["healthy", "dead"], [("healthy", "dead")])
    model = space.build(transitions={("healthy", "dead"): rate.intensity(features)})
    options = dict(initial="healthy", horizon=2, steps_per_unit=4, age=jnp.array([0.3, 0.6]))
    return model, options


def _solve_both(rate, same_result):
    model, options = _projection(rate)
    expected = jact.solve(model, **options)
    native = smkov.solve(
        model, engine="smkov", device="cpu", kernel="generic", threads=1, **options
    )
    same_result(native, expected)


@pytest.fixture
def python_glm(tmp_path):
    age, duration = (grid.ravel() for grid in np.meshgrid(np.linspace(0, 3, 8), [0, 0.5, 1, 2]))
    exposure = np.full(len(age), 100.0)
    events = np.rint(exposure * np.exp(-3.1 + 0.2 * age - 0.35 * duration))
    fit = smkov.glm(
        events,
        {"age": smkov.Spline(age, df=3, natural=True), "d": duration},
        "poisson",
        offset=np.log(exposure),
        threads=1,
        device="cpu",
    )
    file = smkov.export_rate(fit, tmp_path / "python-glm.smrate")
    values = {"age": [0.2, 0.8, 2.4], "d": [0.1, 1.0, 1.5]}
    return file, values, fit.predict(values, threads=1)


def test_python_glm_keeps_numeric_spline_and_predictions(python_glm, same_result):
    file, values, expected = python_glm
    rate = smkov.read_rate(file)
    assert set(rate.inputs) == set(values)
    np.testing.assert_allclose(rate.predict(**values), expected, rtol=1e-12, atol=1e-14)
    _solve_both(rate, same_result)


def _predict_from_r(file, tmp_path, expected):
    output = tmp_path / "predictions"
    _r(
        """
        library(smkov)
        paths <- commandArgs(trailingOnly = TRUE)
        predict_rate <- sm_read_rate(paths[1])
        values <- predict_rate(age = c(0.2, 0.8, 2.4), d = c(0.1, 1.0, 1.5))
        writeLines(sprintf("%.17g", values), paths[2])
        """,
        file,
        output,
    )
    np.testing.assert_allclose(np.loadtxt(output), expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    ("operation", "arguments", "expected"),
    [
        ("<", (np.nan, 1.0), np.nan),
        ("==", (np.nan, 1.0), np.nan),
        ("!=", (np.nan, 1.0), np.nan),
        ("not", (np.nan,), np.nan),
        ("&", (np.nan, 1.0), np.nan),
        ("&", (np.nan, 0.0), 0.0),
        ("|", (np.nan, 0.0), np.nan),
        ("|", (np.nan, 1.0), 1.0),
        ("|", (0.0, 0.0), 0.0),
        ("ifelse", (np.nan, 1.0, 2.0), np.nan),
        ("ifelse", (2.0, 1.0, np.nan), 1.0),
    ],
)
def test_a_missing_value_stays_missing_in_a_rate(tmp_path, operation, arguments, expected):
    # Otherwise a person without an age gets the rate of some age.
    names = [f"x{index}" for index in range(1, len(arguments) + 1)]
    nodes = [f"leaf {name}" for name in names]
    nodes.append(" ".join([operation, *(str(index + 1) for index in range(len(names)))]))
    file = tmp_path / "rate.smrate"
    file.write_text("\n".join(["smkov-rate 1", str(len(nodes)), *nodes, ""]), newline="\n")
    value = smkov.read_rate(file).predict(**dict(zip(names, arguments, strict=True)))
    np.testing.assert_equal(float(value), expected)


def test_a_table_rate_clamps_its_index_and_keeps_a_missing_one(tmp_path):
    file = tmp_path / "table.smrate"
    file.write_text(
        "smkov-rate 1\n4\nleaf age\nconst 0.25\nconst 0.5\nsm_lookup 1 2 3\n", newline="\n"
    )
    age = np.array([np.nan, -np.inf, -1.0, 0.9, 1.0, 5.0, 1e30, np.inf])
    expected = [np.nan, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5]
    np.testing.assert_array_equal(smkov.read_rate(file).predict(age=age), expected)


def test_python_glm_is_readable_in_r(python_glm, tmp_path):
    file, _, expected = python_glm
    _predict_from_r(file, tmp_path, expected)


def test_imported_spline_uses_opencl_when_available(python_glm, same_result):
    file, _, _ = python_glm
    unavailable = _compare_gpu(smkov.read_rate(file), same_result)
    if unavailable is not None:
        pytest.skip(unavailable)


def _compare_gpu(rate, same_result):
    model, options = _projection(rate)
    opts = dict(engine="smkov", kernel="generic", threads=1, **options)
    try:
        gpu = smkov.solve(model, device="gpu", gpu_fallback=False, **opts)
    except ValueError as error:
        if "GPU execution unavailable" not in str(error):
            raise
        return str(error)
    same_result(gpu, smkov.solve(model, device="cpu", **opts))
    return None


def test_r_glm_runs_in_jact_and_on_the_native_engine(tmp_path, same_result):
    file = tmp_path / "r-glm.smrate"
    output = tmp_path / "predictions"
    _r(
        """
        library(smkov)
        paths <- commandArgs(trailingOnly = TRUE)
        train <- expand.grid(age = seq(0, 3, length.out = 9), d = c(0, 0.5, 1, 2))
        train$exposure <- 100
        train$events <- round(with(train, exposure * exp(-3.1 + 0.2 * age - 0.35 * d)))
        fit <- sm_glm(
          events ~ splines::ns(age, df = 3) + d + offset(log(exposure)),
          poisson(), train, threads = 1
        )
        sm_export_rate(fit, paths[1], constants = list(exposure = 1))
        newdata <- data.frame(age = c(0.2, 0.8, 2.4), d = c(0.1, 1.0, 1.5), exposure = 1)
        writeLines(sprintf("%.17g", predict(fit, newdata, type = "response")), paths[2])
        """,
        file,
        output,
    )
    rate = smkov.read_rate(file)
    actual = rate.predict(age=[0.2, 0.8, 2.4], d=[0.1, 1.0, 1.5])
    np.testing.assert_allclose(actual, np.loadtxt(output), rtol=1e-12, atol=1e-14)
    _solve_both(rate, same_result)


def test_r_nnet_runs_in_jact_and_on_the_native_engine(tmp_path, same_result):
    file = tmp_path / "r-nnet.smrate"
    output = tmp_path / "predictions"
    _r(
        """
        library(smkov)
        paths <- commandArgs(trailingOnly = TRUE)
        set.seed(36)
        train <- expand.grid(age = seq(0, 3, length.out = 9), d = c(0, 0.5, 1, 2))
        train$log_rate <- with(train, -3.1 + 0.2 * age - 0.35 * d + 0.1 * sin(age))
        fit <- nnet::nnet(
          log_rate ~ age + d,
          data = train,
          size = 2,
          skip = TRUE,
          linout = TRUE,
          decay = 0.02,
          trace = FALSE,
          maxit = 500
        )
        sm_export_rate(fit, paths[1], log_rate = TRUE)
        newdata <- data.frame(age = c(0.2, 0.8, 2.4), d = c(0.1, 1.0, 1.5))
        writeLines(sprintf("%.17g", exp(predict(fit, newdata))), paths[2])
        """,
        file,
        output,
    )
    rate = smkov.read_rate(file)
    actual = rate.predict(age=[0.2, 0.8, 2.4], d=[0.1, 1.0, 1.5])
    np.testing.assert_allclose(actual, np.loadtxt(output), rtol=1e-12, atol=1e-14)
    _solve_both(rate, same_result)
    _compare_gpu(rate, same_result)


@pytest.fixture
def torch_rate(tmp_path):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    torch.manual_seed(2027)
    model = nn.Sequential(
        nn.Linear(2, 4, dtype=torch.float64),
        nn.Tanh(),
        nn.Sigmoid(),
        nn.Linear(4, 1, dtype=torch.float64),
    )
    x = torch.linspace(0, 2, 24, dtype=torch.float64).reshape(-1, 2)
    y = -3.1 + 0.2 * x[:, 0] - 0.35 * x[:, 1]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    for _ in range(25):
        optimizer.zero_grad()
        torch.mean((model(x)[:, 0] - y) ** 2).backward()
        optimizer.step()
    model.eval()
    file = smkov.export_rate(model, tmp_path / "torch.smrate", inputs=["age", "d"], log_rate=True)
    rows = torch.tensor([[0.2, 0.1], [0.8, 1.0], [2.4, 1.5]], dtype=torch.float64)
    expected = torch.exp(model(rows).detach())[:, 0].cpu().numpy()
    return file, expected


def test_fitted_torch_rates_agree_in_python(torch_rate, same_result):
    file, expected = torch_rate
    rate = smkov.read_rate(file)
    actual = rate.predict(age=[0.2, 0.8, 2.4], d=[0.1, 1.0, 1.5])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    _solve_both(rate, same_result)


def test_fitted_torch_rates_agree_in_r(torch_rate, tmp_path):
    file, expected = torch_rate
    _predict_from_r(file, tmp_path, expected)


@pytest.fixture
def python_booster():
    xgb = pytest.importorskip("xgboost")
    train = np.linspace(30.0, 80.0, 100)
    return xgb.train(
        {"objective": "count:poisson", "max_depth": 3, "nthread": 1},
        xgb.DMatrix(train[:, None], label=np.exp(-5.4 + 0.036 * train), feature_names=["age"]),
        num_boost_round=12,
    )


def _xgboost_survival(file, age):
    forest = smkov.read_rate(file)
    space = jact.StateSpace(["healthy", "dead"], [("healthy", "dead")])
    model = space.build(transitions={("healthy", "dead"): forest.intensity()})
    result = smkov.solve(
        model, "healthy", 2, 4, age=age, record_every=8, engine="smkov", device="cpu", threads=1
    )
    return result.probability[-1, :, 0]


def test_python_xgboost_export_keeps_fitted_rates_and_missing_branches(tmp_path, python_booster):
    xgb = pytest.importorskip("xgboost")
    file = smkov.export_rate(python_booster, tmp_path / "mortality.json")
    age = np.array([35.0, 47.0, 63.0, 80.0, np.nan])
    margin = python_booster.predict(
        xgb.DMatrix(age[:, None], feature_names=["age"]), output_margin=True
    )
    expected = np.exp(-2 * np.exp(margin.astype(float)))
    np.testing.assert_allclose(_xgboost_survival(file, age), expected, rtol=1e-12)


@pytest.mark.parametrize("training", ["python", "r"])
def test_xgboost_json_transfers_a_trained_model_between_r_and_python(tmp_path, training, request):
    xgb = pytest.importorskip("xgboost")
    file = tmp_path / "mortality.json"
    expected_file = tmp_path / "r-occupancy"
    age = np.array([35.0, 47.0, 63.0, 80.0, np.nan])
    if training == "python":
        smkov.export_rate(request.getfixturevalue("python_booster"), file)
    _r(
        """
        library(smkov)
        paths <- commandArgs(trailingOnly = TRUE)
        if (!file.exists(paths[1])) {
          age <- seq(30, 80, length.out = 100)
          data <- xgboost::xgb.DMatrix(matrix(age, ncol = 1, dimnames = list(NULL, "age")),
                                      label = exp(-5.4 + 0.036 * age), nthread = 1)
          booster <- xgboost::xgb.train(
            params = list(objective = "count:poisson", max_depth = 3, nthread = 1),
            data = data, nrounds = 12
          )
          sm_export_rate(booster, paths[1])
        }
        hazard <- sm_read_rate(paths[1])
        space <- state_space(c("healthy", "dead"), "healthy -> dead")
        model <- build_model(space, transitions = list("healthy -> dead" = hazard))
        projected <- solve_model(model, "healthy", 2, 4, threads = 1, device = "cpu",
                                 record_interval = 2,
                                 data = data.frame(age = c(35, 47, 63, 80, NA_real_)))
        writeLines(sprintf("%.17g", projected$probability[2, , "healthy"]), paths[2])
        """,
        file,
        expected_file,
    )
    survival = _xgboost_survival(file, age)
    np.testing.assert_allclose(survival, np.loadtxt(expected_file), rtol=1e-12, atol=1e-14)
    margin = xgb.Booster(model_file=file).predict(
        xgb.DMatrix(age[:, None], feature_names=["age"]), output_margin=True
    )
    np.testing.assert_allclose(survival, np.exp(-2 * np.exp(margin.astype(float))), rtol=1e-12)
