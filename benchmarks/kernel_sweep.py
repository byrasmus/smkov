"""Paired timing of the generic and the compiled kernel over generated models.

The default kernel switches to the compiled kernel as soon as it is ready, so the compiled
kernel must never be slower (AGENTS.md). This script generates JACT models that vary the
state space, the rates, payments and events, the duration limits, the grid, the number of
people and threads, solves each with both kernels in alternating order and lists every
model where the compiled kernel loses beyond the noise. It also checks that both kernels
give the same numbers.

Usage with the smkov build under test installed:

    python benchmarks/kernel_sweep.py --models 60 --seed 1 --out timing.jsonl
    python benchmarks/kernel_sweep.py --replay timing.jsonl --only 17,23

Each line of the output describes one model (seed, features) and its timings.
Wrong numbers, missing execution reports and fallbacks fail every run.
Use --strict on a quiet machine to fail on measured slowdowns as well.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings

import jact
import jax
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf

import smkov

jax.config.update("jax_enable_x64", True)

RATE_KINDS = (
    "const",
    "age",
    "duration",
    "smooth",
    "time_switch",
    "duration_switch",
    "mlp",
    "mlp_time",
    "mlp_switch",
    "shared",
)
PAYMENT_KINDS = (
    "const",
    "age",
    "duration",
    "smooth",
    "duration_switch",
    "mlp",
    "shared",
)
PARITY_ATOL = 1e-12
PARITY_RTOL = 1e-12


def network(seed: int):
    """A 3-layer 32-wide MLP of one input, as a function of a JAX array."""
    rng = np.random.default_rng(seed)
    weights = jnp.asarray(rng.normal(size=(32, 32)) / 6)
    freqs = jnp.asarray(np.linspace(0.1, 1.0, 32))

    def mlp(z):
        f = jnp.sin(z[..., None] * freqs)
        for _ in range(3):
            f = jnp.tanh(f @ weights)
        return jax.nn.sigmoid(f.mean(axis=-1))

    return mlp


def shared_field(kind: str, mlp):
    """The field that 'shared' rates and payments use: cheap or a network."""
    if kind == "mlp":
        return lambda t, d, x: mlp(d + x[:, None] + 0.01 * t)
    return lambda t, d, x: jnp.sin(3.0 * (d + x[:, None] + 0.1 * t) ** 2)


def rate_function(
    kind: str, rng: np.random.Generator, mlp, field, level: float, horizon: float
):
    """A positive rate of kind `kind` around `level`."""
    a = level * rng.uniform(0.5, 1.5)
    if kind == "const":
        return lambda t, d, **_: a + 0.0 * d
    if kind == "age":
        k = rng.uniform(0.03, 0.09)
        return lambda t, d, *, age, **_: (
            a * jnp.exp(k * (age[:, None] + t - 40.0)) + 0.0 * d
        )
    if kind == "duration":
        b = rng.uniform(0.3, 1.5)
        return lambda t, d, **_: a * (1.0 + 3.0 * jnp.exp(-b * d))
    if kind == "smooth":
        return lambda t, d, *, x, **_: (
            a * (1.0 + 0.5 * jnp.sin(t + 2.0 * d + x[:, None]))
        )
    if kind == "time_switch":
        t0 = rng.uniform(0.2, 0.9)

        def switched(t, d, *, x, **_):
            return jnp.where(
                t >= t0 * horizon, a * (1.0 + 0.5 * jnp.cos(d + x[:, None])), 0.0
            )

        return switched
    if kind == "duration_switch":
        cut = rng.uniform(0.25, 2.0)
        return lambda t, d, **_: jnp.where(d >= cut, a, 0.2 * a) + 0.0 * t
    if kind == "mlp":
        return lambda t, d, *, x, **_: a * (0.5 + mlp(d + x[:, None]))
    if kind == "mlp_time":
        return lambda t, d, *, x, **_: a * (0.5 + mlp(d + x[:, None] + 0.01 * t))
    if kind == "mlp_switch":
        t1 = rng.uniform(0.2, 0.9)
        return lambda t, d, *, x, **_: jnp.where(
            t >= t1 * horizon, a * (0.5 + mlp(d + x[:, None])), 0.0
        )
    if kind == "shared":
        b = rng.uniform(0.2, 0.8)
        return lambda t, d, *, x, **_: a * (1.0 + b * field(t, d, x))
    raise ValueError(kind)


def payment_function(kind: str, rng: np.random.Generator, mlp, field, horizon: float):
    """A payment amount of kind `kind`."""
    if kind == "shared":
        b = rng.uniform(1.0, 5.0)
        return lambda t, d, *, x, **_: 1.0 + b * field(t, d, x)
    sign = -1.0 if rng.random() < 0.3 else 1.0
    rate = rate_function(kind, rng, mlp, field, 10.0, horizon)
    return lambda t, d, **kw: sign * rate(t, d, **kw)


def generate(seed: int) -> dict:
    """The features of model `seed`: everything that build() needs, as plain data."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    absorbing = n >= 3 and rng.random() < 0.7
    live = n - 1 if absorbing else n
    pairs = []
    for i in range(live):
        targets = [j for j in range(n) if j != i]
        count = int(rng.integers(1, min(3, len(targets)) + 1))
        pairs += [(i, int(j)) for j in rng.choice(targets, size=count, replace=False)]
    expensive = rng.random() < 0.35
    rate_kinds = [k for k in RATE_KINDS if expensive or not k.startswith("mlp")]
    pay_kinds = [k for k in PAYMENT_KINDS if expensive or k != "mlp"]
    rates = {f"{i}>{j}": str(rng.choice(rate_kinds)) for i, j in pairs}
    payments = {}
    if rng.random() < 0.75:
        for s in rng.choice(live, size=int(rng.integers(1, live + 1)), replace=False):
            payments[f"rate:{s}"] = str(rng.choice(pay_kinds))
        for i, j in pairs:
            if rng.random() < 0.4:
                payments[f"lump:{i}>{j}"] = str(rng.choice(pay_kinds))
    events = []
    if payments and rng.random() < 0.3:
        events.append("scheduled")
    if payments and rng.random() < 0.3:
        events.append("duration")
    limits = {}
    if rng.random() < 0.4:
        for name in ("intensity", "payment", "probability"):
            if rng.random() < 0.6:
                limits[name] = float(rng.choice([1.0, 2.0]))
    horizon = int(rng.choice([5, 10, 20, 40]))
    spu = int(rng.choice([4, 12]))
    people = int(rng.choice([1, 8, 64, 512]))
    if expensive:
        people = min(people, 64)
        horizon = min(horizon, 20)
    return {
        "seed": seed,
        "states": n,
        "absorbing": absorbing,
        "rates": rates,
        "payments": payments,
        "events": events,
        "limits": limits,
        "field": "mlp" if expensive and rng.random() < 0.5 else "cheap",
        "horizon": horizon,
        "spu": spu,
        "people": people,
        "threads": int(rng.choice([1, 4])),
        # a solve needs an output: probabilities when there are no payments
        "probability": bool(rng.random() < 0.7) or not payments,
    }


def targeted_specs() -> list[dict]:
    """Fixed acyclic, shared-exit and outlined-kernel workloads."""
    # Acyclic model with duration-dependent exits.
    acyclic = {
        "seed": -1,
        "name": "acyclic_duration",
        "states": 3,
        "absorbing": True,
        "rates": {"0>1": "age", "0>2": "age", "1>2": "duration"},
        "payments": {"rate:1": "const"},
        "events": [],
        "limits": {},
        "field": "cheap",
        "horizon": 20,
        "spu": 12,
        "people": 64,
        "threads": 1,
        "probability": True,
    }
    # Five states sharing identical expensive duration exits (> kMaxCoStepStates = 4)
    # with late-switched activation so support tracking is essential.
    shared5_rates = {
        "0>1": "time_switch",
        "0>2": "time_switch",
        "0>3": "time_switch",
        "0>4": "time_switch",
        "0>5": "time_switch",
    }
    for s in range(1, 6):
        shared5_rates[f"{s}>6"] = "shared"
    shared5 = {
        "seed": -2,
        "name": "shared_exits_late",
        "states": 7,
        "absorbing": True,
        "rates": shared5_rates,
        "payments": {"rate:1": "const", "rate:3": "const"},
        "events": [],
        "limits": {"intensity": 2.0},
        "field": "mlp",
        "horizon": 10,
        "spu": 12,
        "people": 8,
        "threads": 1,
        "probability": True,
        "identical_shared_exits": True,
    }
    # Outlined kernel (S = 34 > kFusedInlineStates = 32) with shared late exits.
    # Reach every state from the initial state, so pruning cannot shrink the kernel.
    outline_rates = {f"0>{s}": "time_switch" for s in range(1, 33)}
    for s in range(1, 33):
        outline_rates[f"{s}>33"] = "shared" if s <= 4 else "duration"
    outline = {
        "seed": -3,
        "name": "outline_late",
        "states": 34,
        "absorbing": True,
        "rates": outline_rates,
        "payments": {"rate:1": "const"},
        "events": [],
        "limits": {"intensity": 2.0},
        "field": "mlp",
        "horizon": 10,
        "spu": 4,
        "people": 4,
        "threads": 1,
        "probability": True,
        "identical_shared_exits": True,
    }
    return [acyclic, shared5, outline]


def build(spec: dict):
    """The JACT model, the cashflows and the inputs of `spec`."""
    rng = np.random.default_rng(10_000 + abs(spec["seed"]))
    mlp = network(abs(spec["seed"]))
    field = shared_field(spec["field"], mlp)
    names = [f"s{i}" for i in range(spec["states"])]
    pairs = [tuple(map(int, key.split(">"))) for key in spec["rates"]]
    space = jact.StateSpace(names, [(names[i], names[j]) for i, j in pairs])
    horizon = float(spec["horizon"])
    shared_exit_fn = None
    if spec.get("identical_shared_exits"):
        shared_exit_fn = rate_function("shared", rng, mlp, field, 0.08, horizon)
    transitions = {}
    for i, j in pairs:
        kind = spec["rates"][f"{i}>{j}"]
        if shared_exit_fn is not None and kind == "shared":
            transitions[(names[i], names[j])] = shared_exit_fn
        else:
            transitions[(names[i], names[j])] = rate_function(
                kind, rng, mlp, field, 0.08, horizon
            )
    model = space.build(transitions=transitions)
    components = {}
    for key, kind in spec["payments"].items():
        what, where = key.split(":")
        amount = payment_function(kind, rng, mlp, field, horizon)
        if what == "rate":
            components[key] = cf.StateRate({names[int(where)]: amount})
        else:
            i, j = map(int, where.split(">"))
            components[key] = cf.TransitionLump({(names[i], names[j]): amount})
    live = spec["states"] - (1 if spec["absorbing"] else 0)
    if "scheduled" in spec["events"]:
        components["scheduled"] = cf.ScheduledEvent(
            when=lambda *, age, **_: jnp.clip(60.0 - age, 0.0, 0.8 * horizon),
            payments={names[0]: lambda t, d, **_: 10.0 + t},
        )
    if "duration" in spec["events"]:
        components["duration"] = cf.DurationEvent(
            at_durations={names[live - 1]: 1.5},
            payments={names[live - 1]: lambda t, d, **_: 3.0 + 0.1 * t},
        )
    cashflows = space.cashflows(components) if components else None
    views = {"total": cf.Total(terminal=True)} if components else None
    people = spec["people"]
    inputs = {
        "age": jnp.asarray(np.linspace(25.0, 65.0, people)),
        "x": jnp.asarray(np.linspace(0.0, 1.0, people)),
    }
    return model, names[0], cashflows, views, inputs


def solver(spec: dict):
    """A function kernel -> complete native solve result for `spec`."""
    model, initial, cashflows, views, inputs = build(spec)
    limits = {f"{k}_duration_limit": v for k, v in spec["limits"].items()}
    extra = {} if spec["probability"] else {"probability": None}

    def run(kernel: str):
        return smkov.solve(
            model,
            initial,
            spec["horizon"],
            spec["spu"],
            cashflows=cashflows,
            cashflow_views=views,
            threads=spec["threads"],
            kernel=kernel,
            device="cpu",
            engine="smkov",
            **limits,
            **extra,
            **inputs,
        )

    return run


def largest_difference(actual, expected) -> float:
    """Worst error as a fraction of the allowed absolute-plus-relative error."""
    actual_leaves, actual_tree = jax.tree_util.tree_flatten_with_path(actual)
    expected_leaves, expected_tree = jax.tree_util.tree_flatten_with_path(expected)
    if actual_tree != expected_tree or not actual_leaves:
        raise ValueError(
            f"different or empty result structure: {actual_tree} vs {expected_tree}"
        )
    worst = 0.0
    for (path, a), (_, b) in zip(actual_leaves, expected_leaves, strict=True):
        x, y = np.asarray(a), np.asarray(b)
        label = jax.tree_util.keystr(path)
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(
                f"{label}: shape or dtype differs: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}"
            )
        if not x.size:
            raise ValueError(f"{label}: empty output in a shared-horizon solve")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{label}: non-finite output in a shared-horizon solve")
        if np.any((x == 0) & (y == 0) & (np.signbit(x) != np.signbit(y))):
            raise ValueError(f"{label}: signed zero differs")
        error = np.abs(x - y) / (PARITY_ATOL + PARITY_RTOL * np.abs(y))
        if np.any(error > 1):
            index = np.unravel_index(error.argmax(), error.shape)
            raise ValueError(
                f"{label}{index}: compiled {x[index]:.17g}, generic {y[index]:.17g}"
            )
        worst = max(worst, float(error.max(initial=0)))
    return worst


def check_path(result, expected: str) -> None:
    report = smkov.report(result)
    if report is None:
        raise RuntimeError(f"{expected} solve has no native execution report")
    if (
        report.kernel != expected
        or report.device != "cpu"
        or report.precision != "float64"
        or report.fallback_reason
    ):
        pending = [
            f"{status.state}: {status.reason or status.structure}"
            for status in smkov.kernels()
            if status.state != "ready"
        ]
        raise RuntimeError(
            f"expected {expected} on CPU in float64, got {report}; kernels: {pending}"
        )


def paired(run, budget: float, least: int = 5) -> tuple[list, list]:
    """Alternating timings of both kernels, at least `least` each, about `budget` s."""
    generic, compiled = [], []
    start = time.perf_counter()
    order = (("generic", "generic", generic), ("auto", "compiled", compiled))
    while len(generic) < least or time.perf_counter() - start < budget:
        for kernel, expected, into in order:
            begin = time.perf_counter()
            result = jax.block_until_ready(run(kernel))
            seconds = time.perf_counter() - begin
            check_path(result, expected)
            into.append(seconds)
        order = order[::-1]
        if len(generic) >= 200:
            break
    return generic, compiled


def measure(spec: dict, budget: float) -> dict:
    out = {"spec": spec}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            run = solver(spec)
            begin = time.perf_counter()
            generic = jax.block_until_ready(run("generic"))
            out["first_generic_ms"] = 1e3 * (time.perf_counter() - begin)
            check_path(generic, "generic")
            out["reachable_states"] = len(generic.states)
            begin = time.perf_counter()
            smkov._kernels.COMPILE_AFTER = 0.0
            compiled = jax.block_until_ready(run("auto"))
            rep = smkov.report(compiled)
            if rep is None or rep.kernel != "compiled":
                smkov.kernels(wait=True, timeout=600)
                compiled = jax.block_until_ready(run("auto"))
            out["ready_s"] = time.perf_counter() - begin
            check_path(compiled, "compiled")
            out["compiled_kernel"] = "compiled"
            out["max_error_fraction"] = largest_difference(compiled, generic)
            times_generic, times_compiled = paired(run, budget)
        except Exception as error:  # noqa: BLE001 - recorded per model
            out["error"] = f"{type(error).__name__}: {error}"
            return out
    fallbacks = [
        str(w.message) for w in caught if isinstance(w.message, smkov.FallbackWarning)
    ]
    if fallbacks:
        out["fallback"] = fallbacks
        return out
    out["generic_ms"] = 1e3 * float(np.median(times_generic))
    out["compiled_ms"] = 1e3 * float(np.median(times_compiled))
    out["generic_min_ms"] = 1e3 * min(times_generic)
    out["compiled_min_ms"] = 1e3 * min(times_compiled)
    out["ratio"] = out["compiled_ms"] / out["generic_ms"]
    out["rounds"] = len(times_generic)
    out["warm_pairs_ms"] = [
        [1e3 * generic, 1e3 * compiled]
        for generic, compiled in zip(times_generic, times_compiled, strict=True)
    ]
    return out


def loses(row: dict, ratio: float, margin_ms: float) -> bool:
    """The compiled kernel is slower beyond the noise: by median and by minimum."""
    if "ratio" not in row:
        return False
    slower = row["compiled_ms"] - row["generic_ms"]
    return (
        row["ratio"] > ratio
        and slower > margin_ms
        and row["compiled_min_ms"] > row["generic_min_ms"] * ratio
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1, help="seed of the first model")
    parser.add_argument("--budget", type=float, default=0.6, help="seconds per model")
    parser.add_argument(
        "--ratio", type=float, default=1.10, help="ratio that counts as slower"
    )
    parser.add_argument("--margin-ms", type=float, default=0.2)
    parser.add_argument(
        "--strict", action="store_true", help="fail on measured slowdowns"
    )
    parser.add_argument("--out", default=None, help="JSONL file for one line per model")
    parser.add_argument(
        "--replay", default=None, help="remeasure the models of a JSONL file"
    )
    parser.add_argument("--only", default=None, help="comma-separated seeds to run")
    parser.add_argument(
        "--targeted",
        action="store_true",
        help="also run fixed acyclic, shared-exit and outlined models",
    )
    args = parser.parse_args()
    if args.models < 0 or args.seed < 0:
        parser.error("--models and --seed must be non-negative")
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be finite and positive")
    if not math.isfinite(args.ratio) or args.ratio < 1:
        parser.error("--ratio must be finite and at least 1")
    if not math.isfinite(args.margin_ms) or args.margin_ms < 0:
        parser.error("--margin-ms must be finite and non-negative")

    specs = {spec["seed"]: spec for spec in targeted_specs()} if args.targeted else {}
    if args.replay:
        with open(args.replay, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                spec = row.get("spec", row)
                specs[spec["seed"]] = spec
    else:
        specs.update(
            (seed, generate(seed)) for seed in range(args.seed, args.seed + args.models)
        )
    if args.only:
        try:
            wanted = {int(s) for s in args.only.split(",")}
        except ValueError:
            parser.error("--only expects comma-separated integer seeds")
        if missing := wanted - specs.keys():
            parser.error(f"seeds not selected: {sorted(missing)}")
        specs = {seed: spec for seed, spec in specs.items() if seed in wanted}
    if not specs:
        parser.error("no models selected")

    print(
        f"Python {sys.version.split()[0]}, JAX {jax.__version__}, smkov at {smkov.__file__}",
        flush=True,
    )
    rows = []
    sink = open(args.out, "a", encoding="utf-8") if args.out else None  # noqa: SIM115
    try:
        for seed, spec in specs.items():
            row = measure(spec, args.budget)
            rows.append(row)
            if sink:
                sink.write(json.dumps(row) + "\n")
                sink.flush()
            flag = "SLOWER" if loses(row, args.ratio, args.margin_ms) else ""
            summary = (
                row.get("error")
                or row.get("fallback")
                or (
                    f"generic {row['generic_ms']:9.2f} ms  compiled {row['compiled_ms']:9.2f} ms  "
                    f"x{row['ratio']:.2f}  error/tolerance {row['max_error_fraction']:.1e}  "
                    f"first generic {row['first_generic_ms']:.2f} ms  "
                    f"compiled ready {row['ready_s']:.2f} s"
                )
            )
            print(
                f"seed {seed:4d} S={row.get('reachable_states', '?')}/{spec['states']} "
                f"B={spec['people']:3d} "
                f"H={spec['horizon']:2d}x{spec['spu']:2d} t={spec['threads']}  {summary} {flag}",
                flush=True,
            )
    finally:
        if sink:
            sink.close()

    timed = [r for r in rows if "ratio" in r]
    bad = sorted(
        (r for r in timed if loses(r, args.ratio, args.margin_ms)),
        key=lambda r: -r["ratio"],
    )
    incomplete = len(rows) - len(timed)
    print(
        f"\n{len(rows)} models, {len(timed)} timed, {len(bad)} slower with the compiled "
        f"kernel, {incomplete} failed numerical or execution checks"
    )
    for r in bad:
        spec = r["spec"]
        print(
            f"  seed {spec['seed']}: x{r['ratio']:.2f} "
            f"({r['generic_ms']:.3f} -> {r['compiled_ms']:.3f} ms)"
            f" rates {spec['rates']} payments {spec['payments']} limits {spec['limits']}"
        )
    return int(bool(incomplete or (args.strict and bad)))


if __name__ == "__main__":
    sys.exit(main())
