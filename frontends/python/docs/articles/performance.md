# Performance

smkov is made for portfolios and for models whose rates vary by person, time and duration.
Thread count, the model's compiled kernel, the device and duration limits affect solve time.

```python exec="on" source="above" session="performance"
import time

import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf

import smkov

space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): lambda t, d, *, age: (
            0.001 + jnp.exp(-9 + 0.07 * (age[:, None] + t))
        ),
        ("healthy", "dead"): lambda t, d, *, age: 0.0005 + jnp.exp(-10 + 0.09 * (age[:, None] + t)),
        ("disabled", "healthy"): lambda t, d, *, age: jnp.exp(
            -d * (0.6 + 0.01 * (age[:, None] + t))
        ),
        ("disabled", "dead"): lambda t, d, *, age: (
            0.004 + jnp.exp(-8.5 + 0.08 * (age[:, None] + t)) * (1 + jnp.exp(-d))
        ),
    }
)
annuity = space.cashflows({"annuity": cf.StateRate({"disabled": lambda t, d, **_: 100000.0})})
views = {"pv": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True)}
ages = jnp.asarray(np.linspace(30, 60, 2000))


def project(**options):
    return smkov.solve(
        model,
        "healthy",
        20,
        12,
        record_every=12,
        cashflows=annuity,
        cashflow_views=views,
        age=ages,
        **options,
    )


def seconds(**options):
    project(**options)  # the first call translates the model
    start = time.perf_counter()
    project(**options)
    return time.perf_counter() - start
```

!!! note "Measure startup and warm calls separately"
    The first solve of a model translates its functions. Later solves with the same model,
    functions and input shapes reuse the translation. The timings on this page are warm
    calls on the machine that built the site; measure your own model on your own hardware.

## Threads

`threads=` sets the CPU threads. The default, `smkov.available_threads()`, is all
processors, or `OMP_NUM_THREADS` if it is set. People are split over the threads, so results
do not depend on the number.

```python exec="on" source="above" result="text" session="performance"
one = project(threads=1, device="cpu")
for threads in (1, 2, 4):
    print(f"{threads} thread(s): {seconds(threads=threads, device='cpu'):.3f} s")
print(
    "same numbers:",
    np.array_equal(one.cashflows["pv"], project(threads=4, device="cpu").cashflows["pv"]),
)
```

Use `smkov.devices()` to check the CPU and OpenCL GPUs visible to the engine.
Each GPU reports whether it supports float64 and why it is unavailable when it does not.

```python exec="on" source="above" result="text" session="performance"
for device in smkov.devices():
    print(device.name, device.compute_units, device.supports_float64, device.float64_reason)
```

## Prepare a repeated projection

For repeated solves on the same model and grid, prepare the projection with
representative inputs. Pass the current inputs to each solve. The values used
for preparation can come from a small example with the same input schema and
number of people as the later calls.

```python exec="on" source="above" result="text" session="prepared-projection"
import jact
import numpy as np
import smkov

space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
model = space.build(
    transitions={
        ("alive", "dead"): lambda t, d, *, rate: rate[:, None],
    }
)
prepared = smkov.prepare(
    model,
    "alive",
    horizon=2,
    steps_per_unit=12,
    record_every=12,
    device="cpu",
    kernel="generic",
    rate=np.array([0.02, 0.04]),
)
result = prepared.solve(rate=np.array([0.03, 0.06]))
assert smkov.report(result).prepared_plan
np.testing.assert_allclose(result.probability[-1, :, 0], np.exp(-2 * np.array([0.03, 0.06])))
print(result.probability[-1, :, 0].round(6))
```

Prepare once when an application starts, then keep the handle for the life of
the process. A package that owns a model can ship its declaration and run
`prepare()` at startup. The projection handle lives in memory. Solver kernels
are cached independently on disk using the rules below.

## A kernel compiled for the model

The engine has one generic solver for every model. When the solves of a model structure have
taken half a second, a background thread compiles a solver for its states, transitions,
payments and outputs, but none of its numbers, and later solves use it. A solve never waits
for the compiler. Kernels are kept on disk for later sessions; no results are stored. This
needs GCC or Clang on the computer. The compiled kernel gives the numbers of the generic
one, to the last digits (about 1e-16).

| `kernel=` | Behaviour |
|---|---|
| `"auto"` (default) | Switch to the compiled kernel as soon as it is ready |
| `"generic"` | Never compile, for identical results to the last digit within a session, or for debugging |

[`smkov.kernels()`][smkov.kernels] reports each structure, its state and the reason if a
compilation failed. `wait=True` waits for the compilations that have started.

```python exec="on" source="above" result="text" session="performance"
for status in smkov.kernels(wait=True, timeout=120):
    print(status.state, f"{status.seconds:.2f} s without kernel", status.reason or "")
```

| Environment variable | Effect |
|---|---|
| `SMKOV_CXX` | The compiler command for kernels |
| `SMKOV_CACHE_DIR` | The folder for compiled kernels and GPU programs |
| `OMP_NUM_THREADS` | The default number of CPU threads |

## Devices: CPU and OpenCL GPU

Large solves run on an OpenCL GPU with float64 when that is expected to be faster.
`device="cpu"` runs on CPU. `device="gpu"` requests OpenCL, with `"gpu:1d"`, `"gpu:2d"`
and `"gpu:cohort"` available to select a layout. Use `gpu_device` with an index from
`smkov.devices()` to select a GPU, and `gpu_max_chunk` to cap the number of people per
launch. The default `gpu_precision="float64"` uses double precision. `"mixed"` uses
single precision for function evaluation and double precision for accumulation.
`"float32"` uses single precision throughout. Set `gpu_fallback=False` to require
the requested GPU execution. With the default `True`, failure warns and reruns the batch on CPU.

```python exec="on" source="above" result="text" session="performance"
cpu = project(device="cpu")
try:
    gpu = project(device="gpu", gpu_fallback=False)
    difference = np.max(
        np.abs(gpu.cashflows["pv"] - cpu.cashflows["pv"]) / np.abs(cpu.cashflows["pv"])
    )
    print(f"largest relative difference between GPU and CPU: {difference:.1e}")
except ValueError as error:
    print("no GPU here:", error)
```

## Duration limits

The work of a step grows with the number of durations on the grid. Many rates stop depending
on the duration after some years. A limit holds a function constant above it, and a
probability limit keeps a regular grid up to the limit and one continuous tail above it.

| Argument | Effect |
|---|---|
| `intensity_duration_limit` | Intensities are evaluated at most at this duration |
| `payment_duration_limit` | Payments are evaluated at most at this duration |
| `probability_duration_limit` | The density beyond this duration is kept as one tail |

```python exec="on" source="above" result="text" session="performance"
exact = project(device="cpu")
print(f"no limit:      {seconds(device='cpu'):.3f} s")
for limit in (10.0, 5.0, 2.0):
    limited = dict(
        device="cpu",
        intensity_duration_limit=limit,
        payment_duration_limit=limit,
        probability_duration_limit=limit,
    )
    error = np.max(np.abs(project(**limited).cashflows["pv"] / exact.cashflows["pv"] - 1))
    print(
        f"limit {limit:>4} years: {seconds(**limited):.3f} s, largest relative change {error:.1e}"
    )
```

Here recovery has faded after a few years, so short limits change little. Check the change on
your own model before you rely on a limit; the results are those of JACT with the same
limits.

## How each function ran

`smkov.report(result).functions` lists each intensity, payment and weight that is not a
number: whether it ran as machine code, bytecode, a constant, a native XGBoost forest or a
`smkov.Predictor`, and what its values vary over. A rate that varies over fewer axes is
evaluated on fewer points.

```python exec="on" source="above" result="text" session="performance"
for function in smkov.report(project(device="cpu")).functions:
    print(f"{function.name:24} {function.evaluation:13} {', '.join(function.axes)}")
```

## Patterns that are fast

- **Solve the portfolio in one call.** Put people along the first axis of the inputs. A
  batch from `jax.vmap` is solved one member at a time.
- **Build the model once.** A model, its functions and input shapes are translated once.
- **Keep shapes fixed.** For data larger than memory, solve fixed-size batches, pad the last
  one and trim its results.
- **Record what you need.** `probability=None` for valuation, terminal views instead of
  streams, and a larger `record_every` all save memory and time.
- **Let shared expressions be shared.** Rates and payments that compute the same expression
  of time, duration and person evaluate it once per person and step.

## When JACT is faster

JACT can be faster for repeated solves of one or a few people, and for rates that are
constant or have an expensive part that does not depend on time. Measure your own model.
