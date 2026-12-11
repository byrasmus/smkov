"""Choosing the device. Without a float64 GPU only the CPU part runs."""

import jact
import jax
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


def project(device):
    return smkov.solve(
        model,
        initial="healthy",
        horizon=20,
        steps_per_unit=12,
        record_every=12,
        cashflows=annuity,
        cashflow_views={"pv": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True)},
        device=device,
        gpu_fallback=False,
        age=np.linspace(30, 60, 2000),
    )


# The default is device="auto", which chooses a GPU for large solves.
result = project("cpu")

# Require OpenCL for the GPU comparison.
try:
    on_gpu = project("gpu")
except ValueError as error:
    on_gpu, reason = None, str(error)

# smkov.glm() takes the same argument.
rng = np.random.default_rng(2027)
age = rng.uniform(30, 70, 200000)
events = rng.poisson(0.01 * np.exp(0.05 * (age - 50)))
fit = smkov.glm(
    events, {"age": age}, "poisson", device="cpu" if on_gpu is None else "gpu", gpu_fallback=False
)

if __name__ == "__main__":
    if on_gpu is None:
        print(reason)
    else:
        largest = max(
            np.max(np.abs(a - b) / np.maximum(1, np.abs(b)))
            for a, b in zip(jax.tree.leaves(on_gpu), jax.tree.leaves(result), strict=True)
        )
        print(f"Largest difference between the GPU and the CPU: {largest:.1e}")
    print("The GLM was fitted on:", fit.device)
