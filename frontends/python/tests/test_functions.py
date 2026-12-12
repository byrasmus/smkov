"""Translated functions against JAX's own evaluation, operation by operation."""

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf
from jax.scipy.interpolate import RegularGridInterpolator

import smkov

X = jnp.asarray([-2.5, -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 2.5, 7.0])
K = jnp.asarray([-3, -2, -1, 0, 0, 1, 2, 3, 4, 5, 6])

FUNCTIONS = {
    "abs": lambda x, k: jnp.abs(x),
    "arithmetic": lambda x, k: (x - 1) * (x + 2) / (x * x + 1) - -x,
    "bool cast": lambda x, k: x.astype(bool) + 2 * k.astype(bool),
    "ceil": lambda x, k: jnp.ceil(x),
    "clip": lambda x, k: jnp.clip(x, -1, 2),
    "comparisons": lambda x, k: (x < 1) + 2 * (x <= 1) + 4 * (x > 1) + 8 * (x >= 1) + 16 * (x == 1),
    "cos": lambda x, k: jnp.cos(x),
    "cosh": lambda x, k: jnp.cosh(x),
    "cube": lambda x, k: x**3,
    "elu": lambda x, k: jax.nn.elu(x),
    "exp": lambda x, k: jnp.exp(x),
    "exp2": lambda x, k: jnp.exp2(x),
    "expm1": lambda x, k: jnp.expm1(x),
    "float modulo": lambda x, k: jnp.mod(x, 0.75),
    "float modulo infinity": lambda x, k: jnp.fmod(x, jnp.where(k < 99, jnp.inf, x)),
    "floor": lambda x, k: jnp.floor(x),
    "floor divide": lambda x, k: x // 0.75,
    "int cast": lambda x, k: x.astype(int),
    "int divide": lambda x, k: k // 2,
    "int modulo": lambda x, k: k % 4,
    "int truncate": lambda x, k: jax.lax.div(k, 2 * jnp.ones_like(k)),
    "inverse power": lambda x, k: (x + 3) ** -2,
    "leaky relu": lambda x, k: jax.nn.leaky_relu(x),
    "log": lambda x, k: jnp.log(x + 3),
    "log1p": lambda x, k: jnp.log1p(x + 3),
    "log2": lambda x, k: jnp.log2(x + 3) + jnp.log10(x + 3),
    "logaddexp": lambda x, k: jnp.logaddexp(x, 1.0),
    "logic": lambda x, k: ((x > 0) & (k > 2)) | ~(x > -1) ^ (k == 0),
    "logsumexp": lambda x, k: jax.nn.logsumexp(jnp.stack([x, 2 * x, -x]), axis=0),
    "matrix": lambda x, k: (jnp.stack([x, x * x], -1) @ jnp.asarray([[1.0, 2], [3, 4]])).sum(-1),
    "max": lambda x, k: jnp.maximum(x, 1) - jnp.minimum(x, -1),
    "not equal": lambda x, k: (x != 0) + 2 * (k != 1),
    "power": lambda x, k: (x + 3) ** 1.7,
    "polynomial": lambda x, k: jnp.polyval(jnp.asarray([0.1, -0.2, 0.3, 1.0]), x),
    "relu": lambda x, k: jax.nn.relu(x),
    "round": lambda x, k: jnp.round(x),
    "select": lambda x, k: jnp.select([x < -1, x < 1], [x, 2 * x], 5.0),
    "sigmoid": lambda x, k: jax.nn.sigmoid(x),
    "sign": lambda x, k: jnp.sign(x),
    "sin": lambda x, k: jnp.sin(x),
    "sinh": lambda x, k: jnp.sinh(x),
    "softplus": lambda x, k: jax.nn.softplus(x),
    "sqrt": lambda x, k: jnp.sqrt(x + 3) + jax.lax.rsqrt(x + 3),
    "switch": lambda x, k: jax.vmap(
        lambda i, v: jax.lax.switch(i, [jnp.sin, jnp.cos, lambda u: u], v)
    )(k.ravel(), jnp.broadcast_to(x, k.shape).ravel()).reshape(k.shape),
    "surface": lambda x, k: RegularGridInterpolator(
        (jnp.asarray([-3.0, 0, 2, 8]), jnp.asarray([-2.0, 1, 5])),
        jnp.asarray([[1.0, 4, 2], [8, 5, 7], [3, 9, 6], [2, 1, 4]]),
        bounds_error=False,
        fill_value=None,
    )(jnp.stack([x, k.astype(float)], axis=-1)),
    "table": lambda x, k: jnp.asarray([1.0, 2, 4, 8, 16, 32, 64])[k],
    "take": lambda x, k: jnp.take(jnp.asarray([1.0, 2, 4]), k, mode="clip"),
    "tan": lambda x, k: jnp.tan(x),
    "tanh": lambda x, k: jnp.tanh(x),
    "where": lambda x, k: jnp.where(x > 0, jnp.log(jnp.where(x > 0, x, 1)), -1.0),
    "unstack": lambda x, k: sum(
        (i + 1) * part for i, part in enumerate(jnp.unstack(jnp.stack([x, x * x, -x], -1), axis=-1))
    ),
    "wide sum": lambda x, k: (x[..., None] * jnp.arange(5.0)).sum(-1),
}


def evaluate(function, engine="smkov"):
    """The value of a function for each individual, as a payment of a certain state."""
    space = jact.StateSpace(["a", "b"], [("a", "b")])
    model = space.build(transitions={("a", "b"): lambda t, d, **_: 0.0})
    payment = cf.StateRate({"a": lambda t, d, *, x, k, **_: function(x[:, None], k[:, None])})
    result = smkov.solve(
        model,
        "a",
        1,
        1,
        probability=None,
        cashflows=space.cashflows({"value": payment}),
        cashflow_views={"value": cf.Raw("value")},
        engine=engine,
        x=X,
        k=K,
    )
    return result.cashflows["value"][0]


@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS)
def test_function_equals_jax(function):
    expected = np.asarray(function(X[:, None], K[:, None]), dtype=float)[:, 0]
    np.testing.assert_allclose(evaluate(function), expected, rtol=1e-14, atol=1e-14)


def test_a_loop_without_steps_returns_its_start():
    def function(x, k):
        carry, steps = jax.lax.scan(lambda c, _: (c * 2.0, c), x + k, None, length=0)
        return carry + jnp.sum(steps, axis=0)

    expected = np.asarray(function(X[:, None], K[:, None]), dtype=float)[:, 0]
    np.testing.assert_allclose(evaluate(function), expected, rtol=1e-14)
