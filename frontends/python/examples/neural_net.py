"""A neural network, trained with JAX, as a transition rate."""

import jact
import jax
import jax.numpy as jnp
import numpy as np

import smkov

# Deaths among disabled lives, grouped by attained age and years disabled.
rng = np.random.default_rng(2027)
attained_age, duration = (
    axis.ravel() for axis in np.meshgrid(np.arange(30.0, 91.0, 2.0), np.arange(0.25, 8.0, 0.5))
)
EXPOSURE = 400.0
true_rate = np.exp(-4.2 + 0.04 * (attained_age - 50) + 1.1 * np.exp(-duration / 1.5))
deaths = rng.poisson(EXPOSURE * true_rate)


def rate_of(network, attained_age, duration):
    """The death rate of a network with one hidden layer."""
    weights, bias, output, constant = network
    age, years = jnp.broadcast_arrays((attained_age - 60) / 20, duration / 4 - 1)
    hidden = jnp.tanh(jnp.stack([age, years], axis=-1) @ weights + bias)
    return jnp.exp(hidden @ output + constant)


def loss(network):
    """The negative Poisson log-likelihood per cell, without its constant."""
    rate = rate_of(network, attained_age, duration)
    return jnp.mean(EXPOSURE * rate - deaths * jnp.log(rate))


@jax.jit
def train(network):
    """Adam with a fixed number of steps."""
    gradient = jax.grad(loss)

    def step(state, count):
        network, mean, square = state
        slope = gradient(network)
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda s, g: 0.999 * s + 0.001 * g**2, square, slope)
        network = jax.tree.map(
            lambda x, m, s: (
                x - 0.01 * (m / (1 - 0.9**count)) / (jnp.sqrt(s / (1 - 0.999**count)) + 1e-8)
            ),
            network,
            mean,
            square,
        )
        return (network, mean, square), None

    zeros = jax.tree.map(jnp.zeros_like, network)
    return jax.lax.scan(step, (network, zeros, zeros), jnp.arange(1.0, 4001.0))[0][0]


start = (
    jnp.asarray(rng.normal(size=(2, 4))),
    jnp.zeros(4),
    jnp.zeros(4),
    jnp.log(jnp.asarray(deaths.sum() / (EXPOSURE * len(deaths)))),
)
network = train(start)


# The engine translates the network to machine code, so it needs no table of rates.
def disabled_death(t, d, *, age):
    return rate_of(network, age[:, None] + t, d)


space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): lambda t, d, *, age: (
            0.001 + jnp.exp(-9 + 0.07 * (age[:, None] + t))
        ),
        ("healthy", "dead"): lambda t, d, *, age: 0.0005 + jnp.exp(-10 + 0.09 * (age[:, None] + t)),
        ("disabled", "dead"): disabled_death,
    }
)
result = smkov.solve(
    model,
    initial="healthy",
    horizon=20,
    steps_per_unit=12,
    record_every=60,
    age=[35.0, 50.0, 65.0],
)

if __name__ == "__main__":
    error = np.abs(np.log(rate_of(network, attained_age, duration) / true_rate))
    print(f"Mean relative error of the network: {error.mean():.1%}")
    print("State probabilities after 20 years:")
    print(np.round(result.probability[-1], 4))
