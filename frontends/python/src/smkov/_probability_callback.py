"""Probability callbacks of JACT, run in JAX on the probabilities of the engine.

JACT calls a callback at each recorded time with its solver state: per state, the density
of the duration cells, the point mass of an initial state and, with a duration limit, the
mass and duration of the tail. The engine records the same numbers, so smkov calls the
callback on them, for all times at once with `jax.vmap`. A callback that reads another
part of JACT's solver state runs in JACT.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import jax
import numpy as np
from jact import probability as prob
from jact.probability import StateCarry, _PointMass, _TailProbability
from jax.extend import core as jax_core

from ._interpreter import NESTED, UnsupportedFunctionError, check_captured

# Individuals of the traces that find what a callback reads. The traces are abstract, so the
# number costs nothing. They are primes larger than any number of states, so that no other
# axis of the program has their length, and one of them differs from the number of durations.
TRACE_INDIVIDUALS = (1009, 1013)


def callback_output(
    callback: Callable[..., Any],
    reachable: Sequence[str],
    initial_states: Sequence[str],
    limited: bool,
    durations: int,
) -> prob.MarginalComponents | prob.Full:
    """The engine output that a callback needs, or UnsupportedFunctionError.

    The cells of the densities are needed unless the callback only sums them over the
    durations. Without a duration limit the sum is then the recorded marginal density, which
    the callback receives as one cell. So the callback must also be the same program for
    `durations` cells and for one cell: a mean or a test of the number of cells is not.
    """
    individuals = TRACE_INDIVIDUALS[durations == TRACE_INDIVIDUALS[0]]
    widths = (durations, 1)
    traces = [
        _trace(callback, reachable, initial_states, limited, (individuals, width))
        for width in widths
    ]
    carries, traced = traces[0]
    try:
        check_captured(traced.consts)
    except UnsupportedFunctionError as error:
        raise UnsupportedFunctionError(f"The probability callback {error}") from None
    leaves = jax.tree_util.tree_flatten_with_path(carries)[0]
    uses = _uses(traced.jaxpr, ["used"] * len(traced.jaxpr.outvars))
    programs = {
        re.sub(rf"\[{individuals},{width}\]", "[cells]", str(jaxpr.jaxpr))
        for width, (_, jaxpr) in zip(widths, traces, strict=True)
    }
    summed = len(programs) == 1
    for (path, _), use in zip(leaves, uses, strict=True):
        part = path[1].name
        if use == "unused":
            continue
        if part == "point_mass" and path[2].key != 0:
            # Only the value of a point mass is recorded, not JACT's integration state.
            raise UnsupportedFunctionError(
                "The probability callback reads a part of JACT's solver state that smkov "
                "does not record"
            )
        summed &= part != "density" or use == "summed"
    return prob.MarginalComponents() if summed and not limited else prob.Full()


def _trace(
    callback: Callable[..., Any],
    reachable: Sequence[str],
    initial_states: Sequence[str],
    limited: bool,
    shape: tuple[int, int],
) -> tuple[tuple[StateCarry, ...], Any]:
    """The callback traced on densities of `shape` (individuals, durations)."""
    with jax.enable_x64(True):
        cells = jax.ShapeDtypeStruct(shape, np.float64)
        row = jax.ShapeDtypeStruct(shape[:1], np.float64)
        carries = _carries(
            reachable, initial_states, limited, lambda name, _: cells if name == "density" else row
        )
        try:
            return carries, jax.make_jaxpr(callback)(carries)
        except Exception as error:
            reason = str(error).strip().splitlines()[0]
            raise UnsupportedFunctionError(
                f"The probability callback fails on smkov's probabilities ({reason})"
            ) from error


def run_callback(
    callback: Callable[..., Any],
    reachable: Sequence[str],
    initial_states: Sequence[str],
    arrays: dict[str, Any],
) -> Any:
    """The callback at every recorded time, on the engine's records (time, individual,
    state[, duration])."""
    density = arrays["density"] if "density" in arrays else arrays["density_marginal"][..., None]

    def part(name: str, index: int) -> Any:
        if name == "unrecorded":
            return jax.numpy.zeros(density.shape[:2])
        return (density if name == "density" else arrays[name])[:, :, index]

    carries = _carries(reachable, initial_states, "tail_mass" in arrays, part)
    return jax.vmap(callback)(carries)


def _carries(
    reachable: Sequence[str],
    initial_states: Sequence[str],
    limited: bool,
    part: Callable[[str, int], Any],
) -> tuple[StateCarry, ...]:
    """JACT's solver state per reachable state, from `part(record, state index)`."""
    carries = []
    for index, state in enumerate(reachable):
        mass = None
        if state in initial_states:
            # The integration state of a point mass is not recorded, see callback_output().
            unrecorded = part("unrecorded", index)
            children = (part("point_mass", index), unrecorded, unrecorded, unrecorded)
            mass = _PointMass.tree_unflatten(None, children)
        tail = None
        if limited:
            tail = _TailProbability(part("tail_mass", index), part("tail_duration", index))
        carries.append(StateCarry(part("density", index), mass, tail))
    return tuple(carries)


def _uses(jaxpr: Any, wanted: Sequence[str]) -> list[str]:
    """How a jaxpr uses each input to compute the wanted outputs: "unused", "summed" (only
    summed over its last axis) or "used". `wanted` holds "used" or "unused" per output."""
    use: dict[Any, str] = {}

    def need(variable: Any, how: str) -> None:
        if isinstance(variable, jax_core.Var):
            known = use.get(variable, "unused")
            use[variable] = how if known in ("unused", how) else "used"

    for variable, how in zip(jaxpr.outvars, wanted, strict=True):
        if how != "unused":
            need(variable, "used")
    for equation in reversed(jaxpr.eqns):
        outputs = [use.get(variable, "unused") for variable in equation.outvars]
        if all(how == "unused" for how in outputs):
            continue
        inner = equation.params.get("jaxpr", equation.params.get("call_jaxpr"))
        name = equation.primitive.name
        if name in NESTED and inner is not None and hasattr(inner, "jaxpr"):
            for variable, how in zip(equation.invars, _uses(inner.jaxpr, outputs), strict=True):
                if how != "unused":
                    need(variable, how)
        elif name == "reduce_sum" and _sums_last_axis(equation):
            need(equation.invars[0], "summed")
        else:
            for variable in equation.invars:
                need(variable, "used")
    return [use.get(variable, "unused") for variable in jaxpr.invars]


def _sums_last_axis(equation: Any) -> bool:
    rank = len(equation.invars[0].aval.shape)
    return tuple(equation.params["axes"]) == (rank - 1,) and rank == 2
