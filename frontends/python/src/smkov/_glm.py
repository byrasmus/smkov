"""Generalised linear models that give intensities for a JACT model."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _core, _design
from ._design import Term

DEFAULT_LINKS = {
    "gaussian": "identity",
    "binomial": "logit",
    "poisson": "log",
    "gamma": "inverse",
    "inverse.gaussian": "1/mu^2",
    "tweedie": "log",
    "negbin": "log",
    "quasibinomial": "logit",
    "quasipoisson": "log",
}

# The mean as a function of the linear predictor, for use inside a JAX intensity.
INVERSE_LINKS: dict[str, Callable[[Any], Any]] = {
    "identity": lambda eta: eta,
    "log": jnp.exp,
    "logit": jax.nn.sigmoid,
    "probit": jax.scipy.special.ndtr,
    "cauchit": lambda eta: 0.5 + jnp.arctan(eta) / math.pi,
    "cloglog": lambda eta: -jnp.expm1(-jnp.exp(eta)),
    "inverse": lambda eta: 1 / eta,
    "sqrt": jnp.square,
    "1/mu^2": lambda eta: 1 / jnp.sqrt(eta),
}


@dataclass(frozen=True)
class GLMFit:
    """A fitted model, as returned by ``smkov.glm()``.

    Attributes
    ----------
    coefficients
        Estimate per design column. A column that is a combination of earlier columns
        has the value NaN and does not contribute to predictions.
    dispersion
        Estimated dispersion, or 1 for the binomial, Poisson and negative binomial families.
    theta
        The negative binomial parameter, or None for other families.
    device
        Name of the GPU that ran the fit, or ``"cpu"``.
    """

    coefficients: dict[str, float]
    family: str
    link: str
    deviance: float
    null_deviance: float
    aic: float
    dispersion: float
    df_residual: float
    df_null: float
    theta: float | None
    iterations: int
    converged: bool
    device: str
    _terms: tuple[Term, ...] = field(repr=False)
    _interactions: tuple[tuple[str, str], ...] = field(repr=False)
    _intercept: bool = field(repr=False)
    _penalised: bool = field(repr=False)
    _native_family: tuple[Any, ...] = field(repr=False)
    _decomposition: tuple[np.ndarray, tuple[int, ...], int] = field(repr=False)

    @property
    def standard_errors(self) -> dict[str, float]:
        """Standard error per design column."""
        errors = np.sqrt(np.diag(self.covariance))
        return dict(zip(self.coefficients, errors.tolist(), strict=True))

    @property
    def covariance(self) -> np.ndarray:
        """Covariance matrix of the coefficients, with NaN for columns without an estimate."""
        self._check_unpenalised()
        r_matrix, pivot, rank = self._decomposition
        size = len(pivot)
        inverse = np.linalg.inv(r_matrix.reshape(size, size)[:rank, :rank])
        kept = np.asarray(pivot[:rank], dtype=int)
        covariance = np.full((size, size), math.nan)
        covariance[np.ix_(kept, kept)] = self.dispersion * inverse @ inverse.T
        return covariance

    def predict(
        self,
        terms: Mapping[str, Any],
        *,
        offset: Any = None,
        scale: str = "response",
        standard_errors: bool = False,
        threads: int | None = None,
    ) -> Any:
        """Predictions for new values of the terms.

        ``scale`` is ``"response"`` for the mean or ``"link"`` for the linear predictor.
        With ``standard_errors=True`` the result is the pair (predictions, standard errors).
        """
        if scale not in ("response", "link"):
            raise ValueError(f"scale must be 'response' or 'link', got {scale!r}.")
        if standard_errors:
            self._check_unpenalised()
        known = tuple(term.encode(_design.require(terms, term.name)) for term in self._terms)
        rows = _design.row_count(known)
        design = _design.build(known, self._interactions, self._intercept, rows)
        predictions, errors = _core.predict_glm(
            design.native,
            np.asarray(list(self.coefficients.values()), dtype=np.float64),
            None if offset is None else _design.numbers(offset, "offset", rows),
            self._native_family,
            scale == "response",
            (*self._decomposition, self.dispersion) if standard_errors else None,
            _core.default_threads() if threads is None else threads,
        )
        predictions = np.frombuffer(predictions, dtype=np.float64)
        if not standard_errors:
            return predictions
        return predictions, np.frombuffer(errors, dtype=np.float64)

    def encode(self, name: str, values: Any) -> np.ndarray:
        """The codes of a factor's values, for use as a solve input."""
        for term in self._terms:
            if term.name == name and term.levels is not None:
                return term.encode(values).values - 1
        raise ValueError(f"'{name}' is not a factor of this model.")

    def intensity(self, terms: Callable[..., Mapping[str, Any]]) -> Callable[..., jax.Array]:
        """The fitted mean as an intensity or payment of a JACT model.

        ``terms(t, d, **inputs)`` returns the value of each term, shaped like any other
        intensity. The values of a factor are the codes from ``encode()``. An offset is
        not part of the intensity, so a model of events with the log of the exposure as
        offset gives the rate per unit of exposure.
        """
        inverse_link = _inverse_link(self.link)
        estimates = np.nan_to_num(np.asarray(list(self.coefficients.values())), nan=0.0)

        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            values = terms(t, d, **inputs)
            by_name = {
                term.name: jnp.asarray(_design.require(values, term.name)) for term in self._terms
            }
            return inverse_link(
                _design.linear_predictor(
                    self._terms, self._interactions, self._intercept, estimates, by_name
                )
            )

        return intensity

    def _check_unpenalised(self) -> None:
        if self._penalised:
            raise ValueError(
                "A penalised fit has no standard errors. Fit with penalty=0 to get them."
            )


def glm(
    y: Any,
    terms: Mapping[str, Any],
    family: str = "gaussian",
    link: str | None = None,
    *,
    interactions: Sequence[tuple[str, str]] = (),
    intercept: bool = True,
    weights: Any = None,
    offset: Any = None,
    var_power: float = 1.5,
    theta: float | None = None,
    alpha: float = 0.0,
    penalty: float = 0.0,
    max_iterations: int = 25,
    tolerance: float = 1e-8,
    threads: int | None = None,
    device: str = "auto",
) -> GLMFit:
    """Fit a generalised linear model.

    Parameters
    ----------
    y
        The response. For the binomial family it is the observed share, with the number
        of trials as ``weights``.
    terms
        One array per explanatory variable. Text becomes a factor with sorted levels and
        the first level as reference. Use ``smkov.Factor`` for numeric codes or another
        reference level.
    family
        ``"gaussian"``, ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"inverse.gaussian"``,
        ``"tweedie"``, ``"negbin"``, ``"quasibinomial"`` or ``"quasipoisson"``.
    link
        Such as ``"log"``, ``"logit"``, ``"identity"`` or ``"mu^0.3"``. The default is the
        log link for count and Tweedie models and the canonical link elsewhere.
    interactions
        Pairs of names from ``terms``.
    intercept
        Without an intercept, the first factor has a coefficient for every level.
    offset
        Known part of the linear predictor, such as the log of the exposure.
    var_power, theta
        Variance power of the Tweedie family and parameter of the negative binomial family.
        ``theta=None`` estimates the latter.
    alpha, penalty
        Mixture and strength of an elastic net penalty. ``alpha=0`` is ridge and 1 is lasso.
    device
        ``"auto"`` uses an OpenCL GPU when that should be faster, ``"cpu"`` and ``"gpu"``
        choose the device. ``"gpu"`` gives an error if the fit cannot run there.
    """
    family = family.lower()
    if family not in DEFAULT_LINKS:
        raise ValueError(f"family must be one of {', '.join(DEFAULT_LINKS)}, got {family!r}.")
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be 'auto', 'cpu' or 'gpu', got {device!r}.")
    if device == "gpu" and family == "negbin" and theta is None:
        raise ValueError("A GPU cannot estimate theta. Pass theta, or use device='auto'.")
    link, power = _core.parse_link(DEFAULT_LINKS[family] if link is None else link)
    if link == "power":
        link = f"mu^{power!r}"
    response = _design.numbers(y, "y")
    known = tuple(_design.make_term(name, values, len(response)) for name, values in terms.items())
    pairs = _design.check_interactions(known, interactions)
    design = _design.build(known, pairs, intercept, len(response))
    estimate_theta = family == "negbin" and theta is None
    fit = _core.fit_glm(
        design.native,
        response,
        None if weights is None else _design.numbers(weights, "weights", len(response)),
        None if offset is None else _design.numbers(offset, "offset", len(response)),
        (family, link, var_power, theta, estimate_theta),
        (
            max_iterations,
            tolerance,
            _core.default_threads() if threads is None else threads,
            alpha,
            penalty,
            None,
        ),
        (device, None, device == "auto"),
    )
    theta = fit["theta"] if family == "negbin" else None
    estimates = np.frombuffer(fit["coefficients"], dtype=np.float64).tolist()
    return GLMFit(
        coefficients=dict(zip(design.columns, estimates, strict=True)),
        family=family,
        link=link,
        theta=theta,
        device=fit["device"] if fit["used_gpu"] else "cpu",
        _terms=tuple(term.without_values() for term in known),
        _interactions=pairs,
        _intercept=intercept,
        _penalised=penalty > 0,
        _native_family=(family, link, var_power, theta, False),
        _decomposition=(
            np.frombuffer(fit["r_matrix"], dtype=np.float64),
            fit["pivot"],
            fit["rank"],
        ),
        **{
            name: fit[name]
            for name in (
                "deviance",
                "null_deviance",
                "aic",
                "dispersion",
                "df_residual",
                "df_null",
                "iterations",
                "converged",
            )
        },
    )


def _inverse_link(link: str) -> Callable[[Any], Any]:
    name, power = _core.parse_link(link)
    return INVERSE_LINKS.get(name, lambda eta: eta ** (1 / power))
