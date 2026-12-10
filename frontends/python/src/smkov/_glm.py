"""Generalised linear models that give intensities for a JACT model."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.special

from . import _core, _design, _kernels
from ._terms import FactorTerm, Term, check_device, make_term, numbers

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
# Families whose AIC counts an estimated dispersion as a parameter.
ESTIMATED_DISPERSION = ("gaussian", "gamma", "inverse.gaussian")


@dataclass(frozen=True)
class GLMFit:
    """A fitted model, as returned by ``smkov.glm()``.

    ``print(fit)`` shows the estimates with standard errors, z or t values and p-values,
    followed by the deviance and the AIC, as R's ``summary.glm()`` does.

    Attributes
    ----------
    coefficients
        Estimate per design column. A column that is a combination of earlier columns
        has the value NaN and does not contribute to predictions.
    family, link
        The family and the link of the fit, such as ``"poisson"`` and ``"log"``.
    deviance, null_deviance
        Deviance of the fit and of the model with the intercept (and offset) alone.
    aic
        Akaike's information criterion, as in R. Infinite for a Poisson fit of a
        non-integer response and NaN for a quasi family.
    dispersion
        Estimated dispersion, or 1 for the binomial, Poisson and negative binomial families.
    df_residual, df_null
        Residual degrees of freedom of the fit and of the null model.
    theta
        The negative binomial parameter, or None for other families.
    observations
        Number of observations with a positive weight.
    iterations, converged
        Iterations of iteratively reweighted least squares, and whether they converged.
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
    observations: int
    iterations: int
    converged: bool
    device: str
    _terms: tuple[Term, ...] = field(repr=False)
    _interactions: tuple[tuple[str, ...], ...] = field(repr=False)
    _intercept: bool = field(repr=False)
    _penalised: bool = field(repr=False)
    _native_family: tuple[Any, ...] = field(repr=False)
    _decomposition: tuple[np.ndarray, tuple[int, ...], int] = field(repr=False)
    _column_means: np.ndarray = field(repr=False)
    _estimated_theta: bool = field(repr=False)

    @property
    def log_likelihood(self) -> float:
        """The log-likelihood of the estimates, or NaN for a family without one."""
        return self._parameters - self.aic / 2

    @property
    def bic(self) -> float:
        """The Bayesian information criterion, or NaN for a family without a likelihood."""
        return math.log(self.observations) * self._parameters - 2 * self.log_likelihood

    @property
    def _parameters(self) -> int:
        rank = self._decomposition[2]
        return rank + (self.family in ESTIMATED_DISPERSION or self._estimated_theta)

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

    def __str__(self) -> str:
        family = f"{self.family} family, {self.link} link, {self.observations} observations"
        rows = [["", "estimate"]]
        rows += [[name, f"{value:.6g}"] for name, value in self.coefficients.items()]
        if not self._penalised:
            normal = self.family in ("binomial", "poisson", "negbin")
            rows[0] += ["std. error", "z" if normal else "t", "p-value"]
            for row, value, error in zip(
                rows[1:], self.coefficients.values(), self.standard_errors.values(), strict=True
            ):
                ratio = value / error if error > 0 else math.nan
                tail = -abs(ratio)
                probability = (
                    scipy.special.ndtr(tail)
                    if normal
                    else scipy.special.stdtr(self.df_residual, tail)
                )
                row += [f"{error:.4g}", f"{ratio:.3f}", f"{2 * probability:.4g}"]
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        lines = [
            "  ".join(
                cell.ljust(width) if position == 0 else cell.rjust(width)
                for position, (cell, width) in enumerate(zip(row, widths, strict=True))
            ).rstrip()
            for row in rows
        ]
        fit = (
            f"deviance {self.deviance:.6g} on {self.df_residual:g} degrees of freedom"
            f" (null {self.null_deviance:.6g} on {self.df_null:g}), AIC {self.aic:.6g}"
        )
        warning = [] if self.converged else ["The fit did not converge."]
        return "\n".join([family, *lines, fit, *warning])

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

        Parameters
        ----------
        terms
            One array per term of the fit, by name, in the form used for the fit: text or
            codes for a factor, and the numbers themselves for bins and splines.
        offset
            Known part of the linear predictor, such as the log of the exposure.
        scale
            ``"response"`` for the mean, ``"link"`` for the linear predictor, or
            ``"terms"`` for a dictionary with the part of the linear predictor that comes
            from each term and interaction, relative to its mean in the data of the fit.
        standard_errors
            Also return the standard errors on the same scale.
        threads
            Number of CPU threads; all processors by default.

        Returns
        -------
        numpy.ndarray or dict or tuple
            The predictions, or the pair (predictions, standard errors).

        Raises
        ------
        ValueError
            For a missing term, an unknown level, a number outside the edges of ``Bins``,
            an offset with ``scale="terms"``, or standard errors of a penalised fit.

        Examples
        --------
        >>> import numpy as np, smkov
        >>> fit = smkov.glm([2, 4, 3, 7], {"age": [0.0, 1.0, 2.0, 3.0]}, "poisson", threads=1)
        >>> fit.predict({"age": np.asarray([0.0, 3.0])}).round(4)
        array([2.1407, 6.3586])
        """
        if scale not in ("response", "link", "terms"):
            raise ValueError(f"scale must be 'response', 'link' or 'terms', got {scale!r}.")
        if scale == "terms" and offset is not None:
            raise ValueError("An offset is not part of any term. Leave it out for scale='terms'.")
        if standard_errors:
            self._check_unpenalised()
        threads = _core.default_threads() if threads is None else threads
        known = tuple(
            term.encode(_design.require(terms, term.name), threads=threads) for term in self._terms
        )
        rows = _design.row_count(known)
        design = _design.build(
            known,
            self._interactions,
            self._intercept,
            rows,
            threads,
            stream_interactions=True,
        )
        estimates = np.asarray(list(self.coefficients.values()), dtype=np.float64)
        uncertainty = (*self._decomposition, self.dispersion) if standard_errors else None
        if scale == "terms":
            # As in R, the parts are relative to a mean only if an intercept takes it up.
            means = self._column_means if self._intercept else np.zeros_like(estimates)
            found = _core.predict_glm_terms(design.native, estimates, means, uncertainty, threads)
        else:
            found = _core.predict_glm(
                design.native,
                estimates,
                None if offset is None else numbers(offset, "offset", rows),
                self._native_family,
                scale == "response",
                uncertainty,
                threads,
            )

        def arrange(buffer: Any) -> Any:
            values = np.frombuffer(buffer, dtype=np.float64)
            if scale != "terms":
                return values
            return dict(zip(design.blocks, values.reshape(-1, rows), strict=True))

        predictions, errors = found
        return (arrange(predictions), arrange(errors)) if standard_errors else arrange(predictions)

    def encode(self, name: str, values: Any) -> np.ndarray:
        """The codes of a factor's values, for use as a solve input.

        ``intensity()`` reads a factor as these integer codes, so pass
        ``fit.encode("sex", ["male", "female"])`` as the solve input ``sex``.

        Raises
        ------
        ValueError
            If ``name`` is not a factor of the fit, or a value is not one of its levels.
        """
        for term in self._terms:
            if term.name == name and isinstance(term, FactorTerm):
                return term.codes(values) - 1
        raise ValueError(f"'{name}' is not a factor of this model.")

    def intensity(self, terms: Callable[..., Mapping[str, Any]]) -> Callable[..., jax.Array]:
        """The fitted mean as an intensity or payment of a JACT model.

        ``terms(t, d, **inputs)`` returns the value of each term, shaped like any other
        intensity. The values of a ``Factor`` are the codes from ``encode()``, and those of
        ``Bins`` and ``Spline`` are the numbers themselves. A term with several columns has
        them in an extra last axis. An offset is not part of the intensity, so a model of
        events with the log of the exposure as offset gives the rate per unit of exposure.

        The engine translates the fitted formula, splines and bins included, to native
        code, and the same function also runs in JACT.

        Examples
        --------
        >>> import jact, smkov
        >>> fit = smkov.glm([2, 4, 3, 7], {"age": [0.0, 1.0, 2.0, 3.0]}, "poisson", threads=1)
        >>> rate = fit.intensity(lambda t, d, *, age: {"age": age[:, None] + t})
        >>> space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
        >>> model = space.build(transitions={("alive", "dead"): rate})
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
    interactions: Sequence[Sequence[str]] = (),
    intercept: bool = True,
    weights: Any = None,
    offset: Any = None,
    var_power: float | None = None,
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
        reference level, ``smkov.Bins`` for intervals of a number and ``smkov.Spline`` for a
        smooth function of it. An array with two axes gives one column per second index.
    family
        ``"gaussian"``, ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"inverse.gaussian"``,
        ``"tweedie"``, ``"negbin"``, ``"quasibinomial"`` or ``"quasipoisson"``.
    link
        Such as ``"log"``, ``"logit"``, ``"identity"`` or ``"mu^0.3"``. The default is the
        log link for count and Tweedie models and the canonical link elsewhere.
    interactions
        Products of two or more terms, given by their names. A product of three usually
        goes with the products of two that it contains.
    intercept
        Without an intercept, the first factor has a coefficient for every level.
    offset
        Known part of the linear predictor, such as the log of the exposure.
    var_power, theta
        Variance power of the Tweedie family and parameter of the negative binomial family.
        ``theta=None`` estimates the latter.
    alpha, penalty
        Mixture and strength of an elastic net penalty. ``alpha=0`` is ridge and 1 is lasso.
        A penalised fit has no standard errors.
    weights
        Prior weight per observation, such as the number of trials of a binomial share.
    max_iterations, tolerance
        Limit and relative deviance tolerance of iteratively reweighted least squares.
    threads
        Number of CPU threads; all processors by default.
    device
        ``"auto"`` uses an OpenCL GPU when that should be faster, ``"cpu"`` and ``"gpu"``
        choose the device. ``"gpu"`` gives an error if the fit cannot run there.

    Returns
    -------
    GLMFit
        The estimates, their uncertainty and the goodness of fit.

    Raises
    ------
    ValueError
        For an unknown family or link, ``var_power`` or ``theta`` with another family,
        terms or weights of the wrong length, NaN or infinite data, an unknown interaction,
        or ``device="gpu"`` when the fit cannot run on a GPU.

    Examples
    --------
    >>> import numpy as np, smkov
    >>> fit = smkov.glm([2, 4, 3, 7], {"age": [0.0, 1.0, 2.0, 3.0]}, "poisson", threads=1)
    >>> {name: round(value, 4) for name, value in fit.coefficients.items()}
    {'(Intercept)': 0.7611, 'age': 0.3629}
    >>> fit.converged, fit.device
    (True, 'cpu')
    """
    family = family.lower()
    if family not in DEFAULT_LINKS:
        raise ValueError(f"family must be one of {', '.join(DEFAULT_LINKS)}, got {family!r}.")
    if var_power is not None and family != "tweedie":
        raise ValueError(f"var_power is only used with family='tweedie', got family={family!r}.")
    if theta is not None and family != "negbin":
        raise ValueError(f"theta is only used with family='negbin', got family={family!r}.")
    resolved_var_power = 1.5 if var_power is None else float(var_power)
    check_device(device)
    if device == "gpu" and family == "negbin" and theta is None:
        raise ValueError("A GPU cannot estimate theta. Pass theta, or use device='auto'.")
    link, power = _core.parse_link(DEFAULT_LINKS[family] if link is None else link)
    if link == "power":
        link = f"mu^{power!r}"
    threads = _core.default_threads() if threads is None else threads
    response = numbers(y, "y")
    known = tuple(
        make_term(name, values, len(response), threads=threads) for name, values in terms.items()
    )
    products = _design.check_interactions(known, interactions)
    design = _design.build(known, products, intercept, len(response), threads)
    estimate_theta = family == "negbin" and theta is None
    fit = _core.fit_glm(
        design.native,
        response,
        None if weights is None else numbers(weights, "weights", len(response)),
        None if offset is None else numbers(offset, "offset", len(response)),
        (family, link, resolved_var_power, theta, estimate_theta),
        (
            max_iterations,
            tolerance,
            threads,
            alpha,
            penalty,
            None,
        ),
        (
            device,
            None,
            device == "auto",
            "" if device == "cpu" else _kernels.program_directory(None),
        ),
    )
    theta = fit["theta"] if family == "negbin" else None
    estimates = np.frombuffer(fit["coefficients"], dtype=np.float64).tolist()
    return GLMFit(
        coefficients=dict(zip(design.columns, estimates, strict=True)),
        family=family,
        link=link,
        theta=theta,
        device=fit["device"] if fit["used_gpu"] else "cpu",
        _terms=tuple(term.without_data() for term in known),
        _interactions=products,
        _intercept=intercept,
        _penalised=penalty > 0,
        _native_family=(family, link, resolved_var_power, theta, False),
        _decomposition=(
            np.frombuffer(fit["r_matrix"], dtype=np.float64),
            fit["pivot"],
            fit["rank"],
        ),
        _column_means=np.frombuffer(fit["column_means"], dtype=np.float64),
        _estimated_theta=estimate_theta,
        **{
            name: fit[name]
            for name in (
                "deviance",
                "null_deviance",
                "aic",
                "dispersion",
                "df_residual",
                "df_null",
                "observations",
                "iterations",
                "converged",
            )
        },
    )


def _inverse_link(link: str) -> Callable[[Any], Any]:
    name, power = _core.parse_link(link)
    return INVERSE_LINKS.get(name, lambda eta: eta ** (1 / power))
