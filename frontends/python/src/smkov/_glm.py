"""Generalised linear models that give intensities for a JACT model."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.special

from . import _core, _design, _kernels
from ._devices import check_device, check_gpu_device, check_gpu_fallback
from ._formula import parse
from ._frame import require_polars
from ._terms import FactorTerm, Term, make_term, numbers

if TYPE_CHECKING:
    import polars as pl

DEFAULT_LINKS = {
    "gaussian": "identity",
    "binomial": "logit",
    "poisson": "log",
    "gamma": "inverse",
    "inverse.gaussian": "1/mu^2",
    "tweedie": "log",
    "negbin": "log",
    "quasi": "identity",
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
    followed by the deviance and the AIC.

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
        Akaike's information criterion. Infinite for a Poisson fit of a non-integer
        response and NaN for a quasi family.
    dispersion
        Estimated dispersion, or 1 for the binomial, Poisson and negative binomial families.
    df_residual, df_null
        Residual degrees of freedom of the fit and of the null model.
    theta
        The negative binomial parameter, or None for other families.
    observations
        Number of observations with a positive weight.
    effective_rows, was_compressed
        Number of rows used by the fitter and whether exact compression reduced the design.
    iterations, converged
        Iterations of iteratively reweighted least squares, and whether they converged.
    boundary
        Whether the fit reached a boundary.
    quasi_variance
        Variance function for a quasi fit, or ``None`` for other families.
    linear_predictors, fitted_values, working_weights, working_residuals
        Per-observation diagnostics in input order. Each is ``None`` unless the fit
        retained the diagnostics with ``keep_fitted``.
    device
        Name of the GPU that ran the fit, or ``"cpu"``.
    device_reason, fell_back_to_cpu
        The engine's device decision and whether it retried on the CPU.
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
    device_reason: str = ""
    fell_back_to_cpu: bool = False
    effective_rows: int = 0
    was_compressed: bool = False
    boundary: bool = False
    quasi_variance: str | None = None
    linear_predictors: np.ndarray | None = field(default=None, repr=False, compare=False)
    fitted_values: np.ndarray | None = field(default=None, repr=False, compare=False)
    working_weights: np.ndarray | None = field(default=None, repr=False, compare=False)
    working_residuals: np.ndarray | None = field(default=None, repr=False, compare=False)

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

    def _inference(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Standard errors, test statistics, p-values, and whether z rather than t is used."""
        values = np.asarray(list(self.coefficients.values()), dtype=float)
        errors = np.sqrt(np.diag(self.covariance))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(errors > 0, values / errors, math.nan)
        normal = self.family in ("binomial", "poisson", "negbin")
        tail = -np.abs(ratios)
        if normal:
            p_values = 2 * scipy.special.ndtr(tail)
        else:
            p_values = 2 * scipy.special.stdtr(self.df_residual, tail)
        return errors, ratios, p_values, normal

    def to_frame(self, level: float = 0.95) -> pl.DataFrame:
        """The coefficients as a Polars table with inference, one row per design column.

        Parameters
        ----------
        level
            Confidence level of the Wald intervals, between 0 and 1.

        Returns
        -------
        polars.DataFrame
            Columns ``term``, ``estimate``, ``std_error``, ``statistic``
            (z for binomial, Poisson and negative binomial fits, else t), ``p_value``,
            ``lower`` and ``upper``. A penalised fit has only ``term`` and ``estimate``.
            Columns without an estimate are NaN.

        Examples
        --------
        >>> import numpy as np, smkov
        >>> fit = smkov.glm(np.array([1.0, 2.0, 2.0, 4.0]), {"x": np.arange(4.0)}, threads=1)
        >>> fit.to_frame()["std_error"].round(3).to_list()
        [0.495, 0.265]
        """
        if not isinstance(level, (int, float)) or not 0 < level < 1:
            raise ValueError(f"level must be a number between 0 and 1, got {level!r}.")
        pl = require_polars("GLMFit.to_frame()")
        values = np.asarray(list(self.coefficients.values()), dtype=float)
        columns: dict[str, Any] = {"term": list(self.coefficients), "estimate": values}
        if self._penalised:
            return pl.DataFrame(columns)
        errors, ratios, p_values, normal = self._inference()
        upper = 0.5 + level / 2
        if normal:
            quantile = scipy.special.ndtri(upper)
        else:
            quantile = scipy.special.stdtrit(self.df_residual, upper)
        width = quantile * errors
        return pl.DataFrame(
            {
                **columns,
                "std_error": errors,
                "statistic": ratios,
                "p_value": p_values,
                "lower": values - width,
                "upper": values + width,
            }
        )

    def __str__(self) -> str:
        family = f"{self.family} family, {self.link} link, {self.observations} observations"
        rows = [["", "estimate"]]
        rows += [[name, f"{value:.6g}"] for name, value in self.coefficients.items()]
        if not self._penalised:
            normal = self.family in ("binomial", "poisson", "negbin")
            rows[0] += ["std. error", "z" if normal else "t", "p-value"]
            errors, ratios, p_values, _ = self._inference()
            for row, error, ratio, p_value in zip(rows[1:], errors, ratios, p_values, strict=True):
                row += [f"{error:.4g}", f"{ratio:.3f}", f"{p_value:.4g}"]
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
        terms: Mapping[str, Any] | pl.DataFrame,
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
            A Polars DataFrame or one array per term, by name, in the form used for the fit: text or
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
        rows = _design.row_count(known) if known else _design.table_rows(terms)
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
            # Center terms when the intercept can absorb their means.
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
    terms: Mapping[str, Any] | None = None,
    family: str = "gaussian",
    link: str | None = None,
    *,
    data: Any = None,
    exposure: Any = None,
    interactions: Sequence[Sequence[str]] = (),
    intercept: bool = True,
    weights: Any = None,
    offset: Any = None,
    var_power: float | None = None,
    theta: float | None = None,
    quasi_variance: str | None = None,
    alpha: float = 0.0,
    penalty: float = 0.0,
    penalty_factor: Sequence[float] | np.ndarray | None = None,
    scale_penalty_by_weight: bool = True,
    max_iterations: int = 25,
    tolerance: float = 1e-8,
    rank_tolerance: float | None = None,
    start: Any = None,
    etastart: Any = None,
    mustart: Any = None,
    compress: Literal["auto", "on", "off"] = "auto",
    keep_fitted: bool | Literal["auto"] = False,
    threads: int | None = None,
    device: str = "auto",
    gpu_device: int | None = None,
    gpu_fallback: bool = True,
) -> GLMFit:
    """Fit a generalised linear model.

    Parameters
    ----------
    y
        The response, or a formula such as ``"deaths ~ bs(age, df=4) + C(sex) + sex:age"``
        whose names are columns of ``data``. For the binomial family the response is the
        observed share, with the number of trials as ``weights``.

        Write a formula as ``response ~ terms``. Terms are separated by ``+``;
        ``a:b`` is the product of two terms, ``a*b`` is ``a + b + a:b``, and ``- 1`` drops the
        intercept. A text column or a Polars ``Enum`` is a factor, in the order of
        its categories. ``C(x, reference=..., levels=[...])`` makes a factor of any column,
        ``bs(x, df=..., knots=[...], degree=3)`` a B-spline, ``cr(x, df=...)`` a natural cubic
        spline and ``bins(x, [edges], right=True)`` intervals of a number. Options are
        literals; compute any other expression as a column of ``data``.
    terms
        Without a formula: one array per explanatory variable. Text becomes a factor with
        sorted levels and the first level as reference. Use ``smkov.Factor`` for numeric
        codes or another reference level, ``smkov.Bins`` for intervals of a number and
        ``smkov.Spline`` for a smooth function of it. An array with two axes gives one
        column per second index.
    family
        ``"gaussian"``, ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"inverse.gaussian"``,
        ``"tweedie"``, ``"negbin"``, ``"quasi"``, ``"quasibinomial"`` or ``"quasipoisson"``.
    link
        Such as ``"log"``, ``"logit"``, ``"identity"`` or ``"mu^0.3"``. The default is the
        log link for count and Tweedie models and the canonical link elsewhere.
    interactions
        Products of two or more terms, given by their names. A product of three usually
        goes with the products of two that it contains.
    intercept
        Without an intercept, the first factor has a coefficient for every level.
    data
        A Polars ``DataFrame``, or any mapping from column names to arrays. Needed with a
        formula. ``weights``, ``offset`` and ``exposure`` may then name its columns.
    exposure
        Positive time at risk or other exposure per observation. Its log is added to the
        offset, so a Poisson or Tweedie model of counts gives rates per unit of exposure.
    offset
        Known part of the linear predictor.
    var_power, theta
        Variance power of the Tweedie family and parameter of the negative binomial family.
        ``theta=None`` estimates the latter.
    quasi_variance
        For ``family="quasi"``, one of ``"constant"`` (the default), ``"mu(1-mu)"``,
        ``"mu"``, ``"mu^2"`` or ``"mu^3"``.
    alpha, penalty
        Mixture and strength of an elastic net penalty. ``alpha=0`` is ridge and 1 is lasso.
        A penalised fit has no standard errors.
    penalty_factor
        Finite, nonnegative penalty multipliers in the order of the fitted coefficients,
        including the intercept when present. The default is zero for the intercept and
        one for every other column. Set a multiplier to zero to leave a term unpenalised.
    scale_penalty_by_weight
        Multiply the penalty by the total prior weight. With unit weights this is the
        observation count. Set to ``False`` to use the supplied penalty directly.
    weights
        Prior weight per observation, such as the number of trials of a binomial share.
    max_iterations, tolerance
        Limit and relative deviance tolerance of iteratively reweighted least squares.
    rank_tolerance
        Nonnegative tolerance for detecting aliased columns. ``None`` uses the engine default.
    start
        Initial coefficients in fitted column order, including the intercept.
    etastart, mustart
        One initial linear predictor or response mean per observation. Coefficients take
        precedence over linear predictors, which take precedence over response means.
    compress
        Exact row compression. ``"auto"`` probes for repeated rows, ``"on"`` attempts
        compression where supported, and ``"off"`` uses original rows. Observation starts
        require original rows unless overridden by a coefficient start.
    keep_fitted
        Retain the fitted values, linear predictors, working weights and working residuals.
        ``"auto"`` retains them for up to 10,000 rows.
    threads
        Number of CPU threads; all processors by default.
    device
        ``"auto"`` uses an OpenCL GPU when that should be faster, ``"cpu"`` and ``"gpu"``
        choose the device.
    gpu_device
        A zero-based index from ``devices()``. ``None`` selects the strongest FP64 GPU.
    gpu_fallback
        Allow the fit to retry on the CPU if it cannot run on the GPU. An explicit GPU
        request warns on fallback. Set to ``False`` to raise an error instead.

    Returns
    -------
    GLMFit
        The estimates, their uncertainty and the goodness of fit.

    Raises
    ------
    ValueError
        For an unknown family or link, family-specific options with another family,
        terms or weights of the wrong length, NaN or infinite data, an unknown interaction,
        or a failed GPU fit with ``gpu_fallback=False``.

    Warns
    -----
    RuntimeWarning
        With ``device="gpu"`` and ``gpu_fallback=True``, when the fit runs on the CPU.

    Examples
    --------
    >>> import numpy as np, smkov
    >>> fit = smkov.glm([2, 4, 3, 7], {"age": [0.0, 1.0, 2.0, 3.0]}, "poisson", threads=1)
    >>> {name: round(value, 4) for name, value in fit.coefficients.items()}
    {'(Intercept)': 0.7611, 'age': 0.3629}
    >>> fit.converged, fit.device
    (True, 'cpu')

    A formula on a table:

    >>> import polars as pl
    >>> table = pl.DataFrame({
    ...     "deaths": [2, 4, 3, 7, 1, 5],
    ...     "years": [10.0, 12.0, 9.0, 11.0, 8.0, 10.0],
    ...     "age": [40.0, 50.0, 60.0, 70.0, 45.0, 65.0],
    ...     "sex": ["f", "m", "f", "m", "f", "m"],
    ... })
    >>> fit = smkov.glm("deaths ~ age + sex", data=table, family="poisson", exposure="years",
    ...                 threads=1)
    >>> list(fit.coefficients)
    ['(Intercept)', 'age', 'sex[m]']
    """
    y, terms, interactions, intercept = _model_terms(y, terms, data, interactions, intercept)
    weights = _column(data, weights, "weights")
    offset = _with_exposure(
        _column(data, offset, "offset"), _column(data, exposure, "exposure"), len(numbers(y, "y"))
    )
    family = family.lower()
    if family not in DEFAULT_LINKS:
        raise ValueError(f"family must be one of {', '.join(DEFAULT_LINKS)}, got {family!r}.")
    if var_power is not None and family != "tweedie":
        raise ValueError(f"var_power is only used with family='tweedie', got family={family!r}.")
    if theta is not None and family != "negbin":
        raise ValueError(f"theta is only used with family='negbin', got family={family!r}.")
    if quasi_variance is not None:
        if family != "quasi":
            raise ValueError(
                f"quasi_variance is only used with family='quasi', got family={family!r}."
            )
        if not isinstance(quasi_variance, str) or not quasi_variance.strip():
            raise ValueError("quasi_variance must name a variance function.")
    if not isinstance(keep_fitted, (bool, np.bool_)):
        if not isinstance(keep_fitted, str) or keep_fitted != "auto":
            raise ValueError("keep_fitted must be True, False or 'auto'.")
    if not isinstance(scale_penalty_by_weight, (bool, np.bool_)):
        raise ValueError("scale_penalty_by_weight must be True or False.")
    resolved_var_power = 1.5 if var_power is None else float(var_power)
    check_device(device)
    gpu_device = check_gpu_device(gpu_device)
    check_gpu_fallback(gpu_fallback)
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
    variance = None
    if family == "quasi":
        variance = "constant" if quasi_variance is None else quasi_variance
    fit = _core.fit_glm(
        design.native,
        response,
        None if weights is None else numbers(weights, "weights", len(response)),
        None if offset is None else numbers(offset, "offset", len(response)),
        (family, link, resolved_var_power, theta, estimate_theta, variance),
        (
            max_iterations,
            tolerance,
            threads,
            alpha,
            penalty,
            None if penalty_factor is None else numbers(penalty_factor, "penalty_factor"),
            scale_penalty_by_weight,
        ),
        (
            device,
            gpu_device,
            gpu_fallback,
            "" if device == "cpu" else _kernels.program_directory(None),
        ),
        (
            compress,
            "auto" if keep_fitted == "auto" else bool(keep_fitted),
            rank_tolerance,
            None if start is None else _coefficient_start(start),
            None if etastart is None else numbers(etastart, "etastart", len(response)),
            None if mustart is None else numbers(mustart, "mustart", len(response)),
        ),
    )
    if device == "gpu" and fit["fell_back_to_cpu"]:
        warnings.warn(
            f"The GLM ran on the CPU. {fit['device_reason']}", RuntimeWarning, stacklevel=2
        )
    theta = fit["theta"] if family == "negbin" else None
    estimates = np.frombuffer(fit["coefficients"], dtype=np.float64).tolist()
    return GLMFit(
        coefficients=dict(zip(design.columns, estimates, strict=True)),
        family=family,
        link=link,
        theta=theta,
        device=fit["device"] if fit["used_gpu"] else "cpu",
        device_reason=fit["device_reason"],
        fell_back_to_cpu=fit["fell_back_to_cpu"],
        effective_rows=fit["effective_rows"],
        was_compressed=fit["was_compressed"],
        boundary=fit["boundary"],
        quasi_variance=variance,
        _terms=tuple(term.without_data() for term in known),
        _interactions=products,
        _intercept=intercept,
        _penalised=penalty > 0,
        _native_family=(family, link, resolved_var_power, theta, False, variance),
        _decomposition=(
            np.frombuffer(fit["r_matrix"], dtype=np.float64),
            fit["pivot"],
            fit["rank"],
        ),
        _column_means=np.frombuffer(fit["column_means"], dtype=np.float64),
        _estimated_theta=estimate_theta,
        **{
            name: np.frombuffer(fit[name], dtype=np.float64)
            for name in (
                "linear_predictors",
                "fitted_values",
                "working_weights",
                "working_residuals",
            )
            if name in fit
        },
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


def _model_terms(
    y: Any, terms: Any, data: Any, interactions: Any, intercept: Any
) -> tuple[Any, Mapping[str, Any], Any, Any]:
    """The response, terms, products and intercept of a formula, or as given."""
    if not isinstance(y, str):
        if terms is None:
            raise TypeError("glm() needs terms, or a formula such as 'y ~ x' with data=.")
        if data is not None:
            raise TypeError("data= goes with a formula. Pass terms or a formula, not both.")
        return y, terms, interactions, intercept
    if terms is not None:
        raise TypeError("With a formula, pass the columns as data=, not as terms.")
    if data is None:
        raise ValueError(f"The formula {y!r} needs data=, a table with its columns.")
    if tuple(interactions) or intercept is not True:
        raise ValueError("With a formula, write products as 'a:b' and '- 1' in the formula.")
    formula = parse(y)
    columns = {name: make(_column(data, name, "column")) for name, make in formula.terms.items()}
    return (
        _column(data, formula.response, "response"),
        columns,
        formula.interactions,
        formula.intercept,
    )


def _column(data: Any, value: Any, role: str) -> Any:
    """`value`, or the column of `data` that it names."""
    if not isinstance(value, str):
        return value
    if data is None:
        raise ValueError(f"The {role} {value!r} names a column, but there is no data=.")
    columns = getattr(data, "columns", data)
    if value not in columns:
        known = ", ".join(map(str, list(columns)[:20]))
        raise ValueError(f"data has no column {value!r} for the {role}; it has {known}.")
    return data[value]


def _with_exposure(offset: Any, exposure: Any, rows: int) -> Any:
    if exposure is None:
        return offset
    amounts = numbers(exposure, "exposure", rows)
    if not np.all(amounts > 0):
        raise ValueError("exposure must be positive. Remove rows without exposure.")
    logs = np.log(amounts)
    return logs if offset is None else logs + numbers(offset, "offset", rows)


def _coefficient_start(start: Any) -> np.ndarray:
    # The engine checks the length against the design; an empty start has no design column.
    if np.ndim(start) != 1 or np.size(start) == 0:
        raise ValueError(
            f"'start' must have one value per design column, got shape {np.shape(start)}."
        )
    return numbers(start, "start")


def _inverse_link(link: str) -> Callable[[Any], Any]:
    name, power = _core.parse_link(link)
    return INVERSE_LINKS.get(name, lambda eta: eta ** (1 / power))
