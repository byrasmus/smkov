"""Fast semi-Markov projections and GLM rates for JACT models."""

from importlib.metadata import PackageNotFoundError, version

from ._glm import GLMFit, glm
from ._interpreter import UnsupportedFunctionError
from ._kernels import KernelError, KernelStatus, kernels
from ._rate_file import FittedRate, export_rate, read_rate
from ._solve import FallbackWarning, solve
from ._terms import Bins, Factor, Spline
from ._torch_rate import export_torch_rate
from ._xgboost import XGBoostModel, read_xgboost

try:
    __version__ = version("smkov")
except PackageNotFoundError:  # the source tree without an installation
    __version__ = "0.0.0"

__all__ = [
    "Bins",
    "Factor",
    "FallbackWarning",
    "FittedRate",
    "GLMFit",
    "KernelError",
    "KernelStatus",
    "Spline",
    "UnsupportedFunctionError",
    "XGBoostModel",
    "export_rate",
    "export_torch_rate",
    "glm",
    "kernels",
    "read_rate",
    "read_xgboost",
    "solve",
]
