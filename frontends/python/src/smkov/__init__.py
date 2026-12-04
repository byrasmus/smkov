"""Fast semi-Markov projections and GLM rates for JACT models."""

from importlib.metadata import PackageNotFoundError, version

from ._design import Factor
from ._glm import GLMFit, glm
from ._interpreter import UnsupportedFunctionError
from ._solve import FallbackWarning, solve

try:
    __version__ = version("smkov")
except PackageNotFoundError:  # the source tree without an installation
    __version__ = "0.0.0"

__all__ = ["Factor", "FallbackWarning", "GLMFit", "UnsupportedFunctionError", "glm", "solve"]
