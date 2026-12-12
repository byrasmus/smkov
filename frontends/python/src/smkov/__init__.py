"""Fast semi-Markov projections and GLM rates for JACT models."""

from importlib.metadata import PackageNotFoundError, version

from ._agents import agent_skill, setup_skill
from ._check import OutputSize, SolveCheck, check
from ._devices import Device, available_threads, devices
from ._execution import FunctionReport, SolveReport, report
from ._frame import to_frame
from ._glm import GLMFit, glm
from ._interpreter import UnsupportedFunctionError
from ._kernels import KernelError, KernelStatus, kernels
from ._native import NativeFunction, cpp, include_directory, native
from ._predict import Predictor
from ._prepare import PreparedProjection, prepare
from ._rate_file import FittedRate, export_rate, read_rate
from ._solve import FallbackWarning, solve
from ._table_input import Table
from ._tabulate import RateTable, TableCheck, tabulate
from ._terms import Bins, Factor, Spline
from ._topology import read_state_space
from ._torch_rate import export_torch_rate
from ._xgboost import XGBoostModel, read_xgboost

try:
    __version__ = version("smkov")
except PackageNotFoundError:  # the source tree without an installation
    __version__ = "0.0.0"

__all__ = [
    "Bins",
    "Device",
    "Factor",
    "FallbackWarning",
    "FittedRate",
    "FunctionReport",
    "GLMFit",
    "KernelError",
    "KernelStatus",
    "NativeFunction",
    "OutputSize",
    "Predictor",
    "PreparedProjection",
    "RateTable",
    "SolveCheck",
    "SolveReport",
    "Table",
    "TableCheck",
    "Spline",
    "UnsupportedFunctionError",
    "XGBoostModel",
    "agent_skill",
    "available_threads",
    "check",
    "cpp",
    "devices",
    "export_rate",
    "export_torch_rate",
    "glm",
    "include_directory",
    "kernels",
    "native",
    "prepare",
    "read_rate",
    "read_state_space",
    "read_xgboost",
    "report",
    "setup_skill",
    "solve",
    "tabulate",
    "to_frame",
]
