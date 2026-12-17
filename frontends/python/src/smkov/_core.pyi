"""The compiled extension. Its arguments are the tuples that native/*.cpp describe."""

from collections.abc import Callable
from typing import Any

import numpy as np

class Buffer:
    """A one-dimensional float64 buffer that owns a native result."""

BUILD_COMPILER: str
COMPILE_AFTER: float
MAX_KERNELS: int
INTERVAL_LOWER_BOUND: int
INTERVAL_NAN_LAST: int

def default_threads() -> int: ...
def devices() -> tuple[
    str, int, list[tuple[int, str, str, str, int, int, bool, bool, str, str]]
]: ...
def horizon_steps(horizons: Any, steps_per_unit: int, /) -> int: ...
def rate_limits() -> tuple[int, int]: ...
def encode_rate(nodes: tuple[Any, ...], output: int, /) -> bytes: ...
def encode_rate_network(
    inputs: tuple[str, ...],
    offsets: Any,
    connections: Any,
    weights: Any,
    activations: tuple[str, ...],
    output: int,
    log_rate: bool,
    /,
) -> bytes: ...
def is_json_file(path: str, /) -> bool: ...
def write_rate_file(path: str, data: bytes, /) -> None: ...
def read_rate_file(
    path: str, /
) -> tuple[tuple[tuple[str, tuple[int, ...], float | None, str | None], ...], int]: ...
def fit_glm(
    design: tuple[Any, ...],
    response: Any,
    weights: Any,
    offset: Any,
    family: tuple[Any, ...],
    options: tuple[Any, ...],
    device: tuple[Any, ...],
    controls: tuple[Any, ...] = ...,
    /,
) -> dict[str, Any]: ...
def ir_function(
    nodes: tuple[Any, ...],
    output: int,
    data_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    /,
) -> Any: ...
def cpp_module(
    code: str,
    data: tuple[str, ...],
    params: tuple[str, ...],
    includes: tuple[str, ...],
    simd: bool,
    flags: str,
    include: str,
    cache: str,
    version_file: str,
    compile: Callable[[str, str, str], tuple[bool, tuple[str, ...]]],
    compiler: str,
    /,
) -> Any: ...
def native_pointer(row: int, points: int, /) -> Any: ...
def native_points(
    module: Any, t: Any, d: Any, x: Any, parameters: tuple[Any, ...], /
) -> memoryview: ...
def validate_cpp_names(data: tuple[str, ...], params: tuple[str, ...], /) -> None: ...
def cpp_code_axes(code: str, data: tuple[str, ...], /) -> int: ...
def simd_available() -> bool: ...
def cpp_split(
    code: str, data: tuple[str, ...], params: tuple[str, ...], /
) -> tuple[tuple[tuple[str, tuple[str, ...], tuple[str, ...], int] | float, ...], ...] | None: ...
def is_machine_code(function: Any, /) -> bool: ...
def kernel_flags(probe: Callable[[tuple[str, ...]], bool], /) -> str: ...
def parse_link(name: str, /) -> tuple[str, float]: ...
def predict_glm(
    design: tuple[Any, ...],
    coefficients: Any,
    offset: Any,
    family: tuple[Any, ...],
    response_scale: bool,
    uncertainty: tuple[Any, ...] | None,
    threads: int,
    /,
) -> tuple[Any, Any]: ...
def predict_glm_terms(
    design: tuple[Any, ...],
    coefficients: Any,
    means: Any,
    uncertainty: tuple[Any, ...] | None,
    threads: int,
    /,
) -> tuple[Any, Any]: ...
def spline_basis(
    values: Any,
    knots: Any,
    lower: float,
    upper: float,
    degree: int,
    natural: bool,
    threads: int,
    /,
) -> Any: ...
def spline_polynomial(
    knots: Any, lower: float, upper: float, degree: int, natural: bool, /
) -> tuple[Any, int, tuple[tuple[float, Any], ...]]: ...
def expand_interaction(parts: tuple[Any, ...], rows: int, threads: int, /) -> Any: ...
def xgboost_json_limit() -> int: ...
def read_xgboost(
    model: bytes, features: tuple[str, ...], label: str, /
) -> tuple[str, tuple[str, ...], Any, tuple[str, ...], bool, bool, tuple[Any, ...]]: ...
def solve(
    model: tuple[Any, ...],
    grid: tuple[Any, ...],
    initial: tuple[Any, ...],
    individuals: int,
    cashflows: tuple[Any, ...],
    outputs: tuple[Any, ...],
    threads: int,
    device: tuple[str, int | None, str, int, bool],
    program_directory: str,
    row_major: bool,
    horizons: Any,
    portfolio_weights: Any,
    plan: Any = None,
    progress: Callable[..., Any] | None = None,
    /,
) -> tuple[
    Any,
    Any,
    str | None,
    tuple[
        str,
        str,
        str,
        str,
        str,
        int,
        int,
        bool,
        tuple[tuple[int, int, int, int, float, float, float, str, str], ...],
    ],
]: ...
def describe(
    *arguments: Any,
) -> tuple[int, tuple[str, ...], int, int, int, Any, tuple[Any, ...]]: ...
def prepare_projection(*arguments: Any) -> Any: ...
def state_frame(
    times: Any,
    wanted_times: Any,
    steps_per_unit: float,
    individuals: int,
    states: int,
    values: Any,
    weights: Any,
    portfolio: bool,
    people: Any,
    state_selection: Any,
    points: tuple[Any, ...],
    /,
) -> tuple[Any, bytes | None, bytes, Any, Any]: ...
def duration_frame(
    times: Any,
    wanted_times: Any,
    durations: Any,
    steps_per_unit: float,
    individuals: int,
    states: int,
    cells: int,
    density: Any,
    tail: Any,
    tail_duration: float | None,
    points: tuple[Any, ...],
    starts: tuple[Any, ...],
    people: Any,
    state_selection: Any,
    /,
) -> tuple[Any, bytes, bytes, Any, Any]: ...
def cashflow_frame(
    times: Any,
    horizons: Any,
    steps_per_unit: float,
    individuals: int,
    leaves: tuple[Any, ...],
    streamed: tuple[bool, ...],
    weights: Any,
    portfolio: bool,
    start: float | None,
    end: float | None,
    people: Any,
    /,
) -> tuple[bytes, bytes | None, Any, Any, Any]: ...
def compare_table(
    actual: np.ndarray, reference: np.ndarray, tolerance: float, /
) -> tuple[int, int, int, float, float, float, float]: ...
def sample_table_grid(
    sizes: tuple[int, ...], max_points: int, /
) -> tuple[tuple[int, ...], ...]: ...
def check_deterministic(first: np.ndarray, repeat: np.ndarray, rel_tol: float, /) -> bool: ...
