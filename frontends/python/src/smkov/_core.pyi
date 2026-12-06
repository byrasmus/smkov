"""The compiled extension. Its arguments are the tuples that native/*.cpp describe."""

from collections.abc import Callable
from typing import Any

class Buffer:
    """A one-dimensional float64 buffer that owns a native result."""

BUILD_COMPILER: str

def default_threads() -> int: ...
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
def decode_rate(
    data: bytes, /
) -> tuple[tuple[tuple[str, tuple[int, ...], float | None, str | None], ...], int]: ...
def fit_glm(
    design: tuple[Any, ...],
    response: Any,
    weights: Any,
    offset: Any,
    family: tuple[Any, ...],
    options: tuple[Any, ...],
    device: tuple[Any, ...],
    /,
) -> dict[str, Any]: ...
def ir_function(
    nodes: tuple[Any, ...],
    output: int,
    data_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    /,
) -> Any: ...
def forget_kernels() -> None: ...
def is_machine_code(function: Any, /) -> bool: ...
def kernel_flags(probe: Callable[[tuple[str, ...]], bool], /) -> str: ...
def load_kernel(
    structure: str,
    flags: str,
    include: str,
    cache: str,
    version_file: str,
    compile: Callable[[str, str, str], tuple[bool, tuple[str, ...]]] | None,
    compiler_file: str = "",
    /,
) -> str | None: ...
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
    use_kernels: bool,
    device: str,
    program_directory: str,
    row_major: bool,
    /,
) -> tuple[Any, Any, tuple[tuple[str, float], ...], str | None]: ...
