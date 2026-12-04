"""The compiled extension. Its arguments are the tuples that native/*.cpp describe."""

from typing import Any

class Buffer:
    """A one-dimensional float64 buffer that owns a native result."""

def default_threads() -> int: ...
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
def is_machine_code(function: Any, /) -> bool: ...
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
def solve(
    model: tuple[Any, ...],
    grid: tuple[Any, ...],
    initial: tuple[Any, ...],
    individuals: int,
    cashflows: tuple[Any, ...],
    outputs: tuple[Any, ...],
    threads: int,
    /,
) -> tuple[Any, Any]: ...
