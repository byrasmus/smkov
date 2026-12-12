"""List the processor and OpenCL graphics devices visible to the native engine."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

from . import _core

_DEVICE_MODES = ("auto", "cpu", "gpu")
_GPU_LAYOUTS = ("gpu:1d", "gpu:2d", "gpu:cohort")


def check_device(device: object, *, allow_layouts: bool = False) -> None:
    allowed = _DEVICE_MODES + _GPU_LAYOUTS if allow_layouts else _DEVICE_MODES
    if not isinstance(device, str) or device not in allowed:
        raise ValueError(
            "device must be 'auto', 'cpu' or 'gpu' "
            "(projections also accept 'gpu:1d', 'gpu:2d' and 'gpu:cohort'), "
            f"got {device!r}."
        )


def check_gpu_device(index: int | None) -> int | None:
    if index is None:
        return None
    if not _nonnegative_int32(index):
        raise ValueError("gpu_device must be None or a non-negative OpenCL device index.")
    return int(index)


def check_gpu_fallback(fallback: bool) -> None:
    if type(fallback) is not bool:
        raise ValueError("gpu_fallback must be True or False.")


class SolveDevice(NamedTuple):
    mode: str
    device_index: int | None
    precision: str
    max_chunk: int
    fallback: bool

    @classmethod
    def checked(
        cls, mode: str, index: int | None, precision: str, max_chunk: int, fallback: bool
    ) -> SolveDevice:
        check_device(mode, allow_layouts=True)
        if precision not in ("float64", "mixed", "float32"):
            raise ValueError("gpu_precision must be 'float64', 'mixed' or 'float32'.")
        if not _nonnegative_int32(max_chunk):
            raise ValueError("gpu_max_chunk must be a non-negative 32-bit integer.")
        check_gpu_fallback(fallback)
        return cls(mode, check_gpu_device(index), precision, int(max_chunk), fallback)


def _nonnegative_int32(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and 0 <= int(value) < 2**31


@dataclass(frozen=True)
class Device:
    """Hardware reported by ``devices()``.

    Attributes
    ----------
    index
        ``None`` for the host CPU, or a zero-based OpenCL device index.
    name
        The CPU and its SIMD instruction set, or the name of the GPU.
    vendor, driver
        OpenCL vendor and driver labels. The CPU uses ``"host"`` and an empty driver label.
    compute_units
        Logical processors on the host or compute units reported by the OpenCL device.
    memory_bytes
        Global memory of the OpenCL device. ``None`` for the host CPU.
    supports_float64, supports_float32
        Whether the device reports the hardware and compiler support for the precision.
    float64_reason, float32_reason
        An empty string for a supported precision, or the reason it is unavailable.
    """

    index: int | None
    name: str
    vendor: str
    driver: str
    compute_units: int
    memory_bytes: int | None
    supports_float64: bool
    supports_float32: bool
    float64_reason: str
    float32_reason: str


def devices() -> tuple[Device, ...]:
    """List the CPU and detected OpenCL GPUs, including their precision support.

    Returns
    -------
    tuple of Device
        The CPU is first, followed by any OpenCL GPUs. The driver reports capabilities
        without running a projection. Use ``device="gpu", gpu_fallback=False`` to require OpenCL.

    Examples
    --------
    >>> import smkov
    >>> cpu, *gpus = smkov.devices()
    >>> cpu.index is None and cpu.supports_float64
    True
    """
    isa, cores, gpu_rows = _core.devices()
    cpu = Device(None, f"CPU ({isa})", "host", "", cores, None, True, True, "", "")
    return (cpu, *(Device(*row) for row in gpu_rows))


def available_threads() -> int:
    """The number of CPU threads that a solve uses when ``threads`` is not given.

    It follows ``OMP_NUM_THREADS`` and ``OMP_THREAD_LIMIT`` when they are set, and
    otherwise counts the logical processors.

    Examples
    --------
    >>> import smkov
    >>> smkov.available_threads() >= 1
    True
    """
    return _core.default_threads()
