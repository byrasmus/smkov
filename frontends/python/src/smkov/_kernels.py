"""Solver kernels compiled for the structure of a model.

The engine has one solver for every model. A kernel is the same solver compiled for one
structure: its states, transitions, payments and outputs, but none of its numbers. It is
several times faster, and a C++ compiler needs seconds to make it. A solve therefore never
waits. A background thread compiles the kernel once a structure has used enough time, and
later solves use it. Kernels are kept on disk for later sessions. No results are stored.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import os
import queue
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from . import _core

# A structure is worth a compilation when its solves have taken this many seconds: the
# engine's rule, which R follows as well.
COMPILE_AFTER = _core.COMPILE_AFTER
# No compiler call may run longer than this.
COMPILE_TIMEOUT = 900.0
# Structures to keep a status for. One that is dropped starts over, with a look on disk.
MAX_KERNELS = _core.MAX_KERNELS
PACKAGE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class KernelStatus:
    """The kernel of one model structure.

    Attributes
    ----------
    structure
        A key of the model structure: its states, transitions, payments and outputs, but
        none of its numbers.
    state
        ``"waiting"`` (its solves have not taken enough time to compile it),
        ``"compiling"``, ``"ready"`` or ``"failed"``.
    seconds
        The time that solves have taken without the kernel.
    reason
        Why the compilation failed, or None.
    """

    structure: str
    state: str
    seconds: float
    reason: str | None = None


class KernelError(RuntimeError):
    """No kernel could be compiled for a model.

    The reason is no compiler, missing headers or the failed compilation. A solve never
    raises it: with ``kernel="auto"`` solves keep the generic kernel and ``kernels()``
    records the error as the reason of a ``"failed"`` kernel.
    """


_lock = threading.Condition()
_flags_lock = threading.Lock()
_kernels: dict[str, KernelStatus] = {}
_jobs: queue.SimpleQueue[tuple[str, bool]] = queue.SimpleQueue()
_worker: threading.Thread | None = None
_processes: set[subprocess.Popen[str]] = set()
_flags: str | None = None
_closing = False


def kernels(*, wait: bool = False, timeout: float | None = None) -> tuple[KernelStatus, ...]:
    """The kernels that the solves of this process asked for.

    Parameters
    ----------
    wait
        Return when the compiler has finished the kernels that it has started on.
    timeout
        Seconds to wait at most, or None for no limit.

    Returns
    -------
    tuple of KernelStatus
        One status per model structure, in the order of the first solve.

    Examples
    --------
    >>> import smkov
    >>> for status in smkov.kernels(wait=True, timeout=60):
    ...     print(status.state, status.reason or "")  # doctest: +SKIP
    ready
    """
    with _lock:
        if wait:
            _lock.wait_for(
                lambda: not any(kernel.state == "compiling" for kernel in _kernels.values()),
                timeout,
            )
        return tuple(_kernels.values())


def note_solve(structure: str, seconds: float) -> None:
    """Record a solve without a kernel, and start on the kernel when that pays."""
    with _lock:
        known = structure in _kernels
        before = _status(structure)
        spent = seconds + before.seconds
        # A finished kernel that a solve misses was evicted, so it is loaded again.
        build = before.state == "ready" or (before.state == "waiting" and spent >= COMPILE_AFTER)
        state = "compiling" if build else before.state
        _remember(KernelStatus(structure, state, spent, before.reason))
    if build or not known:
        _enqueue(structure, build=build)


def compile_kernel(structure: str) -> None:
    """Load or compile a kernel now. Raises KernelError with the reason if that fails."""
    with _lock:
        _lock.wait_for(lambda: _status(structure).state != "compiling")
        _remember(KernelStatus(structure, "compiling", _status(structure).seconds))
    status = _make(structure, build=True)
    if status.state == "failed":
        raise KernelError(f"No kernel could be compiled for this model: {status.reason}")


def _status(structure: str) -> KernelStatus:
    return _kernels.get(structure) or KernelStatus(structure, "waiting", 0.0)


def _remember(status: KernelStatus) -> None:
    """Store a status and drop the oldest ones that nobody waits for."""
    _kernels[status.structure] = status
    if len(_kernels) > MAX_KERNELS:
        idle = [name for name, kernel in _kernels.items() if kernel.state != "compiling"]
        for name in idle[: len(_kernels) - MAX_KERNELS]:
            del _kernels[name]


# ---- the background thread ------------------------------------------------------


def _enqueue(structure: str, *, build: bool) -> None:
    global _worker
    _jobs.put((structure, build))
    with _lock:
        # A fork leaves the thread behind, so ask whether it runs.
        if not _closing and (_worker is None or not _worker.is_alive()):
            _worker = threading.Thread(target=_work, name="smkov-kernels", daemon=True)
            _worker.start()


def _work() -> None:
    while True:
        structure, build = _jobs.get()
        _make(structure, build=build)


def _make(structure: str, *, build: bool) -> KernelStatus:
    """Load a kernel from disk, or compile it if `build`. A failure is part of the status."""
    reason: str | None = ""
    interrupted = True
    try:
        compiler_path = ""
        if build:
            compiler_path = shutil.which(_compiler()[0]) or _compiler()[0]
        reason = _core.load_kernel(
            structure,
            _compile_flags(),
            str(_include_directory()),
            str(_cache_directory()),
            str(Path(_core.__file__)),
            _compile if build else None,
            compiler_path,
        )
        interrupted = False
    except Exception as error:  # a kernel is optional, so no failure may reach a solve
        reason = f"{type(error).__name__}: {error}"
        build, interrupted = True, False
    finally:
        with _lock:
            before = _status(structure)
            if reason is None:
                state = "ready"
            elif interrupted:
                state, reason = "waiting", None
            elif build:
                state = "failed"
            else:
                # It is not on disk. A solve in the meantime may have asked for the compiler.
                state, reason = before.state, None
            status = KernelStatus(structure, state, before.seconds, reason)
            _remember(status)
            _lock.notify_all()
    return status


@atexit.register
def _close() -> None:
    """Do not let the compiler outlive Python."""
    global _closing
    with _lock:
        _closing = True
        processes = list(_processes)
    for process in processes:
        with contextlib.suppress(OSError):
            process.kill()


# ---- the compiler ---------------------------------------------------------------


def _compiler() -> list[str]:
    """The command in SMKOV_CXX, or else the first compiler that exists."""
    chosen = os.environ.get("SMKOV_CXX")
    named = (chosen,) if chosen else (os.environ.get("CXX"), _core.BUILD_COMPILER)
    for text in (*named, *(() if chosen else ("g++", "clang++", "c++"))):
        if text:
            # A Windows path has backslashes, which a POSIX shell would remove.
            command = [part.strip('"') for part in shlex.split(text, posix=sys.platform != "win32")]
            if shutil.which(command[0]):
                return command
    if chosen:
        raise KernelError(f"The compiler in SMKOV_CXX was not found: {chosen}")
    raise KernelError(
        "No C++ compiler was found. Put GCC or Clang on PATH, or set SMKOV_CXX to the compiler."
    )


def _run(arguments: list[str]) -> tuple[bool, tuple[str, ...]]:
    compiler = _compiler()
    program = shutil.which(compiler[0]) or compiler[0]
    environment = dict(os.environ)
    options: dict[str, object] = {}
    command = [program, *compiler[1:], *arguments]
    if sys.platform == "win32":
        # GCC finds its assembler and linker through PATH.
        environment["PATH"] = os.pathsep.join(
            (str(Path(program).parent), environment.get("PATH", ""))
        )
        options["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )
    elif shutil.which("nice"):
        command = ["nice", "-n", "10", *command]
    with _lock:
        if _closing:
            return False, ("Python is closing.",)
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=environment,
            **options,  # type: ignore[call-overload]
        )
        _processes.add(process)
    try:
        output, _ = process.communicate(timeout=COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, (f"The compiler took more than {COMPILE_TIMEOUT:.0f} seconds.",)
    finally:
        if process.poll() is None:  # a timeout or an interrupt
            process.kill()
            process.communicate()
        with _lock:
            _processes.discard(process)
    return process.returncode == 0, tuple(output.splitlines())


def _compile_flags() -> str:
    """The optimisation flags that the compiler accepts for this computer."""
    global _flags
    if _flags is not None:
        return _flags
    with _flags_lock:
        if _flags is None:
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory, "probe.cpp")
                source.write_text("double probe(double x) { return 2.0 * x; }\n", encoding="utf-8")

                def accepts(flags: tuple[str, ...]) -> bool:
                    target = str(Path(directory, "probe.o"))
                    return _run([*flags, "-Werror", "-c", str(source), "-o", target])[0]

                _compiler()  # raises if there is none
                _flags = "-O2 " + _core.kernel_flags(accepts)
        return _flags


def _compile(source: str, output: str, flags: str) -> tuple[bool, tuple[str, ...]]:
    if sys.platform == "win32":
        link = ["-shared", "-static"]
    elif sys.platform == "darwin":
        link = ["-dynamiclib", "-fPIC", "-undefined", "dynamic_lookup"]
    else:
        link = ["-shared", "-fPIC"]
    include = f"-I{_include_directory()}"
    return _run(["-std=c++17", *shlex.split(flags), include, *link, source, "-o", output])


# ---- files ----------------------------------------------------------------------


def _include_directory() -> Path:
    """The engine's headers: in the installed package, a source archive or a checkout."""
    candidates = (
        PACKAGE / "include",
        PACKAGE.parents[1] / "include",
        PACKAGE.parents[3],
    )
    for directory in candidates:
        if (directory / "smkov" / "cpu" / "fused.h").is_file():
            return directory
    raise KernelError("The smkov headers are missing. Reinstall the package.")


@functools.cache
def program_directory(configured: str | None) -> str:
    """Where OpenCL programs are kept, next to the kernels. Empty if it cannot be created."""
    directory = _cache_directory(configured) / "opencl"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return ""
    return str(directory)


def _cache_directory(configured: str | None = None) -> Path:
    configured = configured or os.environ.get("SMKOV_CACHE_DIR")
    if configured:
        return Path(configured)
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        root = str(Path.home() / "Library" / "Caches")
    else:
        root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root, "smkov", "python")
