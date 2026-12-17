"""C++ toolchain discovery and cache directories for smkov.cpp() and OpenCL programs."""

from __future__ import annotations

import atexit
import contextlib
import functools
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from . import _core

COMPILE_TIMEOUT = 900.0
PACKAGE = Path(__file__).resolve().parent


class KernelError(RuntimeError):
    """Compilation of a C++ user function failed (missing compiler, headers, or build error)."""


_lock = threading.Lock()
_flags_lock = threading.Lock()
_processes: set[subprocess.Popen[str]] = set()
_flags: str | None = None
_closing = False


@atexit.register
def _close() -> None:
    """Do not let a child compiler outlive Python."""
    global _closing
    with _lock:
        _closing = True
        processes = list(_processes)
    for process in processes:
        with contextlib.suppress(OSError):
            process.kill()


def _compiler() -> list[str]:
    """The command in SMKOV_CXX, or else the first compiler that exists."""
    chosen = os.environ.get("SMKOV_CXX")
    named = (chosen,) if chosen else (os.environ.get("CXX"), _core.BUILD_COMPILER)
    for text in (*named, *(() if chosen else ("g++", "clang++", "c++"))):
        if text:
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
        if process.poll() is None:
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

                _compiler()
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


def _include_directory() -> Path:
    """The engine's headers: in the installed package, a source archive or a checkout."""
    candidates = (
        PACKAGE / "include",
        PACKAGE.parents[1] / "include",
        PACKAGE.parents[3],
    )
    for directory in candidates:
        if (directory / "smkov" / "cpu" / "plugin.h").is_file():
            return directory
    raise KernelError("The smkov headers are missing. Reinstall the package.")


@functools.cache
def program_directory(configured: str | None) -> str:
    """Where OpenCL programs are kept. Empty if it cannot be created."""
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
