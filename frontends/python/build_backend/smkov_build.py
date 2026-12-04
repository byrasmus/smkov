"""PEP 517 build backend of the smkov package.

The extension is a few C++ files over the header-only engine, so a build is one
compiler call per file and one link. The backend needs only the standard library,
builds a stable-ABI extension, and also works with GCC and Clang on Windows.

Environment: CXX (compiler), CXXFLAGS and LDFLAGS (extra options).
"""

from __future__ import annotations

import base64
import hashlib
import os
import platform
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
# A checkout builds against the repository's headers, a source archive against its copy.
REPOSITORY = PROJECT.parents[1]
HEADER_LAYERS = ("core", "compiler", "runtime")
SOURCES = ("module.cpp", "solve.cpp", "kernels.cpp", "glm.cpp", "xgboost.cpp")
INCLUDE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)', re.MULTILINE)
LIMITED_API = "0x030C0000"
EXTENSION = "_core.pyd" if sys.platform == "win32" else "_core.abi3.so"


def _metadata() -> dict:
    return tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _include_directories() -> list[Path]:
    bundled = PROJECT / "include"
    if bundled.is_dir():
        return [bundled]
    directories = [REPOSITORY / layer / "include" for layer in HEADER_LAYERS]
    missing = [str(path) for path in directories if not path.is_dir()]
    if missing:
        raise RuntimeError("smkov native headers not found: " + ", ".join(missing))
    return directories


def _compiler() -> list[str]:
    if os.environ.get("CXX"):
        return shlex.split(os.environ["CXX"], posix=sys.platform != "win32")
    for name in ("g++", "clang++", "c++"):
        if shutil.which(name):
            return [name]
    raise RuntimeError(
        "Building smkov needs a C++17 compiler (GCC or Clang). Put one on PATH or set CXX. "
        "On Windows, Rtools or MSYS2 provide GCC."
    )


def _build_compiler_define(compiler: list[str]) -> str:
    """Tells the package which compiler can make its kernels."""
    program = Path(shutil.which(compiler[0]) or compiler[0]).as_posix()
    command = " ".join(f'"{part}"' if " " in part else part for part in (program, *compiler[1:]))
    quoted = command.replace("\\", "\\\\").replace('"', '\\"')
    return f'-DSMKOV_BUILD_COMPILER="{quoted}"'


def _kernel_headers() -> dict[str, Path]:
    """The headers that a kernel is compiled from, by their path below the include directory."""
    found: dict[str, Path] = {}
    pending = ["smkov/fused.h"]
    while pending:
        name = posixpath.normpath(pending.pop())
        if name in found:
            continue
        paths = [root / name for root in _include_directories() if (root / name).is_file()]
        if not paths:
            continue
        found[name] = paths[0]
        for quoted, angled in INCLUDE.findall(paths[0].read_text(encoding="utf-8")):
            pending.append(f"{posixpath.dirname(name)}/{quoted}" if quoted else angled)
    return found


def _platform_flags(compiler: list[str]) -> tuple[list[str], list[str]]:
    """Compiler and linker options of this platform."""
    if sys.platform == "win32":
        machine = subprocess.run(
            [*compiler, "-dumpmachine"], capture_output=True, text=True, check=True
        ).stdout
        # GCC on Windows does not align the stack for AVX, so loads must not assume it.
        unaligned = ["-DSMKOV_WIN_AVX2", "-Wa,-muse-unaligned-vector-move"]
        # Python never unloads an extension module, so its threads can live as long.
        pool = ["-DSMKOV_USE_THREAD_POOL"]
        libraries = Path(sys.base_prefix)
        return pool + (unaligned if "x86_64" in machine else []), [
            "-shared",
            "-static",
            str(libraries / "python3.dll"),
        ]
    compile_flags = ["-fPIC", "-fvisibility=hidden", "-pthread"]
    if sys.platform == "darwin":
        return compile_flags, ["-bundle", "-undefined", "dynamic_lookup"]
    return compile_flags, ["-shared", "-pthread", "-ldl"]


def compile_extension(directory: Path) -> Path:
    """Compile the extension module into `directory` and return its path."""
    compiler = _compiler()
    compile_flags, link_flags = _platform_flags(compiler)
    includes = [
        f"-I{path}" for path in (*_include_directories(), Path(sysconfig.get_path("include")))
    ]
    command = [
        *compiler,
        "-std=c++17",
        "-O2",
        f"-DPy_LIMITED_API={LIMITED_API}",
        _build_compiler_define(compiler),
        *compile_flags,
        *includes,
        *shlex.split(os.environ.get("CXXFLAGS", "")),
    ]
    output = directory / EXTENSION
    with tempfile.TemporaryDirectory() as objects:

        def compile_source(name: str) -> str:
            target = str(Path(objects, name).with_suffix(".o"))
            source = str(PROJECT / "native" / name)
            subprocess.run([*command, "-c", source, "-o", target], check=True)
            return target

        with ThreadPoolExecutor(len(SOURCES)) as pool:
            compiled = list(pool.map(compile_source, SOURCES))
        extra = shlex.split(os.environ.get("LDFLAGS", ""))
        subprocess.run([*compiler, *compiled, "-o", str(output), *link_flags, *extra], check=True)
    return output


def _wheel_tag() -> str:
    target = os.environ.get("_PYTHON_HOST_PLATFORM") or sysconfig.get_platform()
    if sys.platform == "darwin" and target.endswith("universal2"):
        # One compiler call builds for the machine it runs on.
        target = target.replace("universal2", platform.machine())
    return "cp312-abi3-" + target.replace("-", "_").replace(".", "_")


def _core_metadata(project: dict) -> str:
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {project['name']}",
        f"Version: {project['version']}",
        f"Summary: {project['description']}",
        f"License-Expression: {project['license']}",
        "License-File: LICENSE",
        "License-File: NOTICE",
        f"Requires-Python: {project['requires-python']}",
        *(f"Project-URL: {name}, {url}" for name, url in project["urls"].items()),
        *(f"Classifier: {name}" for name in project["classifiers"]),
        *(f"Requires-Dist: {requirement}" for requirement in project["dependencies"]),
    ]
    for extra, requirements in project["optional-dependencies"].items():
        lines.append(f"Provides-Extra: {extra}")
        lines += [f'Requires-Dist: {item}; extra == "{extra}"' for item in requirements]
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    return "\n".join([*lines, "Description-Content-Type: text/markdown", "", readme])


def _license_file(name: str) -> Path:
    bundled = PROJECT / name
    return bundled if bundled.is_file() else REPOSITORY / name


def _write_wheel(directory: str, files: dict[str, bytes]) -> str:
    project = _metadata()
    tag = _wheel_tag()
    stem = f"{project['name']}-{project['version']}"
    info = f"{stem}.dist-info"
    files = {
        **files,
        f"{info}/METADATA": _core_metadata(project).encode(),
        f"{info}/WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: smkov_build\nRoot-Is-Purelib: false\nTag: {tag}\n"
        ).encode(),
        f"{info}/licenses/LICENSE": _license_file("LICENSE").read_bytes(),
        f"{info}/licenses/NOTICE": _license_file("NOTICE").read_bytes(),
    }
    record = []
    name = f"{stem}-{tag}.whl"
    with zipfile.ZipFile(Path(directory, name), "w", zipfile.ZIP_DEFLATED) as wheel:
        for path, content in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=")
            record.append(f"{path},sha256={digest.decode()},{len(content)}")
            wheel.writestr(path, content)
        record.append(f"{info}/RECORD,,")
        wheel.writestr(f"{info}/RECORD", "\n".join(record) + "\n")
    return name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    package = PROJECT / "src" / "smkov"
    files = {
        f"smkov/{path.name}": path.read_bytes()
        for path in sorted(package.iterdir())
        if path.suffix in {".py", ".pyi", ".typed"}
    }
    for name, path in sorted(_kernel_headers().items()):
        files[f"smkov/include/{name}"] = path.read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        files[f"smkov/{EXTENSION}"] = compile_extension(Path(directory)).read_bytes()
    return _write_wheel(wheel_directory, files)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    compile_extension(PROJECT / "src" / "smkov")
    return _write_wheel(wheel_directory, {"smkov.pth": str(PROJECT / "src").encode()})


def build_sdist(sdist_directory, config_settings=None) -> str:
    project = _metadata()
    stem = f"{project['name']}-{project['version']}"
    entries = {name: PROJECT / name for name in ("pyproject.toml", "README.md")}
    entries |= {name: _license_file(name) for name in ("LICENSE", "NOTICE")}
    for folder, suffixes in (
        ("src/smkov", {".py", ".pyi", ".typed"}),
        ("native", {".cpp", ".h"}),
        ("build_backend", {".py"}),
        ("tests", {".py"}),
        ("examples", {".py", ".json"}),
    ):
        for path in sorted((PROJECT / folder).iterdir()):
            if path.suffix in suffixes:
                entries[f"{folder}/{path.name}"] = path
    for root in _include_directories():
        for path in sorted(root.rglob("*.h")):
            entries[f"include/{path.relative_to(root).as_posix()}"] = path
    name = f"{stem}.tar.gz"
    with tarfile.open(Path(sdist_directory, name), "w:gz", format=tarfile.PAX_FORMAT) as archive:
        with tempfile.TemporaryDirectory() as directory:
            information = Path(directory, "PKG-INFO")
            information.write_text(_core_metadata(project), encoding="utf-8", newline="\n")
            archive.add(information, f"{stem}/PKG-INFO")
        for target, path in entries.items():
            archive.add(path, f"{stem}/{target}")
    return name


if __name__ == "__main__":
    print(compile_extension(PROJECT / "src" / "smkov"))
