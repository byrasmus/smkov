"""PEP 517 build backend of the smkov package.

The extension is a few C++ files over the header-only engine, so a build is one
compiler call per file and one link. The backend needs only the standard library,
builds a stable-ABI extension, and also works with GCC and Clang on Windows.

Environment: CXX (compiler), CXXFLAGS and LDFLAGS (extra options),
SMKOV_BUILD_JOBS (maximum parallel compiler invocations), and
SMKOV_BUILD_LAUNCHER (optional compiler launcher executable).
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
PACKAGE = PROJECT / "src" / "smkov"
SKILL = Path("agents/smkov-python/SKILL.md")
SOURCES = (
    "module.cpp",
    "solve.cpp",
    "kernels.cpp",
    "native_functions.cpp",
    "glm.cpp",
    "xgboost.cpp",
    "frame.cpp",
)
INCLUDE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)', re.MULTILINE)
LIMITED_API = "0x030C0000"
EXTENSION = "_core.pyd" if sys.platform == "win32" else "_core.abi3.so"


def _metadata() -> dict:
    return tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _include_directories() -> list[Path]:
    bundled = PROJECT / "include"
    if bundled.is_dir():
        return [bundled]
    if (REPOSITORY / "smkov").is_dir():
        return [REPOSITORY]
    raise RuntimeError(f"smkov native headers not found: {REPOSITORY / 'smkov'}")


def _compiler() -> list[str]:
    configured = os.environ.get("CXX")
    if configured:
        if Path(configured).is_file():
            return [str(Path(configured).resolve())]
        command = shlex.split(configured, posix=sys.platform != "win32")
        if sys.platform == "win32":
            command = [part.strip('"') for part in command]
        if command:
            return command
    for name in ("g++", "clang++", "c++"):
        if shutil.which(name):
            return [name]
    raise RuntimeError(
        "Building smkov needs a C++17 compiler (GCC or Clang). Put one on PATH or set CXX. "
        "On Windows, Rtools or MSYS2 provide GCC."
    )


def _build_compiler_define(compiler: list[str], record: bool) -> str:
    """Tells the package which compiler can make its kernels.

    A wheel for other machines records no compiler: the path of the build machine's compiler
    means nothing elsewhere, and the package then looks for one on PATH.
    """
    program = Path(shutil.which(compiler[0]) or compiler[0]).as_posix()
    parts = (program, *compiler[1:]) if record else ()
    command = " ".join(f'"{part}"' if " " in part else part for part in parts)
    quoted = command.replace("\\", "\\\\").replace('"', '\\"')
    return f'-DSMKOV_BUILD_COMPILER="{quoted}"'


def _kernel_headers() -> dict[str, Path]:
    """The headers that kernels and C++ functions (`smkov.cpp()`) are compiled from, by their
    path below the include directory: what `header_scope_roots()` of the engine lists."""
    found: dict[str, Path] = {}
    roots = _include_directories()
    pending = [
        "smkov/cpu/fused.h",
        "smkov/cpu/plugin.h",
        "smkov/ir/r_ops.h",
        "smkov/xgboost/forest.h",
    ]
    while pending:
        name = posixpath.normpath(pending.pop())
        if name in found:
            continue
        paths = [root / name for root in roots if (root / name).is_file()]
        if not paths:
            continue
        found[name] = paths[0]
        for quoted, angled in INCLUDE.findall(paths[0].read_text(encoding="utf-8")):
            pending.append(f"{posixpath.dirname(name)}/{quoted}" if quoted else angled)
    return found


_BASE_SIMD_FLAGS = (
    "-ftree-vectorize",
    "-fopenmp-simd",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-ffp-contract=fast",
)


def _probe_simd_flags(compiler: list[str], environment: dict[str, str]) -> list[str]:
    """Probe IEEE-754-safe SIMD vectorization flags supported by `compiler` (no -fopenmp)."""
    with tempfile.TemporaryDirectory() as work:
        probe_src = Path(work) / "probe.cpp"
        probe_obj = Path(work) / "probe.o"
        probe_src.write_text("int smkov_probe() { return 0; }\n", encoding="utf-8")

        def accepts(flags: list[str]) -> bool:
            res = subprocess.run(
                [
                    *compiler,
                    "-std=c++17",
                    "-O2",
                    *flags,
                    "-c",
                    str(probe_src),
                    "-o",
                    str(probe_obj),
                ],
                capture_output=True,
                env=environment,
            )
            return res.returncode == 0

        if accepts(list(_BASE_SIMD_FLAGS)):
            return [*_BASE_SIMD_FLAGS, "-DSMKOV_OPENMP_SIMD"]
        kept: list[str] = []
        for flag in _BASE_SIMD_FLAGS:
            if accepts([flag]):
                kept.append(flag)
            elif flag == "-ftree-vectorize" and accepts(["-fvectorize"]):
                kept.append("-fvectorize")
        if "-fopenmp-simd" in kept:
            kept.append("-DSMKOV_OPENMP_SIMD")
        return kept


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


def _records_compiler(config_settings: dict | None) -> bool:
    """False for `--config-settings=record-compiler=false`, used to build wheels to publish."""
    value = (config_settings or {}).get("record-compiler", "true")
    if value not in ("true", "false"):
        raise ValueError("Set the config setting record-compiler to true or false.")
    return value == "true"


def compile_extension(directory: Path, record_compiler: bool = True) -> Path:
    """Compile the extension module into `directory` and return its path."""
    try:
        jobs = int(os.environ.get("SMKOV_BUILD_JOBS", "2"))
        if jobs < 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Set SMKOV_BUILD_JOBS to a positive integer.") from exc
    compiler = _compiler()
    launcher = os.environ.get("SMKOV_BUILD_LAUNCHER")
    compile_flags, link_flags = _platform_flags(compiler)
    compiler_path = shutil.which(compiler[0]) or compiler[0]
    # A configured Windows compiler can be outside PATH along with its assembler and linker.
    environment = os.environ.copy()
    if launcher:
        environment.setdefault("CCACHE_BASEDIR", str(PROJECT))
    if sys.platform == "win32" and Path(compiler_path).is_file():
        environment["PATH"] = os.pathsep.join(
            (str(Path(compiler_path).parent), environment.get("PATH", os.defpath))
        )
    simd_flags = _probe_simd_flags(compiler, environment)
    includes = [
        f"-I{path}" for path in (*_include_directories(), Path(sysconfig.get_path("include")))
    ]
    command = [
        *([launcher] if launcher else []),
        *compiler,
        "-std=c++17",
        "-O2",
        f"-DPy_LIMITED_API={LIMITED_API}",
        _build_compiler_define(compiler, record_compiler),
        *compile_flags,
        *simd_flags,
        *includes,
        *shlex.split(os.environ.get("CXXFLAGS", "")),
    ]
    output = directory / EXTENSION
    with tempfile.TemporaryDirectory(dir=directory) as work:
        staging = Path(work)

        def compile_source(name: str) -> str:
            target = str((staging / name).with_suffix(".o"))
            source = str(PROJECT / "native" / name)
            subprocess.run([*command, "-c", source, "-o", target], check=True, env=environment)
            return target

        with ThreadPoolExecutor(min(jobs, len(SOURCES))) as pool:
            compiled = list(pool.map(compile_source, SOURCES))
        extra = shlex.split(os.environ.get("LDFLAGS", ""))
        linked = staging / EXTENSION
        subprocess.run(
            [*compiler, *compiled, "-o", str(linked), *link_flags, *extra],
            check=True,
            env=environment,
        )
        linked.replace(output)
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
        *(f"Author-email: {person['name']} <{person['email']}>" for person in project["authors"]),
        f"Keywords: {','.join(project['keywords'])}",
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


def _examples() -> list[Path]:
    return [
        path for path in sorted((PROJECT / "examples").iterdir()) if path.suffix in {".py", ".json"}
    ]


def _distribution_files(project: dict, tag: str) -> dict[str, bytes]:
    return {
        "METADATA": _core_metadata(project).encode(),
        "WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: smkov_build\nRoot-Is-Purelib: false\nTag: {tag}\n"
        ).encode(),
        "licenses/LICENSE": _license_file("LICENSE").read_bytes(),
        "licenses/NOTICE": _license_file("NOTICE").read_bytes(),
    }


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None) -> str:
    """Resolve dependencies without compiling the native extension."""
    project = _metadata()
    info = f"{project['name']}-{project['version']}.dist-info"
    for path, content in _distribution_files(project, _wheel_tag()).items():
        target = Path(metadata_directory, info, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return info


prepare_metadata_for_build_editable = prepare_metadata_for_build_wheel


def _write_wheel(directory: str, files: dict[str, bytes]) -> str:
    project = _metadata()
    tag = _wheel_tag()
    stem = f"{project['name']}-{project['version']}"
    info = f"{stem}.dist-info"
    files.update(
        {f"{info}/{path}": data for path, data in _distribution_files(project, tag).items()}
    )
    record = []
    name = f"{stem}-{tag}.whl"
    with tempfile.TemporaryDirectory(dir=directory) as work:
        staged = Path(work, name)
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as wheel:
            for path, content in files.items():
                digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=")
                record.append(f"{path},sha256={digest.decode()},{len(content)}")
                wheel.writestr(path, content)
            record.append(f"{info}/RECORD,,")
            wheel.writestr(f"{info}/RECORD", "\n".join(record) + "\n")
        staged.replace(Path(directory, name))
    return name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    files = {
        f"smkov/{path.name}": path.read_bytes()
        for path in sorted(PACKAGE.iterdir())
        if path.suffix in {".py", ".pyi", ".typed"}
    }
    files[f"smkov/{SKILL.as_posix()}"] = (PACKAGE / SKILL).read_bytes()
    files.update({f"smkov/examples/{path.name}": path.read_bytes() for path in _examples()})
    for name, path in sorted(_kernel_headers().items()):
        files[f"smkov/include/{name}"] = path.read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        extension = compile_extension(Path(directory), _records_compiler(config_settings))
        files[f"smkov/{EXTENSION}"] = extension.read_bytes()
    return _write_wheel(wheel_directory, files)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    compile_extension(PACKAGE, _records_compiler(config_settings))
    return _write_wheel(wheel_directory, {"smkov.pth": str(PROJECT / "src").encode()})


def build_sdist(sdist_directory, config_settings=None) -> str:
    project = _metadata()
    stem = f"{project['name']}-{project['version']}"
    entries = {name: PROJECT / name for name in ("pyproject.toml", "README.md", "NEWS.md")}
    entries |= {name: _license_file(name) for name in ("LICENSE", "NOTICE")}
    entries[f"src/smkov/{SKILL.as_posix()}"] = PACKAGE / SKILL
    entries.update({f"examples/{path.name}": path for path in _examples()})
    for folder, suffixes in (
        ("src/smkov", {".py", ".pyi", ".typed"}),
        ("native", {".cpp", ".h"}),
        ("build_backend", {".py"}),
        ("tests", {".py"}),
    ):
        for path in sorted((PROJECT / folder).iterdir()):
            if path.suffix in suffixes:
                entries[f"{folder}/{path.name}"] = path
    for root in _include_directories():
        for path in sorted((root / "smkov").rglob("*.h")):
            entries[f"include/{path.relative_to(root).as_posix()}"] = path
    name = f"{stem}.tar.gz"
    with tempfile.TemporaryDirectory(dir=sdist_directory) as work:
        staged = Path(work, name)
        with tarfile.open(staged, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            information = Path(work, "PKG-INFO")
            information.write_text(_core_metadata(project), encoding="utf-8", newline="\n")
            archive.add(information, f"{stem}/PKG-INFO")
            for target, path in entries.items():
                archive.add(path, f"{stem}/{target}")
        staged.replace(Path(sdist_directory, name))
    return name


if __name__ == "__main__":
    print(compile_extension(PACKAGE))
