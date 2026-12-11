"""The agent skill that ships in the package, and a way to put it where agents read skills."""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path

_SKILL = "smkov-python"


def agent_skill() -> Path:
    """The path of ``SKILL.md``, guidance for AI coding agents that use smkov from Python.

    The file covers fitting rates, writing intensities that run natively, solving, getting
    tables out and diagnosing the CPU and GPU paths. It starts with the ``name`` and
    ``description`` that agents which discover skills read.

    Examples
    --------
    >>> import smkov
    >>> smkov.agent_skill().name
    'SKILL.md'
    """
    # The wheel installs the package as files, so the resource is a path on disk.
    return Path(str(files("smkov").joinpath("agents", _SKILL, "SKILL.md")))


def setup_skill(directory: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
    """Copy the skill to ``<directory>/skills/smkov-python/SKILL.md``, where agents find it.

    Several agents, such as Codex and Cursor, read ``.agents``; Claude Code reads
    ``.claude``. A folder in the home directory serves every project. The copy does not
    follow package updates: run the call again with ``overwrite=True`` after one.

    Parameters
    ----------
    directory
        The agent's folder. It is created if needed; there is no default.
    overwrite
        Replace a copy that differs from the installed skill. A copy that is up to date
        is left as it is.

    Returns
    -------
    pathlib.Path
        The path of the copy.

    Raises
    ------
    FileExistsError
        For a different copy without ``overwrite=True``.

    Examples
    --------
    >>> import tempfile, smkov
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     smkov.setup_skill(folder).relative_to(folder).as_posix()
    'skills/smkov-python/SKILL.md'
    """
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be True or False.")
    content = agent_skill().read_bytes()
    target = Path(directory) / "skills" / _SKILL / "SKILL.md"
    if target.exists():
        if target.read_bytes() == content:
            return target
        if not overwrite:
            raise FileExistsError(
                f"{target} differs from the installed skill. Pass overwrite=True to replace it."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target
