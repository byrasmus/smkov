"""Read a portable state-space declaration as a JACT model topology."""

import json
from pathlib import Path
from typing import TypeGuard

import jact


def _strings(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def read_state_space(path: str | Path) -> jact.StateSpace:
    """Read a UTF-8 state-space JSON file and preserve the declared state order.

    ``path`` names a file containing an object with a ``states`` array of names and a
    ``transitions`` array of ``[source, target]`` pairs. A state may contain Unicode
    characters, and its name must be non-empty, without surrounding whitespace or ``->``.
    The returned ``jact.StateSpace`` can build models and save its topology with ``to_json()``.

    Raises
    ------
    OSError
        If the file cannot be opened or read.
    ValueError
        If the file is malformed or has invalid states or transitions.
    """
    with Path(path).open(encoding="utf-8") as file:
        topology = json.load(file)
    if not isinstance(topology, dict) or not {"states", "transitions"} <= topology.keys():
        raise ValueError(f"{path}: expected a JSON object with 'states' and 'transitions'.")
    states, edges = topology["states"], topology["transitions"]
    if not _strings(states) or not states or not all(states):
        raise ValueError(f"{path}: 'states' must be a non-empty array of non-empty strings.")
    for state in states:
        if state != state.strip(" \t\r\n"):
            raise ValueError(f"{path}: state {state!r} has surrounding whitespace.")
        if "->" in state:
            raise ValueError(f"{path}: state names must not contain '->'.")
    if not isinstance(edges, list):
        raise ValueError(f"{path}: 'transitions' must be an array of [source, target] pairs.")
    transitions = []
    for edge in edges:
        if not _strings(edge) or len(edge) != 2:
            raise ValueError(f"{path}: 'transitions' must be an array of [source, target] pairs.")
        transitions.append((edge[0], edge[1]))
    return jact.StateSpace(states, transitions)
