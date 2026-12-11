"""Scalar expression graphs in the operations of the smkov IR."""

from __future__ import annotations

import struct
from collections.abc import Hashable
from typing import Any, NamedTuple


class Node(NamedTuple):
    """One operation. `leaf` identifies an input and is set for leaves only."""

    op: str
    arguments: tuple[int, ...] = ()
    value: float | None = None
    leaf: Any = None


class Graph:
    """A list of nodes in which equal nodes are stored once."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self._ids: dict[Hashable, int] = {}

    def add(self, op: str, *arguments: int, value: float | None = None) -> int:
        key = (op, arguments) if value is None else (op, arguments, value)
        return self._insert(Node(op, arguments, value), key)

    def leaf(self, leaf: Hashable) -> int:
        return self._insert(Node("leaf", leaf=leaf), ("leaf", leaf))

    def constant(self, value: float) -> int:
        # The bits keep -0.0 apart from 0.0 and make NaN equal to itself.
        return self._insert(Node("const", value=value), ("const", struct.pack("d", value)))

    def _insert(self, node: Node, key: Hashable) -> int:
        found = self._ids.setdefault(key, len(self.nodes))
        if found == len(self.nodes):
            self.nodes.append(node)
        return found

    def reachable(self, output: int) -> list[int]:
        """The nodes that `output` needs, each after its arguments."""
        needed = {output}
        pending = [output]
        while pending:
            for argument in self.nodes[pending.pop()].arguments:
                if argument not in needed:
                    needed.add(argument)
                    pending.append(argument)
        return sorted(needed)
