"""Check the standalone reader of state-space JSON."""

import json

import pytest

import smkov


def test_state_space_json_preserves_utf8_and_state_order(tmp_path):
    file = tmp_path / "topology.json"
    states = ["på arbejde", "reparation 🛠", "pension"]
    edges = [[states[0], states[2]], [states[0], states[1]]]
    file.write_text(
        json.dumps({"states": states, "transitions": edges}, ensure_ascii=False), encoding="utf-8"
    )
    space = smkov.read_state_space(file)
    assert space.states == tuple(states)
    assert space.targets(states[0]) == tuple(states[1:])
    assert space.transitions == frozenset(tuple(edge) for edge in edges)


@pytest.mark.parametrize(
    ("states", "transitions", "message"),
    [
        ("ab", [], "states.*array"),
        ([], [], "states.*non-empty"),
        (["ok", None], [], "states.*strings"),
        (["a", " b"], [], "surrounding whitespace"),
        (["a->b"], [], "must not contain"),
        (["a", "a"], [], "Duplicate state"),
        (["a", "b"], ["ab"], "transitions.*pairs"),
        (["a", "b"], [{"from": "a", "to": "b"}], "transitions.*pairs"),
        (["a", "b"], [["a", "b", "b"]], "transitions.*pairs"),
        (["a", "b"], [["a", "unlisted"]], "not a declared state"),
    ],
)
def test_state_space_json_rejects_malformed_topologies(tmp_path, states, transitions, message):
    file = tmp_path / "invalid.json"
    file.write_text(json.dumps({"states": states, "transitions": transitions}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        smkov.read_state_space(file)
