"""Verify JACT and smkov R exchange their public state-space JSON files."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import jact

import smkov


def verify(rscript: str, folder: Path) -> None:
    driver = r"""
    library(smkov)
    states <- c("working", "r\u00e9paration", "retired", "standby")
    edges <- list(c(states[2], states[1]), c(states[1], states[3]), c(states[1], states[2]))
    topology <- state_space(states, edges)
    lone <- state_space("standby", character())
    args <- commandArgs(trailingOnly = TRUE)
    for (i in seq_along(list(topology, lone))) {
      expected <- list(topology, lone)[[i]]
      from_python <- ss_from_json(file.path(args[[1]], paste0("python-", i, ".json")))
      stopifnot(identical(ss_states(from_python), ss_states(expected)))
      stopifnot(identical(ss_transitions(from_python), ss_transitions(expected)))
      ss_to_json(expected, file.path(args[[1]], paste0("r-", i, ".json")))
    }
    """
    states = ("working", "réparation", "retired", "standby")
    edges = ((states[1], states[0]), (states[0], states[2]), (states[0], states[1]))
    spaces = (jact.StateSpace(states, edges), jact.StateSpace(["standby"], []))
    for index, space in enumerate(spaces, start=1):
        space.to_json(str(folder / f"python-{index}.json"))
    script = folder / "exchange.R"
    script.write_text(driver, encoding="ascii")
    subprocess.run(
        [rscript, "--vanilla", str(script), str(folder)], check=True, timeout=30
    )
    for index, expected in enumerate(spaces, start=1):
        path = folder / f"r-{index}.json"
        actual = smkov.read_state_space(path)
        if (
            actual.states != expected.states
            or actual.transitions != expected.transitions
        ):
            raise RuntimeError(f"JACT read a different state space from {path.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rscript", default=os.environ.get("SMKOV_TEST_RSCRIPT", "Rscript")
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        verify(args.rscript, Path(temporary))
    print("State-space JSON exchange passed in both directions.")
