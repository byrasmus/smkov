"""Exercise the documented training and projection commands across all four frontends."""

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OBSERVATIONS = ROOT / "examples/fitted-rate/mortality.csv"
PYTHON = [sys.executable, str(ROOT / "frontends/python/examples/portable_rate.py")]
R_EXAMPLE = ROOT / "frontends/r/inst/examples/portable-rate.R"
SURVIVAL_COLUMNS = ["age_score", "alive_at_2", "dead_at_2"]


def run(command, *args, env, rejected=False):
    argv = [*map(str, command), *map(str, args)]
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=90, cwd=ROOT, env=env, check=False
    )
    if rejected:
        if result.returncode <= 0 or "version" not in result.stderr.lower():
            raise RuntimeError(f"Expected a format-version error from {argv}: {result.stderr}")
    elif result.returncode:
        raise RuntimeError(
            f"Command failed with status {result.returncode}: {argv}\n{result.stderr}"
        )
    return result.stdout


def rows_from_csv(text, columns):
    table = csv.DictReader(text.splitlines())
    if table.fieldnames != columns:
        raise RuntimeError(f"Expected the columns {columns}, got {table.fieldnames}.")
    rows = [tuple(float(row[column]) for column in columns) for row in table]
    if len(rows) != 3:
        raise RuntimeError(f"Expected predictions for three people, got {len(rows)}.")
    return rows


def check_agreement(label, actual, expected):
    for row, target in zip(actual, expected, strict=True):
        if not all(
            math.isclose(value, answer, rel_tol=1e-12, abs_tol=1e-12)
            for value, answer in zip(row, target, strict=True)
        ):
            raise RuntimeError(f"{label} disagrees: {row} vs {target}.")


def verify(cpp, c, rscript, gpu, jobs):
    r = [rscript, "--vanilla", str(R_EXAMPLE)]
    consumers = {"Python/JACT": [*PYTHON, "project"], "R": [*r, "project"], "C++": [cpp], "C": [c]}
    producers = {
        "python-glm": [*PYTHON, "train", "glm"],
        "python-torch": [*PYTHON, "train", "torch"],
        "r-glm": [*r, "train", "glm"],
        "r-nnet": [*r, "train", "nnet"],
    }
    with tempfile.TemporaryDirectory(prefix="smkov-cross-language-") as temporary:
        work = Path(temporary)
        summary = partial(rows_from_csv, columns=SURVIVAL_COLUMNS)

        def verify_model(origin):
            output = work / origin
            environment = {**os.environ, "SMKOV_CACHE_DIR": str(work / "cache" / origin)}
            invoke = partial(run, env=environment)
            invoke(producers[origin], OBSERVATIONS, output)
            model, reference = (output / name for name in ("mortality.smrate", "reference.csv"))
            results = {
                name: summary(invoke(command, model, reference))
                for name, command in consumers.items()
            }
            if gpu:
                results["Python OpenCL"] = summary(
                    invoke(consumers["Python/JACT"], model, reference, "--device", "gpu")
                )
                results["R OpenCL"] = summary(invoke(consumers["R"], model, reference, "gpu"))
            for name, rows in results.items():
                check_agreement(f"{origin} in {name}", rows, results["Python/JACT"])
            return f"{origin}: {', '.join(results)} passed the fitted-rate survival check."

        with ThreadPoolExecutor(max_workers=min(jobs, len(producers))) as pool:
            for result in pool.map(verify_model, producers):
                print(result, flush=True)

        invalid = work / "future-version.smrate"
        invalid.write_bytes(b"smkov-rate 2\n1\nconst 0.02\n")
        reference = work / "python-glm/reference.csv"
        r_reference = work / "r-glm/reference.csv"
        rate_columns = ["age_score", "rate"]
        check_agreement(
            "Python and R GLMs fitted to the same observations",
            rows_from_csv(reference.read_text(encoding="utf-8"), rate_columns),
            rows_from_csv(r_reference.read_text(encoding="utf-8"), rate_columns),
        )
        for command in consumers.values():
            run(command, invalid, reference, env=os.environ, rejected=True)
        print("All four frontends reported an unsupported model format version.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", required=True, type=Path)
    parser.add_argument("--c", required=True, type=Path)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--gpu", action="store_true", help="Also require OpenCL from R and Python.")
    parser.add_argument("--jobs", default=1, type=int, help="Maximum concurrent model fits.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    verify(args.cpp.resolve(), args.c.resolve(), args.rscript, args.gpu, args.jobs)
