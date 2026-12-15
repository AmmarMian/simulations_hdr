#!/usr/bin/env python
"""One line per method: tables read by the forest plots of the learning chapter.

Reshapes the summary tables the figures already have (nothing is recomputed) into
one row per line of the plot and one pair of columns (mean, sd) per panel and method.

    uv run python 3-learning/forest_tables.py <dir with plot.dat or synth_f1.dat>
"""
import csv
import sys
from pathlib import Path


def rows(path):
    return list(csv.DictReader(path.open(), delimiter="\t"))


def write(path, cells):
    """``cells``: {(line, panel, method): (mean, sd)}."""
    series = sorted({(p, m) for _, p, m in cells})
    with path.open("w") as f:
        f.write("y " + " ".join(f"{p}_{m} {p}_{m}_sd" for p, m in series) + "\n")
        for y in sorted({y for y, _, _ in cells}):
            f.write(f"{y:g} " + " ".join(" ".join(cells.get((y, p, m), ("nan", "nan"))) for p, m in series) + "\n")


for folder in map(Path, sys.argv[1:]):
    if (folder / "plot.dat").exists():          # validation protocol of the corrected mean
        slug = {"1": "scm", "2": "lw", "3": "lwnl", "4": "rmt"}
        order = {1: ("lw", "lwnl", "scm", "rmt"), 2: ("lw", "lwnl", "scm", "rmt"), 3: ("lw", "scm", "rmt")}
        cells = {}
        for r in rows(folder / "plot.dat"):
            group, m = min(round(float(r["row"])), 3), slug[r["method"]]
            y = 5.5 * (group - 1) + order[group].index(m) + 1
            cells[y, {"1": "ip", "2": "sa"}[r["scene"]], m] = r["acc_mean"], r["acc_std"]
        write(folder / "lignes.dat", cells)
    if (folder / "synth_f1.dat").exists():      # synthetic graphs of the ECML23 protocol
        cells = {}
        for r in rows(folder / "synth_f1.dat"):
            pair = (int(r["ci"]) - 1) // 2
            y = 4.9 * pair + .9 * (pair // 2) + int(r["mi"])
            cells[y, "n" + r["n"], r["method"].lower()] = r["f1_mean"], r["f1_sd"]
        write(folder / "synth_lignes.dat", cells)
