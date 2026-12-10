"""Collect a grid of K-means runs (one sub-directory per scene/dimension/window)
into one table: mean and standard deviation of the overall accuracy over the
seeds, per method, plus the paired RMT - SCM difference.

Reads <dir>/<scene>_d<d>_w<w>/summary.json and writes tab-separated rows
    scene d w method acc_mean acc_std miou_mean miou_std n_seeds rmt_minus_scm rmt_wins
(the last two columns are repeated on every row of the cell).
    python collect_grid.py <dir> > data.dat
    python collect_grid.py <dir> --plot > plot.dat
With --plot, the same means in numeric form for pgfplots: scene index
(alphabetical, from 1), method index (SCM, LW, LW-NL, RMT = 1..4), window,
mean and standard deviation.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ORDER = ["SCM", "LW", "LW-NL", "RMT"]


def rows(root):
    for summary in sorted(Path(root).glob("*/summary.json")):
        m = re.match(r"(\w+)_d(\d+)_w(\d+)$", summary.parent.name)
        if not m:
            continue
        scene, d, w = m.group(1), int(m.group(2)), int(m.group(3))
        by = {}
        for r in json.loads(summary.read_text())["per_seed"]:
            by.setdefault(r["method"], {})[r["seed"]] = r
        common = sorted(set(by.get("RMT", {})) & set(by.get("SCM", {})))
        diff = [by["RMT"][s]["accuracy"] - by["SCM"][s]["accuracy"] for s in common]
        dmean = st.mean(diff) if diff else float("nan")
        wins = sum(x > 0 for x in diff)
        for method in ORDER:
            seeds = by.get(method, {})
            if not seeds:
                continue
            acc = [r["accuracy"] for r in seeds.values()]
            miou = [r["mIoU"] for r in seeds.values()]
            sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
            yield (scene, d, w, method, st.mean(acc), sd(acc), st.mean(miou), sd(miou),
                   len(acc), dmean, wins)


if __name__ == "__main__" and "--plot" in sys.argv:
    table = list(rows(sys.argv[1]))
    scenes = sorted({r[0] for r in table})
    print("scene\tmethod\tw\tacc_mean\tacc_std")
    for r in table:
        print(f"{scenes.index(r[0]) + 1}\t{ORDER.index(r[3]) + 1}\t{r[2]}\t{r[4]:.4f}\t{r[5]:.4f}")
elif __name__ == "__main__":
    print("scene\td\tw\tmethod\tacc_mean\tacc_std\tmiou_mean\tmiou_std\tn_seeds\trmt_minus_scm\trmt_wins")
    for r in rows(sys.argv[1]):
        print("\t".join([r[0], str(r[1]), str(r[2]), r[3]]
                        + [f"{x:.4f}" for x in r[4:8]] + [str(r[8]), f"{r[9]:+.4f}", str(r[10])]))
