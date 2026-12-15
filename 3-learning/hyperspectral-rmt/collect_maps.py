"""Salinas maps with and without centred windows, from the runs of ablation.sh.

Reads the label maps of the four matched runs <dir>/**/<CONDITION>/results.npz
(SCM and RMT, windows centred or not, same seed) and writes to <out>:

- ``truth.png`` and ``<condition>.png``: one pixel per window, class colours;
- ``maps.dat``: condition, method, centred, accuracy recomputed from the map.

Pixels without a ground-truth label are left white in every map, since they do
not count in the accuracy. A labelled pixel assigned to a cluster that the
alignment left without a class is grey.
    python collect_maps.py <dir> <out>
"""
import sys
from pathlib import Path

import numpy as np

CONDITIONS = [("SCM_A_ours", "SCM", 0), ("RMT_A_ours", "RMT", 0),
              ("SCM_G_centred", "SCM", 1), ("RMT_I_centred", "RMT", 1)]
UNMATCHED = "#b9b4aa"
PALETTE = ["#ffffff", "#b3261e", "#e0a526", "#1d4e9e", "#2e7d32", "#7fb2d9", "#8c5a8c", "#e58f6b", "#0b7a75",
           "#c9b98f", "#5a6470", "#d46a9f", "#a3c36b", "#6b3f1d", "#f2d16b", "#4b3f8f", "#79c7b5"]


def load(run_dir: Path):
    """Ground truth, then (condition, method, centred, map, accuracy) for each run."""
    truth, maps = None, []
    for cond, method, centred in CONDITIONS:
        path, = Path(run_dir).rglob(f"{cond}/results.npz")
        with np.load(path) as r:
            t, m = r["truth"], r[f"map_{method}"]
        if truth is not None and not np.array_equal(t, truth):
            sys.exit(f"{path}: ground truth differs from the other runs")
        truth = t
        maps.append((cond, method, centred, m, float((m == t)[t > 0].mean())))
    return truth, maps


def colour(labels, truth):
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in [*PALETTE, UNMATCHED]], np.uint8)
    index = np.where(labels == 0, len(PALETTE), labels)
    return rgb[np.where(truth == 0, 0, index)]


if __name__ == "__main__":
    from PIL import Image
    truth, maps = load(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colour(truth, truth)).save(out / "truth.png")
    with open(out / "maps.dat", "w") as f:
        f.write("condition\tmethod\tcentred\tacc\n")
        for cond, method, centred, m, acc in maps:
            Image.fromarray(colour(m, truth)).save(out / f"{cond.replace('_', '-')}.png")
            f.write(f"{cond}\t{method}\t{centred}\t{acc:.3f}\n")
            print(f"{cond:14s} acc={acc:.3f}  grey={((m == 0) & (truth > 0)).sum() / (truth > 0).sum():.1%}")
