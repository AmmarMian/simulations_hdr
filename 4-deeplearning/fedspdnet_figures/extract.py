#!/usr/bin/env python
"""Convergence curves of the FedSPDnet article (EUSIPCO 2026), read back from its TikZ source.

    uv run python 4-deeplearning/fedspdnet_figures/extract.py <convergence_figure.tex> <out dir>

One table per data set and participation rate: communication round, then the
mean, mean - sd and mean + sd over ten seeds of the test F1 score of each
method. Values plotted in the article, not recomputed. The horizontal offset of
1.5 rounds that the article gives to ProjAvg and RLAvg is removed.
"""
import re
import sys
from pathlib import Path

source = Path(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) == 3 else sys.argv[sys.argv.index("--storage_path") + 1])
COLOURS = {"eegnetcolor": "eegnet", "projavgcolor": "projavg", "rlavgcolor": "rlavg"}
for name, figure in zip(("weibo", "physionet"), source.read_text().split(r"\begin{figure}")[1:]):
    curves = {}
    for plot in figure.split(r"\addplot[")[1:]:
        if "coordinates" not in plot:
            continue
        options, rest = plot.split("coordinates", 1)
        method = COLOURS[options.split(",")[0]]
        points = [(float(x), float(y)) for x, y in re.findall(r"\(([-\d.]+),([-\d.]+)\)", rest.split("};")[0])]
        band = re.search(r"name path=\w_[a-z]+(\d+)_([ul])", options)
        if band:
            key = (band[1], method, {"u": "hi", "l": "lo"}[band[2]])
        else:
            key = ("50" if "dashed" in options else "100", method, "mean")
            shift = {"eegnet": 0, "projavg": 1.5, "rlavg": -1.5}[method]
            points = [(x + shift, y) for x, y in points]
        assert key not in curves, key
        curves[key] = points
    for share in ("100", "50"):
        keys = [(share, m, s) for m in COLOURS.values() for s in ("mean", "lo", "hi")]
        rounds = [x for x, _ in curves[keys[0]]]
        for k in keys:
            assert [x for x, _ in curves[k]] == rounds, k
        for m in COLOURS.values():
            for i in range(len(rounds)):
                lo, mid, hi = (curves[(share, m, s)][i][1] for s in ("lo", "mean", "hi"))
                assert abs((lo + hi) / 2 - mid) < .011, (name, share, m, rounds[i], lo, mid, hi)
        with open(out / f"{name}_{share}.dat", "w") as f:
            f.write("round " + " ".join(f"{m}_{s}" for _, m, s in keys) + "\n")
            for i, x in enumerate(rounds):
                f.write(f"{x:g} " + " ".join(f"{curves[k][i][1]:.2f}" for k in keys) + "\n")
        print(name, share, len(rounds), "rounds", {m: curves[(share, m, "mean")][-1][1] for m in COLOURS.values()})
