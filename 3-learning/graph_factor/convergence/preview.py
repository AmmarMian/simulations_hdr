"""Quick look at a run of main.py: one panel per configuration, PNG only.

The dissertation figure is drawn in PGFPlots from the same .dat tables; this
file only checks the data.

    uv run python 3-learning/graph_factor/convergence/preview.py <storage_path>
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

run = Path(sys.argv[1])
rows = {r["config"]: r for r in csv.DictReader(open(run / "summary.tsv"), delimiter="\t")}
order = [f"{d}_{m}" for d in ("animals", "gnss") for m in ("GGM", "EGM", "GGFM", "EGFM")]
fig, axes = plt.subplots(2, 4, figsize=(13, 5.8), sharex=True, sharey=True)
for ax, tag in zip(axes.flat, order):
    t = np.genfromtxt(run / f"{tag}.dat", names=True)
    h = np.genfromtxt(run / f"{tag}_homotopy.dat", names=True)
    pub = t["phase"] == 0
    h = h[h["gap"] > 1e-15]  # the stage that reaches f* defines it: nothing to plot there
    ax.plot(t["it"][pub] + 1, t["gap"][pub], color="0.15", lw=1.4, label="code publié (2023)")
    ax.plot(h["it"] + 1, h["gap"], "o--", color="#d55e00", ms=4, lw=1, label="suite : homotopie en ε")
    ax.plot(h["it"][0] + 1, h["gap"][0], "s", color="0.15", ms=6)
    r = rows[tag]
    ax.set_title(tag.replace("_", " "), fontsize=10)
    ax.text(0.03, 0.04,
            f"arrêt : {int(r['pub_iterations']) + 1} it., ‖grad‖ = {float(r['pub_grad']):.2g}\n"
            f"écart {float(r['gap_pub']):.3g} ; arêtes {r['edges_pub']} → {r['edges_best']}",
            transform=ax.transAxes, fontsize=7.5, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both", lw=0.4)
for ax in axes[-1]:
    ax.set_xlabel("itération")
for ax in axes[:, 0]:
    ax.set_ylabel("$f - f^\\star$")
axes[0, 0].legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig(run / "convergence_preview.png", dpi=160)
print(run / "convergence_preview.png")
