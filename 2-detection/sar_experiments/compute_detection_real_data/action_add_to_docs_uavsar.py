#!/usr/bin/env python
"""Qanat action: export the UAVSAR change-detection maps as Plotly JSON for the docs.

Expects the layout written by uavsar_maps.sh:

  full/   offline Gaussian and robust GLRT maps on the whole scene
  repN/   offline and online maps (robust and Kronecker) on the 200x200 zone,
          the series replayed N times as a palindrome (T = 68 N)
  datesN/ same maps on the first N dates only (T = N)

Writes two figures:
  {name}.cartes.json   full scene, Gaussian vs robust
  {name}.enligne.json  one row per T: robust offline / online, Kronecker
                       offline / online, with Spearman's rho of each pair
                       (--label replaces "enligne")

Maps are drawn as in the dissertation: log10 of the statistic, clipped to its
2nd-99.5th percentiles, inferno colormap, one scale per map.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from matplotlib import colormaps
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import (
    docs_parser, export, png_data_uri, resolve_run, style,
)

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
CMAP = colormaps["inferno"]


def latest(folder: Path, prefix: str) -> Path | None:
    c = sorted(folder.glob(f"{prefix}*.npy"))
    return c[-1] if c else None


def render(npy: Path) -> tuple[str, float, float]:
    x = np.load(npy).astype(float)
    x = np.log10(np.clip(x, np.finfo(float).tiny, None))
    lo, hi = np.nanpercentile(x, [2, 99.5])
    rgb = (CMAP(np.clip((x - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    return png_data_uri(rgb), 10 ** lo, 10 ** hi


def spearman(a: Path, b: Path) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(np.load(a).ravel(), np.load(b).ravel()).statistic)


def image(fig, npy, row, col):
    uri, lo, hi = render(npy)
    fig.add_trace(go.Image(source=uri, hoverinfo="skip"), row=row, col=col)
    return lo, hi


def tidy(fig):
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor=None)


written = 0

full = run_dir / "full"
g, r = latest(full, "gaussian_"), latest(full, "dcg_")
if g and r:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=.03,
                        subplot_titles=["Gaussian GLRT", "robust GLRT"])
    for j, npy in enumerate((g, r)):
        lo, hi = image(fig, npy, 1, j + 1)
        fig.layout.annotations[j].text += f"<br><sub>scale {lo:,.0f} – {hi:,.0f} (log)</sub>"
    tidy(fig)
    style(fig, height=520)
    export(fig, name, "cartes", source=full)
    written += 1

def n_dates(p: Path) -> int:
    n = int(re.sub(r"\D", "", p.name))
    return n if p.name.startswith("dates") else 68 * n


reps = sorted((p for pat in ("rep*", "dates*") for p in run_dir.glob(pat) if p.is_dir()),
              key=n_dates)
PAIRS = [("robust", "dcg_torch", "dcg_online_"),
         ("Kronecker", "kronecker_a3b4_torch", "kronecker_online_")]
if reps:
    titles = [f"{det}, {kind}" for det, _, _ in PAIRS for kind in ("offline", "online")]
    fig = make_subplots(rows=len(reps), cols=4, horizontal_spacing=.015,
                        vertical_spacing=.07,
                        subplot_titles=titles + [""] * 4 * (len(reps) - 1),
                        row_titles=[f"T = {n_dates(p)}" for p in reps])
    for i, rep in enumerate(reps):
        for k, (det, off_p, on_p) in enumerate(PAIRS):
            off, on = latest(rep, off_p), latest(rep, on_p)
            if off:
                image(fig, off, i + 1, 2 * k + 1)
            if on:
                image(fig, on, i + 1, 2 * k + 2)
            if off and on:
                rho = spearman(off, on)
                fig.add_annotation(
                    text=f"ρ = {rho:.3f}", showarrow=False,
                    xref=f"x{4 * i + 2 * k + 2} domain",
                    yref=f"y{4 * i + 2 * k + 2} domain",
                    x=.98, y=.02, xanchor="right", yanchor="bottom",
                    bgcolor="rgba(255,255,255,.85)")
    tidy(fig)
    style(fig, height=260 * len(reps) + 60)
    export(fig, name, args.label or "enligne", source=run_dir)
    written += 1

if not written:
    print(f"No full/ or rep*/ maps under {run_dir}")
    sys.exit(0)
