#!/usr/bin/env python
"""Qanat action: export the animals graphs at a converged minimum
(converged_graphs.py tables) as Plotly JSON for the docs."""
from __future__ import annotations

import csv

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from graph_tables import FRENCH
from hdrlib.core.docs_figures import INK2, MUTED, PALETTE, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
read = lambda f: list(csv.DictReader((run_dir / "tables" / f).open(), delimiter="\t"))
ENGLISH = {french: english for english, french in FRENCH.items()}
METHODS = ("GGM", "GGFM", "EGM", "EGFM")
nodes = read("converged_nodes.dat")
xy = [(float(n["x"]), float(n["y"])) for n in nodes]
edges = {m: read(f"converged_{m}_edges.dat") for m in METHODS}
chosen = {r["method"]: r for r in read("converged_summary.tsv") if r["chosen"] == "1"}
fig = make_subplots(rows=2, cols=2, horizontal_spacing=.03, vertical_spacing=.06, subplot_titles=[
    f"{m} · λ = {float(chosen[m]['lambda']):.3f} — {len(edges[m])} edges" for m in METHODS])
for k, m in enumerate(METHODS):
    row, col = k // 2 + 1, k % 2 + 1
    for lo, hi, width in ((0, .15, .6), (.15, .4, 1.4), (.4, 1.01, 2.6)):    # one trace per width
        x, y = [], []
        for r in edges[m]:
            if lo <= float(r["weight"]) < hi:
                (xa, ya), (xb, yb) = xy[int(r["i"])], xy[int(r["j"])]
                x += [xa, xb, None]
                y += [ya, yb, None]
        if x:
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color="#b9b4aa", width=width)), row=row, col=col)
    group = [int(n[m]) for n in nodes]
    fig.add_trace(go.Scatter(
        x=[p[0] for p in xy], y=[p[1] for p in xy], mode="markers+text", showlegend=False,
        text=[ENGLISH[n["nom"]] for n in nodes], textposition="top center", textfont=dict(size=10, color=INK2),
        marker=dict(size=8, color=[PALETTE[(g - 1) % len(PALETTE)] if g else MUTED for g in group]),
        customdata=[f"community {g}" if g else "isolated" for g in group],
        hovertemplate="%{text}<br>%{customdata}<extra></extra>"), row=row, col=col)
style(fig, height=1000)
fig.update_xaxes(visible=False, range=[-.2, 6.2])
fig.update_yaxes(visible=False, range=[-.2, 5.6])
fig.update_layout(margin=dict(t=40, r=10, b=20, l=10))
export(fig, name, args.label or "graphes-animals-converges", source=run_dir / "tables" / "converged_summary.tsv")
