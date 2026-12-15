#!/usr/bin/env python
"""Qanat action: export the animals graphs, at the published stopping point and
at the best point found, as Plotly JSON for the docs (four methods)."""
from __future__ import annotations

import csv

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import INK2, MUTED, PALETTE, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
read = lambda f: list(csv.DictReader((run_dir / f).open(), delimiter="\t"))
METHODS = ("GGM", "EGM", "GGFM", "EGFM")
ENDS = (("published", "published stop"), ("best", "minimum"))
edges = {(m, e): read(f"graph_animals_{m}_{e}_edges.dat") for m in METHODS for e, _ in ENDS}
fig = make_subplots(rows=4, cols=2, horizontal_spacing=.03, vertical_spacing=.04,
                    subplot_titles=[f"{m} · {label} — {len(edges[m, e])} edges" for m in METHODS for e, label in ENDS])
for row, m in enumerate(METHODS, start=1):
    nodes = read(f"graph_animals_{m}_nodes.dat")
    xy = [(float(n["x"]), float(n["y"])) for n in nodes]
    for col, (e, _) in enumerate(ENDS, start=1):
        for lo, hi, width in ((0, .15, .6), (.15, .4, 1.4), (.4, 1.01, 2.6)):    # one trace per width
            x, y = [], []
            for r in edges[m, e]:
                if lo <= float(r["weight"]) < hi:
                    (xa, ya), (xb, yb) = xy[int(r["i"])], xy[int(r["j"])]
                    x += [xa, xb, None]
                    y += [ya, yb, None]
            if x:
                fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                                         line=dict(color="#b9b4aa", width=width)), row=row, col=col)
        group = [int(n[e]) for n in nodes]
        fig.add_trace(go.Scatter(
            x=[p[0] for p in xy], y=[p[1] for p in xy], mode="markers+text", showlegend=False,
            text=[n["name"] for n in nodes], textposition="top center", textfont=dict(size=10, color=INK2),
            marker=dict(size=8, color=[PALETTE[(g - 1) % len(PALETTE)] if g else MUTED for g in group]),
            customdata=[f"community {g}" if g else "isolated" for g in group],
            hovertemplate="%{text}<br>%{customdata}<extra></extra>"), row=row, col=col)
style(fig, height=1700)
fig.update_xaxes(visible=False, range=[-.2, 6.2])
fig.update_yaxes(visible=False, range=[-.2, 5.6])
fig.update_layout(margin=dict(t=40, r=10, b=20, l=10))
export(fig, name, args.label or "graphes-animals", source=run_dir / "summary.tsv")
