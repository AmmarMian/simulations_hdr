#!/usr/bin/env python
"""Qanat action: export the GPR values of JSTARS25 as Plotly JSON for the docs.

  {name}.donnees.json   accuracy against training fraction and label noise,
                        mean over 100 draws and 5 % / 95 % quantiles
  {name}.decalage.json  boxplots of the 100 draws, scenarios A to D

Values plotted in the article (see extract.py), not recomputed.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import PALETTE, axis, docs_parser, export, line, resolve_run, style
from hdrlib.core.plotly_style import hex_to_rgba

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
METHODS = {"scnn": ("S-CNN", PALETTE[9]), "rrt": ("ResNet, re-trained", PALETTE[2]), "rft": ("ResNet, fine-tuned", PALETTE[4]),
           "rcnet": ("RCNet", PALETTE[1]), "srcnet": ("SRCNet", PALETTE[0])}
read = lambda p: list(csv.DictReader(p.open(), delimiter=" "))

fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=.05)
for j, f in enumerate(("ratio.dat", "erreurs.dat")):
    rows = read(run_dir / "gpr-donnees" / f)
    for m, (label, colour) in METHODS.items():
        r = sorted((float(q["x"]), float(q["mean"]), float(q["q05"]), float(q["q95"])) for q in rows if q["method"] == m)
        x, y, lo, hi = map(list, zip(*r))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], mode="lines", fill="toself", fillcolor=hex_to_rgba(colour, .12), line=dict(width=0),
                                 legendgroup=m, showlegend=False, hoverinfo="skip"), row=1, col=j + 1)
        fig.add_trace(line(x, y, label, colour, markers=True, legendgroup=m, showlegend=j == 0), row=1, col=j + 1)
style(fig, height=460, xaxis=axis("fraction of the base used for training"), xaxis2=axis("fraction of wrong labels"),
      yaxis=axis("test accuracy (%)"), yaxis2=axis(""))
fig.update_layout(legend=dict(orientation="h", y=-.22, x=.5, xanchor="center"), margin=dict(b=100))
export(fig, name, "donnees", source=run_dir / "gpr-donnees" / "ratio.dat")

SCENARIOS = {"A": "A. radar height", "B": "B. frequency", "C": "C. dry gravel vs wet gravel", "D": "D. wet sand vs dry sand"}
box = read(run_dir / "gpr-decalage" / "decalage.dat")
out = defaultdict(list)
for q in read(run_dir / "gpr-decalage" / "decalage_atypiques.dat"):
    out[q["scenario"], q["method"]].append(float(q["acc"]))
fig = make_subplots(rows=2, cols=2, shared_yaxes=True, horizontal_spacing=.05, vertical_spacing=.15, subplot_titles=list(SCENARIOS.values()))
for k, s in enumerate(SCENARIOS):
    for m, (label, colour) in METHODS.items():
        q = next((q for q in box if q["scenario"] == s and q["method"] == m), None)
        pos = dict(row=k // 2 + 1, col=k % 2 + 1)
        if q:
            v = {c: [float(q[c])] for c in ("lo", "q1", "med", "q3", "hi")}
            fig.add_trace(go.Box(y=[label], q1=v["q1"], median=v["med"], q3=v["q3"], lowerfence=v["lo"], upperfence=v["hi"],
                                 orientation="h", line=dict(color=colour, width=1.5), fillcolor=hex_to_rgba(colour, .25),
                                 name=label, showlegend=False), **pos)
        if out[s, m]:
            fig.add_trace(go.Scatter(x=out[s, m], y=[label] * len(out[s, m]), mode="markers", showlegend=False, name=label,
                                     marker=dict(symbol="circle-open", size=6, color=colour)), **pos)
style(fig, height=680)
fig.update_xaxes(axis("test accuracy (%)"))
fig.update_yaxes(axis("", type="category", categoryorder="array", categoryarray=[v[0] for v in METHODS.values()][::-1], showgrid=False))
fig.update_layout(margin=dict(l=150))
export(fig, name, "decalage", source=run_dir / "gpr-decalage" / "decalage.dat")
