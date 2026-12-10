#!/usr/bin/env python
"""Qanat action: export the Salinas ablation (ablation.sh, collect_ablation.py)
as Plotly JSON for the docs.

Reads data.dat in the run directory (one row per condition, SCM and RMT
accuracies side by side, nan when not run) and draws one row per condition:
open circle for the plain Fréchet mean of the SCMs, filled for the corrected
mean, dashed lines at the values published in ICML24.
"""
from __future__ import annotations

import math

import plotly.graph_objects as go

from hdrlib.core.docs_figures import axis, docs_parser, export, resolve_run, style

LABELS = {
    "A_ours": "protocole de référence",
    "B_points": "départ sur des pixels tirés au hasard",
    "C_norevive": "groupes vidés abandonnés",
    "D_points_norevive": "les deux précédents",
    "E_pyriemann": "K-moyennes de pyriemann",
    "F_icmlrmt": "protocole publié de la moyenne corrigée",
    "G_centred": "centrées : protocole de référence",
    "I_centred": "centrées : protocole de référence",
    "H_centred_pyriemann": "centrées : K-moyennes de pyriemann",
}
PUBLISHED = {"SCM": 0.542, "RMT": 0.777}

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
lines = (run_dir / "data.dat").read_text().splitlines()
head = lines[0].split("\t")
points = {"SCM": {}, "RMT": {}}
for line in lines[1:]:
    r = dict(zip(head, line.split("\t")))
    label = LABELS.get(r["condition"], r["condition"])
    for method, col in (("SCM", "scm_acc"), ("RMT", "rmt_acc")):
        v = float(r[col])
        if not math.isnan(v):
            points[method][label] = v
order = list(dict.fromkeys(LABELS[c] for c in LABELS if LABELS[c] in points["SCM"] or LABELS[c] in points["RMT"]))

fig = go.Figure()
for label in order:
    if label in points["SCM"] and label in points["RMT"]:
        fig.add_trace(go.Scatter(x=[points["SCM"][label], points["RMT"][label]], y=[label, label],
                                 mode="lines", line=dict(color="#c8c2b4", width=1.5),
                                 showlegend=False, hoverinfo="skip"))
for method, label, symbol, colour in (("SCM", "moyenne des covariances empiriques", "circle-open", "#4a4a4a"),
                                      ("RMT", "moyenne corrigée", "circle", "#c0504d")):
    ys = [l for l in order if l in points[method]]
    fig.add_trace(go.Scatter(x=[points[method][l] for l in ys], y=ys, mode="markers", name=label,
                             marker=dict(symbol=symbol, size=11, color=colour, line=dict(width=1.6, color=colour)),
                             hovertemplate="%{y}<br>exactitude %{x:.3f}<extra>" + method + "</extra>"))
for method, colour in (("SCM", "#4a4a4a"), ("RMT", "#c0504d")):
    fig.add_vline(x=PUBLISHED[method], line=dict(color=colour, dash="dash", width=1),
                  annotation_text=f"{method} publié", annotation_position="top")
style(fig, height=460, xaxis=axis("exactitude globale sur Salinas (graine 42)", range=[0.45, 0.82]),
      yaxis=axis("", type="category", categoryorder="array", categoryarray=order, autorange="reversed", showgrid=False))
fig.update_layout(margin=dict(t=50, r=30, b=60, l=290),
                  legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center", entrywidth=260))
export(fig, name, args.label or "ablation", source=run_dir / "data.dat")
