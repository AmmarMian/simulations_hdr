#!/usr/bin/env python
"""Qanat action: export the RMT validation protocol (collect_protocol.py) as
Plotly JSON for the docs.

Reads cells.dat in the run directory. One panel per scene, one group of bars
per condition, one bar per method: mean overall accuracy over the seeds, with
one standard deviation as error bar.
"""
from __future__ import annotations

import csv

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import axis, docs_parser, export, resolve_run, style

CONDITIONS = [("P-raw", "appariée<br>non centrées"), ("P-centred", "appariée<br>centrées"),
              ("R-base", "publiée<br>références"), ("R-rmt", "publiée<br>corrigée")]
METHODS = [("SCM", "#4a4a4a"), ("LW", "#9a9a9a"), ("LW-NL", "#4a7c9e"), ("RMT", "#c0504d")]

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
rows = list(csv.DictReader(open(run_dir / "cells.dat"), delimiter="\t"))
cell = {(r["scene"], r["condition"], r["method"]): (float(r["acc_mean"]), float(r["acc_std"]), r["n"])
        for r in rows}
scenes = sorted({r["scene"] for r in rows})
fig = make_subplots(rows=1, cols=len(scenes), subplot_titles=[{"indianpines": "Indian Pines", "salinas": "Salinas"}.get(s, s) for s in scenes], horizontal_spacing=0.08)
for col, scene in enumerate(scenes, start=1):
    for method, colour in METHODS:
        xs, ys, es = [], [], []
        for cond, label in CONDITIONS:
            v = cell.get((scene, cond, method))
            if v:
                xs.append(label); ys.append(v[0]); es.append(v[1])
        fig.add_trace(go.Bar(x=xs, y=ys, error_y=dict(type="data", array=es, thickness=1),
                             name=method, marker_color=colour, legendgroup=method, showlegend=(col == 1),
                             hovertemplate="%{x}<br>%{y:.3f}<extra>" + method + "</extra>"), row=1, col=col)
style(fig, height=460, xaxis=axis("", type="category", tickangle=0),
      yaxis=axis("exactitude globale (10 graines)", range=[0, 0.85]),
      xaxis2=axis("", type="category", tickangle=0), yaxis2=axis("", range=[0, 0.85]))
fig.update_layout(barmode="group", margin=dict(t=50, r=30, b=110, l=70),
                  legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
export(fig, name, args.label or "protocole", source=run_dir / "cells.dat")
