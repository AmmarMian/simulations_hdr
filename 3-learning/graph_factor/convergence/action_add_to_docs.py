#!/usr/bin/env python
"""Qanat action: export the ECML23 convergence study as Plotly JSON for the docs.

One panel per configuration: gap to the best known cost along the published
conjugate gradient (phase 0), then one point per step of the eps continuation.
"""
from __future__ import annotations

import csv
import math

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import INK2, axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
read = lambda f: list(csv.DictReader((run_dir / f).open(), delimiter="\t"))
edges = {r["config"]: r for r in read("summary.tsv")}
DATA, METHODS = ("animals", "gnss"), ("GGM", "EGM", "GGFM", "EGFM")
titles = [f"{d} · {m} — {edges[f'{d}_{m}']['edges_pub']} edges → {edges[f'{d}_{m}']['edges_best']}"
          for m in METHODS for d in DATA]
fig = make_subplots(rows=4, cols=2, shared_xaxes=True, shared_yaxes=True, subplot_titles=titles,
                    horizontal_spacing=.05, vertical_spacing=.06)
for i, m in enumerate(METHODS):
    for j, d in enumerate(DATA):
        pub = [r for r in read(f"{d}_{m}.dat") if r["phase"] == "0"]
        # The last continuation step defines the best cost: its gap is zero by construction.
        hom = [r for r in read(f"{d}_{m}_homotopy.dat") if float(r["gap"]) > 1e-15]
        fig.add_trace(go.Scatter(x=[int(r["it"]) + 1 for r in pub], y=[float(r["gap"]) for r in pub],
                                 mode="lines", line=dict(color=INK2, width=2), name="published optimiser",
                                 legendgroup="p", showlegend=i + j == 0,
                                 hovertemplate="iteration %{x}<br>gap %{y:.3g}<extra></extra>"), row=i + 1, col=j + 1)
        eps = ["published stop" if math.isnan(float(r["eps"])) else f"ε = {float(r['eps']):g}" for r in hom]
        fig.add_trace(go.Scatter(x=[int(r["it"]) + 1 for r in hom], y=[float(r["gap"]) for r in hom], text=eps,
                                 mode="lines+markers", line=dict(color="#c0504d", width=1.5), marker=dict(size=7),
                                 name="continuation in ε", legendgroup="h", showlegend=i + j == 0,
                                 hovertemplate="%{text}<br>iteration %{x}<br>gap %{y:.3g}<extra></extra>"),
                      row=i + 1, col=j + 1)
style(fig, height=1000)
fig.update_xaxes(axis("", log=True))
fig.update_yaxes(axis("", log=True, exponentformat="power"))
fig.update_xaxes(title_text="iteration", row=4)
fig.update_yaxes(title_text="gap to best cost", col=1)
fig.update_layout(legend=dict(orientation="h", y=-.06, x=.5, xanchor="center"), margin=dict(b=90))
export(fig, name, args.label, source=run_dir / "summary.tsv")
