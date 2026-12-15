#!/usr/bin/env python
"""Qanat action: export the ECML23 protocol (aggregate.py tables) as Plotly JSON.

Reads tables/ in the run directory and writes two figures:
  {name}.gnss.json   held-out log-likelihood per day (one dot per outer block,
                     mean ± std) and graph stability (Jaccard) on GNSS
  {name}.synth.json  F1 of the true edges on synthetic graphs, mean ± std over draws
"""
from __future__ import annotations

import csv

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import INK2, axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
tab = run_dir / "tables"


def read(f):
    return list(csv.DictReader((tab / f).open(), delimiter="\t"))


METHODS = {"GGM": (INK2, "circle-open"), "EGM": (INK2, "circle"),
           "GGFM": ("#c0504d", "square-open"), "EGFM": ("#c0504d", "square")}


def marker(m):
    colour, symbol = METHODS[m]
    return dict(color=colour, symbol=symbol, size=10, line=dict(width=2, color=colour))


folds, summary = read("gnss_folds.dat"), {r["method"]: r for r in read("gnss_summary.dat")}
fig = make_subplots(rows=1, cols=2, column_widths=[.6, .4], shared_yaxes=True, horizontal_spacing=.06)
for m in METHODS:
    x = [float(r["all"]) for r in folds if r["method"] == m]
    fig.add_trace(go.Scatter(x=x, y=[m] * len(x), mode="markers", showlegend=False,
                             marker=dict(size=5, color=METHODS[m][0], opacity=.35),
                             hovertemplate="outer block: %{x:.2f}<extra>" + m + "</extra>"), row=1, col=1)
    for col, key in ((1, "all"), (2, "jaccard")):
        fig.add_trace(go.Scatter(
            x=[float(summary[m][f"{key}_mean"])], y=[m], mode="markers", name=m, legendgroup=m,
            showlegend=False, marker=marker(m),
            error_x=dict(array=[float(summary[m][f"{key}_sd"])], thickness=1.2, width=4),
            hovertemplate="%{x:.3f} ± %{error_x.array:.3f}<extra>" + m + "</extra>"), row=1, col=col)
style(fig, height=340, xaxis=axis("held-out log-likelihood per day"), xaxis2=axis("stability between blocks (Jaccard)"),
      yaxis=axis("", type="category", categoryorder="array", categoryarray=list(METHODS)[::-1], showgrid=False))
export(fig, name, "gnss", source=tab / "gnss_folds.dat")

rows = read("synth_f1.dat")
laws = {"gauss": "Gaussian", "t3": "Student t, 3 d.o.f."}
fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=.05, vertical_spacing=.12,
                    subplot_titles=[f"{laws.get(w, w)}, n = {n}" for w in laws for n in ("105", "500")])
for i, law in enumerate(laws):
    for j, n in enumerate(("105", "500")):
        for m in METHODS:
            r = [q for q in rows if q["law"] == law and q["n"] == n and q["method"] == m]
            fig.add_trace(go.Bar(
                x=[q["graph"] for q in r], y=[float(q["f1_mean"]) for q in r], name=m, legendgroup=m,
                showlegend=i + j == 0, offsetgroup=m,
                marker=dict(color=METHODS[m][0], opacity=.9 if m in ("EGM", "EGFM") else .45),
                error_y=dict(array=[float(q["f1_sd"]) for q in r], thickness=1, width=2),
                hovertemplate="%{x}: F1 = %{y:.3f} ± %{error_y.array:.3f}<extra>" + m + "</extra>"), row=i + 1, col=j + 1)
style(fig, height=560, **{f"xaxis{k}": axis("graph" if k in ("3", "4") else "", type="category") for k in ("", "2", "3", "4")},
      **{f"yaxis{k}": axis("F1 of the true edges" if k in ("", "3") else "", range=[0, 1.05]) for k in ("", "2", "3", "4")})
fig.update_layout(barmode="group", legend=dict(orientation="h", y=-.14, x=.5, xanchor="center"), margin=dict(b=90))
export(fig, name, "synth", source=tab / "synth_f1.dat")
