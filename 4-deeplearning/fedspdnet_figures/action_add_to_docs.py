#!/usr/bin/env python
"""Qanat action: export the convergence curves of FedSPDnet as Plotly JSON for the docs.

Values plotted in the article (see extract.py), not recomputed.
"""
from __future__ import annotations

import csv

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import INK2, PALETTE, axis, docs_parser, export, line, resolve_run, style
from hdrlib.core.plotly_style import hex_to_rgba

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
PANELS = [("weibo_100", "Weibo2014, 5 clients, all of them"), ("physionet_100", "PhysionetMI, 53 clients, all of them"),
          ("weibo_50", "Weibo2014, half of the clients"), ("physionet_50", "PhysionetMI, half of the clients")]
METHODS = {"eegnet": ("EEGNet", INK2), "projavg": ("SPDnet, ProjAvg", PALETTE[1]), "rlavg": ("SPDnet, RLAvg", PALETTE[0])}
fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=.04, vertical_spacing=.09,
                    subplot_titles=[t for _, t in PANELS])
for k, (table, _) in enumerate(PANELS):
    pos = dict(row=k // 2 + 1, col=k % 2 + 1)
    rows = list(csv.DictReader((run_dir / f"{table}.dat").open(), delimiter=" "))
    x = [float(r["round"]) for r in rows]
    for m, (label, colour) in METHODS.items():
        if m == "rlavg":            # on top of ProjAvg at this scale: markers only
            fig.add_trace(go.Scatter(x=x[::5], y=[float(r["rlavg_mean"]) for r in rows[::5]], mode="markers", name=label, legendgroup=m, showlegend=k == 0,
                                     marker=dict(symbol="circle-open", size=8, color=colour, line=dict(width=1.5)),
                                     hovertemplate=f"<b>{label}</b><br>round = %{{x}}<br>%{{y:.4g}}<extra></extra>"), **pos)
            continue
        mean, lo, hi = ([float(r[f"{m}_{s}"]) for r in rows] for s in ("mean", "lo", "hi"))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], mode="lines", fill="toself", fillcolor=hex_to_rgba(colour, .12),
                                 line=dict(width=0), legendgroup=m, showlegend=False, hoverinfo="skip"), **pos)
        fig.add_trace(line(x, mean, label, colour, hover_x="round",
                           legendgroup=m, showlegend=k == 0), **pos)
a = axis("")
style(fig, height=640, xaxis=a, xaxis2=a, xaxis3=axis("communication round"), xaxis4=axis("communication round"),
      yaxis=axis("test F1 (%)"), yaxis2=a, yaxis3=axis("test F1 (%)"), yaxis4=a)
fig.update_xaxes(matches="x")
fig.update_yaxes(matches="y")
fig.update_layout(legend=dict(orientation="h", y=-.12, x=.5, xanchor="center"), margin=dict(b=90))
export(fig, name, args.label, source=run_dir / "weibo_100.dat")
