#!/usr/bin/env python
"""Qanat action: export the WHU-Hi collection (collect_whuhi.py) as Plotly JSON.

Reads graines.dat (one accuracy per scene, window, setting, method and seed):
  {name}.whuhi-meilleur.json  each method at its best setting, seeds and mean ± std
  {name}.whuhi-c.json         all 27 configurations, by increasing c = d / n
"""
from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
src = run_dir / "graines.dat"
SCENES = {"longkou": "LongKou", "hanchuan": "HanChuan", "honghu": "HongHu"}
CHAINS = {"brute": ("reference", "circle"), "pixels": ("drawn pixels", "triangle-up"),
          "centree": ("centred windows", "square")}
METHODS = {"SCM": "#4a4a4a", "LW": "#9a9a9a", "LW-NL": "#4a7c9e", "RMT": "#c0504d"}
acc, ratio = defaultdict(list), {}
for r in csv.DictReader(src.open(), delimiter="\t"):
    acc[r["scene"], int(r["w"]), r["chaine"], r["methode"]].append(float(r["acc"]))
    ratio[r["scene"], int(r["w"])] = float(r["c"])

fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=.04, subplot_titles=list(SCENES.values()))
for j, s in enumerate(SCENES):
    for m, colour in METHODS.items():
        best = {w: max((c for c in CHAINS if (s, w, c, m) in acc), key=lambda c: st.mean(acc[s, w, c, m])) for w in (5, 7, 9)}
        x = [f"{w}×{w}" for w in best]
        v = [acc[s, w, c, m] for w, c in best.items()]
        fig.add_trace(go.Box(x=[f"{w}×{w}" for w, q in zip(best, v) for _ in q], y=[a for q in v for a in q], offsetgroup=m,
                             boxpoints="all", pointpos=0, jitter=.3, fillcolor="rgba(0,0,0,0)", line=dict(width=0),
                             marker=dict(size=4, color=colour, opacity=.35), showlegend=False, hoverinfo="skip",
                             ), row=1, col=j + 1)
        fig.add_trace(go.Bar(x=x, y=[st.mean(q) for q in v], offsetgroup=m, name=m, legendgroup=m, showlegend=j == 0,
                             marker=dict(color=colour, opacity=.75), customdata=[CHAINS[c][0] for c in best.values()],
                             error_y=dict(array=[st.stdev(q) for q in v], thickness=1, width=3),
                             hovertemplate="%{x}: %{y:.3f} ± %{error_y.array:.3f}<br>setting: %{customdata}<extra>" + m + "</extra>"),
                      row=1, col=j + 1)
style(fig, height=460, **{f"xaxis{k}": axis("window", type="category") for k in ("", "2", "3")},
      **{f"yaxis{k}": axis("overall accuracy (10 seeds)" if not k else "", range=[0, 1]) for k in ("", "2", "3")})
fig.update_layout(barmode="group", boxmode="group", bargap=.2, boxgap=.2, boxgroupgap=0, legend=dict(orientation="h", y=-.24, x=.5, xanchor="center"), margin=dict(b=100))
export(fig, name, "whuhi-meilleur", source=src)

cells = sorted(ratio, key=lambda k: ratio[k])
pos = {k: i for i, k in enumerate(cells)}
fig = go.Figure()
for a, (m, colour) in enumerate(METHODS.items()):
    for b, (c, (label, symbol)) in enumerate(CHAINS.items()):
        ks = [k for k in cells if (*k, c, m) in acc]
        v = [acc[(*k, c, m)] for k in ks]
        fig.add_trace(go.Scatter(
            x=[pos[k] + (a - 1.5) * .2 + (b - 1) * .05 for k in ks], y=[st.mean(q) for q in v], mode="markers",
            name=m if b == 0 else label, legendgroup=m, showlegend=b == 0,
            marker=dict(size=8, color=colour, symbol=symbol),
            # 97.5 % quantile of Student's t with 9 degrees of freedom: 95 % interval of the mean.
            error_y=dict(array=[2.262 * st.stdev(q) / len(q) ** .5 for q in v], thickness=1, width=0),
            hovertemplate="%{y:.3f} ± %{error_y.array:.3f}<extra>" + f"{m}, {label}</extra>"))
for label, symbol in CHAINS.values():
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=label, marker=dict(symbol=symbol, size=8, color="#9a8a75")))
style(fig, height=500, yaxis=axis("overall accuracy (mean, 95 % interval)", range=[0, 1]),
      xaxis=axis("scene, window and c = d / n", tickvals=list(range(len(cells))), showgrid=False,
                 ticktext=[f"{SCENES[s]}<br>{w}×{w}<br>c = {ratio[s, w]:.2f}" for s, w in cells]))
fig.update_layout(legend=dict(orientation="h", y=-.32, x=.5, xanchor="center"), margin=dict(b=130))
export(fig, name, "whuhi-c", source=src)
