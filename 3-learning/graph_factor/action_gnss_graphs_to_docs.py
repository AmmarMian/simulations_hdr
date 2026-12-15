#!/usr/bin/env python
"""Qanat action: export the GNSS graphs at the cross-validated hyperparameters
(gnss_graphs.py tables) as Plotly JSON for the docs."""
from __future__ import annotations

import base64
import csv
import io

import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots

from gnss_graphs import CRATER, WINDOW
from hdrlib.core.docs_figures import INK2, MUTED, PALETTE, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
read = lambda f: list(csv.DictReader((run_dir / "tables" / f).open(), delimiter="\t"))
METHODS = ("GGM", "GGFM", "EGM", "EGFM")
nodes = read("gnss_graph_nodes.dat")
at = {n["station"]: (float(n["x"]), float(n["y"])) for n in nodes}
fig = make_subplots(rows=2, cols=2, horizontal_spacing=.03, vertical_spacing=.06, subplot_titles=METHODS)
buf = io.BytesIO()
with Image.open(run_dir / "tables" / "gnss_map.png") as im:
    im.convert("RGB").save(buf, format="JPEG", quality=82, optimize=True)
relief = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
for k, m in enumerate(METHODS):
    row, col = k // 2 + 1, k % 2 + 1
    fig.add_layout_image(source=relief, x=WINDOW[0], y=WINDOW[3], sizex=WINDOW[1] - WINDOW[0], sizey=WINDOW[3] - WINDOW[2],
                         sizing="stretch", layer="below", row=row, col=col)
    for lo, hi, colour, width, label in ((3, 4, "#b9b4aa", 1.2, "3 or 4 blocks out of 5"), (5, 5, INK2, 2.2, "all 5 blocks")):
        x, y = [], []
        for e in read(f"gnss_graph_{m}_edges.dat"):
            if lo <= int(e["blocks"]) <= hi:
                x += [at[e["a"]][0], at[e["b"]][0], None]
                y += [at[e["a"]][1], at[e["b"]][1], None]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", line=dict(color=colour, width=width),
                                 name=label, legendgroup=label, showlegend=k == 0), row=row, col=col)
    group = [int(n[m]) for n in nodes]
    fig.add_trace(go.Scatter(
        x=[at[n["station"]][0] for n in nodes], y=[at[n["station"]][1] for n in nodes], mode="markers+text",
        text=[n["station"] for n in nodes], textposition="top center", textfont=dict(size=9, color=INK2), showlegend=False,
        marker=dict(size=9, color=[PALETTE[(g - 1) % len(PALETTE)] if g else MUTED for g in group]),
        customdata=[f"community {g}" if g else "isolated" for g in group],
        hovertemplate="%{text}<br>%{customdata}<extra></extra>"), row=row, col=col)
    fig.add_trace(go.Scatter(x=[CRATER[0]], y=[CRATER[1]], mode="markers", marker=dict(symbol="star", size=11, color="#c0504d"),
                             name="summit crater", legendgroup="crater", showlegend=k == 0, hoverinfo="name"), row=row, col=col)
style(fig, height=820)
fig.update_xaxes(visible=False, range=WINDOW[:2])
fig.update_yaxes(visible=False, range=WINDOW[2:])
fig.update_layout(margin=dict(t=40, r=10, b=70, l=10), legend=dict(orientation="h", y=-.03, x=.5, xanchor="center"))
fig.add_annotation(text="Base map: WebObs/IPGP. Elevation: SRTM/NASA.", xref="paper", yref="paper", x=1, y=-.02, xanchor="right", yanchor="top",
                   showarrow=False, font=dict(size=10, color=MUTED))
export(fig, name, args.label or "graphes-valides", source=run_dir / "tables" / "gnss_graph_nodes.dat")
