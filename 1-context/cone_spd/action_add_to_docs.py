#!/usr/bin/env python
"""Qanat action: export the cone of 2x2 covariance matrices as Plotly JSON for the docs."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from hdrlib.core.docs_figures import INK2, PALETTE, TITLE_FONT, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
z = np.load(run_dir / "results.npz")
a, b, g = (np.round(z[k], 4) for k in ("alpha", "beta", "gamma"))
top = float(z["trace_max"])
fig = go.Figure()
fig.add_trace(go.Surface(x=a, y=b, z=g, showscale=False, opacity=.55, colorscale=[[0, "#e3cfb0"], [1, "#e3cfb0"]],
                         name="boundary", hovertemplate="α = %{x:.2f}<br>β = %{y:.2f}<br>γ = %{z:.2f}<br>αβ = γ²<extra></extra>"))
fig.add_trace(go.Scatter3d(x=a[:, -1], y=b[:, -1], z=g[:, -1], mode="lines", line=dict(color=PALETTE[1], width=5),
                           name="αβ = γ², α + β = %g" % top, hoverinfo="skip"))
fig.add_trace(go.Scatter3d(x=[0, top / 2], y=[0, top / 2], z=[0, 0], mode="lines", line=dict(color=INK2, width=3, dash="dash"),
                           name="multiples of the identity", hoverinfo="skip"))
fig.add_trace(go.Scatter3d(x=[top / 2], y=[top / 2], z=[0], mode="markers", marker=dict(color=INK2, size=4),
                           name="α = β, γ = 0", hovertemplate="α = β = %{x:.2f}, γ = 0<extra></extra>"))
style(fig, height=560)
ax = lambda title: dict(title=dict(text=title, font=TITLE_FONT), backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(120,110,100,.25)")
fig.update_layout(scene=dict(xaxis=ax("α"), yaxis=ax("β"), zaxis=ax("γ"), aspectmode="data", camera=dict(eye=dict(x=1.5, y=-1.5, z=.9))),
                  margin=dict(t=10, r=10, b=60, l=10), legend=dict(orientation="h", y=-.02, x=.5, xanchor="center"), dragmode="orbit")
export(fig, name, args.label, source=run_dir / "results.npz")
