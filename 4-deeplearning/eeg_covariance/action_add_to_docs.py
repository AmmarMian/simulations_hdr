#!/usr/bin/env python
"""Qanat action: export the EEG trial and its covariance as Plotly JSON for the docs.

Reads eeg.npz: electrodes linked when their correlation passes the threshold of
the run, the first second of signal, and the covariance of the standardised
channels.
"""
from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import C_OFF, C_ON, INK2, MUTED, axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
source = run_dir / "eeg.npz"
z = np.load(source)
params = json.loads((run_dir / "eeg.json").read_text())["args"]
threshold, shown = params["threshold"], params["shown"]
channels, xy, cov, sfreq = z["channels"].tolist(), z["xy"], z["cov"], float(z["sfreq"])

fig = make_subplots(rows=1, cols=3, column_widths=[.32, .34, .34], horizontal_spacing=.06,
                    subplot_titles=["electrodes, seen from above", f"first {shown:g} s of the trial", "covariance"])
angle = np.linspace(0, 2 * np.pi, 120)
fig.add_trace(go.Scatter(x=(1.15 * np.cos(angle)).tolist(), y=(1.15 * np.sin(angle)).tolist(), mode="lines",
                         line=dict(color=MUTED, width=1.5), showlegend=False, hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=[-.14, 0, .14], y=[1.14, 1.3, 1.14], mode="lines", line=dict(color=MUTED, width=1.5),
                         showlegend=False, hoverinfo="skip"), row=1, col=1)
for a in range(len(channels)):
    for b in range(a + 1, len(channels)):
        c = cov[a, b]
        if abs(c) >= threshold:
            fig.add_trace(go.Scatter(x=[xy[a, 0], xy[b, 0]], y=[xy[a, 1], xy[b, 1]], mode="lines",
                                     line=dict(color="#b3261e" if c > 0 else "#2c5f8a", width=6 * (abs(c) - threshold) + 1),
                                     showlegend=False, hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=xy[:, 0].tolist(), y=xy[:, 1].tolist(), mode="markers+text", text=channels,
                         textfont=dict(size=10, color=INK2), marker=dict(size=26, color="#ffffff", line=dict(color=INK2, width=1)),
                         showlegend=False, hoverinfo="text"), row=1, col=1)
x = z["x"][:, : int(shown * sfreq)]
time = (np.arange(x.shape[1]) / sfreq).tolist()
for k, signal in enumerate(x):
    fig.add_trace(go.Scatter(x=time, y=np.round(signal / 5 - k, 3).tolist(), mode="lines", line=dict(color=INK2, width=1),
                             showlegend=False, name=channels[k], hoverinfo="name"), row=1, col=2)
fig.add_trace(go.Heatmap(z=np.round(cov, 4).tolist(), x=channels, y=channels, zmin=-1, zmax=1,
                         colorscale=[[0, "#2c5f8a"], [.5, "#ffffff"], [1, "#b3261e"]], showscale=False,
                         hovertemplate="%{y}, %{x}<br>%{z:.2f}<extra></extra>"), row=1, col=3)
style(fig, height=400)
fig.update_xaxes(visible=False, range=[-1.35, 1.35], row=1, col=1)
fig.update_yaxes(visible=False, range=[-1.35, 1.45], scaleanchor="x", row=1, col=1)
fig.update_xaxes(axis("time (s)"), row=1, col=2)
fig.update_yaxes(tickvals=[-k for k in range(len(channels))], ticktext=channels, tickfont_size=10, showgrid=False,
                 zeroline=False, row=1, col=2)
fig.update_xaxes(tickfont_size=9, tickangle=-90, row=1, col=3)
fig.update_yaxes(tickfont_size=9, autorange="reversed", row=1, col=3)
export(fig, name, args.label, source=source)
