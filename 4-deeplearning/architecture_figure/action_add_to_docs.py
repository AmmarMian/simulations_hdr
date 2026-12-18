#!/usr/bin/env python
"""Qanat action: export the SPDnet illustration on Salinas as Plotly JSON for the docs.

Reads architecture.npz and writes two figures. {name}.architecture.json follows
one covariance through the layers of the trained network; {name}.windows.json
shows three windows of the scene, their covariances and the predicted
probabilities.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import C_OFF, C_ON, MUTED, axis, docs_parser, export, resolve_run, style

CROPS = ["Broccoli 1", "Broccoli 2", "Fallow", "Fallow, rough plow", "Fallow, smooth", "Stubble", "Celery",
         "Grapes, untrained", "Soil, vineyard", "Corn, senesced", "Lettuce, 4 weeks", "Lettuce, 5 weeks",
         "Lettuce, 6 weeks", "Lettuce, 7 weeks", "Vineyard, untrained", "Vineyard, trellis"]
SCALE = [[0, "#2c5f8a"], [.5, "#ffffff"], [1, "#b3261e"]]


def matrix(z):
    """Heatmap with a colour scale symmetric around zero."""
    top = float(np.abs(z).max())
    return go.Heatmap(z=np.asarray(z).tolist(), zmin=-top, zmax=top, colorscale=SCALE, showscale=False,
                      hovertemplate="row %{y}, column %{x}<br>%{z:.3g}<extra></extra>")


def probabilities(p, label):
    return go.Bar(x=CROPS, y=p.tolist(), marker_color=[C_ON if i == label else MUTED for i in range(len(p))],
                  showlegend=False, hovertemplate="%{x}<br>%{y:.3f}<extra></extra>")


def hide_axes(fig, row, col):
    fig.update_xaxes(visible=False, row=row, col=col)
    fig.update_yaxes(visible=False, autorange="reversed", row=row, col=col)


args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
source = run_dir / "architecture.npz"
z = np.load(source)
eps = float(z["eps"])

tiles = [("sigma0", "input Σ₀"), ("w1", "BiMap W₁"), ("sigma1", "ReEig Σ₁"),
         ("w2", "BiMap W₂"), ("sigma2", "ReEig Σ₂"), ("log", "LogEig log Σ₂")]
titles = [f"{text}<br>{z[key].shape[0]} × {z[key].shape[1]}" for key, text in tiles]
fig = make_subplots(rows=2, cols=6, specs=[[{}] * 6, [{"colspan": 3}, None, None, {"colspan": 3}, None, None]],
                    row_heights=[.3, .7], horizontal_spacing=.03, vertical_spacing=.14,
                    subplot_titles=titles + ["eigenvalues before ReEig", "predicted probabilities"])
for col, (key, _) in enumerate(tiles, start=1):
    fig.add_trace(matrix(z[key]), row=1, col=col)
for level, (text, color) in enumerate([("input", MUTED), ("after W₁", C_OFF), ("after W₂", C_ON)]):
    values = z[f"spectrum{level}"]
    fig.add_trace(go.Scatter(x=list(range(1, len(values) + 1)), y=values.tolist(), mode="lines+markers", name=text,
                             line=dict(color=color, width=2), marker=dict(size=5),
                             hovertemplate=f"{text}, rank %{{x}}<br>%{{y:.3g}}<extra></extra>"), row=2, col=1)
fig.add_trace(probabilities(z["proba"], int(z["label"])), row=2, col=4)
style(fig, height=720, legend=dict(x=.24, y=.5, bgcolor="rgba(0,0,0,0)"))
fig.update_xaxes(axis("rank"), row=2, col=1)
fig.update_yaxes(axis("eigenvalue", log=True), row=2, col=1)
fig.add_trace(go.Scatter(x=[1, 34], y=[eps, eps], mode="lines", name=f"ReEig threshold {eps:g}",
                         line=dict(color=C_ON, width=1, dash="dot"), hoverinfo="skip"), row=2, col=1)
fig.update_xaxes(axis("", type="category"), tickangle=-60, tickfont_size=10, row=2, col=4)
fig.update_yaxes(axis("probability"), row=2, col=4)
for col in range(1, 7):
    hide_axes(fig, 1, col)
fig.update_layout(margin=dict(t=60, b=130))
export(fig, name, "architecture", source=source)

fig = make_subplots(rows=3, cols=3, column_widths=[.42, .22, .36], horizontal_spacing=.07, vertical_spacing=.07,
                    shared_xaxes=True, column_titles=["centred spectra of the window", "covariance", "predicted probabilities"])
for row in range(3):
    x = z[f"problem_x{row}"]
    x = (x - x.mean(axis=0))[::3]
    label = int(z[f"problem_label{row}"])
    for spectrum in x:
        fig.add_trace(go.Scatter(x=list(range(1, x.shape[1] + 1)), y=np.round(spectrum, 2).tolist(), mode="lines",
                                 line=dict(color=C_OFF, width=.8), opacity=.45, showlegend=False, hoverinfo="skip"),
                      row=row + 1, col=1)
    fig.add_trace(matrix(z[f"problem_sigma{row}"]), row=row + 1, col=2)
    fig.add_trace(probabilities(z[f"problem_proba{row}"], label), row=row + 1, col=3)
style(fig, height=760)
for row in range(1, 4):
    crop = CROPS[int(z[f"problem_label{row - 1}"])]
    fig.update_xaxes(axis("channel" if row == 3 else ""), row=row, col=1)
    fig.update_yaxes(axis(crop), row=row, col=1)
    hide_axes(fig, row, 2)
    fig.update_xaxes(axis("", type="category"), tickangle=-60, tickfont_size=10, row=row, col=3)
    fig.update_yaxes(axis("", range=[0, 1.02]), row=row, col=3)
fig.update_layout(margin=dict(b=130))
export(fig, name, "windows", source=source)
