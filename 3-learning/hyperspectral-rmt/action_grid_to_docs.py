#!/usr/bin/env python
"""Qanat action: export a grid of K-means runs (collect_grid.py) as Plotly JSON.

One panel per scene, overall accuracy against the window size, mean +- one
standard deviation over the seeds, one line per method.

Output: docs/docs/assets/data/learning_hyperspectral_rmt.<label>.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    sys.exit("plotly not found — run: uv add plotly --dev")

from hdrlib.core.plotly_style import AXIS_LINE, BG, FONT_MONO, FONT_SANS, INK2, MUTED

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_grid import ORDER, rows  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--storage_path", required=True, help="Run directory injected by qanat.")
parser.add_argument("--label", default="whuhi", help="Figure label in the file name.")
args = parser.parse_args()

repo_root = Path(__file__).resolve().parents[2]
table = list(rows(args.storage_path))
if not table:
    sys.exit(f"No <scene>_d<d>_w<w>/summary.json under {args.storage_path}")

scenes = sorted({r[0] for r in table})
colours = {"SCM": "#4a4a4a", "LW": "#9a9a9a", "LW-NL": "#4a7c9e", "RMT": "#c0504d"}
titles = []
for s in scenes:
    d = next(r[1] for r in table if r[0] == s)
    n = next(r[8] for r in table if r[0] == s)
    titles.append(f"{s} · d = {d} · {n} graines")
fig = make_subplots(rows=1, cols=len(scenes), subplot_titles=titles, horizontal_spacing=0.06)
for col, s in enumerate(scenes, start=1):
    for method in ORDER:
        pts = sorted((r[2], r[4], r[5]) for r in table if r[0] == s and r[3] == method)
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[f"{w}×{w}" for w, _, _ in pts], y=[m for _, m, _ in pts],
            error_y=dict(type="data", array=[e for _, _, e in pts], thickness=1, width=3),
            mode="lines+markers", name=method, legendgroup=method, showlegend=(col == 1),
            line=dict(color=colours.get(method), width=2 if method == "RMT" else 1.4),
            hovertemplate=f"{method}<br>fenêtre %{{x}}<br>exactitude %{{y:.3f}}<extra></extra>",
        ), row=1, col=col)
fig.update_xaxes(title_text="fenêtre", linecolor=AXIS_LINE, showgrid=False)
fig.update_yaxes(linecolor=AXIS_LINE, gridcolor="#e6e2d8")
fig.update_yaxes(title_text="exactitude globale", row=1, col=1)
for ann in fig.layout.annotations:
    ann.font = dict(family=FONT_SANS, size=12, color=MUTED)
fig.update_layout(
    paper_bgcolor=BG, plot_bgcolor=BG, height=380, width=320 * len(scenes),
    font=dict(family=FONT_SANS, size=13, color=INK2),
    margin=dict(t=60, r=20, b=70, l=60),
    legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"),
    title=dict(text="K-moyennes riemannien, fenêtres non centrées · moyenne ± écart type sur les graines",
               font=dict(family=FONT_MONO, size=11, color=MUTED), x=0.0, xanchor="left"),
)
out = repo_root / "docs" / "docs" / "assets" / "data" / f"learning_hyperspectral_rmt.{args.label}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(fig.to_json())
(out.parent / f"learning_hyperspectral_rmt.{args.label}.source.txt").write_text(
    f"{Path(args.storage_path).resolve().relative_to(repo_root)}\n")
print(f"Written {out.relative_to(repo_root)}")
