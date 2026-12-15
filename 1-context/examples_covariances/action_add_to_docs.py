#!/usr/bin/env python
"""Qanat action: export covariance matrix examples as Plotly JSON for the docs.

Reads the three matrices of the run (results.npz).

Output: docs/docs/assets/data/context_example_covariances.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    sys.exit("plotly not found — run: uv add plotly --dev")

from hdrlib.core.plotly_style import BG, MUTED, INK2, FONT_SANS, FONT_MONO

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--storage_path", required=True,
    help="Run directory injected by qanat.")
parser.add_argument("--name", default=None,
    help="Experiment name (output filename). Defaults to grandparent dir.")
args = parser.parse_args()

repo_root = Path(__file__).resolve().parents[2]
storage = Path(args.storage_path)
name = args.name or storage.parent.name

d = np.load(storage / "results.npz")
matrices = [d[k] for k in ("identite", "toeplitz", "quelconque")]
titles = ["Identity", f"Toeplitz, ρ = {float(d['rho']):g}", "No pattern"]

# ── Figure ───────────────────────────────────────────────────────────────────
fig = make_subplots(
    rows=1, cols=3,
    horizontal_spacing=0.08,
    subplot_titles=titles,
)

for i, mat in enumerate(matrices):
    fig.add_trace(
        go.Heatmap(
            z=mat[::-1],
            colorscale="RdBu", reversescale=True, zmin=-1, zmax=1,
            x=list(range(1, 8)), y=list(range(7, 0, -1)),
            showscale=i == 2,
            colorbar=dict(
                len=0.9,
                thickness=12,
                tickfont=dict(family=FONT_MONO, size=10, color=MUTED),
            ),
            hovertemplate="i=%{x}, j=%{y}<br>value=%{z:.3f}<extra></extra>",
        ),
        row=1, col=i + 1,
    )

axis_common = dict(
    showgrid=False,
    zeroline=False,
    constrain="domain",
    tickfont=dict(family=FONT_MONO, size=11, color=MUTED),
    title=dict(text="variable i", font=dict(family=FONT_SANS, size=12, color=INK2)),
)
yaxis_common = dict(
    autorange="reversed",
    showgrid=False,
    zeroline=False,
    tickfont=dict(family=FONT_MONO, size=11, color=MUTED),
)

for i in range(3):
    xref = f"xaxis{i + 1}" if i > 0 else "xaxis"
    yref = f"yaxis{i + 1}" if i > 0 else "yaxis"
    fig.update_layout(**{
        xref: axis_common,
        yref: {
            **yaxis_common,
            "scaleanchor": f"x{i + 1}" if i > 0 else "x",
            "title": dict(
                text="variable j" if i == 0 else "",
                font=dict(family=FONT_SANS, size=12, color=INK2),
            ),
        },
    })

fig.update_layout(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    margin=dict(t=40, r=10, b=50, l=50),
    font=dict(family=FONT_SANS, size=13, color=INK2),
    height=350,
    width=950,
)
for ann in fig.layout.annotations:
    ann.font = dict(family=FONT_SANS, size=12, color=MUTED)

# ── Export ───────────────────────────────────────────────────────────────────
out = repo_root / "docs" / "docs" / "assets" / "data" / f"{name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(fig.to_json())
(out.parent / f"{name}.source.txt").write_text(f"deterministic\n")
print(f"Written {out.relative_to(repo_root)}")
