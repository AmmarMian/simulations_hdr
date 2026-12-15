#!/usr/bin/env python
"""Qanat action: export the Salinas maps, windows centred or not (ablation.sh,
collect_maps.py), as Plotly JSON for the docs."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from collect_maps import PALETTE, UNMATCHED, load
from hdrlib.core.docs_figures import docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
truth, maps = load(run_dir)
METHOD = {"SCM": "SCM mean", "RMT": "corrected mean"}
titles = ["ground truth"] + [f"{METHOD[m]}<br>{'centred' if c else 'not centred'} · {acc:.3f}"
                             for _, m, c, _, acc in maps]
colours = [*PALETTE, UNMATCHED]
n = len(colours)
scale = [[(i + e) / n, c] for i, c in enumerate(colours) for e in (0, 1)]
fig = make_subplots(rows=1, cols=5, horizontal_spacing=.015, subplot_titles=titles)
for col, image in enumerate([truth, *(m for *_, m, _ in maps)], start=1):
    shown = np.where(truth == 0, 0, np.where(image == 0, n - 1, image))
    text = np.where(truth == 0, "no label", np.where(image == 0, "no class", np.char.add("class ", image.astype(str))))
    fig.add_trace(go.Heatmap(z=shown, text=text, customdata=truth, colorscale=scale, zmin=-.5, zmax=n - .5,
                             showscale=False, hovertemplate="%{text}<br>truth: %{customdata}<extra></extra>"),
                  row=1, col=col)
style(fig, height=560)
fig.update_xaxes(visible=False, constrain="domain")
fig.update_yaxes(visible=False, autorange="reversed", constrain="domain")
for i in range(1, 6):
    fig.update_yaxes(scaleanchor=f"x{i if i > 1 else ''}", scaleratio=1, col=i)
fig.update_layout(margin=dict(t=60, r=10, b=20, l=10))
export(fig, name, args.label or "cartes-salinas", source=run_dir / "data.dat")
