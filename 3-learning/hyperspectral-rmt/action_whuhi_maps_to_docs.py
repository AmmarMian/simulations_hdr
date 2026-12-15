#!/usr/bin/env python
"""Qanat action: export the WHU-Hi maps, 5x5 windows centred or not
(collect_whuhi_maps.py), as Plotly JSON for the docs.

The run is the reference grid; the centred runs are read in --variants.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from collect_whuhi_maps import PALETTE, SCENES, UNMATCHED, load
from hdrlib.core.docs_figures import docs_parser, export, resolve_run, style

parser = docs_parser(__doc__)
parser.add_argument("--variants", default="whuhi_w5_variantes", help="Sibling directory holding the centred runs.")
args = parser.parse_args()
run_dir, name = resolve_run(args)
data = load(run_dir, run_dir.parent / args.variants)
METHOD, TITLE = {"SCM": "SCM mean", "RMT": "corrected mean"}, {"longkou": "LongKou", "hanchuan": "HanChuan", "honghu": "HongHu"}
titles = []
for k in range(5):
    for s in SCENES:
        if k == 0:
            titles.append(f"{TITLE[s]} · ground truth")
        else:
            m, c, _, acc = data[s][1][k - 1]
            titles.append(f"{METHOD[m]}, {'centred' if c else 'not centred'} · {acc:.3f}")
colours = [*PALETTE, UNMATCHED]
n = len(colours)
scale = [[(i + e) / n, c] for i, c in enumerate(colours) for e in (0, 1)]
widths = [np.rot90(data[s][0]).shape[1] / np.rot90(data[s][0]).shape[0] for s in SCENES]
fig = make_subplots(rows=5, cols=3, column_widths=widths, horizontal_spacing=.01, vertical_spacing=.045, subplot_titles=titles)
for j, s in enumerate(SCENES, start=1):
    truth, maps = data[s]
    for i, image in enumerate([truth, *(p for _, _, p, _ in maps)], start=1):
        shown = np.where(truth == 0, 0, np.where(image == 0, n - 1, image)).astype(np.uint8)
        fig.add_trace(go.Heatmap(z=np.rot90(shown), colorscale=scale, zmin=-.5, zmax=n - .5, showscale=False,
                                 hovertemplate="class %{z}<extra></extra>"), row=i, col=j)
style(fig, height=1050)
fig.update_annotations(font_size=11)
fig.update_xaxes(visible=False, constrain="domain")
fig.update_yaxes(visible=False, autorange="reversed", constrain="domain")
fig.update_layout(margin=dict(t=40, r=10, b=20, l=10))
export(fig, name, args.label or "cartes-whuhi", source=run_dir / "data.dat")
