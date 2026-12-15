#!/usr/bin/env python
"""Qanat action: export the UAVSAR series (Pauli representation, pauli_series.py)
as Plotly JSON. Reads the tiles staged in hdr_exports/sar_det_uavsar/serie-uavsar."""
from __future__ import annotations

import base64
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import REPO_ROOT, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
_, name = resolve_run(args)
src = REPO_ROOT / "hdr_exports" / name / "serie-uavsar"
tiles = sorted(src.glob("date_*.png"))
if not tiles:
    sys.exit(f"No tiles in {src}")
cols = 4
rows = -(-len(tiles) // cols)
fig = make_subplots(rows=rows, cols=cols, horizontal_spacing=.01, vertical_spacing=.05,
                    subplot_titles=[f"date {int(t.stem[5:])}" for t in tiles])
for i, t in enumerate(tiles):
    uri = "data:image/png;base64," + base64.b64encode(t.read_bytes()).decode()
    fig.add_trace(go.Image(source=uri, hoverinfo="skip"), row=i // cols + 1, col=i % cols + 1)
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False)
style(fig, height=230 * rows + 60)
fig.update_layout(margin=dict(l=10, r=10))
export(fig, name, "serie", source=src)
