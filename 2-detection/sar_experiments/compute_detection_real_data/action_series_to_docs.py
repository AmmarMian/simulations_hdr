#!/usr/bin/env python
"""Qanat action: export the UAVSAR series (Pauli representation, pauli_series.py)
as Plotly JSON. The tiles (12 MB of PNG, not tracked) come from --tiles, the output
directory of pauli_series.py; they are embedded as reduced JPEG."""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import docs_parser, export, resolve_run, style

p = docs_parser(__doc__)
p.add_argument("--tiles", required=True)
args = p.parse_args()
run_dir, name = resolve_run(args)
src = Path(args.tiles)
tiles = sorted(src.glob("date_*.png"))
if not tiles:
    sys.exit(f"No tiles in {src}")
cols = 4
rows = -(-len(tiles) // cols)
fig = make_subplots(rows=rows, cols=cols, horizontal_spacing=.01, vertical_spacing=.05,
                    subplot_titles=[f"date {int(t.stem[5:])}" for t in tiles])
for i, t in enumerate(tiles):
    im = Image.open(t).convert("RGB")
    im.thumbnail((420, 420))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    fig.add_trace(go.Image(source=uri, hoverinfo="skip"), row=i // cols + 1, col=i % cols + 1)
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False)
style(fig, height=230 * rows + 60)
fig.update_layout(margin=dict(l=10, r=10))
export(fig, name, "serie", source=run_dir)
