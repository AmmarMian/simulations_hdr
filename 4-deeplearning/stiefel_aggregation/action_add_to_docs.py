#!/usr/bin/env python
"""Qanat action: export the projavg / rlavg gap on the Stiefel manifold as Plotly JSON."""
from __future__ import annotations

import itertools

import numpy as np
import plotly.graph_objects as go

from hdrlib.core.docs_figures import MUTED, PALETTE, axis, docs_parser, export, line, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
z = np.load(run_dir / "results.npz")
fig = go.Figure()
cases = list(itertools.product(z["geometries"].tolist(), z["n_clients"].tolist()))
for i, ((g, k), x, y, o) in enumerate(zip(cases, z["displacements"], z["gaps"], z["orders"])):
    fig.add_trace(line(x, y, f"St({g[0]}, {g[1]}), {k} clients — order {o:.2f}", PALETTE[i // len(z["n_clients"])],
                       dash=("solid", "dash", "dot")[i % 3], markers=True, hover_x="displacement"))
x = np.array([z["displacements"].min(), z["displacements"].max()])
fig.add_trace(go.Scatter(x=x, y=z["gaps"].max() * (x / x[1]) ** 3, mode="lines", name="slope 3", line=dict(color=MUTED, dash="dashdot", width=1.4)))
style(fig, height=520, xaxis=axis("displacement of the clients", log=True, exponentformat="power"),
      yaxis=axis("gap between projavg and rlavg", log=True, exponentformat="power"))
export(fig, name, args.label, source=run_dir / "results.npz")
