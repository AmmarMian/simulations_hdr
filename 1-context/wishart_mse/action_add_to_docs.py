#!/usr/bin/env python
"""Qanat action: export the Monte Carlo MSE of the SCM and its closed form as Plotly JSON."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import PALETTE, axis, docs_parser, export, line, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
z = np.load(run_dir / "results.npz")
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.12)
panels = (("N", "d", z["N_vec"], z["d_sweep_values"]), ("d", "N", z["d_vec"], z["n_sweep_values"]))
for col, (x_name, fixed, x, values) in enumerate(panels, 1):
    for i, v in enumerate(values.tolist()):
        key, colour = f"vs_{x_name}_{fixed}{v}", PALETTE[2 * (col - 1) + i]
        fig.add_trace(line(x, z[f"theory_{key}"], f"closed form, {fixed} = {v}", colour, hover_x=x_name), row=1, col=col)
        fig.add_trace(go.Scatter(
            x=x.tolist(), y=z[f"mse_{key}"].tolist(), mode="markers", name=f"Monte Carlo, {fixed} = {v}",
            marker=dict(symbol="circle-open", size=8, color=colour, line=dict(width=1.5)),
            error_y=dict(type="data", array=(2 * z[f"std_{key}"]).tolist(), color=colour, thickness=1.2),
            hovertemplate=f"{x_name} = %{{x}}<br>%{{y:.4g}} ± %{{error_y.array:.2g}}<extra></extra>"), row=1, col=col)
style(fig, height=470, xaxis=axis("N", log=True), xaxis2=axis("d", log=True),
      yaxis=axis("E‖Σ̂ − Σ‖²<sub>F</sub>", log=True, exponentformat="power"), yaxis2=axis("", log=True, exponentformat="power"))
fig.update_layout(legend=dict(orientation="h", y=-.2, x=.5, xanchor="center"), margin=dict(b=110))
export(fig, name, args.label, source=run_dir / "results.npz")
