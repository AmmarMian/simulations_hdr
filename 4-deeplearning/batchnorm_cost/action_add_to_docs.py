#!/usr/bin/env python
"""Qanat action: export one batch-norm cost sweep as Plotly JSON for the docs.

Reads results.npz: memory retained by the autograd graph and time of one
forward and backward pass, per mean, explicit backward (solid) against automatic
differentiation (dashed). The sweep names the figure: {name}.<sweep>.json
"""
from __future__ import annotations

import numpy as np
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import PALETTE, axis, docs_parser, export, line, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
z = np.load(run_dir / "results.npz")
sweep = str(z["sweep"][0])
XLABEL = {"size": "matrix size p", "batch": "batch size", "depth": "stacked layers", "iterations": "fixed-point iterations"}
LABEL = {"affine_invariant": "affine-invariant", "arithmetic": "arithmetic", "bures_wasserstein": "Bures-Wasserstein",
         "geometric_arithmetic_harmonic": "GAH", "harmonic": "harmonic", "log_euclidean": "log-Euclidean"}
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.1, subplot_titles=["memory retained by the graph", "time per pass"])
for i, mean in enumerate(sorted(set(z["mean_types"].tolist()))):
    for auto in (False, True):
        sel = (z["mean_types"] == mean) & (z["use_autograd"] == auto)
        if not sel.any():
            continue
        o = np.argsort(z["values"][sel])
        for col, y in ((1, z["graph_bytes"][sel] / 2**20), (2, z["times"][sel] * 1e3)):
            fig.add_trace(line(z["values"][sel][o], y[o], LABEL.get(mean, mean) + (", autograd" if auto else ", explicit"),
                               PALETTE[i], dash="dash" if auto else "solid", markers=True, hover_x=XLABEL[sweep],
                               legendgroup=f"{mean}{auto}", showlegend=col == 1), row=1, col=col)
style(fig, height=520, xaxis=axis(XLABEL[sweep], log=True), xaxis2=axis(XLABEL[sweep], log=True),
      yaxis=axis("MiB", log=True), yaxis2=axis("ms", log=True))
fig.update_layout(legend=dict(orientation="h", y=-.22, x=.5, xanchor="center"), margin=dict(b=170))
export(fig, name, args.label or sweep, source=run_dir / "results.npz")
