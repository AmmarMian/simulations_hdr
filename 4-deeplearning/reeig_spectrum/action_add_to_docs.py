#!/usr/bin/env python
"""Qanat action: export the ReEig spectrum study as Plotly JSON for the docs.

Reads results.npz: largest Loewner factor of the LogEig backward before and
after the ReEig threshold, and share of clamped eigenvalues, against n / p.
"""
from __future__ import annotations

import numpy as np
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import MUTED, PALETTE, axis, docs_parser, export, line, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
z = np.load(run_dir / "results.npz")
eps, p = float(z["eps"]), int(z["n_filters"])
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.1,
                    subplot_titles=["largest Loewner factor", "eigenvalues clamped by ReEig"])
for i, dec in enumerate(sorted(set(z["decays"].tolist()))):
    s = z["decays"] == dec
    x, tag = z["ratios"][s], f"decay {dec:g}"
    raw = z["loewner_max"][s].astype(float)
    raw[raw <= 0] = np.nan          # numerically singular: no meaningful factor
    fig.add_trace(line(x, raw, f"{tag}, without ReEig", PALETTE[i], dash="dash", markers=True, hover_x="n / p"), row=1, col=1)
    fig.add_trace(line(x, z["loewner_max_reeig"][s], f"{tag}, with ReEig", PALETTE[i], markers=True, hover_x="n / p"), row=1, col=1)
    fig.add_trace(line(x, 100 * z["fraction_clamped"][s], tag, PALETTE[i], markers=True, hover_x="n / p", showlegend=False), row=1, col=2)
fig.add_hline(y=1 / eps, line=dict(color=MUTED, dash="dot", width=1.4), row=1, col=1)
style(fig, height=500, xaxis=axis(f"pixels per filter n / p (p = {p})", log=True), xaxis2=axis("n / p", log=True),
      yaxis=axis("", log=True, exponentformat="power"), yaxis2=axis("%"))
fig.update_layout(legend=dict(orientation="h", y=-.24, x=.5, xanchor="center"), margin=dict(b=130))
export(fig, name, args.label, source=run_dir / "results.npz")
