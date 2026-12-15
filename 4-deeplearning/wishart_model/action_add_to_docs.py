#!/usr/bin/env python
"""Qanat action: export the Wishart sweep as Plotly JSON: test accuracy per
batch-norm mean against the degrees of freedom, mean ± std over the seeds."""
from __future__ import annotations

import numpy as np
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import PALETTE, axis, docs_parser, export, line, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
z = np.load(run_dir / "results.npz")
acc = z["accuracies"]                 # (df, model, mean, seed)
n = acc.shape[-1]
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=.05,
                    subplot_titles=[str(m).replace("_", " ") for m in z["models"]])
for k, mean in enumerate(map(str, z["means"])):
    for j in range(len(z["models"])):
        fig.add_trace(line(z["df"], acc[:, j, k].mean(-1), mean.replace("_", " "), PALETTE[k], markers=True, hover_x="d.o.f.",
                           legendgroup=mean, showlegend=j == 0,
                           error_y=dict(array=acc[:, j, k].std(-1, ddof=1).tolist(), thickness=1, width=2)), row=1, col=j + 1)
style(fig, height=500, xaxis=axis("degrees of freedom", log=True), xaxis2=axis("degrees of freedom", log=True),
      yaxis=axis(f"test accuracy (mean ± std, {n} seeds)"), yaxis2=axis(""))
fig.update_layout(legend=dict(orientation="h", y=-.22, x=.5, xanchor="center"), margin=dict(b=130))
export(fig, name, args.label, source=run_dir / "results.npz")
