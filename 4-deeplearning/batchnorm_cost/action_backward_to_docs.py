#!/usr/bin/env python
"""Qanat action: export the real-size backward passes as Plotly JSON for the docs.

Reads passes.jsonl: share of passes that return finite gradients (the rest are
NaN or errors), per mean, precision and backward, at the sizes of HDM05 and HyperLeaf.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
src = run_dir / "passes.jsonl"
count = defaultdict(Counter)
size = {}
for r in map(json.loads, src.open()):
    count[r["dataset"], r["dtype"], r["path"], r["mean"]][r["outcome"]] += 1
    size[r["dataset"]] = r["p"]
means = sorted({k[3] for k in count})
cols = [(t, p) for t in ("float32", "float64") for p in ("manual", "autograd")]
xlab = [f"{t}<br>{'explicit' if p == 'manual' else 'autograd'}" for t, p in cols]
fig = make_subplots(rows=1, cols=len(size), shared_yaxes=True, horizontal_spacing=.05,
                    subplot_titles=[f"{d} (p = {p})" for d, p in size.items()])
for j, d in enumerate(size):
    z, txt = [], []
    for m in means:
        cells = [count[d, t, p, m] for t, p in cols]
        z.append([c["ok"] / sum(c.values()) if c else None for c in cells])
        txt.append(["<br>".join(f"{o}: {n}" for o, n in sorted(c.items(), key=lambda x: x[0] != "ok")) for c in cells])
    fig.add_trace(go.Heatmap(z=z, x=xlab, y=[m.replace("_", " ") for m in means], text=txt, texttemplate="%{text}",
                             zmin=0, zmax=1, colorscale=[[0, "#d99a93"], [.5, "#ead9b8"], [1, "#b9cfb0"]],
                             showscale=False, xgap=3, ygap=3, hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>"),
                  row=1, col=j + 1)
style(fig, height=460, xaxis=axis("", type="category", showgrid=False), xaxis2=axis("", type="category", showgrid=False),
      yaxis=axis("", type="category", showgrid=False))
fig.update_layout(margin=dict(l=210))
export(fig, name, args.label, source=src)
