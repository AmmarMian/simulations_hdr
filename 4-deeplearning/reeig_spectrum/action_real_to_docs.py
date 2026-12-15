#!/usr/bin/env python
"""Qanat action: export the ReEig study on real data as Plotly JSON for the docs.

The run keeps no array, only its figure (.tex) and its printed table (stdout.txt):
both are read back. Left, the spectra drawn in the figure; right, the largest
Loewner factor with and without the ReEig threshold. {name}.<dataset>.json
"""
from __future__ import annotations

import json
import re
import sys

from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import INK2, PALETTE, axis, docs_parser, export, line, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
tex = next(run_dir.glob("*.tex"))
dataset = json.loads(tex.with_suffix(".json").read_text())["args"]["dataset"]
table = re.findall(r"^\s+(1e-\d+)\s+([\d.]+)%\s+([\d.e+-]+)\s+([\d.e+-]+)\s+[\d.]+x", (run_dir / "stdout.txt").read_text(), re.M)
first_panel = tex.read_text().split(r"\nextgroupplot")[1]
curve = None
for body in re.findall(r"\\addplot[^;]*?table\s*\{%?\n(.*?)\n?\};", first_panel, re.S):
    pts = [tuple(map(float, r.split())) for r in body.splitlines() if len(r.split()) == 2]
    if len(pts) > 10:
        curve = pts
        break
if not curve or not table:
    sys.exit(f"nothing to draw in {run_dir}")
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.1, subplot_titles=[f"{dataset}: median spectrum", "largest Loewner factor"])
fig.add_trace(line([x for x, _ in curve], [y for _, y in curve], "median eigenvalue", INK2, hover_x="rank", showlegend=False), row=1, col=1)
eps = [float(r[0]) for r in table]
fig.add_trace(line(eps, [float(r[2]) for r in table], "without ReEig", PALETTE[0], dash="dash", markers=True, hover_x="ε"), row=1, col=2)
fig.add_trace(line(eps, [float(r[3]) for r in table], "with ReEig", PALETTE[1], markers=True, hover_x="ε",
                   text=[f"{r[1]} % clamped" for r in table]), row=1, col=2)
style(fig, height=440, xaxis=axis("rank of the eigenvalue"), xaxis2=axis("threshold ε", log=True, exponentformat="power"),
      yaxis=axis("eigenvalue", log=True, exponentformat="power"), yaxis2=axis("", log=True, exponentformat="power"))
fig.update_layout(legend=dict(orientation="h", y=-.22, x=.5, xanchor="center"), margin=dict(b=100))
export(fig, name, args.label or dataset, source=tex)
