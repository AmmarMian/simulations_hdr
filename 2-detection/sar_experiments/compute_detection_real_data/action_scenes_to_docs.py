#!/usr/bin/env python
"""Qanat action: export the offline / online comparison on scenes 1 and 2 as
Plotly JSON for the docs.

Reads scenes/table.tsv in the run directory, written by
compare_maps.py --against-truth with labels scene<k>_T<T>_<det>_<off|on>:
    scene1_T4_kron_off   auc 0.9467  pd5 0.741
One panel per criterion (AUC, Pd at 5 % false alarm), bars grouped by
scene and series length, one bar per detector.
"""
from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
table = run_dir / "scenes" / "table.tsv"
rows = {}
for line in table.read_text().splitlines():
    f = line.split("\t")
    rows[f[0]] = {f[1]: float(f[2]), f[3]: float(f[4])}
groups = sorted({k.rsplit("_", 2)[0] for k in rows}, key=lambda g: (g.split("_")[0], int(g.split("_T")[1])))
DETS = [("kron_off", "Kronecker hors ligne", "#4a4a4a"), ("kron_on", "Kronecker en ligne", "#c0504d"),
        ("dcg_off", "sans structure hors ligne", "#9a9a9a"), ("dcg_on", "sans structure en ligne", "#4a7c9e")]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                    subplot_titles=("AUC", "probabilité de détection à 5 % de fausse alarme"))
for col, crit in ((1, "auc"), (2, "pd5")):
    for det, label, colour in DETS:
        x = [g.replace("scene", "scène ").replace("_T", "<br>T = ") for g in groups if f"{g}_{det}" in rows]
        y = [rows[f"{g}_{det}"][crit] for g in groups if f"{g}_{det}" in rows]
        fig.add_trace(go.Bar(x=x, y=y, name=label, marker_color=colour, legendgroup=det,
                             showlegend=(col == 1),
                             hovertemplate="%{x}<br>%{y:.3f}<extra>" + label + "</extra>"), row=1, col=col)
style(fig, height=440, xaxis=axis("", type="category", tickangle=0), yaxis=axis("AUC", range=[0.85, 1.0]),
      xaxis2=axis("", type="category", tickangle=0), yaxis2=axis("P_d", range=[0, 1.02]))
fig.update_layout(barmode="group", margin=dict(t=50, r=30, b=110, l=70),
                  legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
export(fig, name, args.label or "scenes", source=table)
