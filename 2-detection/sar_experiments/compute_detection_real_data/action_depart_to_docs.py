#!/usr/bin/env python
"""Qanat action: export the start-point comparison (start_point.sh, compare_maps.py)
as Plotly JSON for the docs.

Reads table.tsv in the run directory, written by compare_maps.py:
    zone_T<T>_<mode>   rho <value>  top1 <value>   (against the offline map)
    scene<k>_<mode>    auc <value>  pd5  <value>   (against the ground truth)
with <mode> in identity, mm (and offline for the scenes).

Left panel: Spearman's rho and top-1 % overlap with the offline map on the
200x200 zone. Right panel: AUC on scenes 1 and 2.
"""
from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
rows = {}
for line in (run_dir / "table.tsv").read_text().splitlines():
    f = line.split("\t")
    rows[f[0]] = {f[1]: float(f[2]), f[3]: float(f[4])}

MODES = [("identity", "départ identité", "#9a9a9a"), ("mm", "départ point fixe", "#c0504d"),
         ("offline", "hors ligne", "#4a4a4a")]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
    "zone 200×200 : accord avec la carte hors ligne", "scènes 1 et 2 : AUC contre la vérité terrain"))
zone = sorted({k.split("_")[1] for k in rows if k.startswith("zone_")}, key=lambda t: int(t[1:]))
for mode, label, colour in MODES[:2]:
    x, y = [], []
    for t in zone:
        r = rows.get(f"zone_{t}_{mode}")
        if r:
            x += [f"ρ<br>T = {t[1:]}", f"1 % commun<br>T = {t[1:]}"]
            y += [r["rho"], r["top1"]]
    fig.add_trace(go.Bar(x=x, y=y, name=label, marker_color=colour, legendgroup=mode,
                         hovertemplate="%{x}<br>%{y:.4f}<extra>" + label + "</extra>"), row=1, col=1)
scenes = sorted({k.split("_")[0] for k in rows if k.startswith("scene")})
for mode, label, colour in MODES:
    x = [s.replace("scene", "scène ") for s in scenes if f"{s}_{mode}" in rows]
    y = [rows[f"{s}_{mode}"]["auc"] for s in scenes if f"{s}_{mode}" in rows]
    fig.add_trace(go.Bar(x=x, y=y, name=label, marker_color=colour, legendgroup=mode,
                         showlegend=(mode == "offline"),
                         hovertemplate="%{x}<br>AUC %{y:.4f}<extra>" + label + "</extra>"), row=1, col=2)
style(fig, height=420, xaxis=axis("", type="category", tickangle=0), yaxis=axis("valeur", range=[0, 1.02]),
      xaxis2=axis("", type="category"), yaxis2=axis("AUC", range=[0.5, 1.0]))
fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.28, x=0.5, xanchor="center"), margin=dict(t=50, r=30, b=110, l=70))
export(fig, name, args.label or "depart", source=run_dir / "table.tsv")
