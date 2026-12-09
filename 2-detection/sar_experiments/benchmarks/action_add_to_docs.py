#!/usr/bin/env python
"""Qanat action: export the SAR detector time benchmark as Plotly JSON for the docs.

Reads benchmark_summary.csv (label, mean_s, std_s; one row per device and
detector, hyperfine mean and standard deviation) and draws a dot plot: one row
per detector, CPU filled, GPU open, ± one standard deviation.

Output: docs/docs/assets/data/{name}[.{label}].json (+ .source.txt)
"""

from __future__ import annotations

import csv
import sys

import plotly.graph_objects as go

from hdrlib.core.docs_figures import (
    PALETTE, axis, docs_parser, export, resolve_run, style,
)

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)

csv_path = run_dir / "benchmark_summary.csv"
if not csv_path.exists():
    print(f"No benchmark_summary.csv under {run_dir}")
    sys.exit(0)
rows = {r["label"]: (float(r["mean_s"]), float(r["std_s"]))
        for r in csv.DictReader(csv_path.open())}

# (row label, csv suffix), top to bottom
DETECTORS = [
    ("Gaussian, d = 3", "gaussian_no_wavelet"),
    ("Gaussian, d = 12 (wavelets)", "gaussian_wavelet"),
    ("robust, d = 3", "dcg_no_wavelet"),
    ("robust, d = 12 (wavelets)", "dcg_wavelet"),
    ("Kronecker, d = 12 (wavelets)", "kronecker_wavelet"),
]
labels = [lab for lab, k in DETECTORS if f"cpu_{k}" in rows or f"gpu_{k}" in rows]

fig = go.Figure()
for dev, symbol, color in [("cpu", "circle", PALETTE[0]),
                           ("gpu", "circle-open", PALETTE[1])]:
    xs, es, ys = [], [], []
    for lab, k in DETECTORS:
        if f"{dev}_{k}" in rows:
            m, s = rows[f"{dev}_{k}"]
            xs.append(m), es.append(s), ys.append(lab)
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers", name=dev.upper(),
        marker=dict(symbol=symbol, size=11, color=color,
                    line=dict(width=2, color=color)),
        error_x=dict(array=es, visible=True, thickness=1.2, width=4, color=color),
        hovertemplate="%{y}<br>%{x:.2f} s ± %{error_x.array:.2f}<extra>"
                      + dev.upper() + "</extra>"))

style(fig, height=360,
      xaxis=axis("time per map (s), mean ± std over 10 runs after 5 warm-up",
                 log=True),
      yaxis=axis("", type="category", categoryorder="array", categoryarray=labels[::-1],
                 showgrid=False))
fig.update_layout(margin=dict(l=210))

export(fig, name, args.label, source=csv_path)
