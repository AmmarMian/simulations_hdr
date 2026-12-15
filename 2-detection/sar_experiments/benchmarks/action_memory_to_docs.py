#!/usr/bin/env python
"""Qanat action: export a SAR detector memory benchmark as Plotly JSON for the docs.

Reads memory_summary.csv or memory_online_summary.csv (label, peak_memory):
memray peak on CPU, torch.cuda.max_memory_allocated on GPU, one run each.
"""
from __future__ import annotations

import csv
import sys

import plotly.graph_objects as go

from hdrlib.core.docs_figures import PALETTE, axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
src = next(run_dir.glob("memory*_summary.csv"), None)
if src is None:
    sys.exit(f"No memory summary under {run_dir}")


def gigabytes(s: str) -> float:
    return float(s.removesuffix("GB")) if s.endswith("GB") else float(s.removesuffix("MB")) / 1024


rows = {r["label"]: gigabytes(r["peak_memory"].strip()) for r in csv.DictReader(src.open())}
DETECTORS = {"gaussian_no_wavelet": "Gaussian, d = 3", "gaussian_wavelet": "Gaussian, d = 12 (wavelets)", "dcg_no_wavelet": "robust, d = 3",
             "dcg_wavelet": "robust, d = 12 (wavelets)", "kronecker_wavelet": "Kronecker, d = 12 (wavelets)"}
fig = go.Figure()
for dev, symbol, colour in (("cpu", "circle", PALETTE[0]), ("gpu", "circle-open", PALETTE[1])):
    ks = [k for k in DETECTORS if f"{dev}_{k}" in rows]
    fig.add_trace(go.Scatter(x=[rows[f"{dev}_{k}"] for k in ks], y=[DETECTORS[k] for k in ks], mode="markers", name=dev.upper(),
                             marker=dict(symbol=symbol, size=11, color=colour, line=dict(width=2, color=colour)),
                             hovertemplate="%{y}<br>%{x:.2f} GB<extra>" + dev.upper() + "</extra>"))
style(fig, height=360, xaxis=axis("peak memory (GB)", log=True),
      yaxis=axis("", type="category", categoryorder="array", categoryarray=list(DETECTORS.values())[::-1], showgrid=False))
fig.update_layout(margin=dict(l=210))
export(fig, name, args.label, source=src)
