#!/usr/bin/env python
"""Qanat action: export the batch-norm benchmark E1 as Plotly JSON for the docs.

Macro F1 per run (dots) and mean ± std, per dataset and normalisation, for the
two-BiMap SPDnet. HyperLeaf also with the random (leaky) split, open squares.
"""
from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import INK2, MUTED, axis, docs_parser, export, resolve_run, style

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)
ROWS = [("noBN", "no normalisation", MUTED), ("Arith", "arithmetic", "#b85c2a"), ("Harm", "harmonic", "#b85c2a"),
        ("GAH", "GAH", "#b85c2a"), ("AdaptiveGAH", "adaptive GAH", "#b85c2a"), ("LogEuc", "log-Euclidean", INK2),
        ("AffInv", "affine-invariant", INK2), ("GBWBN", "GBWBN", INK2)]
DATASETS = {"hdm05": "HDM05", "hyperleaf": "HyperLeaf", "gsoff": "GSOFF", "ci4r_77ghz": "CI4R 77 GHz"}


def read(path):
    out = defaultdict(list)
    for r in csv.DictReader(path.open()):
        if r["status"] == "ok" and r["model"].startswith("SPDnet-2BiMap-"):
            out[r["dataset"], r["model"].removeprefix("SPDnet-2BiMap-")].append(100 * float(r["test_f1_macro"]))
    return out


f1, leaky = read(run_dir / "runs.csv"), read(run_dir / "diag_hyperleaf_random" / "runs.csv")
fig = make_subplots(rows=2, cols=2, shared_yaxes=True, horizontal_spacing=.05, vertical_spacing=.14, subplot_titles=list(DATASETS.values()))


def mean_dot(v, label, colour, symbol, pos, text):
    fig.add_trace(go.Scatter(x=[st.mean(v)], y=[label], mode="markers", showlegend=False,
                             marker=dict(size=10, color=colour, symbol=symbol, line=dict(width=2, color=colour)),
                             error_x=dict(array=[st.stdev(v)], thickness=1.3, width=4, color=colour),
                             hovertemplate=f"{text}<br>%{{x:.1f}} ± %{{error_x.array:.1f}} ({len(v)} runs)<extra></extra>"), **pos)


for k, d in enumerate(DATASETS):
    pos = dict(row=k // 2 + 1, col=k % 2 + 1)
    for key, label, colour in ROWS:
        v = f1.get((d, key))
        if v:
            fig.add_trace(go.Scatter(x=v, y=[label] * len(v), mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=5, color=colour, opacity=.35)), **pos)
            mean_dot(v, label, colour, "circle", pos, "grouped split")
        if d == "hyperleaf" and leaky.get(("hyperleaf_random", key)):
            mean_dot(leaky["hyperleaf_random", key], label, colour, "square-open", pos, "random split (leaky)")
style(fig, height=720)
fig.update_xaxes(axis("test macro F1 (%)"))
fig.update_yaxes(axis("", type="category", categoryorder="array", categoryarray=[r[1] for r in ROWS][::-1], showgrid=False))
fig.update_layout(margin=dict(l=150))
export(fig, name, args.label, source=run_dir / "runs.csv")
