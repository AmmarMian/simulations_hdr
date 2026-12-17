#!/usr/bin/env python
"""Qanat action: export a SAR Monte Carlo run as Plotly JSON for the docs.

One action serves the SAR Monte Carlo experiments; the run's .npz says which:

  sar_mc_power        P_D vs number of dates T, one curve per detector
                      (keys T, pfa, detectors, <det>_power)
  sar_mc_kron_mse     squared Riemannian error of each component vs T, offline,
                      online and the intrinsic Cramér-Rao bound (A_*, B_*, tau_*)
  sar_mc_kron_struct  total error vs N, Kronecker vs unstructured, with bounds
                      (kron_mean, full_mean, *_icrb)

Output: docs/docs/assets/data/{name}[.{label}].json (+ .source.txt)

Run:
    uv run qanat experiment action sar_mc_power add_to_docs <run_id> --label k
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import (
    MUTED, PALETTE, axis, docs_parser, export, line, resolve_run, style,
)

parser = docs_parser(__doc__)
parser.add_argument("--override", default=None,
                    help="Second sar_mc_power run (more trials on some T): its powers replace those at the same T.")
args = parser.parse_args()
run_dir, name = resolve_run(args)

npz_path = next((p for p in sorted(run_dir.glob("*.npz"))), None)
if npz_path is None:
    print(f"No .npz found under {run_dir}")
    sys.exit(0)
d = np.load(npz_path)
keys = set(d.files)

BOUND = dict(color=MUTED, dash="dot", width=1.6)

if "detectors" in keys and "pfa" in keys:
    T = d["T"]
    power = {str(det): np.array(d[f"{det}_power"], dtype=float) for det in d["detectors"]}
    if args.override:
        o = np.load(next(iter(sorted(Path(args.override).glob("*.npz")))))
        if float(o["pfa"]) != float(d["pfa"]) or not np.isin(o["T"], T).all():
            sys.exit("--override: false alarm rate or dates do not match the main run")
        for det in power:
            power[det][np.searchsorted(T, o["T"])] = o[f"{det}_power"]
    fig = go.Figure()
    for det in power:
        online = det.endswith("-O")
        base = det[:-2] if online else det
        color = PALETTE[0] if base.startswith("K-") else PALETTE[1]
        fig.add_trace(line(T, power[det], det, color,
                           dash="dash" if online else "solid", markers=True,
                           hover_x="T"))
    pfa = float(d["pfa"])
    fig.add_hline(y=pfa, line=BOUND,
                  annotation_text=f"<i>P</i><sub>fa</sub> = {pfa:g}",
                  annotation_position="bottom right")
    style(fig, xaxis=axis("number of dates <i>T</i>", log=True),
          yaxis=axis("<i>P</i><sub>D</sub>", range=[-.02, 1.04]))

elif "A_icrb" in keys:
    T = d["T"]
    comps = [("A", "δ²(Â, A)"), ("B", "δ²(B̂, B)"), ("tau", "δ²(τ̂, τ)")]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                        subplot_titles=[t for _, t in comps],
                        horizontal_spacing=.04)
    for j, (c, _) in enumerate(comps):
        show = j == 0
        fig.add_trace(go.Scatter(x=T, y=d[f"{c}_icrb"], name="ICRB bound",
                                 mode="lines", line=BOUND, legendgroup="b",
                                 showlegend=show), row=1, col=j + 1)
        fig.add_trace(line(T, d[f"{c}_offline"], "offline", PALETTE[0], dash="dash",
                           hover_x="T", legendgroup="off", showlegend=show,
                           error_y=dict(array=d[f"{c}_offline_se"].tolist(),
                                        visible=True, thickness=1, width=0)),
                      row=1, col=j + 1)
        fig.add_trace(line(T, d[f"{c}_online"], "online (stochastic gradient)",
                           PALETTE[1], hover_x="T", legendgroup="on",
                           showlegend=show,
                           error_y=dict(array=d[f"{c}_online_se"].tolist(),
                                        visible=True, thickness=1, width=0)),
                      row=1, col=j + 1)
        fig.update_xaxes(axis("<i>T</i>", log=True), row=1, col=j + 1)
    fig.update_yaxes(axis("squared Riemannian error", log=True,
                          exponentformat="power"), row=1, col=1)
    fig.update_yaxes(type="log")
    style(fig, height=430)

elif "kron_icrb" in keys:
    N = d["N"]
    fig = go.Figure()
    fig.add_trace(line(N, d["full_mean"], "unstructured", PALETTE[0], dash="dash",
                       markers=True, hover_x="N",
                       error_y=dict(array=d["full_se"].tolist(), visible=True,
                                    thickness=1, width=0)))
    fig.add_trace(line(N, d["kron_mean"], "Kronecker", PALETTE[1], markers=True,
                       hover_x="N",
                       error_y=dict(array=d["kron_se"].tolist(), visible=True,
                                    thickness=1, width=0)))
    fig.add_trace(go.Scatter(x=N, y=d["full_icrb"], name="bound, unstructured",
                             mode="lines", line=BOUND))
    fig.add_trace(go.Scatter(x=N, y=d["kron_icrb"], name="bound, Kronecker",
                             mode="lines", line=dict(BOUND, dash="dashdot")))
    style(fig, xaxis=axis("number of samples <i>N</i>", log=True),
          yaxis=axis("total squared Riemannian error", log=True,
                     exponentformat="power"))

else:
    print(f"{npz_path.name}: no SAR Monte Carlo layout recognised")
    sys.exit(0)

export(fig, name, args.label, source=npz_path)
