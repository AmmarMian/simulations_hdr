#!/usr/bin/env python
"""Qanat action: export a sonar Monte Carlo run as Plotly JSON for the docs.

One action serves the five sonar experiments; the run's .npz says which one:

  sonar_pd_snr        P_D vs SNR, two-array detectors (keys pd_*, snr_db)
  sonar_fls_pd_snr    P_D vs SNR, multi-ping FLS, one panel per N (n_secondary)
  sonar_pd_angle      P_D maps over (theta1, theta2) (pd_map_*)
  sonar_pfa_threshold Pfa vs threshold (pfa_*, thresh_*)
  sonar_tyler_conv    2TYL fixed-point deviation vs iteration (deviations_mean)

Output: docs/docs/assets/data/{name}[.{label}].json (+ .source.txt)

Run:
    uv run qanat experiment action sonar_pd_snr add_to_docs <run_id> --label k
"""

from __future__ import annotations

import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hdrlib.core.docs_figures import (
    PALETTE, axis, docs_parser, export, line, resolve_run, style,
)

args = docs_parser(__doc__).parse_args()
run_dir, name = resolve_run(args)

npz_path = next((p for p in sorted(run_dir.glob("*.npz"))), None)
if npz_path is None:
    print(f"No .npz found under {run_dir}")
    sys.exit(0)
d = np.load(npz_path)
keys = set(d.files)
names = [str(n) for n in d["detector_names"]] if "detector_names" in keys else []

PD = "<i>P</i><sub>D</sub>"


def known_m(det: str) -> bool:
    """Detectors with known covariance are drawn solid, adaptive ones dashed."""
    return "ANMF" not in det


if "deviations_mean" in keys:
    fig = go.Figure()
    fig.add_trace(line(d["iterations"], d["deviations_mean"], "2TYL", PALETTE[0],
                       hover_x="iteration"))
    style(fig, showlegend=False,
          xaxis=axis("iteration <i>k</i>"),
          yaxis=axis("‖M̂<sup>(k)</sup> − M̂<sup>(k−1)</sup>‖ / ‖M̂<sup>(k−1)</sup>‖",
                     log=True, exponentformat="power"))

elif any(k.startswith("pd_map_") for k in keys):
    theta = d["theta_grid"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=names,
                        horizontal_spacing=.10, vertical_spacing=.14)
    for i, det in enumerate(names):
        fig.add_trace(go.Heatmap(
            x=theta, y=theta, z=d[f"pd_map_{det}"], zmin=0, zmax=1,
            colorscale="Inferno", showscale=(i == 0),
            colorbar=dict(title=PD, len=.9),
            hovertemplate="θ<sub>1</sub> = %{x}°<br>θ<sub>2</sub> = %{y}°<br>"
                          "P<sub>D</sub> = %{z:.3f}<extra>" + det + "</extra>"),
            row=i // 2 + 1, col=i % 2 + 1)
    snr = float(np.atleast_1d(d["snr_db"])[0])
    fig.update_xaxes(title_text="θ<sub>1</sub> (°)")
    fig.update_yaxes(title_text="θ<sub>2</sub> (°)")
    style(fig, height=720)
    fig.update_layout(title=dict(text=f"SNR = {snr:g} dB", x=.5))

elif "n_secondary" in keys:
    Ns = [int(n) for n in d["n_secondary"]]
    fig = make_subplots(rows=1, cols=len(Ns), shared_yaxes=True,
                        subplot_titles=[f"<i>N</i> = {n}" for n in Ns],
                        horizontal_spacing=.06)
    shown = set()
    for j, N in enumerate(Ns):
        for i, det in enumerate(names):
            k = f"pd_{det}_N{N}"
            if k not in keys:
                continue
            pd = np.where(d[k] < 0, np.nan, d[k])   # -1: detector undefined at this N
            if np.all(np.isnan(pd)):
                continue
            fig.add_trace(line(d["snr_db"], pd, det, PALETTE[i],
                               dash="solid" if "KT" in det or det.startswith("NMF") else "dash",
                               hover_x="SNR (dB)", legendgroup=det,
                               showlegend=det not in shown),
                          row=1, col=j + 1)
            shown.add(det)
        fig.update_xaxes(axis("SNR (dB)"), row=1, col=j + 1)
    fig.update_yaxes(axis(PD, range=[0, 1.02]), row=1, col=1)
    style(fig, height=440)

elif any(k.startswith("pfa_") for k in keys):
    fig = go.Figure()
    for i, det in enumerate(names):
        fig.add_trace(line(d[f"thresh_{det}"], d[f"pfa_{det}"], det, PALETTE[i],
                           dash="solid" if known_m(det) else "dash",
                           hover_x="threshold"))
    style(fig, xaxis=axis("threshold"),
          yaxis=axis("<i>P</i><sub>fa</sub>", log=True, exponentformat="power"))

elif "snr_db" in keys:
    fig = go.Figure()
    for i, det in enumerate(names):
        fig.add_trace(line(d["snr_db"], d[f"pd_{det}"], det, PALETTE[i],
                           dash="solid" if known_m(det) else "dash",
                           hover_x="SNR (dB)"))
    style(fig, xaxis=axis("SNR (dB)"), yaxis=axis(PD, range=[0, 1.02]))

else:
    print(f"{npz_path.name}: no sonar layout recognised (keys {sorted(keys)[:8]}…)")
    sys.exit(0)

export(fig, name, args.label, source=npz_path)
