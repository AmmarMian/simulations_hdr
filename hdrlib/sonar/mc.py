"""Sonar-specific MC helpers: CLI args, aggregation, and plot templates."""

from __future__ import annotations

import argparse
import logging
from string import Template
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ..core.mc import add_mc_base_args  # re-export for convenience
from ..core.devices import to_numpy

if TYPE_CHECKING:
    from ..core.xp import Array

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sonar-specific CLI arguments
# ---------------------------------------------------------------------------

def add_mc_args(parser: argparse.ArgumentParser) -> None:
    """Add all sonar MC CLI arguments (base + sonar-specific) to *parser*."""
    add_mc_base_args(parser)

    g = parser.add_argument_group("sonar model")
    g.add_argument("--m", type=int, default=64,
        help="Per-array dimension (total = 2m, default 64).")
    g.add_argument("--beta", type=float, default=3e-4,
        help="Covariance scale factor beta (default 3e-4).")
    g.add_argument("--rho1", type=float, default=0.4,
        help="Array-1 correlation coefficient rho1 (default 0.4).")
    g.add_argument("--rho2", type=float, default=0.9,
        help="Array-2 correlation coefficient rho2 (default 0.9).")
    g.add_argument("--K", dest="K_secondary", type=int, default=None,
        help="Secondary data size K (default = 2*2m = 4m).")
    g.add_argument("--theta1", type=float, default=45.0,
        help="Array-1 steering angle in degrees (default 45).")
    g.add_argument("--theta2", type=float, default=45.0,
        help="Array-2 steering angle in degrees (default 45).")

    g2 = parser.add_argument_group("clutter model")
    g2.add_argument("--gaussian", dest="clutter", action="store_const", const="gaussian",
        default="gaussian", help="Gaussian clutter (default).")
    g2.add_argument("--k-dist", dest="clutter", action="store_const", const="k",
        help="K-distributed clutter.")
    g2.add_argument("--nu", type=float, default=0.5,
        help="K-distribution shape parameter nu (default 0.5).")

    g3 = parser.add_argument_group("SNR sweep")
    g3.add_argument("--snr-min", type=float, default=-25.0,
        help="Minimum SNR in dB (default -25).")
    g3.add_argument("--snr-max", type=float, default=5.0,
        help="Maximum SNR in dB (default 5).")
    g3.add_argument("--n-snr", type=int, default=150,
        help="Number of SNR values (default 150).")
    g3.add_argument("--pfa", type=float, default=1e-2,
        help="Nominal PFA for PD curves (default 1e-2).")

    parser.add_argument("--debug", action="store_true",
        help="Tiny configuration, to validate the pipeline in seconds. Results "
             "are NOT publication grade: see apply_debug for what is reduced.")


def apply_debug(args, logger_=None, **overrides):
    """Shrink *args* to a fast pipeline check and say so.

    Only the Monte-Carlo effort is reduced -- trial counts, grid sizes. The
    dimension m is deliberately LEFT ALONE: the two-array Tyler estimator needs
    a large enough array to behave, and at m = 8 its H0 distribution grows a
    tail two orders of magnitude heavier than at m = 64 (median 1.45 against
    1.03), which collapses every adaptive detection probability. A debug run
    that changed m would therefore not be testing the same estimator.
    """
    defaults = {"n_trials": 64}
    for k, v in {**defaults, **overrides}.items():
        setattr(args, k, v)
    if logger_ is not None:
        shown = ", ".join(f"{k}={getattr(args, k)}" for k in sorted({**defaults, **overrides}))
        logger_.warning(f"--debug: {shown}. Vérification de chaîne, pas un résultat.")
    return args


def add_angle_args(parser: argparse.ArgumentParser) -> None:
    """Add angular-grid arguments for PD-vs-angle experiments."""
    g = parser.add_argument_group("angle grid")
    g.add_argument("--theta-min", type=float, default=-75.0,
        help="Minimum steering angle for grid (default -75).")
    g.add_argument("--theta-max", type=float, default=75.0,
        help="Maximum steering angle for grid (default 75).")
    g.add_argument("--n-theta", type=int, default=51,
        help="Number of angles per dimension (default 51).")
    g.add_argument("--snr-db", type=float, default=-12.0,
        help="Fixed SNR in dB for PD-vs-angle map (default -12).")


def add_tyler_conv_args(parser: argparse.ArgumentParser) -> None:
    """Add 2TYL convergence tracking arguments."""
    g = parser.add_argument_group("Tyler convergence")
    g.add_argument("--iter-max", type=int, default=500,
        help="Number of fixed-point iterations to track (default 500).")
    g.add_argument("--K-conv", dest="K_conv", type=int, default=None,
        help="Secondary samples for convergence experiment (default = K_secondary).")


def resolve_K(args) -> int:
    """Return K_secondary, defaulting to 4*m (= 2*2m) if not set."""
    if args.K_secondary is not None:
        return args.K_secondary
    return 4 * args.m


def clutter_params(args) -> tuple[float, float]:
    """Return (tau_shape, tau_scale) for the chosen clutter model."""
    if args.clutter == "gaussian":
        return 1.0, 1.0
    # K-distributed: tau ~ Gamma(nu, 1/nu)
    return args.nu, 1.0 / args.nu


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def empirical_pfa(stats_h0: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Empirical PFA curve P(stat > threshold) for each threshold value.

    Parameters
    ----------
    stats_h0 : (n_trials,) H0 test statistics.
    thresholds : (n_thresh,) threshold values.

    Returns
    -------
    pfa : (n_thresh,) empirical PFA.
    """
    return np.mean(stats_h0[:, None] > thresholds[None, :], axis=0)


def threshold_at_pfa(stats_h0: np.ndarray, pfa: float) -> float:
    """Return the (1-pfa) empirical quantile of H0 statistics."""
    return float(np.quantile(stats_h0, 1.0 - pfa))


def empirical_pd(stats_h1: np.ndarray, threshold: float) -> float:
    """Empirical PD P(stat > threshold) for H1 statistics."""
    return float(np.mean(stats_h1 > threshold))


def aggregate_pd_snr(
    stats_h0: np.ndarray,
    stats_h1_per_snr: Sequence[np.ndarray],
    pfa: float,
) -> np.ndarray:
    """Compute PD vs SNR at a fixed empirical PFA.

    Parameters
    ----------
    stats_h0 : (n_trials_h0,) H0 test statistics.
    stats_h1_per_snr : sequence of (n_trials_h1,) arrays, one per SNR point.
    pfa : nominal false alarm rate.

    Returns
    -------
    pd : (n_snr,) detection probabilities.
    """
    eta = threshold_at_pfa(stats_h0, pfa)
    return np.array([empirical_pd(s, eta) for s in stats_h1_per_snr])


def aggregate_pfa_threshold(
    stats_h0: np.ndarray,
    n_thresh: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PFA-threshold curve from H0 statistics.

    Returns (thresholds, pfa) sorted ascending in threshold.
    """
    lo, hi = float(np.min(stats_h0)), float(np.max(stats_h0))
    thresholds = np.linspace(lo, hi, n_thresh)
    pfa = empirical_pfa(stats_h0, thresholds)
    return thresholds, pfa


def tyler_relative_deviations(
    X_secondary: Array,
    m: int,
    iter_max: int = 500,
    tol: float = 0.0,  # 0 → run all iter_max steps
) -> np.ndarray:
    """Track 2TYL relative deviation ||M^(k) - M^(k-1)||_F / ||M^(k-1)||_F.

    Thin wrapper over the estimator itself. It used to be a second copy of the
    fixed-point iteration, which is how it kept, long after the estimator was
    fixed, both a conjugated update and a trace normalisation whose determinant
    underflows at 2m = 128 -- and reported a convergence that stalled around
    1e-3 while the estimator reaches machine precision in some fifty iterations.

    Parameters
    ----------
    X_secondary : (K, 2m) or (n_trials, K, 2m)
        When batched, the mean relative deviation across trials is returned.
    m, iter_max, tol : see two_array_tyler.

    Returns
    -------
    deviations : (iter_max,) numpy array, NaN past the last iteration run.
    """
    from .estimation import two_array_tyler

    _, history = two_array_tyler(
        X_secondary, m, tol=tol, iter_max=iter_max, return_history=True,
    )
    return history


# ---------------------------------------------------------------------------
# Detector batch runner helper
# ---------------------------------------------------------------------------

def run_detectors(
    x: Array,
    detectors: dict,
    X_secondary: "Array | None" = None,
) -> dict[str, np.ndarray]:
    """Run a dict of detectors on primary data and return statistics.

    Parameters
    ----------
    x : (n_trials, 2m)  primary data
    detectors : {name: detector_instance}
        Known-M detectors are called as ``det.compute(x)``.
        Adaptive detectors are called as ``det.compute(x, X_secondary=X_sec)``.
    X_secondary : (n_trials, K, 2m)  or None

    Returns
    -------
    dict {name: (n_trials,) np.ndarray}
    """
    results = {}
    for name, det in detectors.items():
        from .detectors import AdaptiveSonarDetector
        if isinstance(det, AdaptiveSonarDetector):
            if X_secondary is None:
                raise ValueError(f"Detector {name!r} requires X_secondary.")
            stat = det.compute(x, X_secondary=X_secondary)
        else:
            stat = det.compute(x)
        results[name] = np.asarray(to_numpy(stat), dtype=np.float64)
    return results


# ---------------------------------------------------------------------------
# Standalone plot-script templates
# ---------------------------------------------------------------------------


_MC_PFA_THRESHOLD_TEMPLATE = Template("""\
#!/usr/bin/env python
# Auto-generated — edit freely to restyle.
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

$style_dict

parser = argparse.ArgumentParser("Plot the PFA-threshold relation, Rao and GLRT.")
parser.add_argument("--tikz", action="store_true",
    help="Export PGFPlots .tex for the dissertation (light background).")
parser.add_argument("--no-save", action="store_true", help="Show only, do not save.")
parser.add_argument("--use-latex", action="store_true", help="LaTeX text rendering.")
args = parser.parse_args()

# The dark theme is for reading on screen. Exported to PGFPlots it would paint a
# black background into a manuscript printed on white, so it is applied on the
# viewing path only -- never on the one that writes the .tex.
if not args.tikz:
    import matplotlib as _mpl
    _mpl.rcParams.update(_DARK_STYLE)
    if args.use_latex:
        _mpl.rcParams.update({"text.usetex": True})

here = Path(__file__).parent
stem = $stem_repr
title = $title_repr
data = np.load(here / (stem + ".npz"), allow_pickle=True)
detector_names = data["detector_names"].tolist()

# Two panels, Rao then GLRT, stacked. Putting every detector on one threshold
# axis is unreadable: the statistics do not share a scale (M-NMF-I is a log
# statistic, so its thresholds run two orders of magnitude above the GLRT ones,
# and it is left out of both panels -- it stays in the .npz).
# The Gaussian reference goes on the Rao panel only: its thresholds are of the
# same order there, whereas the GLRT statistic is a ratio of scale products
# living just above 1, and adding it would flatten the three curves that panel
# exists to separate.
_REFERENCE = "MIMO-MF"
rao_names  = [n for n in detector_names if "-R" in n]
glrt_names = [n for n in detector_names if "-G" in n]
if _REFERENCE in detector_names:
    rao_names = rao_names + [_REFERENCE]

# Colour by covariance knowledge, dash by estimator: what the figure compares is
# the price of estimating M, not which detector is which.
def _style(name):
    if name == _REFERENCE:
        return {"color": "#6b7280", "linestyle": (0, (1, 1)), "linewidth": 1.2}
    if "TYL" in name:
        return {"color": "#e0a050", "linestyle": "--"}
    if "SCM" in name:
        return {"color": "#e06b6b", "linestyle": "-."}
    return {"color": "#5ca8d3", "linestyle": "-"}

_LEGEND = dict(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)

fig, axes = plt.subplots(2, 1, figsize=(7, 8))
for ax, names, panel in zip(axes, (rao_names, glrt_names), ("Rao", "GLRT")):
    for name in names:
        ax.semilogy(data[f"thresh_{name}"], data[f"pfa_{name}"], label=name, **_style(name))
    ax.set_xlabel("seuil")
    ax.set_ylabel(r"$$P_{fa}$$")
    ax.set_title(panel)
    ax.legend(**_LEGEND)
if not args.tikz:
    fig.suptitle(title)
fig.tight_layout()

if not args.no_save:
    out = here / (stem + "_pfa_threshold.pdf")
    fig.savefig(out)
    print(f"Saved {out}")
    if args.tikz:
        from hdrlib.core.exporter import save_tikz
        tex = here / (stem + "_pfa_threshold.tex")
        save_tikz(str(tex), axis_width=r"\\textwidth", axis_height="5cm")

plt.show()
""")

_MC_PD_SNR_TEMPLATE = Template("""\
#!/usr/bin/env python
# Auto-generated — edit freely to restyle.
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

$style_dict
parser = argparse.ArgumentParser()
parser.add_argument("--tikz", action="store_true")
parser.add_argument("--no-save", action="store_true")
parser.add_argument("--use-latex", action="store_true")
args = parser.parse_args()

# The dark theme is for reading on screen. Exported to PGFPlots it would paint a
# black background into a manuscript printed on white, so it is applied on the
# viewing path only -- never on the one that writes the .tex.
if not args.tikz:
    import matplotlib as _mpl
    _mpl.rcParams.update(_DARK_STYLE)
    if args.use_latex:
        _mpl.rcParams.update({"text.usetex": True})

# Legends sit outside the axes: inside, the curves run under the entries. Below
# the axis rather than to its right, since the axis already spans \\textwidth.
_LEGEND = dict(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3,
               frameon=False)

here = Path(__file__).parent
stem = $stem_repr
title = $title_repr
data = np.load(here / (stem + ".npz"), allow_pickle=True)
detector_names = data["detector_names"].tolist()
snr_db = data["snr_db"]
# One colour per test, one line style per covariance: known (solid), Tyler
# (dashed), SCM (dotted). Cycling six colours over ten curves gave M-ANMF-G-TYL
# the colour and dash of M-NMF-G.
_COLOR = {"G": "#5ca8d3", "R": "#e06b6b", "I": "#a57bc5",
          "SA-1": "#6bbf6b", "SA-2": "#e0a050", "MIMO-MF": "#50c8c0"}
def _style(name):
    if name.endswith("-TYL"):
        return _COLOR[name.split("-")[2]], "--"
    if name.endswith("-SCM"):
        return _COLOR[name.split("-")[2]], ":"
    if name.startswith("M-NMF-"):
        return _COLOR[name[-1]], "-"
    return _COLOR.get(name, "gray"), "-"

fig, ax = plt.subplots(figsize=(8, 5))
for name in detector_names:
    color, ls = _style(name)
    ax.plot(snr_db, data[f"pd_{name}"], color=color, linestyle=ls, label=name)
ax.set_xlabel("SNR (dB)")
ax.set_ylabel("PD")
ax.set_ylim(-0.02, 1.02)
if not args.tikz:
    ax.set_title(title)
ax.legend(**_LEGEND)
fig.tight_layout()
if not args.no_save:
    out = here / (stem + "_pd_snr.pdf")
    fig.savefig(out); print(f"Saved {out}")
    if args.tikz:
        from hdrlib.core.exporter import save_tikz
        save_tikz(str(here / (stem + "_pd_snr.tex")),
                  axis_width=r"\\textwidth", axis_height="5cm")
plt.show()
""")

_MC_PD_ANGLE_TEMPLATE = Template("""\
#!/usr/bin/env python
# Auto-generated — edit freely to restyle.
#
# Three figures from one run:
#   *_pd_angle_maps   one Pd(theta1, theta2) colour map per detector (2x2)
#   *_pd_angle_cuts   cuts through the nominal direction, all detectors overlaid
#   *_pd_angle_surf   the same maps as 3-D surfaces (PDF only: PGFPlots surf at
#                     this resolution is too heavy for the manuscript build)
# --tikz writes the .tex of the first two.
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

$style_dict
parser = argparse.ArgumentParser()
parser.add_argument("--tikz", action="store_true")
parser.add_argument("--no-save", action="store_true")
parser.add_argument("--detectors", default=None,
                    help="Comma-separated subset to plot (default: all, at most 4 maps).")
args = parser.parse_args()

# The dark theme is for reading on screen. Exported to PGFPlots it would paint a
# black background into a manuscript printed on white, so it is applied on the
# viewing path only -- never on the one that writes the .tex.
if not args.tikz:
    import matplotlib as _mpl
    _mpl.rcParams.update(_DARK_STYLE)

here = Path(__file__).parent
stem = $stem_repr
title = $title_repr
data = np.load(here / (stem + ".npz"), allow_pickle=True)
detector_names = data["detector_names"].tolist()
names = args.detectors.split(",") if args.detectors else detector_names
names = [n for n in names if f"pd_map_{n}" in data][:4]
theta = data["theta_grid"]
# pd_map[i, j] = Pd at (theta1 = theta[i], theta2 = theta[j]).
maps = {n: data[f"pd_map_{n}"] for n in names}
k0 = int(np.argmin(np.abs(theta - np.median(theta))))   # nominal direction
_COLOR = {"SA-1": "#6bbf6b", "SA-2": "#e0a050", "M-NMF-G": "#5ca8d3",
          "M-NMF-R": "#e06b6b", "M-NMF-I": "#a57bc5", "MIMO-MF": "#50c8c0"}
_LS = {"M-NMF-R": "--"}
TH1, TH2 = r"$$\\theta_1$$ (deg)", r"$$\\theta_2$$ (deg)"
ext = [theta[0], theta[-1], theta[0], theta[-1]]

def _save(fig, suffix, tikz_kw=None):
    if args.no_save:
        return
    out = here / f"{stem}_pd_angle_{suffix}.pdf"
    fig.savefig(out, bbox_inches="tight"); print(f"Saved {out}")
    if args.tikz and tikz_kw is not None:
        from hdrlib.core.exporter import save_tikz
        plt.figure(fig.number)
        save_tikz(str(here / f"{stem}_pd_angle_{suffix}.tex"), **tikz_kw)

# --- 1. colour maps ---------------------------------------------------------
nr = 1 if len(names) <= 2 else 2
nc = min(2, len(names))
fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.8 * nr), squeeze=False)
for ax, n in zip(axes.ravel(), names):
    # x = theta1, y = theta2: transpose so that rows follow theta2.
    im = ax.imshow(maps[n].T, origin="lower", extent=ext, vmin=0, vmax=1,
                   cmap="viridis", aspect="equal", interpolation="nearest")
    ax.set_title(n)
    ax.set_xlabel(TH1); ax.set_ylabel(TH2)
for ax in axes.ravel()[len(names):]:
    ax.set_visible(False)
fig.colorbar(im, ax=axes.ravel().tolist(), label="PD", shrink=0.8)
if not args.tikz:
    fig.suptitle(title)
_save(fig, "maps", dict(axis_width=r"0.4\\textwidth", axis_height=r"0.4\\textwidth",
                        vertical_sep="2cm"))

# --- 2. cuts through the nominal direction ---------------------------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6))
for n in names:
    kw = dict(color=_COLOR.get(n, "gray"), linestyle=_LS.get(n, "-"))
    # label= on the panel that carries the legend only: matplot2tikz gathers
    # every labelled curve of that axis, and nothing from the other one.
    a1.plot(theta, maps[n][:, k0], **kw)             # theta2 nominal, theta1 swept
    a2.plot(theta, maps[n][k0, :], label=n, **kw)    # theta1 nominal, theta2 swept
a1.set_xlabel(TH1); a2.set_xlabel(TH2)
for a in (a1, a2):
    a.set_ylabel("PD"); a.set_ylim(-0.02, 1.02)
a1.set_title(rf"$$\\theta_2 = {theta[k0]:g}^\\circ$$")
a2.set_title(rf"$$\\theta_1 = {theta[k0]:g}^\\circ$$")
a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.6), ncol=len(names),
          frameon=False)
fig.tight_layout()
_save(fig, "cuts", dict(axis_width=r"\\textwidth", axis_height="4cm", vertical_sep="2cm"))

# --- 3. surfaces (preview, PDF only) ---------------------------------------
T1, T2 = np.meshgrid(theta, theta, indexing="ij")
fig = plt.figure(figsize=(4.2 * nc, 3.6 * nr))
for idx, n in enumerate(names):
    ax = fig.add_subplot(nr, nc, idx + 1, projection="3d")
    ax.plot_surface(T1, T2, maps[n], cmap="viridis", vmin=0, vmax=1,
                    rstride=1, cstride=1, linewidth=0, antialiased=False)
    ax.set_title(n); ax.set_xlabel(TH1); ax.set_ylabel(TH2); ax.set_zlim(0, 1)
    ax.view_init(elev=30, azim=-135)
fig.tight_layout()
_save(fig, "surf")

# matplot2tikz does not export 3-D axes: the PGFPlots surfaces are written
# here by hand, subsampled to at most 51 x 51 nodes per panel so that the
# manuscript build stays reasonable (pdflatex memory, externalisation time).
def _write_surf_tikz(path, step=None, view=(-52, 30)):
    n = len(theta)
    step = step or max(1, int(np.ceil((n - 1) / 50)))
    idx = np.arange(0, n, step)
    lines = [
        "% Written by the plot script of this run (3-D surfaces, hand-made PGFPlots).",
        "\\\\begin{tikzpicture}",
        "\\\\begin{groupplot}[",
        f"  group style={{group size={nc} by {nr}, horizontal sep=1.2cm, vertical sep=1.6cm}},",
        "  width=0.42\\\\textwidth, height=0.42\\\\textwidth,",
        f"  view={{{view[0]}}}{{{view[1]}}},",
        "  colormap name=viridis, point meta min=0, point meta max=1,",
        f"  xmin={theta[0]:g}, xmax={theta[-1]:g}, ymin={theta[0]:g}, ymax={theta[-1]:g},",
        "  zmin=0, zmax=1,",
        "  xlabel={$$\\\\theta_1$$ (deg)}, ylabel={$$\\\\theta_2$$ (deg)}, zlabel={$$P_{\\\\mathrm{d}}$$},",
        "  label style={font=\\\\footnotesize}, tick label style={font=\\\\scriptsize},",
        "  title style={font=\\\\footnotesize},",
        "  grid=major, grid style={gray!25},",
        "]",
    ]
    for k_, n_ in enumerate(names):
        Z = maps[n_][np.ix_(idx, idx)]
        # One colour bar per row, on the right-hand panel: same scale [0, 1].
        cb = (", colorbar, colorbar style={width=0.15cm, ytick={0,0.5,1},"
              " ylabel={$$P_{\\\\mathrm{d}}$$}, yticklabel style={font=\\\\scriptsize},"
              " ylabel style={font=\\\\footnotesize}}") if k_ % nc == nc - 1 else ""
        lines.append(f"\\\\nextgroupplot[title={{{n_}}}{cb}]")
        # shader=flat : les ombrages lisses (shader=interp, PDF type 4) ne
        # s'impriment pas sur nombre de pilotes d'imprimante.
        lines.append(f"\\\\addplot3[surf, shader=flat mean, mesh/rows={len(idx)}] table {{%")
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                lines.append(f"{theta[i]:.4g} {theta[j]:.4g} {Z[a, b]:.4g}")
        lines.append("};")
    lines += ["\\\\end{groupplot}", "\\\\end{tikzpicture}", ""]
    Path(path).write_text("\\n".join(lines))
    print(f"Saved {path}")

if args.tikz and not args.no_save:
    _write_surf_tikz(here / f"{stem}_pd_angle_surf.tex")
plt.show()
""")

_MC_TYLER_CONV_TEMPLATE = Template("""\
#!/usr/bin/env python
# Auto-generated — edit freely to restyle.
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

$style_dict
parser = argparse.ArgumentParser()
parser.add_argument("--tikz", action="store_true")
parser.add_argument("--no-save", action="store_true")
args = parser.parse_args()

# The dark theme is for reading on screen. Exported to PGFPlots it would paint a
# black background into a manuscript printed on white, so it is applied on the
# viewing path only -- never on the one that writes the .tex.
if not args.tikz:
    import matplotlib as _mpl
    _mpl.rcParams.update(_DARK_STYLE)

# Legends sit outside the axes: inside, the curves run under the entries.
_LEGEND = dict(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)

here = Path(__file__).parent
stem = $stem_repr
title = $title_repr
data = np.load(here / (stem + ".npz"), allow_pickle=True)
iterations = data["iterations"]
deviations = data["deviations_mean"]

fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(iterations, deviations, color="#5ca8d3")
ax.axhline(1e-6, color="#e06b6b", linestyle="--", linewidth=1.2, label=r"$$10^{-6}$$")
ax.set_xlabel("Iteration")
ax.set_ylabel(r"Relative deviation $$\\|\\hat{M}^{(k)}-\\hat{M}^{(k-1)}\\| / \\|\\hat{M}^{(k-1)}\\|$$")
if not args.tikz:
    ax.set_title(title)
ax.legend(**_LEGEND)
fig.tight_layout()
if not args.no_save:
    out = here / (stem + "_convergence.pdf")
    fig.savefig(out); print(f"Saved {out}")
    if args.tikz:
        from hdrlib.core.exporter import save_tikz
        save_tikz(str(here / (stem + "_convergence.tex")),
                  axis_width=r"\\textwidth", axis_height="5cm")
plt.show()
""")

_MC_FLS_PD_SNR_TEMPLATE = Template("""\
#!/usr/bin/env python
# Auto-generated — edit freely to restyle.
# One panel per number N of secondary data, stacked. A detector whose
# estimator is undefined at that N is stored as NaN and simply not drawn.
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

$style_dict
parser = argparse.ArgumentParser()
parser.add_argument("--tikz", action="store_true")
parser.add_argument("--no-save", action="store_true")
args = parser.parse_args()

# Dark theme on screen only, never on the path that writes the .tex.
if not args.tikz:
    import matplotlib as _mpl
    _mpl.rcParams.update(_DARK_STYLE)

here = Path(__file__).parent
stem = $stem_repr
title = $title_repr
data = np.load(here / (stem + ".npz"), allow_pickle=True)
snr_db = data["snr_db"]
Ns = data["n_secondary"].tolist()[::-1]          # large N on top
names = data["detector_names"].tolist()
_STYLE = {"NMF-P5":      dict(color="#6b7280", linestyle=(0, (1, 1))),
          "ANMF-P5-KT":  dict(color="#e0a050", linestyle="-"),
          "ANMF-P5-TYL": dict(color="#e06b6b", linestyle="--"),
          "ANMF-P1-TYL": dict(color="#5ca8d3", linestyle="-.")}

fig, axes = plt.subplots(len(Ns), 1, figsize=(8, 4 * len(Ns)), squeeze=False)
for ax, N in zip(axes[:, 0], Ns):
    for name in names:
        pd = data[f"pd_{name}_N{N}"]
        if np.all(np.isnan(pd)):
            continue
        # label= on the last panel only: matplot2tikz gathers that axis' labels.
        ax.plot(snr_db, pd, label=name if N == Ns[-1] else None, **_STYLE.get(name, {}))
    ax.set_title(f"N = {N}")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("PD"); ax.set_ylim(-0.02, 1.02)
axes[-1, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
if not args.tikz:
    fig.suptitle(title)
fig.tight_layout()
if not args.no_save:
    out = here / (stem + "_pd_snr.pdf")
    fig.savefig(out); print(f"Saved {out}")
    if args.tikz:
        from hdrlib.core.exporter import save_tikz
        save_tikz(str(here / (stem + "_pd_snr.tex")),
                  axis_width=r"\\textwidth", axis_height="5cm", vertical_sep="2cm")
plt.show()
""")
