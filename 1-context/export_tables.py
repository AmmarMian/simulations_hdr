#!/usr/bin/env python
"""Tables (.dat) read by the hand-drawn context figures of the dissertation.

Nothing is simulated here: each function reads the results.npz a run has left and
writes the curves, ellipses and points the figure draws into ``<run>/tables/``.

    uv run python 1-context/export_tables.py results/context_riemann_moyennes/run_39
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def write(path, **columns):
    """Space-separated table; shorter columns are padded with nan."""
    n = max(len(c) for c in columns.values())
    table = np.full((n, len(columns)), np.nan)
    for j, c in enumerate(columns.values()):
        table[:len(c), j] = c
    np.savetxt(path, table, fmt="%.5g", header=" ".join(columns), comments="")


def ellipse(shape, radius=1.0, n=121):
    """Curve {x : x^T shape^{-1} x = radius^2}."""
    t = np.linspace(0, 2 * np.pi, n)
    values, vectors = np.linalg.eigh(shape)
    return radius * vectors @ np.diag(np.sqrt(values)) @ np.stack([np.cos(t), np.sin(t)])


def xy(prefix, points):
    """Columns <prefix>x, <prefix>y from a (2, n) array."""
    return {f"{prefix}x": points[0], f"{prefix}y": points[1]}


def panels(prefix, arrays):
    return {k: v for i, a in enumerate(arrays, 1) for k, v in xy(f"{prefix}{i}", a).items()}


def complex_circularity(z, out):
    write(out / "points.dat", **panels("p", z["samples"].transpose(0, 2, 1)))
    write(out / "courbes.dat", **xy("ref", z["reference"][:, ::4]), **panels("e", z["ellipses"][:, :, ::4]))


def elliptical_examples(z, out):
    write(out / "points.dat", **panels("p", z["samples"].transpose(0, 2, 1)))
    write(out / "courbes.dat", **{k: v for q in range(3)
                                  for k, v in panels("abc"[q], z["contours"][:, q, :, ::3]).items()})


def gaussian_isocontours(z, out):
    write(out / "points.dat", **panels("p", z["samples"].transpose(0, 2, 1)))
    write(out / "courbes.dat", **{k: v for q, proba in enumerate(z["probabilities"])
                                  for k, v in panels("abc"[q], [
                                      ellipse(c, np.sqrt(-2 * np.log(1 - proba))) for c in z["covariances"]]).items()})


def lwf_underregime(z, out):
    write(out / "data.dat", d=z["d_vec"], scm=z["cond_scm_mean"], scm_sd=z["cond_scm_std"],
          lwf=z["cond_lwf_mean"], lwf_sd=z["cond_lwf_std"])


def scm_underregime(z, out):
    write(out / "data.dat", d=z["d_vec"], cond=z["cond_cov_mean"], cond_sd=z["cond_cov_std"])


def scm_grandnombres(z, out):
    write(out / "data.dat", N=z["N_vec"], mean=z["error_mean_mean"], mean_sd=z["error_mean_std"],
          cov=z["error_cov_mean"], cov_sd=z["error_cov_std"])


def riemann_convergence(z, out):
    names = {"pf": "point_fixe", "gr": "gradient_riemannien", "ge": "gradient_euclidien_projete"}
    best = float(z["optimum"])
    write(out / "data.dat", iter=np.arange(max(len(z[f"cost_{n}"]) for n in names.values())),
          **{k: v for s, n in names.items() for k, v in {
              f"{s}_ecart": np.maximum(z[f"cost_{n}"] - best, 1e-14), f"{s}_temps": 1e3 * z[f"time_{n}"]}.items()})


def riemann_frobenius_rao(z, out):
    cols = {"N": z["n_samples"]}
    for s, n in (("scm", "scm"), ("tyler", "Tyler")):
        for e in ("frobenius", "rao"):
            v = z[f"{n}_{e}"]
            cols |= {f"{s}_{e}": v.mean(1), f"{s}_{e}_lo": np.quantile(v, .025, 1), f"{s}_{e}_hi": np.quantile(v, .975, 1)}
    write(out / "data.dat", **cols)


def riemann_gconvexite(z, out):
    write(out / "data.dat", t=z["times"], eucl=z["cost_euclidean"], geo=z["cost_geodesic"])


def riemann_interpolation(z, out):
    names = {"eu": "euclidienne", "ai": "affine_invariante", "le": "log_euclidienne"}
    write(out / "courbes.dat", **{k: v for s, n in names.items()
                                  for k, v in panels(s, [ellipse(m, float(z["radius"])) for m in z[f"path_{n}"]]).items()})
    write(out / "det.dat", t=z["fine_times"], **{s: z[f"det_{n}"] for s, n in names.items()})


def riemann_moyennes(z, out):
    names = {"ari": "arithmetique", "har": "harmonique", "fre": "de_Frechet", "gah": "\\textsc{gah}", "le": "log_euclidienne"}
    r = float(z["radius"])
    write(out / "courbes.dat", **panels("m", [ellipse(m, r) for m in z["cloud"]]),
          **{k: v for s, n in names.items() for k, v in xy(s, ellipse(z[f"mean_{n}"], r)).items()})
    write(out / "det.dat", rang=np.arange(1, len(z["cloud"]) + 1), det=np.sort(np.linalg.det(z["cloud"])))
    write(out / "det_moyennes.dat", **{s: [np.linalg.det(z[f"mean_{n}"])] for s, n in names.items()})


def robust_mestimation(z, out):
    r, names = float(z["radius"]), z["names"]
    write(out / "points.dat", **panels("p", z["samples"].transpose(0, 2, 1)))
    write(out / "courbes.dat", **xy("ref", ellipse(z["shape_true"], r)),
          **{k: v for s in ("scm", "mle", "tyler") for k, v in panels(s, [ellipse(z[f"{s}_{n}"], r) for n in names]).items()})


def example_covariances(z, out):
    d = len(z["identite"])
    i, j = np.meshgrid(np.arange(1, d + 1), np.arange(1, d + 1), indexing="ij")
    write(out / "data.dat", i=i.ravel(), j=j.ravel(), **{k: z[k].ravel() for k in ("identite", "toeplitz", "quelconque")})


if __name__ == "__main__":
    for run in map(Path, sys.argv[1:]):
        out = run / "tables"
        out.mkdir(exist_ok=True)
        globals()[run.parent.name.removeprefix("context_")](np.load(run / "results.npz"), out)
        print(out, *sorted(f.name for f in out.iterdir()))
