#!/usr/bin/env python
"""Tables (.dat) read by the Marchenko-Pastur and Frechet MSE figures of the dissertation.

Nothing is simulated here: the results.npz of the run is reduced to the curves drawn,
written into ``<run>/tables/``.

    uv run python 3-learning/export_tables.py results/learning_frechet_mse/run_43
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def write(path, **columns):
    np.savetxt(path, np.column_stack(list(columns.values())), fmt="%.5g", header=" ".join(columns), comments="")


def marchenko_pastur(z, out):
    """Histogram of the eigenvalues (left edges, last row closes it) and limiting density."""
    spec = importlib.util.spec_from_file_location("mp", HERE / "marchenko_pastur" / "main.py")
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    for i in range(len(z["ratios"])):
        ratio = float(z[f"ratio_c{i}"])
        lower, upper = (1 - ratio**.5) ** 2, (1 + ratio**.5) ** 2
        density, edges = np.histogram(z[f"eigenvalues_c{i}"], bins=50, range=(.9 * lower, 1.03 * upper), density=True)
        write(out / f"histo{i + 1}.dat", x=edges, h=np.append(density, 0))
        # Quadratic spacing at both ends, where the density is steep.
        x = lower + (upper - lower) * np.sin(np.linspace(0, np.pi / 2, 161)) ** 2
        x = np.clip(x, max(lower, 1e-3), upper)
        write(out / f"densite{i + 1}.dat", x=x, f=mp.marchenko_pastur_density(x, ratio)[0])


def frechet_mse(z, out):
    """Mean squared error in dB, and the 2.5 % and 97.5 % quantiles of the squared error."""
    for prefix, axis, name in (("samples", "n_samples", "N"), ("matrices", "n_matrices", "K")):
        columns = {name: z[axis]}
        for m in ("SCM", "LW", "OAS", "LW-NL", "RMT"):
            e, s = z[f"{prefix}_{m}"], m.lower().replace("-", "")
            lo, hi = np.quantile(e, (.025, .975), axis=1)
            columns |= {s: 10 * np.log10(e.mean(axis=1)), f"{s}_lo": 10 * np.log10(lo), f"{s}_hi": 10 * np.log10(hi)}
        write(out / f"{prefix}.dat", **columns)


if __name__ == "__main__":
    for run in map(Path, sys.argv[1:]):
        out = run / "tables"
        out.mkdir(exist_ok=True)
        globals()[run.parent.name.removeprefix("learning_")](np.load(run / "results.npz"), out)
        print(out, *sorted(f.name for f in out.iterdir()))
