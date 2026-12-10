# Eigenvalue spectra of a hyperspectral scene, to choose n_features.
#
# main.py and mdm.py keep the n_features leading directions of a PCA fitted on
# the whole scene, then compare the covariances of small windows. Five was the
# configuration of the published Indian Pines/Salinas table; nothing says it
# suits the WHU-Hi scenes, which have 270 bands and centimetre resolution.
# This script looks at how the eigenvalues spread, at two levels:
#
#   1. the global covariance, the one the PCA diagonalises;
#   2. the within-window covariance, averaged over every window of side w,
#
#        W_w = (1/P) sum_windows (1/n) sum_k (x_k - m)(x_k - m)^T,  n = w^2,
#
#      which is the population the per-pixel SCMs of the K-means estimate
#      (they are centred on the window's own mean). It is computed exactly,
#      without forming the windows: the first term is a weighted Gram matrix
#      of the pixels, the second the Gram matrix of the box-mean image.
#
# Then, for d = 1..d_max and each w:
#   - the share of the within-window variance that the d global PCs capture,
#     against the share the d best directions of W_w would capture;
#   - the eigenvalues of U_d^T W_w U_d (population, in the reduced space), and
#     the mean sorted eigenvalues of the SCMs of a random subset of windows.
#     The log-spread of the latter over the former is the dispersion added by
#     estimating d x d covariances from n - 1 degrees of freedom; Marchenko-
#     Pastur puts it at (1 + sqrt(c)) / (1 - sqrt(c)) for c = d/(n-1).
#
# float64 numpy, no scikit-learn.

import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from hdrlib.core.exporter import write_prov_sidecar
from hdrlib.core.mc import Progress, add_mc_base_args, make_mc_parser
from hdrlib.learning.hyperspectral import download_scene, read_scene


def _list(text, kind=str):
    return [kind(token) for token in str(text).split(",") if token]


def box_sum(image, window):
    """Sum over every full window x window block; output (H-w+1, W-w+1, ...)."""
    padded = np.zeros((image.shape[0] + 1, image.shape[1] + 1) + image.shape[2:])
    padded[1:, 1:] = image.cumsum(0).cumsum(1)
    return (padded[window:, window:] - padded[:-window, window:]
            - padded[window:, :-window] + padded[:-window, :-window])


def within_window_covariance(cube, window):
    """Exact mean of the window-centred SCMs over all full windows."""
    rows, cols, bands = cube.shape
    n = window * window
    # How many windows contain each pixel: separable, rows times columns.
    valid_r = np.ones(rows - window + 1)
    valid_c = np.ones(cols - window + 1)
    count_r = np.convolve(valid_r, np.ones(window))
    count_c = np.convolve(valid_c, np.ones(window))
    weight = np.outer(count_r, count_c).reshape(-1)
    pixels = cube.reshape(-1, bands)
    second = (pixels * weight[:, None]).T @ pixels / n
    means = box_sum(cube, window).reshape(-1, bands) / n
    n_windows = means.shape[0]
    return (second - means.T @ means) / n_windows


def sample_windows(cube, window, n_samples, rng):
    """Window-centred SCMs of randomly drawn windows, on a reduced cube."""
    rows, cols, dim = cube.shape
    r = rng.integers(0, rows - window + 1, n_samples)
    c = rng.integers(0, cols - window + 1, n_samples)
    offsets = np.arange(window)
    rr = r[:, None, None] + offsets[None, :, None]
    cc = c[:, None, None] + offsets[None, None, :]
    blocks = cube[rr, cc].reshape(n_samples, window * window, dim)
    blocks = blocks - blocks.mean(axis=1, keepdims=True)
    return np.einsum("snd,sne->sde", blocks, blocks) / (window * window)


def analyse(scene, args, rng, progress):
    download_scene(scene, args.data_path)
    cube, labels, _ = read_scene(scene, args.data_path)
    cube = cube - cube.mean(axis=(0, 1), keepdims=True)
    cube = cube / cube.std()
    rows, cols, bands = cube.shape
    pixels = cube.reshape(-1, bands)

    global_cov = pixels.T @ pixels / pixels.shape[0]
    g_val, g_vec = np.linalg.eigh(global_cov)
    g_val, g_vec = g_val[::-1], g_vec[:, ::-1]
    total = g_val.sum()
    cumulative = np.cumsum(g_val) / total
    out = {
        "scene": scene, "shape": [rows, cols, bands],
        "global_eigenvalues": g_val.tolist(),
        "global_cumulative": cumulative.tolist(),
        "global_components_for": {
            str(q): int(np.searchsorted(cumulative, q) + 1)
            for q in (0.9, 0.95, 0.99, 0.995, 0.999)
        },
        "windows": {},
    }
    d_max = args.d_max
    reduced = (pixels @ g_vec[:, :d_max]).reshape(rows, cols, d_max)

    for window in args.window_sizes:
        n = window * window
        within = within_window_covariance(cube, window)
        w_val, w_vec = np.linalg.eigh(within)
        w_val = w_val[::-1]
        w_total = w_val.sum()
        entry = {
            "n": n,
            "within_eigenvalues": w_val.tolist(),
            "within_cumulative": (np.cumsum(w_val) / w_total).tolist(),
            "within_trace_over_global": float(w_total / total),
            "per_d": [],
        }
        scms = sample_windows(reduced, window, args.n_windows, rng)
        for d in range(1, d_max + 1):
            projected = g_vec[:, :d].T @ within @ g_vec[:, :d]
            pop = np.linalg.eigvalsh(projected)[::-1]
            row = {
                "d": d,
                "c": d / (n - 1),
                "captured_by_global_pca": float(np.trace(projected) / w_total),
                "captured_by_best_d": float(w_val[:d].sum() / w_total),
                "population_eigenvalues": pop.tolist(),
                "population_log10_spread": float(np.log10(pop[0] / pop[-1])),
            }
            if d < n - 1:
                local = np.linalg.eigvalsh(scms[:, :d, :d])[:, ::-1]
                c = d / (n - 1)
                row["scm_mean_eigenvalues"] = local.mean(axis=0).tolist()
                row["scm_median_log10_spread"] = float(
                    np.median(np.log10(local[:, 0] / local[:, -1])))
                row["mp_log10_spread_white"] = float(
                    np.log10((1 + np.sqrt(c)) ** 2 / (1 - np.sqrt(c)) ** 2))
            entry["per_d"].append(row)
        out["windows"][str(window)] = entry
        progress.step()
        print(f"{scene} w={window}: within/global trace "
              f"{entry['within_trace_over_global']:.3f}", flush=True)
    return out


def draw(results, window_sizes):
    fig, axes = plt.subplots(2, len(results), figsize=(4 * len(results), 7),
                             squeeze=False)
    for col, res in enumerate(results):
        ax = axes[0, col]
        g = np.asarray(res["global_eigenvalues"])
        ax.semilogy(np.arange(1, 41), g[:40] / g[0], "k-", label="globale")
        for w in window_sizes:
            v = np.asarray(res["windows"][str(w)]["within_eigenvalues"])
            ax.semilogy(np.arange(1, 41), v[:40] / v[0], label=f"intra {w}x{w}")
        ax.set_title(res["scene"].replace("whuhi-", ""))
        ax.set_xlabel("rang")
        if col == 0:
            ax.set_ylabel(r"$\lambda_k / \lambda_1$")
            ax.legend(fontsize=7)
        ax = axes[1, col]
        for w in window_sizes:
            per_d = res["windows"][str(w)]["per_d"]
            d = [r["d"] for r in per_d]
            ax.plot(d, [r["captured_by_global_pca"] for r in per_d],
                    label=f"ACP globale, {w}x{w}")
        per_d = res["windows"][str(window_sizes[0])]["per_d"]
        ax.plot(d, [r["captured_by_best_d"] for r in per_d], "k--",
                label=f"optimum, {window_sizes[0]}x{window_sizes[0]}")
        ax.set_xlabel("d")
        if col == 0:
            ax.set_ylabel("part de la variance intra-fenêtre")
            ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def main():
    parser = make_mc_parser(
        "Eigenvalue spectra of hyperspectral scenes, global and within-window, "
        "to choose the number of principal components."
    )
    add_mc_base_args(parser)
    parser.add_argument("--scenes", type=_list,
                        default=["whuhi-longkou", "whuhi-hanchuan",
                                 "whuhi-honghu", "salinas"])
    parser.add_argument("--data_path", type=str, default="data/hyperspectral")
    parser.add_argument("--window_sizes", type=lambda t: _list(t, int),
                        default=[3, 5, 7, 9, 11])
    parser.add_argument("--d_max", type=int, default=20)
    parser.add_argument("--n_windows", type=int, default=20000,
                        help="Random windows whose SCM spread is measured.")
    args = parser.parse_args()
    args.storage_path = args.export_path
    os.makedirs(args.storage_path, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    results = []
    start = time.perf_counter()
    with Progress(args.storage_path, len(args.scenes) * len(args.window_sizes),
                  description="spectra", unit="windows") as progress:
        for scene in args.scenes:
            results.append(analyse(scene, args, rng, progress))
            with open(os.path.join(args.storage_path, "spectrum.json"), "w") as f:
                json.dump(results, f)
    print(f"done in {time.perf_counter() - start:.0f} s")
    if args.export:
        fig = draw(results, args.window_sizes)
        path = os.path.join(args.storage_path, "spectrum.pdf")
        fig.savefig(path, bbox_inches="tight")
        write_prov_sidecar(os.path.join(args.storage_path, "spectrum.tex"), args)


if __name__ == "__main__":
    main()
