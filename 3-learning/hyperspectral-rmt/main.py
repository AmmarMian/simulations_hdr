# Does the correction survive downstream? Segmenting a hyperspectral scene.
#
# The eqm figure of the same chapter measures an *internal* criterion: how far
# the estimated Fréchet mean is from the true one. But the thesis of
# ch:learning is that the criterion has left the model — so the estimate has to
# be judged on the task, not on itself. That is what this experiment does.
#
# The pipeline is the standard one for covariance-based segmentation:
#
#   scene -> remove the global mean -> PCA to n_features bands
#         -> sliding window -> one covariance per pixel
#         -> Riemannian K-means -> compare to the ground truth
#
# and it is where the dimensional regime becomes concrete. A 5x5 window on 5
# principal components gives 25 samples for 5 variables: c = 0.2, and every
# pixel's covariance is estimated from a handful of neighbours. Exactly the
# regime of subsec:learning-rmt, and exactly the regime the second panel of the
# eqm figure describes — many matrices, each badly estimated.
#
# Four methods, differing only in what the centroids minimise: the plain
# Fréchet mean of the SCMs, of the linearly shrunk covariances, of the
# non-linearly shrunk ones, and the corrected mean. Two scores, because they
# disagree informatively: accuracy is dominated by the large classes, mIoU is
# not.
#
# Backend-free, float64 (see hdrlib.core.xp.require_double), and no
# scikit-learn: the pipeline must be able to run on a GPU backend.

import json
import logging
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from hdrlib.learning.clustering import (
    clustering_accuracy,
    match_labels,
    reference_mean_iou,
    mean_iou,
    riemannian_kmeans,
)
from hdrlib.core.exporter import write_prov_sidecar
from hdrlib.learning.hyperspectral import (
    download_scene,
    prepare_scene,
    unvectorize_labels,
)
from hdrlib.core.mc import Progress, add_mc_base_args, make_mc_parser
from hdrlib.core.plot_style import apply_style


METHODS = ("SCM", "LW", "LW-NL", "RMT")


_CELL_CONTEXT = None


def _fit_cell(context, seed, method):
    """One K-means fit and its scores: the unit of work, serial or parallel."""
    windows, truth, image_shape, n_classes, args = context
    start = time.perf_counter()
    labels, inertia, histories = riemannian_kmeans(
        windows, n_classes, method=method, n_init=args.n_init,
        max_iter=args.max_iter, mean_iterations=args.mean_iterations,
        revive_empty=args.revive_empty, init=args.init, tol=args.tol,
        n_dof=windows.shape[1] - 1 if args.center_windows else None,
        seed=seed, verbose=True,
    )
    segmented = unvectorize_labels(
        labels, *image_shape, args.window_size, args.stride
    )
    matched = match_labels(segmented, truth)
    accuracy = clustering_accuracy(matched, truth)
    ious, miou = mean_iou(matched, truth)
    miou_reference = reference_mean_iou(matched, truth)
    elapsed = time.perf_counter() - start
    row = {
        "seed": seed, "method": method,
        "accuracy": accuracy, "mIoU": miou,
        "mIoU_reference": miou_reference,
        "inertia": inertia, "seconds": elapsed,
        "worst_moved": max(h["moved"] for h in histories),
        "n_clusters_final": [h["n_clusters"] for h in histories],
    }
    return row, matched, histories


def _fit_cell_star(cell):
    return _fit_cell(_CELL_CONTEXT, *cell)



def main():
    parser = make_mc_parser(
        "Riemannian K-means segmentation of a hyperspectral scene, with and "
        "without the random-matrix-theory correction."
    )
    add_mc_base_args(parser)
    parser.add_argument(
        "--scene", type=str, default="salinas",
        help="Scene to segment: indianpines, salinas, whuhi-longkou, whuhi-hanchuan or whuhi-honghu.",
    )
    parser.add_argument(
        "--data_path", type=str, default="data/hyperspectral",
        help="Where the .mat files live; downloaded there if missing.",
    )
    parser.add_argument(
        "--n_features", type=int, default=5,
        help="Principal components kept. Five is the configuration of the "
             "published table, and a handful of directions represent these "
             "scenes well.",
    )
    parser.add_argument(
        "--window_size", type=int, default=5,
        help="Side of the square neighbourhood, odd. With n_features=5 this "
             "gives 25 samples for 5 variables, c = 0.2.",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Step between two windows. One segments every pixel; a larger "
             "value trades resolution for time, and the caption must say so.",
    )
    parser.add_argument(
        "--n_init", type=int, default=5,
        help="Restarts of the K-means; the one of least inertia is kept.",
    )
    parser.add_argument(
        "--max_iter", type=int, default=30,
        help="Assignment/re-estimation rounds per restart.",
    )
    parser.add_argument(
        "--mean_iterations", type=int, default=50,
        help="Iteration budget of one Fréchet mean.",
    )
    parser.add_argument(
        "--no-revive-empty", action="store_false", dest="revive_empty",
        help="Do not give a point back to a cluster that empties mid-run. This "
             "is what the reference implementation does; an emptied cluster "
             "then stops the run rather than being repaired.",
    )
    parser.add_argument(
        "--init", type=str, default="labels", choices=["labels", "points"],
        help="Start each restart from a random partition (labels) or from the "
             "covariances of n_clusters random pixels (points, pyriemann's "
             "Kmeans and the published baselines).",
    )
    parser.add_argument(
        "--tol", type=float, default=1e-3,
        help="Stop a restart when fewer than this fraction of points move. "
             "pyriemann's Kmeans, as the published baselines called it, used 1e-6.",
    )
    parser.add_argument(
        "--center-windows", action="store_true", dest="center_windows",
        help="Subtract each window's own mean before estimating its covariance, "
             "as pyriemann's scm and lwf estimators do by default (the published "
             "baselines); the published corrected method did not.",
    )
    parser.add_argument(
        "--seeds", type=str, nargs="+", default=None,
        help="Repeat the whole comparison on several starting partitions and "
             "report the mean and spread across them; defaults to the single "
             "--seed. Accepts either form: '--seeds 42 123 456' or "
             "'--seeds 42,123,456'. The comma form is the one to use through "
             "qanat, which passes only the first token of a multi-value "
             "argument and turns the rest into positionals.",
    )
    parser.add_argument(
        "--methods", type=str, nargs="+", default=list(METHODS),
        help="Subset of the four methods to run. Accepts '--methods SCM LW' or "
             "'--methods SCM,LW'; the comma form is the one to use through "
             "qanat, as for --seeds.",
    )
    parser.add_argument(
        "--figure_width", type=str, default="0.23\\textwidth",
        help="Width of one map in the exported figure.",
    )
    args = parser.parse_args()
    args.methods = [m for token in args.methods for m in token.split(",") if m]
    unknown = sorted(set(args.methods) - set(METHODS))
    if unknown:
        parser.error(f"unknown method(s) {unknown}; known: {list(METHODS)}")
    args.storage_path = args.export_path

    # Not init_logging: its GPU disclaimer is written for the Monte-Carlo
    # experiments, whose batched path walks T checkpoints sequentially. Nothing
    # here is a Monte-Carlo trial, so the warning would be misleading.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.show_interactive:
        apply_style()
    os.makedirs(args.storage_path, exist_ok=True)

    download_scene(args.scene, args.data_path)
    windows, truth, image_shape, n_classes = prepare_scene(
        args.scene, args.data_path, args.n_features, args.window_size,
        args.stride, args.backend, center_windows=args.center_windows,
    )
    concentration = args.n_features / args.window_size**2
    print(f"{args.scene}: {windows.shape[0]} fenêtres de "
          f"{windows.shape[1]} échantillons en dimension {windows.shape[2]}, "
          f"c = {concentration:.2f}, {n_classes} classes", flush=True)

    seeds = (
        [int(value) for token in args.seeds for value in token.split(",") if value]
        if args.seeds else [args.seed]
    )
    # One step per estimator per seed, which is the coarsest unit that still
    # moves often enough to be worth watching: the corrected method alone takes
    # a quarter of an hour on Salinas.
    progress = Progress(
        args.storage_path, len(seeds) * len(args.methods),
        description="Estimators x seeds", unit="fits",
    )
    maps, scores, per_seed = {}, {}, []
    cells = [(seed, method) for seed in seeds for method in args.methods]
    workers = args.n_workers or 1
    if workers > 1 and args.backend != "numpy":
        logging.warning("--n-workers ignored on %s: worker processes are "
                        "forked, which a GPU context does not survive",
                        args.backend)
        workers = 1
    if workers > 1:
        # Every (seed, method) cell is independent and seeded on its own, so
        # running them in forked processes changes the order of completion and
        # nothing else. The windows are handed over by fork, not pickled. The
        # corrected method is about three times slower than the others: its
        # cells go first, so that the pool does not end on a lone RMT fit.
        import multiprocessing
        global _CELL_CONTEXT
        _CELL_CONTEXT = (windows, truth, image_shape, n_classes, args)
        cells.sort(key=lambda cell: cell[1] != "RMT")
        pool = multiprocessing.get_context("fork").Pool(min(workers, len(cells)))
        outcomes = pool.imap_unordered(_fit_cell_star, cells)
    else:
        context = (windows, truth, image_shape, n_classes, args)
        outcomes = (_fit_cell(context, seed, method) for seed, method in cells)

    for row, matched, histories in outcomes:
        seed, method = row["seed"], row["method"]
        per_seed.append(row)
        # The maps and the figure show the first seed; the table below is what
        # carries the comparison when there is more than one.
        if seed == seeds[0]:
            maps[method] = matched
            scores[method] = {
                "accuracy": row["accuracy"], "mIoU": row["mIoU"],
                "mIoU_reference": row["mIoU_reference"],
                "inertia": row["inertia"], "seconds": row["seconds"],
                "restarts": histories,
                "worst_moved": row["worst_moved"],
            }
        # Written after every cell so a run killed part way still leaves a
        # readable table of what it did finish.
        with open(os.path.join(args.storage_path, "seeds.json"), "w") as handle:
            json.dump(per_seed, handle, indent=2)
        progress.step()
        print(f"seed {seed} {method:6s} acc={row['accuracy']:.3f}  "
              f"mIoU={row['mIoU']:.3f}  ({row['seconds']:.0f}s, worst restart "
              f"left {row['worst_moved']:.2%} moving)", flush=True)
    if workers > 1:
        pool.close()
        pool.join()
    # Completion order is not the cell order in parallel; sort so that the
    # files read the same whichever path produced them.
    order = {method: k for k, method in enumerate(args.methods)}
    per_seed.sort(key=lambda r: (seeds.index(r["seed"]), order[r["method"]]))
    with open(os.path.join(args.storage_path, "seeds.json"), "w") as handle:
        json.dump(per_seed, handle, indent=2)

    if len(seeds) > 1:
        # Mean and spread over the seeds, and how often each method actually
        # came first: a mean can hide the difference between a method that wins
        # narrowly every time and one that wins once by a lot.
        summary = {}
        print(f"\n{'method':7s} {'accuracy':>18s} {'mIoU':>18s}   wins", flush=True)
        for method in args.methods:
            rows = [r for r in per_seed if r["method"] == method]
            acc = [r["accuracy"] for r in rows]
            iou = [r["mIoU"] for r in rows]
            wins = sum(
                max((r for r in per_seed if r["seed"] == s),
                    key=lambda r: r["accuracy"])["method"] == method
                for s in seeds
            )
            summary[method] = {
                "accuracy_mean": float(np.mean(acc)),
                "accuracy_std": float(np.std(acc, ddof=1)) if len(acc) > 1 else 0.0,
                "mIoU_mean": float(np.mean(iou)),
                "mIoU_std": float(np.std(iou, ddof=1)) if len(iou) > 1 else 0.0,
                "wins": wins, "n_seeds": len(rows),
            }
            entry = summary[method]
            print(f"{method:7s} {entry['accuracy_mean']:8.4f} ± "
                  f"{entry['accuracy_std']:.4f} {entry['mIoU_mean']:8.4f} ± "
                  f"{entry['mIoU_std']:.4f}   {wins}/{len(seeds)}", flush=True)
        with open(os.path.join(args.storage_path, "summary.json"), "w") as handle:
            json.dump({"scene": args.scene, "seeds": seeds,
                       "per_seed": per_seed, "summary": summary},
                      handle, indent=2)

    # ── the figure: ground truth, then one map per method ────────────────
    panels = ["vérité terrain"] + list(args.methods)
    figure, axes = plt.subplots(
        1, len(panels), figsize=(2.0 * len(panels), 2.4)
    )
    axes = np.atleast_1d(axes)
    # A discrete colormap: these are class labels, not a continuous field, so a
    # perceptual gradient would suggest an order between crops that has none.
    colormap = plt.get_cmap("tab20", n_classes + 1)
    for axis, panel in zip(axes, panels):
        image = truth if panel == "vérité terrain" else maps[panel]
        axis.imshow(image, cmap=colormap, vmin=0, vmax=n_classes,
                    interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        if panel == "vérité terrain":
            axis.set_title(panel, fontsize=8)
        else:
            axis.set_title(
                f"{panel}\\n{scores[panel]['accuracy']:.3f} / "
                f"{scores[panel]['mIoU']:.3f}",
                fontsize=8,
            )
    figure.tight_layout()

    if args.export:
        np.savez(
            os.path.join(args.storage_path, "results.npz"),
            scene=args.scene, seed=args.seed, n_features=args.n_features,
            window_size=args.window_size, stride=args.stride,
            n_init=args.n_init, max_iter=args.max_iter,
            n_classes=n_classes, concentration=concentration,
            truth=truth, **{f"map_{m}": maps[m] for m in args.methods},
        )
        with open(os.path.join(args.storage_path, "scores.json"), "w") as handle:
            json.dump(scores, handle, indent=2)
        # Saved as an image rather than PGFPlots: these are label maps, and a
        # PGFPlots export of a few hundred thousand coloured cells would be
        # unusable both to compile and to open.
        save_path = os.path.join(args.storage_path, "segmentation.pdf")
        figure.savefig(save_path, bbox_inches="tight", dpi=300)
        write_prov_sidecar(save_path, args)
        print(f"Saved segmentation maps in {save_path}")

    progress.done()

    if args.show_interactive:
        plt.show()


if __name__ == "__main__":
    main()
