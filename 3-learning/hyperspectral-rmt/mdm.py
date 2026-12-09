# Supervised counterpart of main.py: minimum distance to the class mean (MDM)
# on the official WHU-Hi training/test splits.
#
# main.py judges the corrected Fréchet mean downstream of a K-means, which
# brings its own noise: random restarts, a matching step between clusters and
# classes, and classes that a partition never separates whatever the mean. With
# labels, all of that goes away. Each class mean is estimated once from its
# training pixels and every test pixel is given the class of the nearest mean,
# so the score depends on the means and on nothing else.
#
#   scene -> remove the global mean -> PCA to n_features bands (whole scene,
#            no label used) -> 5x5 window -> one covariance per pixel
#         -> one Fréchet mean per class on Train{n}.tif
#         -> nearest mean for every pixel of Test{n}.tif -> OA, AA, kappa
#
# The pipeline is main.py's, through the same prepare_scene. The PCA is fitted
# on every pixel of the scene, test pixels included, but without their labels:
# an unsupervised pre-processing, legitimate in a supervised protocol.
#
# The training set is small on purpose. With n = 25 pixels per class, the
# class mean is a Fréchet mean of 25 matrices each estimated from 25 samples in
# dimension 5 — the regime where the correction is meant to matter. At n = 300
# the effect should fade.
#
# Two protocols, see hdrlib.learning.classification: "method" keeps the whole
# K-means triplet (pixel estimate, mean, distance), "mean" lets only the mean
# vary and compares every test SCM with the plain affine-invariant distance.
#
# float64 and numpy, like main.py; no scikit-learn.

import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from hdrlib.core.devices import device_of, to_device
from hdrlib.core.exporter import save_tikz, write_prov_sidecar
from hdrlib.core.mc import Progress, add_mc_base_args, init_logging, make_mc_parser
from hdrlib.core.plot_style import apply_style
from hdrlib.core.xp import array_namespace
from hdrlib.learning.classification import (
    PROTOCOLS,
    class_distances,
    classification_scores,
    confusion_matrix,
    fit_class_means,
    mdm_predict,
)
from hdrlib.learning.hyperspectral import (
    SCENES,
    crop_labels,
    download_scene,
    prepare_scene,
    read_split,
)


METHODS = ("SCM", "LW", "LW-NL", "RMT")
SCORES = ("OA", "AA", "kappa")


def _list(text, kind=str):
    return [kind(token) for token in str(text).split(",") if token]


def take_rows(points, index):
    """Rows of a device array, selected by a host-side integer index."""
    xp = array_namespace(points)
    return xp.take(points, to_device(index, device_of(points)), axis=0)


def run_scene(scene, args, progress, results, maps):
    """Every training size, method and protocol on one scene."""
    download_scene(scene, args.data_path)
    start = time.perf_counter()
    windows, truth, image_shape, n_classes = prepare_scene(
        scene, args.data_path, args.n_features, args.window_size, 1,
        args.backend,
    )
    print(f"{scene}: {windows.shape[0]} fenêtres, {n_classes} classes "
          f"(préparation {time.perf_counter() - start:.0f}s)", flush=True)
    flat_truth = truth.ravel()

    for n_train in args.n_train:
        train_full, test_full = read_split(scene, args.data_path, n_train)
        # A window must fit inside the scene, so the pixels within half a
        # window of the border have no covariance and drop out of both sets.
        # Counted, because it makes the effective n slightly smaller than the
        # nominal one for the classes that touch the border.
        train = crop_labels(train_full, args.window_size).ravel()
        test = crop_labels(test_full, args.window_size).ravel()
        train_index = np.flatnonzero(train > 0)
        test_index = np.flatnonzero(test > 0)
        dropped = {
            "train": int((train_full > 0).sum() - train_index.size),
            "test": int((test_full > 0).sum() - test_index.size),
        }
        assert np.all(train[train_index] == flat_truth[train_index])
        train_labels = train[train_index]
        test_labels = test[test_index]
        counts = np.bincount(train_labels, minlength=n_classes + 1)[1:]

        train_windows = take_rows(windows, train_index)
        test_windows = take_rows(windows, test_index)

        for method in args.methods:
            tic = time.perf_counter()
            classes, means = fit_class_means(
                train_windows, train_labels, method=method,
                mean_iterations=args.mean_iterations,
            )
            fit_seconds = time.perf_counter() - tic
            for protocol in args.protocols:
                tic = time.perf_counter()
                distances = class_distances(
                    test_windows, means, method=method, protocol=protocol,
                    batch_size=args.batch_size,
                )
                prediction = mdm_predict(distances, classes)
                confusion = confusion_matrix(test_labels, prediction, classes)
                scores, per_class = classification_scores(confusion)
                predict_seconds = time.perf_counter() - tic
                results.append({
                    "scene": scene, "n_train": n_train, "method": method,
                    "protocol": protocol, **scores,
                    "per_class_accuracy": per_class.tolist(),
                    "train_per_class": counts.tolist(),
                    "dropped_border": dropped,
                    "n_test": int(test_index.size),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "confusion": confusion.tolist(),
                })
                if n_train == max(args.n_train) or n_train == min(args.n_train):
                    full = np.zeros(truth.size, dtype=np.uint8)
                    full[test_index] = prediction
                    maps[f"{scene}|{n_train}|{method}|{protocol}"] = \
                        full.reshape(truth.shape)
                print(f"  {scene} n={n_train:3d} {method:6s} {protocol:6s} "
                      f"OA={scores['OA']:.4f} AA={scores['AA']:.4f} "
                      f"kappa={scores['kappa']:.4f} "
                      f"(fit {fit_seconds:.0f}s, predict {predict_seconds:.0f}s)",
                      flush=True)
                # Written after every cell, so a run cut short still leaves a
                # readable table of what it finished.
                with open(os.path.join(args.storage_path, "scores.json"), "w") as handle:
                    json.dump(results, handle, indent=1)
                progress.step()
    maps[f"{scene}|truth"] = truth.astype(np.uint8)


def draw(results, args):
    """OA, AA and kappa against n: one row per scene, one column per score."""
    scenes = args.scenes
    figure, axes = plt.subplots(
        len(scenes), len(SCORES), figsize=(7.0, 2.3 * len(scenes)),
        squeeze=False,
    )
    styles = {"method": "-", "mean": "--"}
    colours = dict(zip(METHODS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for row, scene in enumerate(scenes):
        for column, score in enumerate(SCORES):
            axis = axes[row, column]
            for method in args.methods:
                for protocol in args.protocols:
                    points = sorted(
                        (r["n_train"], r[score]) for r in results
                        if r["scene"] == scene and r["method"] == method
                        and r["protocol"] == protocol
                    )
                    if not points:
                        continue
                    x, y = zip(*points)
                    # Only the first panel is labelled: matplot2tikz emits one
                    # legend entry per labelled artist and per axis.
                    label = (f"{method} ({protocol})"
                             if row == 0 and column == 0 else None)
                    axis.plot(x, y, styles[protocol], marker="o", markersize=3,
                              color=colours.get(method), label=label)
            axis.set_xlabel(r"pixels d'apprentissage par classe $n$")
            axis.set_title(f"{scene} — {score}", fontsize=8)
            axis.grid(True, alpha=0.3)
    axes[0, 0].legend(
        loc="upper left", bbox_to_anchor=(0.0, -0.35),
        ncol=4, frameon=False, fontsize=7,
    )
    figure.tight_layout()
    return figure


def main():
    parser = make_mc_parser(
        "Minimum-distance-to-mean classification of the WHU-Hi scenes on their "
        "official splits, with the plain, shrunk and RMT-corrected Fréchet means."
    )
    add_mc_base_args(parser)
    parser.add_argument(
        "--scenes", type=_list, default=["whuhi-longkou", "whuhi-hanchuan",
                                         "whuhi-honghu"],
        help="Comma-separated scenes with an official split.",
    )
    parser.add_argument("--data_path", type=str, default="data/hyperspectral")
    parser.add_argument(
        "--n_train", type=lambda t: _list(t, int),
        default=[25, 50, 100, 150, 200, 250, 300],
        help="Comma-separated training sizes per class: Train{n}.tif.",
    )
    parser.add_argument("--n_features", type=int, default=5)
    parser.add_argument("--window_size", type=int, default=5)
    parser.add_argument("--mean_iterations", type=int, default=50,
        help="Iteration budget of one Fréchet mean, as in main.py.")
    parser.add_argument("--methods", type=_list, default=list(METHODS))
    parser.add_argument("--protocols", type=_list, default=list(PROTOCOLS),
        help="'method' (the K-means triplet whole) and/or 'mean' (test SCM, "
             "plain distance, only the mean varies).")
    parser.add_argument("--batch_size", type=int, default=100_000,
        help="Test pixels per distance batch.")
    parser.add_argument("--axis_width", type=str, default="0.30\\textwidth")
    parser.add_argument("--axis_height", type=str, default="4.0cm")
    args = parser.parse_args()
    args.storage_path = args.export_path

    init_logging(args.backend)
    if args.show_interactive:
        apply_style()
    os.makedirs(args.storage_path, exist_ok=True)
    for scene in args.scenes:
        if "splits" not in SCENES[scene]:
            parser.error(f"{scene} has no official split")

    results, maps = [], {}
    total = (len(args.scenes) * len(args.n_train) * len(args.methods)
             * len(args.protocols))
    with Progress(args.storage_path, total, description="MDM cells",
                  unit="cells") as progress:
        for scene in args.scenes:
            run_scene(scene, args, progress, results, maps)

    figure = draw(results, args)
    if args.export:
        np.savez_compressed(
            os.path.join(args.storage_path, "maps.npz"),
            **{key.replace("|", "__"): value for key, value in maps.items()},
        )
        figure.savefig(os.path.join(args.storage_path, "mdm.pdf"),
                       bbox_inches="tight")
        save_path = os.path.join(args.storage_path, "mdm.tex")
        save_tikz(save_path, axis_width=args.axis_width,
                  axis_height=args.axis_height)
        write_prov_sidecar(save_path, args)
        print(f"Saved MDM curves in {save_path}")

    if args.show_interactive:
        plt.show()


if __name__ == "__main__":
    main()
