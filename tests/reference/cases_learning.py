"""Reference cases for ``hdrlib.learning`` (rmt, clustering, hyperspectral).

Real-valued throughout: the RMT estimators and the K-means work on real
symmetric matrices. Many entry points call ``require_double`` and are expected
to refuse float32 backends (torch-mps); the refusal is part of the record.
"""

import numpy as np

from hdrlib.learning.clustering import (
    clustering_accuracy,
    match_labels,
    mean_iou,
    reference_mean_iou,
    riemannian_kmeans,
    spd_kmeans,
    squared_fisher_distance,
)
from hdrlib.learning.hyperspectral import (
    covariance_per_pixel,
    crop_labels,
    pca_image,
    remove_global_mean,
    sliding_window_vectorize,
    unvectorize_labels,
)
from hdrlib.learning.rmt import (
    analytical_shrinkage,
    frechet_mean_cholesky,
    ledoit_wolf_linear,
    oas,
    rmt_corrected_squared_distance,
    rmt_frechet_mean,
    scm,
)
from tests.reference.harness import case, hpd, put, rng

# ── helpers ───────────────────────────────────────────────────────────────────


def _data(seed, k, n, p):
    """Real Gaussian data (k, n, p) with a non-trivial covariance."""
    g = rng(seed)
    mix = np.linalg.cholesky(hpd(seed + 100, p, complex_=False))
    return g.standard_normal((k, n, p)) @ mix.T


def _two_populations(seed=0, n_per=12, n=20, p=4):
    g = rng(seed)
    stretch = np.diag(np.linspace(1.0, 5.0, p))
    w = np.concatenate(
        [g.standard_normal((n_per, n, p)), g.standard_normal((n_per, n, p)) @ stretch]
    )
    truth = np.repeat([0, 1], n_per)
    order = g.permutation(2 * n_per)
    return w[order], truth[order]


# ── rmt ───────────────────────────────────────────────────────────────────────

# The two Frechet-mean descents stop on a tolerance of the step size, and their
# step history (info/error, even the number of iterations) is a quantity of the
# order of 1e-8 that float64 rounding noise moves by a few 1e-9: array-api-strict
# computes its einsums with the standard fallback, whose reduction order differs
# from numpy's, which is enough. The first ~10 steps agree to tolerance; the
# means agree to ~1e-7 (the descent is only converged to `tol`), looser than the
# 1e-8 bar. Same exclusion, same reason, as core minimize_tyler.euclidean.
_NOT_STRICT = ("numpy", "torch-cpu", "torch-mps", "torch-cuda", "cupy", "jax-cpu", "jax-cuda")


@case("learning.rmt.scm")
def _(backend):
    return {"cov": scm(put(_data(0, 3, 30, 5), backend))}


for _tag, _n, _p in (("n_lt_p", 8, 12), ("n_gt_p", 40, 6)):

    @case(f"learning.rmt.ledoit_wolf_linear.{_tag}")
    def _(backend, _n=_n, _p=_p):
        return {"cov": ledoit_wolf_linear(put(_data(1, 3, _n, _p), backend))}

    @case(f"learning.rmt.oas.{_tag}")
    def _(backend, _n=_n, _p=_p):
        return {"cov": oas(put(_data(2, 3, _n, _p), backend))}



# analytical_shrinkage is only valid for n_features <= n_samples (see its docstring).
@case("learning.rmt.analytical_shrinkage.n_gt_p")
def _(backend):
    return {"cov": analytical_shrinkage(put(_data(3, 3, 40, 6), backend))}


@case("learning.rmt.analytical_shrinkage.n_close_p")
def _(backend):
    return {"cov": analytical_shrinkage(put(_data(3, 3, 14, 12), backend))}


@case("learning.rmt.analytical_shrinkage.shrink")
def _(backend):
    X = put(_data(3, 2, 30, 8), backend)
    return {"cov": analytical_shrinkage(X, shrink=4)}


@case("learning.rmt.frechet_mean_cholesky", backends=_NOT_STRICT)
def _(backend):
    C = put(hpd(4, 5, (6,), complex_=False), backend)
    mean, info = frechet_mean_cholesky(C, max_iterations=30)
    return {"mean": mean, "info": info}


@case("learning.rmt.frechet_mean_cholesky.init", backends=_NOT_STRICT)
def _(backend):
    C = put(hpd(4, 5, (6,), complex_=False), backend)
    init = put(hpd(5, 5, complex_=False), backend)
    mean, info = frechet_mean_cholesky(
        C, init=init, max_iterations=30, tol=1e-6
    )
    return {"mean": mean, "info": info}


@case("learning.rmt.rmt_frechet_mean.n_gt_p", backends=_NOT_STRICT)
def _(backend):
    X = put(_data(6, 5, 60, 4), backend)
    mean, info = rmt_frechet_mean(X, max_iterations=30)
    return {"mean": mean, "info": info}


@case("learning.rmt.rmt_frechet_mean.n_lt_p", backends=_NOT_STRICT)
def _(backend):
    X = put(_data(7, 5, 12, 6), backend)
    mean, info = rmt_frechet_mean(X, max_iterations=30)
    return {"mean": mean, "info": info}


@case("learning.rmt.rmt_frechet_mean.n_dof_init", backends=_NOT_STRICT)
def _(backend):
    X = put(_data(8, 4, 30, 4), backend)
    init = put(hpd(9, 4, complex_=False), backend)
    mean, info = rmt_frechet_mean(
        X, n_dof=25, init=init, max_iterations=20, tol=1e-8
    )
    return {"mean": mean, "info": info}


@case("learning.rmt.rmt_corrected_squared_distance")
def _(backend):
    C = hpd(10, 5, (8,), complex_=False)
    d = rmt_corrected_squared_distance(
        put(C[0], backend), put(C[1:], backend), 40
    )
    return {"dist": d}


@case("learning.rmt.rmt_corrected_squared_distance.small_n")
def _(backend):
    C = hpd(11, 6, (6,), complex_=False)
    d = rmt_corrected_squared_distance(
        put(C[0], backend), put(C[1:], backend), 20
    )
    return {"dist": d}


# ── clustering ────────────────────────────────────────────────────────────────


@case("learning.clustering.squared_fisher_distance")
def _(backend):
    C = hpd(12, 5, (7,), complex_=False)
    return {"dist": squared_fisher_distance(put(C[0], backend), put(C[1:], backend))}


@case("learning.clustering.squared_fisher_distance.batched")
def _(backend):
    C = hpd(13, 4, (3, 5), complex_=False)
    ref = hpd(14, 4, complex_=False)
    return {"dist": squared_fisher_distance(put(ref, backend), put(C, backend))}


for _k in (2, 3):
    for _method in ("SCM", "RMT"):

        @case(f"learning.clustering.riemannian_kmeans.{_method.lower()}.k{_k}")
        def _(backend, _k=_k, _method=_method):
            w, _ = _two_populations(15)
            labels, inertia, hist = riemannian_kmeans(
                put(w, backend),
                _k,
                method=_method,
                n_init=2,
                max_iter=5,
                mean_iterations=5,
                seed=0,
            )
            return {
                "labels": np.asarray(labels).astype(int),
                "inertia": inertia,
                "n_hist": len(hist),
            }


@case("learning.clustering.riemannian_kmeans.no_revive")
def _(backend):
    w, _ = _two_populations(15)
    labels, inertia, hist = riemannian_kmeans(
        put(w, backend), 2, method="SCM", n_init=1, max_iter=5,
        mean_iterations=5, revive_empty=False, seed=3,
    )
    return {"labels": np.asarray(labels).astype(int), "inertia": inertia, "n_hist": len(hist)}


def _spd_pops(seed=16):
    w, truth = _two_populations(seed)
    return np.swapaxes(w, -1, -2) @ w / w.shape[-2]


for _metric in ("riemann", "euclid", "logeuclid"):
    for _k in (2, 3):

        @case(f"learning.clustering.spd_kmeans.{_metric}.k{_k}")
        def _(backend, _metric=_metric, _k=_k):
            C = put(_spd_pops(), backend)
            labels, inertia, hist = spd_kmeans(
                C, _k, metric=_metric, n_init=2, max_iter=10,
                mean_iterations=5, seed=0,
            )
            return {
                "labels": np.asarray(labels).astype(int),
                "inertia": inertia,
                "n_hist": len(hist),
            }


@case("learning.clustering.match_labels")
def _(backend):
    g = rng(17)
    truth = g.integers(0, 3, 60)
    perm = np.array([2, 0, 1])
    pred = perm[truth].copy()
    pred[g.choice(60, 6, replace=False)] = g.integers(0, 3, 6)
    return {"matched": match_labels(pred, truth)}


@case("learning.clustering.match_labels.unlabelled")
def _(backend):
    g = rng(18)
    truth = g.integers(0, 4, 50)  # 0 acts as unlabelled
    pred = g.integers(0, 3, 50)
    return {
        "matched_true": match_labels(pred, truth, match_unlabelled=True),
        "matched_false": match_labels(pred, truth, match_unlabelled=False),
    }


def _pred_truth(seed=19):
    g = rng(seed)
    truth = g.integers(0, 4, 80)
    pred = truth.copy()
    pred[g.choice(80, 15, replace=False)] = g.integers(0, 4, 15)
    return pred, truth


@case("learning.clustering.clustering_accuracy")
def _(backend):
    pred, truth = _pred_truth()
    return {"acc": clustering_accuracy(pred, truth)}


@case("learning.clustering.mean_iou")
def _(backend):
    pred, truth = _pred_truth()
    per_class, miou = mean_iou(pred, truth)
    return {"per_class": per_class, "miou": miou}


@case("learning.clustering.reference_mean_iou")
def _(backend):
    pred, truth = _pred_truth()
    return {"miou": reference_mean_iou(pred, truth)}


# ── hyperspectral ─────────────────────────────────────────────────────────────


def _cube(seed=20, r=9, c=11, b=6):
    return rng(seed).standard_normal((r, c, b)) + np.linspace(0, 2, b)


@case("learning.hyperspectral.remove_global_mean")
def _(backend):
    return {"cube": remove_global_mean(put(_cube(), backend))}


@case("learning.hyperspectral.pca_image")
def _(backend):
    return {"cube": pca_image(put(_cube(), backend), 3)}


@case("learning.hyperspectral.pca_image.passthrough")
def _(backend):
    return {"cube": pca_image(put(_cube(), backend), 6)}


for _w, _s in ((3, 1), (3, 2), (5, 1)):

    @case(f"learning.hyperspectral.sliding_window_vectorize.w{_w}s{_s}")
    def _(backend, _w=_w, _s=_s):
        return {"windows": sliding_window_vectorize(put(_cube(), backend), _w, _s)}


@case("learning.hyperspectral.unvectorize_labels")
def _(backend):
    labels = np.arange(7 * 9)
    return {
        "s1": unvectorize_labels(labels, 9, 11, 3, 1),
        "s2": unvectorize_labels(np.arange(4 * 5), 9, 11, 3, 2),
    }


@case("learning.hyperspectral.crop_labels")
def _(backend):
    gt = rng(21).integers(0, 4, (9, 11))
    return {"s1": crop_labels(gt, 3, 1), "s2": crop_labels(gt, 3, 2), "w5": crop_labels(gt, 5)}


@case("learning.hyperspectral.covariance_per_pixel")
def _(backend):
    w = sliding_window_vectorize(put(_cube(), backend), 3, 1)
    return {"cov": covariance_per_pixel(w)}
