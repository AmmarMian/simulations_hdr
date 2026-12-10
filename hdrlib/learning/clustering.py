# Riemannian K-means on the cone, with and without the RMT correction.
#
# The two algorithms differ by one thing only: the distance whose sum of
# squares the centroids minimise. Everything else — the alternation between
# assignment and re-estimation, the restarts, the choice of the best one by
# inertia — is common, and is written once here so that a comparison between
# them measures the correction and not the optimiser.
#
# That single difference is the whole point of the comparison: the shrinkage
# baselines regularise every covariance *before* averaging, while the
# corrected version leaves the covariances alone and corrects the distance
# the average minimises.
#
# No scikit-learn anywhere, here or in rmt.py: it is numpy-only, and one import
# would pin the whole pipeline to the CPU. The shrinkage estimators are written
# out by hand for the same reason. scipy appears twice, and only for host-side
# work that never touches the data on the device: reading a .mat file, and a
# 16x16 assignment problem on the label numbering.

from typing import Optional, Tuple

import numpy as np

from ..core.devices import device_of, to_device, to_numpy, uniform
from ..core.manifolds import logm_psd, sqrtm_invsqrtm_psd
from ..core.xp import (
    array_namespace,
    batched_eigh,
    batched_inv,
    device,
    einsum,
    require_double,
    to_scalar,
)
from .rmt import (
    analytical_shrinkage,
    frechet_mean_cholesky,
    ledoit_wolf_linear,
    rmt_corrected_squared_distance,
    rmt_frechet_mean,
    scm,
)


__all__ = [
    "squared_fisher_distance",
    "riemannian_kmeans",
    "SPD_METRICS",
    "spd_kmeans",
    "match_labels",
    "clustering_accuracy",
    "mean_iou",
    "reference_mean_iou",
]


def squared_fisher_distance(reference, covariances):
    r"""Squared affine-invariant distance from one SPD matrix to a set of them.

    $$
    \frac{1}{d}\,\delta^2\!\left(\boldsymbol{\Sigma}_0,
                                 \boldsymbol{\Sigma}\right)
    = \frac{1}{d} \left\| \operatorname{logm}\!\left(
      \boldsymbol{\Sigma}_0^{-1/2} \boldsymbol{\Sigma}
      \boldsymbol{\Sigma}_0^{-1/2}\right) \right\|_{\mathbb{F}}^2
    = \frac{1}{d} \sum_{i=1}^{d} \log^2 \lambda_i,
    $$

    the $\lambda_i$ being the eigenvalues of
    $\boldsymbol{\Sigma}_0^{-1}\boldsymbol{\Sigma}$, computed here as those of
    $\boldsymbol{L}^{-1} \boldsymbol{\Sigma} \boldsymbol{L}^{-\mathrm{T}}$
    with $\boldsymbol{L}$ the Cholesky factor of $\boldsymbol{\Sigma}_0$.

    Normalised by the dimension, like
    :func:`~hdrlib.learning.rmt.rmt_corrected_squared_distance`, which it is
    compared against, so that the two are on the same scale.
    """
    xp = array_namespace(reference, covariances)
    n_features = covariances.shape[-1]
    inverse_factor = batched_inv(xp.linalg.cholesky(reference))
    transformed = inverse_factor @ covariances @ inverse_factor.mT
    # batched_eigh rather than linalg.eigvalsh: on CUDA the latter reaches a
    # cuSOLVER path that refuses batches this routine is routinely given.
    eigenvalues, _ = batched_eigh(transformed)
    logarithms = xp.log(eigenvalues)
    return einsum("...i,...i->...", logarithms, logarithms) / n_features


# ── the two estimator families ────────────────────────────────────────────────


# Each family is three functions, and the split is the point: what the
# covariances are depends on the windows alone, what the centroids are depends
# on the labels. Estimating is therefore hoisted out of the alternation and
# done once per run, as it already is in spd_kmeans. It used to sit inside
# ``centroids``, which re-estimated all of them on every re-estimation — up to
# n_init * (max_iter + 1) times, and for LW-NL that is an eigendecomposition
# per window per round. Nothing about the result changes; the estimator is a
# function of the windows, and it was being asked the same question repeatedly.


def _members(points, labels, cluster):
    """The rows of ``points`` whose host-side label is ``cluster``.

    The labels of :func:`riemannian_kmeans` live on the host: they are drawn by
    a NumPy generator and they steer Python control flow. The members are
    therefore selected by an integer index placed next to the data, which every
    array library accepts, rather than by a boolean mask, whose shape depends on
    the values.
    """
    xp = array_namespace(points)
    index = to_device(np.flatnonzero(labels == cluster), device_of(points))
    return xp.take(points, index, axis=0)


def _plain_centroid_factory(shrinkage: Optional[str]):
    """Estimator, centroid and distance of a two-step method: regularise, then average."""

    def estimate(windows):
        if shrinkage is None:
            return scm(windows)
        if shrinkage == "lw":
            return ledoit_wolf_linear(windows)
        if shrinkage == "lwnl":
            return analytical_shrinkage(windows, shrink=0)
        raise ValueError(f"unknown shrinkage {shrinkage!r}")

    def centroids(windows, covariances, labels, classes, n_samples, max_iterations):
        out = []
        for cluster in classes:
            out.append(
                frechet_mean_cholesky(
                    _members(covariances, labels, cluster),
                    max_iterations=max_iterations,
                )[0]
            )
        return out

    def distances(centre, covariances, n_samples):
        return squared_fisher_distance(centre, covariances)

    return estimate, centroids, distances


def _rmt_centroid_factory():
    """Estimator, centroid and distance of the corrected method."""

    def estimate(windows):
        return scm(windows)

    def centroids(windows, covariances, labels, classes, n_samples, max_iterations):
        out = []
        for cluster in classes:
            # Warm start on the plain mean of the cluster's SCMs: the corrected
            # descent has no closed-form optimality condition, so a decent
            # starting point saves most of its iterations.
            warm = frechet_mean_cholesky(
                _members(covariances, labels, cluster), max_iterations=20
            )[0]
            out.append(
                rmt_frechet_mean(
                    _members(windows, labels, cluster), n_dof=n_samples,
                    init=warm, max_iterations=max_iterations,
                )[0]
            )
        return out

    def distances(centre, covariances, n_samples):
        return rmt_corrected_squared_distance(centre, covariances, n_samples)

    return estimate, centroids, distances


METHODS = {
    "SCM": lambda: _plain_centroid_factory(None),
    "LW": lambda: _plain_centroid_factory("lw"),
    "LW-NL": lambda: _plain_centroid_factory("lwnl"),
    "RMT": _rmt_centroid_factory,
}


# ── the algorithm ─────────────────────────────────────────────────────────────


def _random_labels(rng, n_points: int, n_clusters: int) -> np.ndarray:
    """Random assignment in which every cluster is non-empty.

    An empty cluster has no centroid, so the first re-estimation would fail;
    redrawing is simpler and costs nothing at these sizes.
    """
    for _ in range(1000):
        labels = rng.integers(n_clusters, size=n_points)
        if len(np.unique(labels)) == n_clusters:
            return labels
    raise RuntimeError("could not draw an assignment with every cluster non-empty")


def _revive_empty_clusters(labels, distances, n_clusters):
    """Give every empty cluster a point, without emptying another one.

    K-means on a real scene does empty clusters: two crops can be close enough
    that one centroid captures both. A cluster with no member has no centroid,
    so the next re-estimation would average nothing and return NaN — and NaN
    then propagates silently through a whole run.

    Each empty cluster is handed the point that its own centroid serves best
    among those still available, taken from a cluster that can spare one. The
    "still available" matters: the naive version gives the same point to two
    empty clusters, which leaves the second one empty and reintroduces the bug
    it was meant to fix.
    """
    labels = labels.copy()
    for cluster in range(n_clusters):
        if np.any(labels == cluster):
            continue
        counts = np.bincount(labels, minlength=n_clusters)
        # Only points whose current cluster would survive losing them.
        movable = counts[labels] > 1
        if not np.any(movable):
            break
        candidates = np.where(movable)[0]
        labels[candidates[distances[candidates, cluster].argmin()]] = cluster
    return labels


def riemannian_kmeans(
    windows,
    n_clusters: int,
    method: str = "SCM",
    n_init: int = 10,
    max_iter: int = 100,
    tol: float = 1e-3,
    mean_iterations: int = 50,
    revive_empty: bool = True,
    init: str = "labels",
    n_dof: Optional[int] = None,
    seed: int = 42,
    verbose: bool = False,
) -> Tuple[np.ndarray, float, list]:
    r"""K-means on the cone, alternating assignment and Fréchet re-estimation.

    Lloyd's algorithm with the Euclidean distance and arithmetic mean replaced
    by a distance on the SPD cone and the Fréchet mean it induces. Writing
    $\mathsf{C}_c$ for the $c$-th group and
    $\overline{\boldsymbol{\Sigma}}^{(c)}$ for its centroid, the two steps
    alternate from a random partition until the labels settle:

    $$
    \mathsf{C}_c \leftarrow \left\{ k \;:\;
      c = \operatorname*{arg\,min}_{c'} \;
      \rho^2\!\left(\boldsymbol{\Sigma}_k,
                    \overline{\boldsymbol{\Sigma}}^{(c')}\right) \right\},
    \qquad
    \overline{\boldsymbol{\Sigma}}^{(c)} \leftarrow
      \operatorname*{arg\,min}_{\boldsymbol{\Sigma} \in \mathcal{S}_d^{++}}
      \sum_{k \in \mathsf{C}_c}
      \rho^2\!\left(\boldsymbol{\Sigma}_k, \boldsymbol{\Sigma}\right),
    $$

    and the restart kept is the one of least inertia
    $\sum_c \sum_{k \in \mathsf{C}_c} \rho^2(\boldsymbol{\Sigma}_k,
    \overline{\boldsymbol{\Sigma}}^{(c)})$.

    Only the divergence $\rho^2$ changes between the four methods. ``SCM``,
    ``LW`` and ``LW-NL`` regularise each covariance first and then use the
    affine-invariant $\delta^2$ of :func:`squared_fisher_distance`; ``RMT``
    leaves the covariances alone and uses the corrected
    $\widehat{\delta}^2$ of
    :func:`~hdrlib.learning.rmt.rmt_corrected_squared_distance` instead.

    Parameters
    ----------
    windows : Array of shape (n_points, n_samples, n_features)
        One block of samples per point to cluster — for an image, the pixel's
        neighbourhood. The covariances are formed inside, because the corrected
        method needs the samples and not only their covariance.
    n_clusters : int
    method : {"SCM", "LW", "LW-NL", "RMT"}
        What the centroids and the distances are. Only this changes between
        the curves of a comparison.
    n_init : int
        Restarts from a random assignment; the one of least inertia is kept.
    max_iter, tol : int, float
        Stop when fewer than ``tol`` of the points change cluster.
    mean_iterations : int
        Iteration budget of one Fréchet mean.
    revive_empty : bool
        Whether a cluster that empties mid-run is given a point back.

        False reproduces the reference implementation, which keeps one centroid
        per label that still has members: an emptied cluster ceases to exist
        and the run finishes with fewer groups than were asked for, silently.
        On Indian Pines at the reference's own settings this happens — LW-NL
        loses a cluster on the ninth restart of ten.

        True, the default here, keeps the count by handing the empty cluster
        one point. That has its own cost: the corrected mean of a single matrix
        whitens to the identity, whose eigenvalues are all equal, and that is a
        pole of the corrected gradient.
    init : {"labels", "points"}
        How a restart begins. ``"labels"`` draws a random partition and starts
        from the means of its groups, which all sit near the global mean.
        ``"points"`` takes the covariances of ``n_clusters`` pixels drawn at
        random (with replacement) as the first centroids, which is what
        pyriemann's ``Kmeans`` does and therefore what the baselines of the
        published table went through; the corrected method there started from
        random labels. Kept to measure what that difference alone is worth.
    n_dof : int, optional
        Degrees of freedom of each window, for the corrected method only;
        defaults to the number of samples. One less when the windows have been
        centred on their own mean.
    seed : int
    verbose : bool

    Returns
    -------
    labels : ndarray of shape (n_points,)
    inertia : float
    histories : list of dict
        One entry per restart: its inertia, how many rounds it took, and what
        fraction of the points was still changing cluster when it stopped.
    """
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; known: {sorted(METHODS)}")
    # The same guard spd_kmeans has, for the same reason. It was missing here,
    # and the omission was not uniform across the four methods: RMT would raise
    # from inside rmt_frechet_mean, while SCM, LW and LW-NL would run to
    # completion in single precision and return a partition. Refusing at the top
    # makes the four behave alike. (It also refuses JAX without x64, whose
    # default float32 would otherwise be computed silently.)
    require_double(windows, f"the {method} K-means", _PRECISION_REASON)
    estimate_fn, centroid_fn, distance_fn = METHODS[method]()

    n_points, n_samples, _ = windows.shape
    if n_dof is not None:
        n_samples = n_dof
    rng = np.random.default_rng(seed)

    # Once for the whole run, restarts included: the estimator is a function of
    # the windows and nothing below changes them.
    covariances = estimate_fn(windows)

    best_labels, best_inertia = None, np.inf
    histories = []
    for restart in range(n_init):
        # Which labels still have members. It stays the full range while empty
        # clusters are revived, and can only shrink when they are not.
        classes = np.arange(n_clusters)
        if init == "labels":
            labels = _random_labels(rng, n_points, n_clusters)
            centres = centroid_fn(
                windows, covariances, labels, classes, n_samples, mean_iterations
            )
        elif init == "points":
            # With replacement, as pyriemann draws them: two identical seeds
            # leave one cluster empty from the first assignment.
            picks = rng.integers(n_points, size=n_clusters)
            centres = [covariances[int(i)] for i in picks]
            labels = np.full(n_points, -1)
        else:
            raise ValueError(f"unknown init {init!r}; known: labels, points")

        for iteration in range(max_iter):
            distances = np.stack(
                [
                    to_numpy(distance_fn(centre, covariances, n_samples))
                    for centre in centres
                ],
                axis=1,
            )
            new_labels = classes[distances.argmin(axis=1)]
            if revive_empty:
                new_labels = _revive_empty_clusters(
                    new_labels, distances, n_clusters
                )
            else:
                # The reference keeps one centroid per label that still has
                # members, so a cluster that empties simply ceases to exist and
                # the run continues with fewer than n_clusters. Nothing warns:
                # the partition is just coarser than the one that was asked for.
                classes = np.unique(new_labels)
            moved = np.mean(new_labels != labels)
            labels = new_labels
            centres = centroid_fn(
                windows, covariances, labels, classes, n_samples, mean_iterations
            )
            if moved <= tol:
                break

        distances = np.stack(
            [
                to_numpy(distance_fn(centre, covariances, n_samples))
                for centre in centres
            ],
            axis=1,
        )
        inertia = float(
            sum(distances[labels == c, j].sum() for j, c in enumerate(classes))
        )
        # ``moved`` is the fraction of points that changed cluster on the last
        # round. Reported because hitting the iteration cap is not by itself a
        # problem: a run that stops with 0.1% of the points still moving has
        # settled, one that stops with 5% moving has not, and only the second
        # makes a comparison meaningless.
        histories.append({"inertia": inertia, "iterations": iteration + 1,
                          "moved": float(moved), "n_clusters": int(len(classes))})
        if verbose:
            print(f"    {method} init {restart + 1}/{n_init}: "
                  f"inertia {inertia:.3f} in {iteration + 1} iterations, "
                  f"{moved:.3%} still moving, {len(classes)} clusters", flush=True)
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia

    return best_labels, best_inertia, histories


# ── scoring an unsupervised partition ─────────────────────────────────────────


def match_labels(
    prediction: np.ndarray, truth: np.ndarray, match_unlabelled: bool = True
) -> np.ndarray:
    r"""Relabel a partition to agree as well as possible with a ground truth.

    A clustering has no reason to name its groups the way the ground truth
    does, so the two are matched before any score is computed by the bijection
    $\pi$ maximising the number of pixels on which they agree,

    $$
    \pi^{\star} = \operatorname*{arg\,max}_{\pi} \sum_{c}
    \left| \{\widehat{y} = c\} \cap \{y = \pi(c)\} \right| ,
    $$

    solved exactly as a linear assignment problem (Hungarian algorithm).
    Without this step every score would measure the arbitrary numbering of the
    clusters rather than the partition.

    Parameters
    ----------
    prediction, truth : ndarray
    match_unlabelled : bool
        Whether class 0, the unannotated background, competes for a cluster.

        True reproduces the reference implementation and is the default. It has
        a consequence worth knowing: on these scenes the background is about
        half the image, so it wins one of the clusters outright, and since
        there are as many clusters as annotated classes, one annotated class is
        then left with no cluster at all and scores an IoU of exactly zero. On
        Indian Pines that is class 1 for SCM and RMT and class 9 for LW-NL.

        False matches on the annotated pixels only, so every cluster is spent
        on a class that is actually scored. It raises mIoU by a few thousandths
        and leaves the ranking of the methods alone.
    """
    from scipy.optimize import linear_sum_assignment

    if match_unlabelled:
        truth_classes = np.unique(truth)
        scored = np.ones(truth.shape, dtype=bool)
    else:
        scored = truth > 0
        truth_classes = np.unique(truth[scored])
    prediction_classes = np.unique(prediction)
    cost = np.zeros((len(truth_classes), len(prediction_classes)))
    for i, truth_class in enumerate(truth_classes):
        mask = (truth == truth_class) & scored
        for j, prediction_class in enumerate(prediction_classes):
            cost[i, j] = -np.sum(prediction[mask] == prediction_class)

    rows, columns = linear_sum_assignment(cost)
    matched = prediction.copy()
    for row, column in zip(rows, columns):
        matched[prediction == prediction_classes[column]] = truth_classes[row]
    return matched


def clustering_accuracy(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Fraction of labelled pixels put in the right group, after matching."""
    labelled = truth > 0
    return float(np.mean(prediction[labelled] == truth[labelled]))


def mean_iou(prediction: np.ndarray, truth: np.ndarray) -> Tuple[np.ndarray, float]:
    r"""Intersection over union, per class and averaged, after matching.

    Over the annotated pixels only, and for each ground-truth class $c$,

    $$
    \mathrm{IoU}_c = \frac{|\{\widehat{y} = c\} \cap \{y = c\}|}
                          {|\{\widehat{y} = c\} \cup \{y = c\}|},
    \qquad
    \mathrm{mIoU} = \frac{1}{K} \sum_{c=1}^{K} \mathrm{IoU}_c ,
    $$

    $K$ being the number of annotated classes.

    Reported alongside the accuracy because the two disagree in an informative
    way: accuracy is dominated by the large classes, since it counts pixels,
    while mIoU weights every class equally however small it is. A method can
    therefore win on one and lose on the other.
    """
    labelled = truth > 0
    classes = np.unique(truth[labelled])
    ious = []
    for cls in classes:
        intersection = np.sum((prediction == cls) & (truth == cls) & labelled)
        union = np.sum(((prediction == cls) | (truth == cls)) & labelled)
        ious.append(intersection / union if union else 0.0)
    ious = np.asarray(ious)
    return ious, float(ious.mean())


def reference_mean_iou(prediction: np.ndarray, truth: np.ndarray) -> float:
    """mIoU as the reference implementation computes it, for comparison.

    Two things differ from :func:`mean_iou`. The prediction is first forced to
    agree with the ground truth wherever the ground truth is unannotated, and
    the average is then taken over every class including that background one —
    whose IoU is consequently close to 1 by construction.

    The result is a number a few hundredths above :func:`mean_iou` on the same
    partition: about +0.04 on Indian Pines and +0.02 on Salinas, being roughly
    ``(1 - mIoU) / n_classes``. It shifts every method by nearly the same
    amount and so changes no ranking, but a figure from this repository cannot
    be read against a published table without knowing which of the two it is.
    """
    forced = prediction.copy()
    forced[truth == 0] = 0
    classes = np.union1d(np.unique(forced), np.unique(truth)).astype(np.int64)
    classes = classes[classes >= 0]
    within = np.isin(truth, classes)
    ious = []
    for cls in classes:
        intersection = np.sum((forced == cls) & (truth == cls))
        union = np.sum(((forced == cls) | (truth == cls)) & within)
        ious.append(intersection / union if union else 0.0)
    return float(np.mean(ious))


# ── K-means on the SPD cone, device-resident ──────────────────────────────────
#
# Same alternation as riemannian_kmeans, but every step is written to run where
# the data already is. Three functions carry the geometry — a representation, a
# batched distance, a re-estimation — and the loop calling them is written once.
#
# Two things stay on the host by necessity: the fraction of points that changed
# cluster, which decides the stopping test, and the inertia, which picks the best
# restart. Both are control flow, so both must become Python numbers.

SPD_METRICS = ("euclid", "logeuclid", "riemann")


# Why these metrics in particular cannot be run in single precision. Every one
# of them ends in the eigenvalues of a small SPD matrix and two of the three
# take their logarithm; in float32 the smallest eigenvalue of a covariance
# estimated from a handful of samples has an unreliable sign, and its logarithm
# is then either a large negative number or a NaN — silently, in both cases.
_PRECISION_REASON = (
    "These metrics take the logarithms of the eigenvalues of a small "
    "covariance, which single precision resolves badly once the concentration "
    "approaches one."
)


# How much single precision costs depends on the concentration. Measured on
# 200 000 covariances of 5 variables from 25 samples -- c = 0.2, the default
# configuration -- float32 loses nothing that matters: no smallest eigenvalue
# changed sign, and the squared-log distance agreed with float64 to 1e-8,
# against method-to-method gaps of order 1e-1. The danger is at c near 1, where
# the smallest eigenvalue approaches zero, its sign stops being reliable, and
# its logarithm is then a large negative number or a NaN -- silently, in both
# cases.
#
# float64 is therefore required because the guard cannot see which regime it is
# in: it is handed a cube, not a concentration ratio. A caller that knows it is
# far from c = 1 and wants the speed -- single precision is 64 times the
# double-precision rate on a workstation NVIDIA card -- is being refused
# something it could safely have, and that is a deliberate trade, not a
# numerical necessity. The check itself is hdrlib.core.xp.require_double,
# called with the reason above.


def _flatten(matrices):
    """``(n, p, p) -> (n, p*p)``, so a batch of matrices can be averaged or
    gathered by a plain matrix product."""
    xp = array_namespace(matrices)
    n_features = matrices.shape[-1]
    return xp.reshape(matrices, (matrices.shape[0], n_features * n_features))


def _unflatten(flat, n_features: int):
    xp = array_namespace(flat)
    return xp.reshape(flat, (-1, n_features, n_features))


def _expm_sym(matrices):
    """Matrix exponential of a batch of symmetric matrices."""
    xp = array_namespace(matrices)
    eigenvalues, eigenvectors = batched_eigh(matrices)
    return einsum(
        "...ij,...j,...kj->...ik", eigenvectors, xp.exp(eigenvalues), eigenvectors
    )


# The labels are held on the device as floats carrying exact small integers,
# not as an integer array. The one-hot membership is built by comparing them
# against the class indices and that comparison has to be exact; every value
# involved is below the number of clusters, so it is. Keeping them in the
# covariances' own dtype means xp.astype does every conversion, instead of each
# library's integer type having to be named at every step.


def _membership(labels, classes, reference):
    """One-hot membership, ``(n_clusters, n_points)``."""
    xp = array_namespace(labels, classes, reference)
    return xp.astype(labels[None, ...] == classes[:, None], reference.dtype)


def _initial_labels(rng, n_points: int, n_clusters: int, classes, reference):
    """A random assignment in which every cluster is non-empty.

    Drawing until no cluster is empty would need a host-side test of a device
    array on every redraw. Instead every cluster is seeded: ``n_clusters``
    distinct points are handed one cluster each and the rest are drawn
    uniformly, which makes non-emptiness structural rather than lucky.

    The host ``rng`` drives both draws, so a given seed produces the same
    starting partition whatever the metric.
    """
    xp = array_namespace(classes, reference)
    draw = uniform(
        (n_points,), device_of(reference), seed=int(rng.integers(1, 2**31 - 1))
    )
    # torch.rand is float32 whatever the ambient dtype, and the labels have to
    # share the reference dtype for the comparison and the index write below.
    draw = xp.astype(draw, reference.dtype)
    labels = xp.floor(draw * n_clusters)
    labels = xp.minimum(labels, classes[-1])  # guards a uniform draw of exactly 1
    seeded = to_device(
        rng.choice(n_points, size=n_clusters, replace=False), device_of(reference)
    )
    # Cluster j takes point seeded[j]. Written as a comparison rather than an
    # index write: integer-array assignment is not in the standard, and `where`
    # also serves JAX's immutable arrays.
    point_index = xp.arange(n_points, device=device(reference))
    hit = point_index[None, ...] == seeded[:, None]  # (n_clusters, n_points)
    seeded_label = xp.sum(xp.astype(hit, reference.dtype) * classes[:, None], axis=0)
    return xp.where(xp.any(hit, axis=0), seeded_label, labels)


def _nearest_and_revive(distances, classes, point_index, n_clusters: int):
    """Nearest centroid, then give every empty cluster a point.

    Same policy as :func:`_revive_empty_clusters` — each empty cluster takes the
    point its own centroid serves best among those whose cluster can spare one —
    written without branches so that nothing is read back to decide anything.
    The running count is a genuine sequential dependency, so the loop over
    clusters stays; what changes is that its trip count is ``n_clusters``, known
    in advance, rather than the number of empty clusters, which is not.
    """
    xp = array_namespace(distances, classes, point_index)
    labels = xp.astype(xp.argmin(distances, axis=1), distances.dtype)
    # Any value above every distance serves as the "not a candidate" sentinel.
    infinity = xp.max(distances) + 1.0

    for cluster in range(n_clusters):
        one_hot = _membership(labels, classes, distances)
        counts = xp.sum(one_hot, axis=-1)
        # Exactly one row of one_hot is 1 in each column, so this reads off the
        # size of each point's own cluster.
        own_count = xp.sum(one_hot * counts[:, None], axis=0)
        score = xp.where(own_count > 1.5, distances[:, cluster], infinity)
        best = xp.argmin(score)
        take = xp.logical_and(point_index == best, counts[cluster] < 0.5)
        labels = xp.where(take, classes[cluster], labels)
    return labels


def _flat_metric(logarithm: bool):
    """Euclidean geometry, on the covariances or on their logarithms.

    Both are flat, so they share every kernel and differ only in what they are
    flat on. The log-Euclidean centroids stay in the tangent representation and
    are never exponentiated back: the distance compares logarithms, so the SPD
    form is never needed. The re-estimation is therefore closed-form for both.
    """

    def precompute(covariances):
        return logm_psd(covariances) if logarithm else covariances

    def assign(representation, centroids):
        xp = array_namespace(representation, centroids)
        points = _flatten(representation)
        centres = _flatten(centroids)
        # ||R - C||² = <R,R> - 2<R,C> + <C,C>: the cross term is the only real
        # work, one product for all n_points x n_clusters pairs.
        cross = points @ centres.mT
        point_norm = xp.sum(points * points, axis=-1)[:, None]
        centre_norm = xp.sum(centres * centres, axis=-1)[None, :]
        return point_norm - 2.0 * cross + centre_norm

    def update(representation, one_hot, centroids, mean_iterations, mean_tol):
        xp = array_namespace(representation, one_hot)
        weights = one_hot / xp.sum(one_hot, axis=-1, keepdims=True)
        flat = weights @ _flatten(representation)
        return _unflatten(flat, representation.shape[-1]), 0

    return precompute, assign, update


def _affine_invariant_metric(max_batch: int):
    """Affine-invariant geometry: centroids are Karcher means."""

    def precompute(covariances):
        return covariances

    def assign(representation, centroids):
        xp = array_namespace(representation, centroids)
        # One whitening per centroid, then every point is measured against all
        # of them at once, rather than looping the distance over centroids and
        # synchronising after each.
        #
        # In slices over the points, though: the eigenvalue problem this poses
        # has n_clusters * n_points matrices in it, and cuSOLVER's batched
        # symmetric solver rejects a batch that large outright — it fails while
        # sizing its workspace, before it has looked at a single value. Slicing
        # changes no result, since every matrix is independent of the others,
        # and it keeps the whitened block small enough to be worth materialising.
        _, inverse_root = sqrtm_invsqrtm_psd(centroids)
        transposed = inverse_root.mT
        n_clusters, n_features = centroids.shape[0], centroids.shape[-1]
        step = max(1, max_batch // n_clusters)

        pieces = []
        for start in range(0, representation.shape[0], step):
            block = representation[start : min(start + step, representation.shape[0]), ...]
            whitened = (
                inverse_root[:, None, ...] @ block[None, ...] @ transposed[:, None, ...]
            )
            # Through batched_eigh, not linalg.eigvalsh: the wrapper is where
            # this repository keeps its knowledge of what cuSOLVER accepts, and
            # eigvalsh takes a different, less forgiving path through it. The
            # eigenvectors are computed and dropped; that is the price of using
            # the call that works.
            eigenvalues, _ = batched_eigh(
                xp.reshape(whitened, (-1, n_features, n_features))
            )
            logarithms = xp.log(xp.abs(eigenvalues))
            squared = xp.reshape(
                xp.sum(logarithms * logarithms, axis=-1),
                (n_clusters, block.shape[0]),
            )
            pieces.append(squared.mT)
        if len(pieces) == 1:
            return pieces[0]
        return xp.concat(pieces, axis=0)

    def update(representation, one_hot, centroids, mean_iterations, mean_tol):
        xp = array_namespace(representation, one_hot, centroids)
        n_features = representation.shape[-1]
        weights = one_hot / xp.sum(one_hot, axis=-1, keepdims=True)

        if centroids is None:
            # The descent has no closed form, so it is warm-started: on the
            # arithmetic mean at the first re-estimation of a restart, and on
            # the previous centroids afterwards. Those barely move once the
            # partition settles, which is what lets mean_iterations stay small
            # without under-solving the mean.
            centroids = _unflatten(weights @ _flatten(representation), n_features)

        steps = 0
        for step in range(mean_iterations):
            root, inverse_root = sqrtm_invsqrtm_psd(centroids)
            # Whiten every point by its own cluster's centroid. one_hot has a
            # single 1 per column, so its transpose gathers the right matrix for
            # each point with a matrix product — there is no scatter or gather
            # primitive common to numpy, torch, cupy and jax, and a product
            # needs none.
            per_point = _unflatten(
                one_hot.mT @ _flatten(inverse_root), n_features
            )
            whitened = per_point @ representation @ per_point.mT
            tangent = logm_psd(whitened)
            mean_tangent = _unflatten(weights @ _flatten(tangent), n_features)
            centroids = root @ _expm_sym(mean_tangent) @ root
            steps = step + 1
            # The tangent mean is the gradient of the Karcher cost: it vanishes
            # exactly when the mean has converged.
            gradient = xp.max(xp.sum(mean_tangent * mean_tangent, axis=(-2, -1)))
            if to_scalar(gradient) <= mean_tol**2:
                break
        return centroids, steps

    return precompute, assign, update


# Every factory takes the batch bound, even the two that cannot exceed it:
# the flat metrics reduce their pairs with a matrix product, which has no such
# limit, so they ignore it.
_SPD_METRIC_FACTORIES = {
    "euclid": lambda max_batch: _flat_metric(logarithm=False),
    "logeuclid": lambda max_batch: _flat_metric(logarithm=True),
    "riemann": _affine_invariant_metric,
}


def spd_kmeans(
    covariances,
    n_clusters: int,
    metric: str = "riemann",
    n_init: int = 10,
    max_iter: int = 100,
    tol: float = 1e-3,
    mean_iterations: int = 10,
    mean_tol: float = 1e-6,
    max_batch: int = 16000,
    seed: int = 42,
    verbose: bool = False,
) -> Tuple[np.ndarray, float, list]:
    r"""K-means on a set of SPD matrices, alternating assignment and re-estimation.

    Same alternation as :func:`riemannian_kmeans`, written to keep the data on
    the device it already lives on, and offering the three geometries the
    covariance-clustering literature compares. Writing $\mathsf{C}_c$ for a
    group and $\overline{\boldsymbol{\Sigma}}^{(c)}$ for its centroid:

    $$
    \begin{aligned}
    \texttt{euclid} &: &
      \rho^2(\boldsymbol{A}, \boldsymbol{B}) &=
        \|\boldsymbol{A} - \boldsymbol{B}\|_{\mathbb{F}}^2, &
      \overline{\boldsymbol{\Sigma}}^{(c)} &=
        \tfrac{1}{|\mathsf{C}_c|} \textstyle\sum_{k \in \mathsf{C}_c}
        \boldsymbol{\Sigma}_k, \\
    \texttt{logeuclid} &: &
      \rho^2(\boldsymbol{A}, \boldsymbol{B}) &=
        \|\operatorname{logm} \boldsymbol{A}
          - \operatorname{logm} \boldsymbol{B}\|_{\mathbb{F}}^2, &
      \overline{\boldsymbol{\Sigma}}^{(c)} &=
        \operatorname{expm}\!\left(\tfrac{1}{|\mathsf{C}_c|}
        \textstyle\sum_{k \in \mathsf{C}_c}
        \operatorname{logm} \boldsymbol{\Sigma}_k\right), \\
    \texttt{riemann} &: &
      \rho^2(\boldsymbol{A}, \boldsymbol{B}) &= \delta^2(\boldsymbol{A},
        \boldsymbol{B}), &
      \overline{\boldsymbol{\Sigma}}^{(c)} &=
        \text{Karcher mean of } \{\boldsymbol{\Sigma}_k\}_{k \in \mathsf{C}_c}.
    \end{aligned}
    $$

    The first two have a closed-form mean; the third does not, and is iterated
    to ``mean_iterations`` or ``mean_tol``.

    Parameters
    ----------
    covariances : Array of shape (n_points, n_features, n_features)
        One SPD matrix per point. Unlike :func:`riemannian_kmeans`, none of
        these metrics needs the samples the covariance came from, so they are
        formed once by the caller and never rebuilt inside the loop.
    n_clusters : int
    metric : {"euclid", "logeuclid", "riemann"}
        The geometry in which the centroids are means.
    n_init : int
        Restarts from a random assignment; the one of least inertia is kept.
        Inertia compares restarts of one metric and nothing else — the three
        metrics measure lengths in different geometries.
    max_iter, tol : int, float
        Stop when fewer than ``tol`` of the points change cluster.
    mean_iterations, mean_tol : int, float
        Budget and stopping gradient of one Karcher mean. Ignored by the flat
        metrics, whose mean is closed-form.
    max_batch : int
        Largest number of matrices in one whitened block. Only the
        affine-invariant metric is bounded by it. The default matches the CUDA
        chunk of :func:`~hdrlib.core.xp.batched_eigh`, which is where the
        cuSOLVER batch limit is actually enforced; this bound is about the size
        of the block being materialised. Changing it changes no result.
    seed : int
        Drives the starting partition, identically for every metric.
    verbose : bool

    Returns
    -------
    labels : ndarray of shape (n_points,)
        On the host, as int64.
    inertia : float
    histories : list of dict
        One entry per restart: its inertia, how many rounds it took, what
        fraction of the points was still changing cluster when it stopped, and
        how many Karcher steps the last re-estimation needed.
    """
    if metric not in _SPD_METRIC_FACTORIES:
        raise KeyError(
            f"unknown metric {metric!r}; known: {sorted(_SPD_METRIC_FACTORIES)}"
        )
    # JAX without x64 defaults to float32, which require_double refuses: the
    # eigenvalue logarithms would otherwise be computed in single precision
    # without any warning.
    xp = array_namespace(covariances)
    require_double(covariances, f"the {metric} K-means", _PRECISION_REASON)

    precompute, assign, update = _SPD_METRIC_FACTORIES[metric](max_batch)
    # Once for the whole run: the representation depends on the covariances,
    # never on the labels.
    representation = precompute(covariances)

    n_points = representation.shape[0]
    rng = np.random.default_rng(seed)
    classes = xp.astype(
        xp.arange(n_clusters, device=device(representation)), representation.dtype
    )
    point_index = xp.arange(n_points, device=device(representation))

    best_labels, best_inertia, histories = None, np.inf, []
    for restart in range(n_init):
        labels = _initial_labels(rng, n_points, n_clusters, classes, representation)
        centroids, moved, mean_steps = None, 1.0, 0

        for iteration in range(max_iter):
            one_hot = _membership(labels, classes, representation)
            centroids, mean_steps = update(
                representation, one_hot, centroids, mean_iterations, mean_tol
            )
            distances = assign(representation, centroids)
            new_labels = _nearest_and_revive(
                distances, classes, point_index, n_clusters
            )
            moved = to_scalar(
                xp.sum(xp.astype(new_labels != labels, representation.dtype))
            ) / n_points
            labels = new_labels
            if moved <= tol:
                break

        # Re-estimate once more, so that the inertia belongs to the labels the
        # loop stopped on rather than to the centroids that produced them.
        one_hot = _membership(labels, classes, representation)
        centroids, _ = update(
            representation, one_hot, centroids, mean_iterations, mean_tol
        )
        distances = assign(representation, centroids)
        inertia = to_scalar(xp.sum(distances * one_hot.mT))

        histories.append(
            {
                "inertia": inertia,
                "iterations": iteration + 1,
                "moved": float(moved),
                "mean_steps": int(mean_steps),
            }
        )
        if verbose:
            print(
                f"    {metric} init {restart + 1}/{n_init}: "
                f"inertia {inertia:.3f} in {iteration + 1} iterations, "
                f"{moved:.3%} still moving",
                flush=True,
            )
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia

    return to_numpy(best_labels).astype(np.int64), best_inertia, histories
