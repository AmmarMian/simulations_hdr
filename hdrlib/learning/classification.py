# Supervised classification on the cone: minimum distance to the class mean.
#
# The supervised counterpart of riemannian_kmeans. With labels available there
# is no alternation: each class mean is estimated once, from its training
# pixels, and every test pixel goes to the class whose mean is nearest. This is
# the MDM classifier of Barachant et al. (2012), and it is the K-means with the
# assignment step done once and the partition given instead of searched for.
#
# The estimator families are not rewritten here: the (estimate, centroids,
# distances) triplets of clustering.METHODS are reused as they are, so that a
# supervised and an unsupervised score of the same method measure the same
# covariances, the same mean and the same distance.
#
# Two ways of reading "the same method" are offered, because they answer two
# different questions:
#
# - ``protocol="method"`` keeps the K-means triplet whole. For LW and LW-NL
#   every pixel's covariance is shrunk, the training ones and the test ones;
#   for RMT the test pixel keeps its SCM and is compared to the corrected mean
#   with the corrected distance. This is what the K-means does.
# - ``protocol="mean"`` changes the mean only. Each test pixel keeps its SCM
#   and is compared to every class mean with the plain affine-invariant
#   distance; the four methods then differ by the training-side estimate
#   alone.

from typing import Dict, Sequence, Tuple

import numpy as np

from ..core.devices import device_of, to_device, to_numpy
from ..core.xp import array_namespace, require_double
from .clustering import METHODS, _PRECISION_REASON, squared_fisher_distance
from .rmt import scm


__all__ = [
    "PROTOCOLS",
    "fit_class_means",
    "class_distances",
    "mdm_predict",
    "confusion_matrix",
    "classification_scores",
]


PROTOCOLS = ("method", "mean")


def _take(points, index):
    xp = array_namespace(points)
    return xp.take(points, to_device(np.asarray(index), device_of(points)), axis=0)


def fit_class_means(
    windows,
    labels: np.ndarray,
    method: str = "SCM",
    mean_iterations: int = 50,
):
    r"""One Fréchet mean per class, from the training windows of that class.

    For a class $c$ with training pixels $\mathsf{T}_c$,

    $$
    \overline{\boldsymbol{\Sigma}}^{(c)} =
      \operatorname*{arg\,min}_{\boldsymbol{\Sigma} \in \mathcal{S}_d^{++}}
      \sum_{k \in \mathsf{T}_c}
      \rho^2\!\left(\boldsymbol{\Sigma}_k, \boldsymbol{\Sigma}\right),
    $$

    with the covariance estimate and the divergence $\rho^2$ of ``method``,
    exactly as in the re-estimation step of
    :func:`~hdrlib.learning.clustering.riemannian_kmeans`.

    Parameters
    ----------
    windows : Array of shape (n_train, n_samples, n_features)
    labels : ndarray of shape (n_train,)
        Host-side class numbers.
    method : {"SCM", "LW", "LW-NL", "RMT"}
    mean_iterations : int

    Returns
    -------
    classes : ndarray
        The class numbers, sorted.
    means : list of Array of shape (n_features, n_features)
    """
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; known: {sorted(METHODS)}")
    require_double(windows, f"the {method} MDM", _PRECISION_REASON)
    estimate_fn, centroid_fn, _ = METHODS[method]()
    labels = np.asarray(labels)
    classes = np.unique(labels)
    covariances = estimate_fn(windows)
    means = centroid_fn(
        windows, covariances, labels, classes, windows.shape[-2], mean_iterations
    )
    return classes, means


def class_distances(
    windows,
    means: Sequence,
    method: str = "SCM",
    protocol: str = "method",
    batch_size: int = 100_000,
) -> np.ndarray:
    """Squared divergence from every test window to every class mean.

    Returns a host array of shape ``(n_test, n_classes)``. See the module
    header for what ``protocol`` changes.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; known: {PROTOCOLS}")
    if protocol == "method":
        estimate_fn, _, distance_fn = METHODS[method]()
    else:
        estimate_fn, distance_fn = scm, (
            lambda centre, covariances, n_samples:
            squared_fisher_distance(centre, covariances)
        )
    n_samples = windows.shape[-2]
    out = []
    # In batches: the corrected distance forms several (n, d, d) temporaries,
    # and a WHU-Hi scene has close to 400 000 test pixels.
    for start in range(0, windows.shape[0], batch_size):
        index = np.arange(start, min(start + batch_size, windows.shape[0]))
        covariances = estimate_fn(_take(windows, index))
        out.append(np.stack(
            [to_numpy(distance_fn(centre, covariances, n_samples))
             for centre in means],
            axis=1,
        ))
    return np.concatenate(out, axis=0)


def mdm_predict(distances: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Class of the nearest mean, for every row of a distance table."""
    return np.asarray(classes)[np.argmin(distances, axis=1)]


def confusion_matrix(
    truth: np.ndarray, prediction: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    """``C[i, j]`` = number of pixels of class ``classes[i]`` predicted ``classes[j]``."""
    position = {int(c): i for i, c in enumerate(classes)}
    rows = np.array([position[int(c)] for c in truth])
    columns = np.array([position[int(c)] for c in prediction])
    counts = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(counts, (rows, columns), 1)
    return counts


def classification_scores(confusion: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    r"""Overall accuracy, average accuracy and Cohen's kappa of a confusion matrix.

    With $n$ test pixels, $n_{ij}$ the entries, $n_{i+}$ and $n_{+j}$ the row
    and column sums,

    $$
    \mathrm{OA} = \frac{1}{n}\sum_i n_{ii}, \qquad
    \mathrm{AA} = \frac{1}{K}\sum_i \frac{n_{ii}}{n_{i+}}, \qquad
    \kappa = \frac{\mathrm{OA} - p_e}{1 - p_e}, \quad
    p_e = \frac{1}{n^2}\sum_i n_{i+} n_{+i} .
    $$

    OA counts pixels and is dominated by the large classes; AA weights every
    class equally; kappa discounts the agreement a random labelling with the
    same marginals would reach. The three are the scores the WHU-Hi paper
    reports.

    Returns the three scores and the per-class accuracies.
    """
    confusion = np.asarray(confusion, dtype=np.float64)
    total = confusion.sum()
    diagonal = np.diag(confusion)
    per_class = diagonal / np.maximum(confusion.sum(axis=1), 1)
    overall = diagonal.sum() / total
    expected = (confusion.sum(axis=1) * confusion.sum(axis=0)).sum() / total**2
    kappa = (overall - expected) / (1 - expected)
    return (
        {"OA": float(overall), "AA": float(per_class.mean()),
         "kappa": float(kappa)},
        per_class,
    )
