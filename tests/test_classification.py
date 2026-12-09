# Tests for the minimum-distance-to-mean classifier and its scores.

from pathlib import Path

import numpy as np
import pytest

from hdrlib.learning.classification import (
    class_distances,
    classification_scores,
    confusion_matrix,
    fit_class_means,
    mdm_predict,
)
from hdrlib.learning.hyperspectral import SCENES, read_scene, read_split


def three_populations(seed=0, n_per=40, n_samples=25, n_features=5):
    """Three SPD populations separated by an anisotropic congruence."""
    rng = np.random.default_rng(seed)
    mixings = [np.eye(n_features),
               np.diag(np.linspace(1.0, 6.0, n_features)),
               np.diag(np.linspace(6.0, 1.0, n_features))]
    windows, labels = [], []
    for cls, mixing in enumerate(mixings, start=1):
        windows.append(rng.standard_normal((n_per, n_samples, n_features)) @ mixing)
        labels.append(np.full(n_per, cls))
    return np.concatenate(windows), np.concatenate(labels)


@pytest.mark.parametrize("method", ["SCM", "LW", "LW-NL", "RMT"])
@pytest.mark.parametrize("protocol", ["method", "mean"])
def test_mdm_separates_well_separated_classes(method, protocol):
    train, train_labels = three_populations(seed=0, n_per=20)
    test, test_labels = three_populations(seed=1, n_per=40)
    classes, means = fit_class_means(train, train_labels, method=method,
                                     mean_iterations=30)
    assert list(classes) == [1, 2, 3]
    distances = class_distances(test, means, method=method, protocol=protocol,
                                batch_size=50)
    assert distances.shape == (test.shape[0], 3)
    prediction = mdm_predict(distances, classes)
    assert np.mean(prediction == test_labels) > 0.95


def test_batching_does_not_change_distances():
    train, labels = three_populations(seed=0, n_per=10)
    test, _ = three_populations(seed=2, n_per=15)
    _, means = fit_class_means(train, labels, method="RMT", mean_iterations=20)
    whole = class_distances(test, means, method="RMT", batch_size=10_000)
    parts = class_distances(test, means, method="RMT", batch_size=7)
    np.testing.assert_allclose(whole, parts, rtol=1e-12, atol=1e-12)


def test_scores_on_a_hand_made_confusion():
    truth = np.array([1, 1, 1, 1, 2, 2, 3, 3, 3, 3])
    prediction = np.array([1, 1, 1, 2, 2, 2, 3, 3, 1, 3])
    confusion = confusion_matrix(truth, prediction, np.array([1, 2, 3]))
    np.testing.assert_array_equal(confusion, [[3, 1, 0], [0, 2, 0], [1, 0, 3]])
    scores, per_class = classification_scores(confusion)
    assert scores["OA"] == pytest.approx(0.8)
    np.testing.assert_allclose(per_class, [0.75, 1.0, 0.75])
    assert scores["AA"] == pytest.approx(2.5 / 3)
    # p_e = (4*4 + 2*3 + 4*3) / 100 = 0.34
    assert scores["kappa"] == pytest.approx((0.8 - 0.34) / (1 - 0.34))


_WHUHI = Path("data/hyperspectral")


@pytest.mark.skipif(
    not (_WHUHI / SCENES["whuhi-longkou"]["labels"][0]).exists(),
    reason="WHU-Hi data not unpacked in data/hyperspectral/whuhi",
)
def test_official_split_is_a_partition_of_the_ground_truth():
    _, labels, n_classes = read_scene("whuhi-longkou", _WHUHI)
    train, test = read_split("whuhi-longkou", _WHUHI, 25)
    assert not np.any((train > 0) & (test > 0))
    np.testing.assert_array_equal(np.where(train > 0, train, test), labels)
    np.testing.assert_array_equal(
        np.bincount(train[train > 0], minlength=n_classes + 1)[1:], 25)
