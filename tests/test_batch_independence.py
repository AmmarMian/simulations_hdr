# Each batch element (a pixel, a Monte Carlo trial) must be estimated on its own.
#
# The tiling processors split a map into tiles and the GPU backends do it by
# default, so any reduction over the batch inside an estimator makes the
# result depend on the tiling. These tests run a batch whole and in two halves
# and require the same numbers.

import numpy as np
import pytest

from hdrlib.core.devices import to_device, to_numpy
from tests.conftest import XP_BACKEND_PARAMS

BACKENDS = XP_BACKEND_PARAMS


def _data(n_batch, T, N, p, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_batch, T, N, p)) + 1j * rng.standard_normal((n_batch, T, N, p))
    # Texture scales that differ across the batch and jump from one date to the
    # next, with heavy-tailed samples: the gradient steps hit the texture cap,
    # and the elements where it binds would have capped all the others.
    x *= rng.uniform(0.05, 20.0, (n_batch, T, 1, 1))
    x *= np.sqrt(rng.pareto(1.5, (n_batch, T, N, 1)) + 0.1)
    return x.astype(np.complex128)


def _whole_vs_halves(fn, X, backend_name):
    k = X.shape[0] // 2
    whole = fn(to_device(X, backend_name))
    halves = [fn(to_device(part, backend_name)) for part in (X[:k], X[k:])]
    for w, h0, h1 in zip(whole, *halves):
        np.testing.assert_allclose(
            to_numpy(w), np.concatenate([to_numpy(h0), to_numpy(h1)]), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("step_rule", ["armijo", "fixed"])
def test_online_kronecker_estimator(backend_name, step_rule):
    from hdrlib.sar.estimation_online import OnlineKroneckerEstimator

    X = _data(8, 4, 20, 6)

    def run(Xd):
        est = OnlineKroneckerEstimator(2, 3, 20, step_rule=step_rule)
        for t in range(Xd.shape[1]):
            A, B, tau = est.update(Xd[:, t, ...])
        return A, B, tau

    _whole_vs_halves(run, X, backend_name)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_online_scaled_gaussian_estimator_fixed_step(backend_name):
    from hdrlib.sar.estimation_online import OnlineScaledGaussianEstimator

    X = _data(8, 4, 20, 3)

    def run(Xd):
        est = OnlineScaledGaussianEstimator(3, 20, step_rule="fixed")
        for t in range(Xd.shape[1]):
            out = est.update(Xd[:, t, ...])
        return out

    _whole_vs_halves(run, X, backend_name)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_kronecker_riemannian_gd_h0(backend_name):
    from hdrlib.sar.estimation_kronecker import kronecker_riemannian_gd_h0

    X = _data(8, 3, 20, 6)
    _whole_vs_halves(
        lambda Xd: kronecker_riemannian_gd_h0(Xd, 2, 3, iter_max=50),
        X, backend_name)


def test_online_kronecker_warm_start_is_unit_determinant():
    """The MM warm start is moved onto det(A) = det(B) = 1 with tau rescaled,
    so the covariance tau * (A (x) B) is the MM one and the first gradient
    step does not rescale it behind tau's back."""
    import numpy as np
    from hdrlib.sar.estimation_kronecker import kronecker_mm_h0
    from hdrlib.sar.estimation_online import OnlineKroneckerEstimator
    a, b, N = 3, 4, 13
    rng = np.random.default_rng(0)
    r = 0.3 + 0.7j
    C = np.array([[r ** (j - i) if j >= i else np.conj(r) ** (i - j) for j in range(a * b)]
                  for i in range(a * b)])
    X = (rng.standard_normal((5, N, a * b)) + 1j * rng.standard_normal((5, N, a * b))) \
        @ np.linalg.cholesky(C).T
    est = OnlineKroneckerEstimator(a, b, N, step_rule="fixed")
    A, B, tau = est.update(X)
    np.testing.assert_allclose(np.abs(np.linalg.det(A)), 1, rtol=1e-10)
    np.testing.assert_allclose(np.abs(np.linalg.det(B)), 1, rtol=1e-10)
    A0, B0, t0 = kronecker_mm_h0(X[:, None], a, b)
    lhs = np.kron(A[0], B[0]) * tau[0, 0, 0]
    rhs = np.kron(A0[0], B0[0]) * t0[0, 0]
    np.testing.assert_allclose(lhs, rhs, rtol=1e-8, atol=1e-10)
