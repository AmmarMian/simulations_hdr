# Tests for the ECML23 graph learning port (hdrlib.learning.graphs).
#
# Three layers: identities of the factor manifold, finite differences, and
# agreement with the published code (fixtures written by
# 3-learning/graph_factor/make_reference.py from ahippert/graphfactormodel).

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from hdrlib.core.optim import riemannian_conjugate_gradient
from hdrlib.learning.graphs import (
    FactorModelManifold,
    adjacency_from_precision,
    factor_to_covariance,
    graph_cost,
    graph_egrad,
    learn_graph,
    smooth_abs,
)

REF = np.load(Path(__file__).parent / "reference" / "graph_factor.npz")
TAGS = ["gauss", "student"]


def to(backend, a):
    return torch.as_tensor(np.asarray(a)) if backend == "torch" else np.asarray(a)


def np_(a):
    return a.numpy() if isinstance(a, torch.Tensor) else np.asarray(a)


def random_point(rng, p=9, k=3):
    U = np.linalg.qr(rng.standard_normal((p, k)))[0]
    B = rng.standard_normal((k, k))
    return [U, B @ B.T + np.eye(k), rng.uniform(0.5, 2.0, p)]


def random_ambient(rng, p=9, k=3):
    return [rng.standard_normal((p, k)), rng.standard_normal((k, k)), rng.standard_normal(p)]


# ── the manifold ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(5))
def test_projection_is_tangent_horizontal_and_idempotent(seed):
    rng = np.random.default_rng(seed)
    man = FactorModelManifold(9, 3)
    x = random_point(rng)
    h = man.proj(x, random_ambient(rng))
    A = rng.standard_normal((3, 3))
    W = A - A.T
    vertical = [x[0] @ W, x[1] @ W - W @ x[1], np.zeros(9)]
    cos = man.inner(x, h, vertical) / (man.norm(x, h) * man.norm(x, vertical))
    assert abs(cos) < 1e-12
    assert np.linalg.norm(x[0].T @ h[0] + h[0].T @ x[0]) < 1e-12
    assert np.allclose(h[1], h[1].T, atol=1e-13)
    again = man.proj(x, h)
    for a, b in zip(again, h):
        assert np.allclose(a, b, atol=1e-11)


def test_retraction_stays_on_manifold_and_is_first_order():
    rng = np.random.default_rng(1)
    man = FactorModelManifold(9, 3)
    x = random_point(rng)
    u = man.proj(x, random_ambient(rng))
    y = man.retr(x, [1e-6 * c for c in u])
    assert np.allclose(y[0].T @ y[0], np.eye(3), atol=1e-12)
    assert np.all(np.linalg.eigvalsh(y[1]) > 0) and np.all(y[2] > 0)
    for a, b, c in zip(y, x, u):
        assert np.allclose((a - b) / 1e-6, c, atol=1e-5)


# ── cost and gradients ────────────────────────────────────────────────────────


def test_smooth_abs_matches_log_cosh_and_does_not_overflow():
    t = np.linspace(-3, 3, 13)
    assert np.allclose(smooth_abs(t, 0.5), 0.5 * np.log(np.cosh(t / 0.5)), atol=1e-14)
    assert np.allclose(smooth_abs(t, 1e-12), np.abs(t), atol=1e-11)


@pytest.mark.parametrize("df", [math.inf, 5.0])
def test_egrad_matches_finite_differences(df):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 6))
    A = rng.standard_normal((6, 6))
    sigma = A @ A.T / 6 + np.eye(6)
    E = rng.standard_normal((6, 6))
    E = E + E.T
    h = 1e-6
    fd = (graph_cost(sigma + h * E, X, df, 0.4, 0.1) - graph_cost(sigma - h * E, X, df, 0.4, 0.1)) / (2 * h)
    assert np.isclose(fd, np.sum(graph_egrad(sigma, X, df, 0.4, 0.1) * E), rtol=1e-7)


def test_riemannian_gradient_matches_directional_derivative_on_factor_manifold():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((40, 9))
    man = FactorModelManifold(9, 3)
    x = random_point(rng)

    def cost(t):
        return graph_cost(factor_to_covariance(t), X, 5.0, 0.4, 0.1)

    rgrad = man.egrad2rgrad(x, man.differential_adjoint(x, graph_egrad(factor_to_covariance(x), X, 5.0, 0.4, 0.1)))
    u = man.proj(x, random_ambient(rng))
    h = 1e-6
    fd = (cost(man.retr(x, [h * c for c in u])) - cost(man.retr(x, [-h * c for c in u]))) / (2 * h)
    assert np.isclose(fd, man.inner(x, rgrad, u), rtol=1e-6)


# ── agreement with the published code ─────────────────────────────────────────


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("tag", TAGS)
def test_cost_and_egrad_match_reference(tag, backend):
    df, lam, eps = REF[f"{tag}_params"]
    X, sigma = to(backend, REF["X"]), to(backend, REF[f"{tag}_sigma"])
    assert np.isclose(float(graph_cost(sigma, X, df, lam, eps)), REF[f"{tag}_cost"], rtol=1e-12)
    assert np.allclose(np_(graph_egrad(sigma, X, df, lam, eps)), REF[f"{tag}_egrad"], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("tag", TAGS)
def test_factor_gradients_and_projection_match_reference(tag, backend):
    df, lam, eps = REF[f"{tag}_params"]
    p, k = REF["X"].shape[1], int(REF["k"])
    man = FactorModelManifold(p, k)
    X = to(backend, REF["X"])
    x = [to(backend, REF[f"{tag}_{c}"]) for c in "USd"]
    assert np.isclose(float(graph_cost(factor_to_covariance(x), X, df, lam, eps)), REF[f"{tag}_factor_cost"], rtol=1e-12)
    eg = man.differential_adjoint(x, graph_egrad(factor_to_covariance(x), X, df, lam, eps))
    for i in range(3):
        assert np.allclose(np_(eg[i]), REF[f"{tag}_factor_egrad{i}"], rtol=1e-9, atol=1e-11)
    rg = man.egrad2rgrad(x, eg)
    for i in range(3):
        assert np.allclose(np_(rg[i]), REF[f"{tag}_factor_rgrad{i}"], rtol=1e-9, atol=1e-11)
    pr = man.proj(x, [to(backend, REF[f"{tag}_amb{i}"]) for i in range(3)])
    for i in range(3):
        assert np.allclose(np_(pr[i]), REF[f"{tag}_proj{i}"], rtol=1e-9, atol=1e-11)


# ── the optimiser and the estimator ───────────────────────────────────────────


def test_conjugate_gradient_reaches_the_gaussian_mle():
    """Without penalty the SPD minimiser is the sample covariance."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((200, 5)) @ np.diag([1, 2, 3, 0.5, 1.5])
    out = learn_graph(X, geometry="spd", lambdas=[0.0], grad_tol=1e-7, max_iterations=500)
    assert out["histories"][-1]["final_grad_norm"] < 1e-7
    assert np.allclose(out["covariance"], X.T @ X / 200, rtol=1e-5)  # error ~ grad_tol * condition


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_factor_estimator_converges_and_backends_agree(backend):
    rng = np.random.default_rng(6)
    L = rng.standard_normal((12, 2))
    X = rng.standard_normal((300, 2)) @ L.T + 0.5 * rng.standard_normal((300, 12))
    out = learn_graph(to(backend, X), geometry="factor", rank=2, df=5.0, lambdas=[0.05],
                      eps=1e-2, grad_tol=1e-5, max_iterations=3000)
    assert out["histories"][-1]["final_grad_norm"] < 1e-5
    ref = learn_graph(X, geometry="factor", rank=2, df=5.0, lambdas=[0.05],
                      eps=1e-2, grad_tol=1e-5, max_iterations=3000)
    # Same stopping tolerance, different rounding: compare in norm.
    diff = np.linalg.norm(np_(out["covariance"]) - ref["covariance"]) / np.linalg.norm(ref["covariance"])
    assert diff < 1e-5


def test_learn_graph_refuses_single_precision():
    with pytest.raises(TypeError):
        learn_graph(np.ones((10, 3), dtype=np.float32))


def test_adjacency_thresholds_and_clears_diagonal():
    P = np.array([[2.0, -0.5, 1e-3], [-0.5, 1.0, 0.2], [1e-3, 0.2, 3.0]])
    A = adjacency_from_precision(P, 1e-2)
    assert np.array_equal(A, np.array([[0, 0.5, 0], [0.5, 0, 0.2], [0, 0.2, 0]]))


def test_conjugate_gradient_reports_budget_exhaustion():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((50, 4))
    from hdrlib.core.manifolds import HermitianPositiveDefinite
    _, hist = riemannian_conjugate_gradient(
        HermitianPositiveDefinite(4),
        lambda s: graph_cost(s, X, math.inf, 0.0, 1.0),
        lambda s: graph_egrad(s, X, math.inf, 0.0, 1.0),
        np.eye(4), max_iterations=2, grad_tol=0.0,
    )
    assert hist["reason"] == "max_iterations" and hist["iterations"] == 2


# --- low-rank parametrisation and L-BFGS ------------------------------------

def test_lbfgs_quadratic():
    from hdrlib.core.optim import lbfgs
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 30))
    A = A @ A.T / 30 + 0.1 * np.eye(30)
    b = rng.standard_normal(30)
    z, h = lbfgs(lambda z: (0.5 * z @ A @ z - b @ z, A @ z - b), np.zeros(30), grad_tol=1e-8, max_iterations=5000)
    assert h["final_grad_norm"] < 1e-6  # float64 Armijo floor, as for the CG
    np.testing.assert_allclose(z, np.linalg.solve(A, b), rtol=1e-6, atol=1e-6)


def test_lowrank_matches_factor_model():
    """Same model, two parametrisations: at k = 3 the minimiser is unique, both must agree."""
    from hdrlib.learning.graphs import learn_graph
    rng = np.random.default_rng(1)
    W = rng.standard_normal((12, 3))
    X = rng.standard_normal((200, 3)) @ W.T + 0.5 * rng.standard_normal((200, 12))
    kw = dict(rank=3, df=5.0, lambdas=[0.01], eps=1e-3, max_iterations=20000, grad_tol=1e-7)
    a = learn_graph(X, geometry="factor", **kw)
    b = learn_graph(X, geometry="lowrank", **kw)
    assert b["histories"][-1]["final_grad_norm"] < 1e-5
    assert abs(a["histories"][-1]["cost"][-1] - b["histories"][-1]["cost"][-1]) < 1e-7
    assert np.linalg.norm(a["covariance"] - b["covariance"]) / np.linalg.norm(a["covariance"]) < 1e-4


def test_lowrank_backends_agree():
    torch = pytest.importorskip("torch")
    from hdrlib.learning.graphs import learn_graph
    rng = np.random.default_rng(2)
    X = rng.standard_normal((100, 10))
    kw = dict(geometry="lowrank", rank=2, df=np.inf, lambdas=[0.02], eps=1e-3, max_iterations=3000, grad_tol=1e-7)
    a = learn_graph(X, **kw)["covariance"]
    b = learn_graph(torch.as_tensor(X), **kw)["covariance"].numpy()
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-6
