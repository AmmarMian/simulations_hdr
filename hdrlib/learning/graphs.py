# Graph learning with elliptical likelihoods and factor models.
#
# Port of the estimators of
#
#   A. Hippert-Ferrer, F. Bouchard, A. Mian, T. Vayer and A. Breloy, "Learning
#   graphical factor models with Riemannian optimization", ECML PKDD 2023.
#   Reference code: https://github.com/ahippert/graphfactormodel
#
# in the Array API standard (numpy, torch, cupy, jax), real data, float64.
#
# The graph is read from the precision matrix P = Sigma^{-1}, where Sigma
# minimises
#
#   1/2 log det Sigma + (nu + p)/(2n) sum_i log(nu + x_i^T P x_i)     (Student t)
#   + lambda * sum_{i != j} phi_eps(P_ij)                              (sparsity)
#
# with phi_eps(t) = eps log cosh(t / eps), a smooth surrogate of |t|. Sigma is
# either any SPD matrix (geometry "spd": GGM, EGM) or a factor model
# Sigma = U S U^T + diag(d), U in Stiefel(p, k), S in SPD(k), d > 0 (geometry
# "factor": GGFM, EGFM). nu = inf gives the Gaussian likelihood.
#
# Two points worth knowing before editing this file.
#
# The factor parametrisation is invariant under (U, S) -> (U O, O^T S O) for O
# orthogonal, so the manifold is a quotient. Tangent vectors are taken
# horizontal, i.e. orthogonal to the vertical directions (U W, S W - W S), W
# skew. The 2023 version of the reference code (pymanopt 0.2.5) returned
# (u0 - u0 W, x1 + W x1 - x1 W) there instead of (u0 - x0 W, u1 + W x1 - x1 W);
# the projection only enters the transport of the conjugate gradient, so the
# optimiser still descends but stalls early, and the graphs of the article are
# those stall points. tests/test_graphs.py checks horizontality explicitly.
#
# With eps = 1e-12 (the reference value) the penalty is non-smooth for any
# practical purpose and no gradient-norm stopping rule is ever met: where the
# iteration stops then depends on the optimiser. Pick eps so that the run ends
# on ``grad_tol`` and check ``history["reason"]``.

from __future__ import annotations

import math
from typing import Optional, Sequence

from ..core.manifolds import HermitianPositiveDefinite
from ..core.optim import lbfgs, riemannian_conjugate_gradient
from ..core.xp import array_namespace, batched_inv, require_double

__all__ = [
    "FactorModelManifold",
    "factor_to_covariance",
    "smooth_abs",
    "graph_cost",
    "graph_egrad",
    "learn_graph",
    "lowrank_to_covariance",
    "adjacency_from_precision",
]


def _sym(x):
    return (x + x.mT) / 2


def _diag(x):
    xp = array_namespace(x)
    return xp.linalg.diagonal(x)


def _eye(n, like):
    xp = array_namespace(like)
    return xp.eye(n, dtype=like.dtype, device=like.device)


# ── the factor model manifold ─────────────────────────────────────────────────


def factor_to_covariance(theta):
    """Sigma = U S U^T + diag(d) for theta = (U, S, d)."""
    U, S, d = theta
    xp = array_namespace(U, S, d)
    return U @ S @ U.mT + xp.eye(d.shape[-1], dtype=d.dtype, device=d.device) * d[..., None, :]


class FactorModelManifold:
    """Quotient manifold of the factor model Sigma = U S U^T + diag(d).

    Points are lists ``[U, S, d]``: U is p x k with orthonormal columns, S is
    k x k SPD, d is a positive p-vector. The metric is the canonical metric
    of the Stiefel manifold, the affine-invariant metric on S and the
    log-metric on d:

        <u, v> = tr(u0^T (I - U U^T / 2) v0) + tr(S^-1 u1 S^-1 v1)
                 + sum(u2 v2 / d^2).
    """

    def __init__(self, n_features: int, rank: int):
        self.p = n_features
        self.k = rank

    def inner(self, x, u, v):
        xp = array_namespace(x[0])
        U, S, d = x
        stiefel = xp.sum(u[0] * (v[0] - 0.5 * U @ (U.mT @ v[0])))
        su = xp.linalg.solve(S, u[1])
        sv = xp.linalg.solve(S, v[1])
        spd = xp.sum(su * sv.mT)
        diag = xp.sum(u[2] * v[2] / d**2)
        return stiefel + spd + diag

    def norm(self, x, u):
        return array_namespace(x[0]).sqrt(self.inner(x, u, u))

    def _proj_tangent(self, x, u):
        U = x[0]
        return [u[0] - U @ _sym(U.mT @ u[0]), _sym(u[1]), u[2]]

    def _proj_horizontal(self, x, u):
        """Remove the vertical part (U W, S W - W S), W skew.

        W is the skew part of the solution X of
        -3 X + 2 (S^-1 X S + S X S^-1) = U^T u0 + 2 (u1 S^-1 - S^-1 u1).
        """
        xp = array_namespace(x[0])
        U, S, _ = x
        # In the eigenbasis S = Q diag(e) Q^T the operator is diagonal:
        # (Q^T X Q)_ij is multiplied by -3 + 2 (e_j / e_i + e_i / e_j) >= 1.
        # O(k^3) instead of the O(k^6) Kronecker solve of the reference code.
        eigvals, Q = xp.linalg.eigh(S)
        iS = (Q / eigvals[None, :]) @ Q.mT
        rhs = U.mT @ u[0] + 2 * (u[1] @ iS - iS @ u[1])
        ratio = eigvals[None, :] / eigvals[:, None]
        X = Q @ ((Q.mT @ rhs @ Q) / (-3 + 2 * (ratio + 1 / ratio))) @ Q.mT
        W = X - _sym(X)
        return [u[0] - U @ W, u[1] + W @ S - S @ W, u[2]]

    def proj(self, x, u):
        return self._proj_horizontal(x, self._proj_tangent(x, u))

    def egrad2rgrad(self, x, egrad):
        U, S, d = x
        return [egrad[0] - U @ egrad[0].mT @ U, S @ _sym(egrad[1]) @ S, d**2 * egrad[2]]

    def retr(self, x, u):
        xp = array_namespace(x[0])
        U, S, d = x
        left, _, right = xp.linalg.svd(U + u[0], full_matrices=False)
        return [
            left @ right,
            _sym(S + u[1] + 0.5 * u[1] @ xp.linalg.solve(S, u[1])),
            d + u[2] + 0.5 * u[2] ** 2 / d,
        ]

    def transp(self, x1, x2, u):
        return self.proj(x2, u)

    def differential_adjoint(self, x, G):
        """Pull a symmetric Euclidean gradient in Sigma back to (U, S, d)."""
        U, S, _ = x
        return [2 * G @ U @ S, U.mT @ G @ U, _diag(G)]


# ── cost and gradient in Sigma ────────────────────────────────────────────────


def smooth_abs(t, eps: float):
    """eps * log cosh(t / eps), written so that it does not overflow."""
    xp = array_namespace(t)
    a = xp.abs(t)
    return a + eps * xp.log1p(xp.exp(-2 * a / eps)) - eps * math.log(2.0)


def _precision(sigma):
    return batched_inv(sigma)


def graph_cost(sigma, data, df: float, lam: float, eps: float):
    """Penalised negative log-likelihood (up to constants) at Sigma.

    ``data`` is n x p, centred; ``df = math.inf`` for the Gaussian model.
    """
    xp = array_namespace(sigma, data)
    n, p = data.shape
    _, logdet = xp.linalg.slogdet(sigma)
    P = _precision(sigma)
    quad = xp.sum((data @ P) * data, axis=-1)
    if math.isinf(df):
        fit = 0.5 * xp.mean(quad)
    else:
        fit = (df + p) / 2 * xp.mean(xp.log(df + quad))
    off = 1 - _eye(p, sigma)
    penalty = xp.sum(off * smooth_abs(P, eps))
    return 0.5 * logdet + fit + lam * penalty


def graph_egrad(sigma, data, df: float, lam: float, eps: float):
    """Euclidean gradient of :func:`graph_cost` with respect to Sigma."""
    xp = array_namespace(sigma, data)
    n, p = data.shape
    P = _precision(sigma)
    quad = xp.sum((data @ P) * data, axis=-1)
    weights = xp.ones_like(quad) if math.isinf(df) else (df + p) / (df + quad)
    psi = (data * weights[:, None]).mT @ data / n
    fit = 0.5 * (P - P @ psi @ P)
    off = 1 - _eye(p, sigma)
    G = off * xp.tanh(P / eps)
    return _sym(fit - lam * (P @ G @ P))


# ── estimator ─────────────────────────────────────────────────────────────────


def lowrank_to_covariance(point):
    """Sigma = L L^T + diag(d) for point = [L, d]."""
    L, d = point
    xp = array_namespace(L, d)
    return L @ L.mT + xp.eye(d.shape[-1], dtype=d.dtype, device=d.device) * d[..., None, :]


def _initial_point(data, geometry: str, rank: Optional[int]):
    xp = array_namespace(data)
    n, p = data.shape
    if geometry == "spd":
        return _eye(p, data)
    scm = data.mT @ data / n
    _, vectors = xp.linalg.eigh(scm)
    ones = xp.ones(p, dtype=data.dtype, device=data.device)
    if geometry == "lowrank":
        return [vectors[:, p - rank:], ones]
    return [vectors[:, p - rank:], _eye(rank, data), ones]


def _fit_lowrank(data, rank, df, lam, eps, init, max_iterations, grad_tol):
    """L-BFGS on z = (vec L, s), Sigma = L L^T + diag(exp(s)): unconstrained."""
    xp = array_namespace(data)
    p = data.shape[1]

    def unpack(z):
        return xp.reshape(z[: p * rank], (p, rank)), xp.exp(z[p * rank:])

    def fun_grad(z):
        L, d = unpack(z)
        sigma = lowrank_to_covariance([L, d])
        G = graph_egrad(sigma, data, df, lam, eps)
        grad = xp.concat([xp.reshape(2 * G @ L, (p * rank,)), _diag(G) * d])
        return graph_cost(sigma, data, df, lam, eps), grad

    L0, d0 = init
    z, history = lbfgs(fun_grad, xp.concat([xp.reshape(L0, (p * rank,)), xp.log(d0)]),
                       max_iterations=max_iterations, grad_tol=grad_tol)
    return list(unpack(z)), history


def learn_graph(
    data,
    geometry: str = "spd",
    rank: Optional[int] = None,
    df: float = math.inf,
    lambdas: Sequence[float] = (0.0,),
    eps: float = 1e-12,
    max_iterations: int = 1000,
    grad_tol: float = 1e-6,
    min_step: float = 1e-10,
    init=None,
):
    """Learn a graph by penalised elliptical maximum likelihood.

    The lambdas are run in order, each one warm-started from the previous
    solution, as in the reference code; the last one is returned.

    Geometries: ``"spd"`` (Sigma SPD, Riemannian CG), ``"factor"`` (quotient
    manifold [U, S, d], Riemannian CG, as in the article) and ``"lowrank"``
    (the same model written Sigma = L L^T + diag(d), point [L, d], L-BFGS on
    (L, log d)). ``"lowrank"`` is the one to use for k >= 10 or so: the
    conjugate gradient crawls along the directions of weak factors there.
    The factor model has several local minima once k exceeds the number of
    useful factors; pass ``init`` to restart from elsewhere.

    Returns
    -------
    dict
        ``precision``, ``covariance``, ``point`` (Sigma, [U, S, d] or [L, d])
        and ``histories`` (one optimiser history per lambda).
    """
    require_double(data, "learn_graph", "The reference implementation is float64 throughout.")
    if geometry not in ("spd", "factor", "lowrank"):
        raise ValueError(f"geometry must be 'spd', 'factor' or 'lowrank', got {geometry!r}")
    if geometry in ("factor", "lowrank") and rank is None:
        raise ValueError("the factor geometry needs a rank")
    p = data.shape[1]
    x = _initial_point(data, geometry, rank) if init is None else init
    histories = []
    for lam in lambdas:
        if geometry == "lowrank":
            x, history = _fit_lowrank(data, rank, df, lam, eps, x, max_iterations, grad_tol)
            history["lambda"] = lam
            histories.append(history)
            continue
        if geometry == "spd":
            manifold = HermitianPositiveDefinite(p)

            def cost(s, lam=lam):
                return graph_cost(s, data, df, lam, eps)

            def egrad(s, lam=lam):
                return graph_egrad(s, data, df, lam, eps)
        else:
            manifold = FactorModelManifold(p, rank)

            def cost(t, lam=lam):
                return graph_cost(factor_to_covariance(t), data, df, lam, eps)

            def egrad(t, lam=lam, manifold=manifold):
                sigma_grad = graph_egrad(factor_to_covariance(t), data, df, lam, eps)
                return manifold.differential_adjoint(t, sigma_grad)
        x, history = riemannian_conjugate_gradient(
            manifold, cost, egrad, x,
            max_iterations=max_iterations, grad_tol=grad_tol, min_step=min_step,
        )
        history["lambda"] = lam
        histories.append(history)
    sigma = {"spd": lambda: x, "factor": lambda: factor_to_covariance(x),
             "lowrank": lambda: lowrank_to_covariance(x)}[geometry]()
    return {"precision": _precision(sigma), "covariance": sigma, "point": x, "histories": histories}


def adjacency_from_precision(precision, tol: float):
    """|P| with entries below ``tol`` and the diagonal set to zero."""
    xp = array_namespace(precision)
    A = xp.abs(precision)
    A = xp.where(A < tol, xp.zeros_like(A), A)
    return A * (1 - _eye(A.shape[-1], A))
