# Generic Riemannian conjugate gradient, written against the Array API standard
# Author: Ammar Mian
#
# A point may be a single array or a list/tuple of arrays (product manifolds).
# The manifold only has to provide ``inner``, ``retr``, ``transp`` and
# ``egrad2rgrad``; tangent vectors are combined here with ``_lincomb``.
#
# The scheme follows Manopt's ``conjugategradient`` with the Hestenes-Stiefel+
# rule and the backtracking line search of ``linesearch.m``, which is what
# pymanopt uses by default. The stopping test that matters is the gradient
# norm: a run that stops on the step size or on the iteration budget is
# reported as such in ``history["reason"]``, never silently accepted.
#
# ``lbfgs`` is a plain Euclidean L-BFGS on a flat array, for problems that a
# reparametrisation makes unconstrained (e.g. Sigma = L L^T + diag(exp(s))):
# on the factor model it is 2 to 10 times faster than the conjugate gradient
# on the quotient manifold, because it absorbs the ill-conditioning that weak
# factors create.

from __future__ import annotations

import math
from typing import Callable, Optional

from .xp import to_scalar

__all__ = ["riemannian_conjugate_gradient", "lbfgs"]


def _lincomb(a: float, u, b: float = 0.0, v=None):
    """a*u + b*v for arrays or lists of arrays."""
    if isinstance(u, (list, tuple)):
        if v is None:
            return [a * ui for ui in u]
        return [a * ui + b * vi for ui, vi in zip(u, v)]
    return a * u if v is None else a * u + b * v


def _inner(manifold, x, u, v) -> float:
    return float(to_scalar(manifold.inner(x, u, v)))


def _backtracking(
    manifold,
    cost: Callable,
    x,
    direction,
    f0: float,
    df0: float,
    previous_f0: Optional[float],
    contraction: float = 0.5,
    optimism: float = 2.0,
    sufficient_decrease: float = 1e-4,
    max_backtracks: int = 25,
    initial_step: float = 1.0,
):
    """Armijo backtracking along ``retr(x, alpha*direction)`` (Manopt's linesearch.m).

    ``df0`` is the directional derivative <grad, direction>, negative for a
    descent direction. The first trial step assumes the cost will decrease as
    much as at the previous iteration, times ``optimism``.
    """
    norm_d = math.sqrt(max(_inner(manifold, x, direction, direction), 0.0))
    if previous_f0 is not None:
        alpha = optimism * 2 * (f0 - previous_f0) / df0
    else:
        alpha = initial_step / norm_d
    if not alpha > 0:
        alpha = initial_step / norm_d

    new_x = manifold.retr(x, _lincomb(alpha, direction))
    new_f = float(to_scalar(cost(new_x)))
    backtracks = 0
    while new_f > f0 + sufficient_decrease * alpha * df0 and backtracks < max_backtracks:
        alpha *= contraction
        new_x = manifold.retr(x, _lincomb(alpha, direction))
        new_f = float(to_scalar(cost(new_x)))
        backtracks += 1
    if new_f > f0:  # no decrease at all: stay put
        return x, f0, 0.0, 0.0
    return new_x, new_f, alpha, alpha * norm_d


def riemannian_conjugate_gradient(
    manifold,
    cost: Callable,
    egrad: Callable,
    x0,
    max_iterations: int = 1000,
    grad_tol: float = 1e-6,
    min_step: float = 1e-10,
    record_every: int = 1,
):
    """Minimise ``cost`` on ``manifold`` by Riemannian conjugate gradient.

    Parameters
    ----------
    manifold
        Object with ``inner``, ``retr``, ``transp`` and ``egrad2rgrad``.
    cost, egrad
        Cost and Euclidean gradient at a point (same structure as the point).
    x0
        Starting point.
    max_iterations, grad_tol, min_step
        Stopping rules: Riemannian gradient norm below ``grad_tol``, accepted
        step length (in the metric) below ``min_step``, or the budget.

    Returns
    -------
    x, history
        Final point; ``history`` holds ``cost``, ``grad_norm`` (every
        ``record_every`` iterations), ``iterations``, ``reason`` and
        ``final_grad_norm``. In float64 the Armijo test stops certifying
        decrease once the gradient norm is near sqrt(machine eps * |f|), so a
        ``min_step`` stop with a small ``final_grad_norm`` is a converged run.
    """
    x = x0
    f = float(to_scalar(cost(x)))
    grad = manifold.egrad2rgrad(x, egrad(x))
    grad_sq = _inner(manifold, x, grad, grad)
    direction = _lincomb(-1.0, grad)
    history = {"cost": [f], "grad_norm": [math.sqrt(grad_sq)], "iterations": 0, "reason": ""}
    previous_f = None

    for it in range(1, max_iterations + 1):
        if math.sqrt(grad_sq) < grad_tol:
            history["reason"] = "grad_tol"
            break
        df0 = _inner(manifold, x, grad, direction)
        if df0 >= 0:  # not a descent direction: restart on the gradient
            direction = _lincomb(-1.0, grad)
            df0 = -grad_sq
        new_x, new_f, alpha, step = _backtracking(manifold, cost, x, direction, f, df0, previous_f)
        if step < min_step:
            # The first trial step is extrapolated from the previous decrease,
            # which near convergence is at rounding level: retry once along
            # the gradient from a standard step before giving up.
            direction = _lincomb(-1.0, grad)
            df0 = -grad_sq
            new_x, new_f, alpha, step = _backtracking(manifold, cost, x, direction, f, df0, None)
        previous_f = f
        if step < min_step:
            history["reason"] = "min_step"
            history["iterations"] = it - 1
            break

        new_grad = manifold.egrad2rgrad(new_x, egrad(new_x))
        new_grad_sq = _inner(manifold, new_x, new_grad, new_grad)
        old_grad = manifold.transp(x, new_x, grad)
        old_dir = manifold.transp(x, new_x, direction)
        diff = _lincomb(1.0, new_grad, -1.0, old_grad)
        denom = _inner(manifold, new_x, diff, old_dir)
        beta = max(0.0, _inner(manifold, new_x, new_grad, diff) / denom) if denom != 0 else 0.0
        direction = _lincomb(-1.0, new_grad, beta, old_dir)

        x, f, grad, grad_sq = new_x, new_f, new_grad, new_grad_sq
        history["iterations"] = it
        if it % record_every == 0:
            history["cost"].append(f)
            history["grad_norm"].append(math.sqrt(grad_sq))
    else:
        history["reason"] = "max_iterations"
    history["final_grad_norm"] = math.sqrt(grad_sq)
    return x, history


def lbfgs(
    fun_grad: Callable,
    z0,
    max_iterations: int = 20000,
    grad_tol: float = 1e-6,
    min_step: float = 1e-12,
    memory: int = 30,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_line_search: int = 40,
    record_every: int = 1,
):
    """Minimise ``fun_grad(z) -> (f, grad)`` over a flat array by L-BFGS.

    Two-loop recursion with ``memory`` pairs and a weak Wolfe line search
    (bisection / doubling). Pairs with non-positive curvature are skipped. The
    history has the same keys as :func:`riemannian_conjugate_gradient`.
    """
    from .xp import array_namespace

    xp = array_namespace(z0)

    def dot(a, b):
        return float(to_scalar(xp.sum(a * b)))

    z = z0
    f, g = fun_grad(z)
    f = float(to_scalar(f))
    pairs = []  # (s, y, rho)
    history = {"cost": [f], "grad_norm": [math.sqrt(dot(g, g))], "iterations": 0, "reason": ""}
    for it in range(1, max_iterations + 1):
        gnorm = math.sqrt(dot(g, g))
        if gnorm < grad_tol:
            history["reason"] = "grad_tol"
            break
        q = g
        alphas = []
        for s_, y_, rho in reversed(pairs):
            a = rho * dot(s_, q)
            alphas.append(a)
            q = q - a * y_
        if pairs:
            s_, y_, _ = pairs[-1]
            q = q * (dot(s_, y_) / dot(y_, y_))
        for (s_, y_, rho), a in zip(pairs, reversed(alphas)):
            b = rho * dot(y_, q)
            q = q + (a - b) * s_
        d = -q
        slope = dot(g, d)
        if slope >= 0:
            pairs.clear()
            d = -g
            slope = -gnorm**2
        step = 1.0 if pairs else min(1.0, 1.0 / gnorm)
        lo, hi = 0.0, math.inf
        accepted = None
        for _ in range(max_line_search):
            z1 = z + step * d
            f1, g1 = fun_grad(z1)
            f1 = float(to_scalar(f1))
            if not math.isfinite(f1) or f1 > f + c1 * step * slope:
                hi = step
            elif dot(g1, d) < c2 * slope:
                lo = step
                accepted = (z1, f1, g1, step)
            else:
                accepted = (z1, f1, g1, step)
                break
            step = (lo + hi) / 2 if math.isfinite(hi) else 2 * step
        if accepted is None or accepted[1] > f:
            history["reason"] = "min_step"
            history["iterations"] = it - 1
            break
        z1, f1, g1, step = accepted
        s_vec, y_vec = z1 - z, g1 - g
        sy = dot(s_vec, y_vec)
        if sy > 1e-10 * math.sqrt(dot(s_vec, s_vec) * dot(y_vec, y_vec)):
            pairs.append((s_vec, y_vec, 1.0 / sy))
            if len(pairs) > memory:
                pairs.pop(0)
        small = step * math.sqrt(dot(d, d)) < min_step
        z, f, g = z1, f1, g1
        history["iterations"] = it
        if it % record_every == 0:
            history["cost"].append(f)
            history["grad_norm"].append(math.sqrt(dot(g, g)))
        if small:
            history["reason"] = "min_step"
            break
    else:
        history["reason"] = "max_iterations"
    history["final_grad_norm"] = math.sqrt(dot(g, g))
    return z, history
