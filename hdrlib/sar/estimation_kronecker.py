# Kronecker-structured covariance estimation via MM algorithm
# Reference: Y. Sun, P. Babu and D. P. Palomar, "Robust estimation of
# structured covariance matrix for heavy-tailed elliptical distributions",
# IEEE Transactions on Signal Processing, 64(14):3576-3590, 2016.
# doi:10.1109/TSP.2016.2546222
# Author: Ammar Mian

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from ..core.estimation import _usable_hpd
from ..core.manifolds import sqrtm_psd, inv_sqrtm_invsqrtm_psd, KroneckerHermitianPositiveScaledGaussian
from ..core.xp import (
    array_namespace,
    batched_inv,
    device,
    herm,
    is_torch_namespace,
)

if TYPE_CHECKING:
    from ..core.xp import Array


def _trace(X):
    """Trace of a stack of square matrices ``(..., n, n) -> (...,)``."""
    xp = array_namespace(X)
    return xp.sum(xp.linalg.diagonal(X), axis=-1)


# -----------------------------------------------------------------------
# MPS path: the same algebra, without per-sample products
# -----------------------------------------------------------------------
#
# Every product below is one small matrix against each of the N samples
# M_n (b×a) of a pixel. Written as a stack, that is N·(pixels) products of
# 3×3 or 4×4 matrices, which torch's MPS matmul runs ~12x slower than the CPU
# does. Stored once per estimate as (b, N, a) and (a, N, b), the samples turn
# each of those stacks into a single wide product per pixel, and the
# per-sample trace into an elementwise product.
#
# On the CPU the reshuffling costs more than it saves, so only MPS takes this
# path; every other backend runs the per-sample code, unchanged.


def _use_mps_layout(X) -> bool:
    xp = array_namespace(X)
    return is_torch_namespace(xp) and X.device.type == "mps"


def _kronecker_layouts(M_i: Array) -> Tuple[Array, Array]:
    """``(..., N, b, a)`` → ``Lb (..., b, N, a)`` and ``La (..., a, N, b)``.

    ``Lb[..., k, n, j] = La[..., j, n, k] = M_i[..., n, k, j]``, both contiguous.
    """
    xp = array_namespace(M_i)
    n = M_i.ndim
    Lb = xp.moveaxis(M_i, -3, -2).contiguous()  # torch only (MPS path)
    La = xp.permute_dims(M_i, (*range(n - 3), n - 1, n - 3, n - 2)).contiguous()
    return Lb, La


def _kronecker_wide_products(
    Lb: Array, La: Array, iA: Array, iB: Array
) -> Tuple[Array, Array, Array]:
    """``iB M_n`` and ``M_n iA`` for every n, in layout Lb, and the quadratic forms.

    Returns
    -------
    Y : Array of shape (..., b, N, a)
        ``iB @ M_n``.
    U : Array of shape (..., b, N, a)
        ``M_n @ iA``.
    Q : Array of shape (..., N)
        ``Re tr(iA M_n^H iB M_n) = Re Σ conj(Y_n) ⊙ U_n``, which holds
        because iB is Hermitian.
    """
    import torch  # this layout is only used on torch-mps

    xp = array_namespace(Lb, La, iA, iB)
    *s, b, N, a = Lb.shape
    Y = xp.reshape(iB @ xp.reshape(Lb, (*s, b, N * a)), (*s, b, N, a))
    U_T = xp.reshape(iA.mT @ xp.reshape(La, (*s, a, N * b)), (*s, a, N, b))  # (M_n iA)^T
    U = xp.moveaxis(xp.moveaxis(U_T, -1, -3), -1, -2).contiguous()
    # Re(conj(y) u) = Re y Re u + Im y Im u, summed on a real view: a reduction
    # over the complex tensor itself is ~20x slower on MPS.
    Q = xp.reshape(torch.view_as_real(Y) * torch.view_as_real(U), (*s, b, N, 2 * a))
    return Y, U, xp.sum(xp.sum(Q, axis=-1), axis=-2)


def _kronecker_weighted_sums(
    Lb: Array, Y: Array, U: Array, w: Array
) -> Tuple[Array, Array]:
    """``Σ_n w_n M_n^H iB M_n`` (a×a) and ``Σ_n w_n M_n iA M_n^H`` (b×b).

    *w* has shape ``(..., N)``; *Y*, *U* come from :func:`_kronecker_wide_products`.
    """
    xp = array_namespace(Lb, Y, U, w)
    *s, b, N, a = Lb.shape
    w = xp.astype(w[..., None, :, None], Lb.dtype)
    S_A = herm(xp.reshape(Lb, (*s, b * N, a))) @ xp.reshape(Y * w, (*s, b * N, a))
    S_B = xp.reshape(U * w, (*s, b, N * a)) @ herm(xp.reshape(Lb, (*s, b, N * a)))
    return S_A, S_B


def _kronecker_quadratic_forms(
    M_i: Array,
    iA: Array,
    iB: Array,
) -> Array:
    """Per-sample quadratic forms via the Kronecker trace identity.

    For x = vec_col(M_i[n]):
        Q[n] = Re(trace(A^{-1} M_i[n]^H B^{-1} M_i[n])) = Re(x^H Sigma^{-1} x)
    with Sigma = kron(A^T, B) = kron(conj(A), B), since
    vec(M)^H (A^T (x) B)^{-1} vec(M) = trace(M^H B^{-1} M A^{-1}).

    CONVENTION. The A factor estimated everywhere in this module is therefore
    the TRANSPOSE of the A of the model Sigma = A (x) B: feeding data whose
    covariance is A (x) B back through these routines returns conj(A), not A.
    Detection statistics are unaffected (they only depend on the fitted Sigma),
    but any comparison of an estimate against a ground-truth A must conjugate
    one side -- see sar.icrb.kronecker_component_errors, which does it.

    Parameters
    ----------
    M_i : Array of shape (..., N, b, a)
        Data in matrix form (Fortran reshape of last axis).
    iA : Array of shape (..., a, a)
        Inverse of A factor.
    iB : Array of shape (..., b, b)
        Inverse of B factor.

    Returns
    -------
    Array of shape (..., N)
        Per-sample quadratic forms.
    """
    xp = array_namespace(M_i, iA, iB)
    if _use_mps_layout(M_i):
        return _kronecker_wide_products(*_kronecker_layouts(M_i), iA, iB)[2]
    # iB @ M_i: (..., 1, b, b) @ (..., N, b, a) -> (..., N, b, a)
    iB_M = iB[..., None, :, :] @ M_i
    # M_i^H @ iB @ M_i: (..., N, a, b) @ (..., N, b, a) -> (..., N, a, a)
    MH_iB_M = herm(M_i) @ iB_M
    # iA @ (M_i^H @ iB @ M_i): (..., 1, a, a) @ (..., N, a, a) -> (..., N, a, a)
    iA_MH_iB_M = iA[..., None, :, :] @ MH_iB_M
    return xp.real(_trace(iA_MH_iB_M))  # (..., N)


def _kronecker_mm_step(
    M_i: Array,
    A: Array,
    B: Array,
    N_eff: int,
    a: int,
    b: int,
    layouts: "Tuple[Array, Array] | None" = None,
) -> Tuple[Array, Array]:
    """One MM geodesic update step for (A, B).

    Parameters
    ----------
    M_i : Array of shape (..., N_eff, b, a)
        Data in matrix form. N_eff = N for H1, T*N for H0.
    A : Array of shape (..., a, a)
    B : Array of shape (..., b, b)
    N_eff : int
        Total number of samples used in the sum.
    a, b : int
        Kronecker factor sizes.
    layouts : tuple of Array, optional
        ``_kronecker_layouts(M_i)``, for the MPS path. The loops pass it so the
        layouts are built once per estimate rather than once per iteration.

    Returns
    -------
    A_new : Array of shape (..., a, a)
    B_new : Array of shape (..., b, b)
    """
    xp = array_namespace(M_i, A, B)

    iA, sqrtm_A, isqrtm_A = inv_sqrtm_invsqrtm_psd(A)
    iB, sqrtm_B, isqrtm_B = inv_sqrtm_invsqrtm_psd(B)

    if _use_mps_layout(M_i):
        Lb, La = layouts if layouts is not None else _kronecker_layouts(M_i)
        Y, U, denominators = _kronecker_wide_products(Lb, La, iA, iB)
        S_A, S_B = _kronecker_weighted_sums(Lb, Y, U, 1.0 / denominators)
        M_A, M_B = (a / N_eff) * S_A, (b / N_eff) * S_B
        A_new = sqrtm_A @ sqrtm_psd(isqrtm_A @ M_A @ isqrtm_A) @ sqrtm_A
        B_new = sqrtm_B @ sqrtm_psd(isqrtm_B @ M_B @ isqrtm_B) @ sqrtm_B
        return A_new, B_new

    # M_num_A[n] = M_i[n]^H @ iB @ M_i[n]: (..., N_eff, a, a)
    iB_M = iB[..., None, :, :] @ M_i  # (..., N_eff, b, a)
    M_num_A = herm(M_i) @ iB_M  # (..., N_eff, a, a)

    # denominators[n] = Re(trace(iA @ M_num_A[n])): (..., N_eff)
    denominators = xp.real(_trace(iA[..., None, :, :] @ M_num_A))

    # M_A = (a / N_eff) * sum_n M_num_A[n] / denom[n]: (..., a, a)
    M_A = (a / N_eff) * xp.sum(M_num_A / denominators[..., None, None], axis=-3)

    # M_num_B[n] = M_i[n] @ iA @ M_i[n]^H: (..., N_eff, b, b)
    M_num_B = (M_i @ iA[..., None, :, :]) @ herm(M_i)
    M_B = (b / N_eff) * xp.sum(M_num_B / denominators[..., None, None], axis=-3)

    # Geodesic update: A_new = sqrtm(A) @ sqrtm(isqrtm(A) @ M_A @ isqrtm(A)) @ sqrtm(A)
    A_new = sqrtm_A @ sqrtm_psd(isqrtm_A @ M_A @ isqrtm_A) @ sqrtm_A
    B_new = sqrtm_B @ sqrtm_psd(isqrtm_B @ M_B @ isqrtm_B) @ sqrtm_B

    return A_new, B_new


def kronecker_mm_h1(
    X: Array,
    a: int,
    b: int,
    tol: float = 1e-4,
    iter_max: int = 30,
) -> Tuple[Array, Array, Array]:
    """Per-date Kronecker MM estimator (H1 model).

    Estimates one (A_t, B_t) per time date independently, treating
    the T dimension as part of the batch.

    Parameters
    ----------
    X : Array of shape (..., T, N, p) where p = a*b
    a, b : int
        Kronecker factor sizes.
    tol : float
        Convergence tolerance on relative Frobenius norm.
    iter_max : int
        Maximum number of iterations.

    Returns
    -------
    A : Array of shape (..., T, a, a)
    B : Array of shape (..., T, b, b)
    tau : Array of shape (..., T, N)
        Per-sample textures tau_{t,n} = Q_{t,n} / p.
    """
    xp = array_namespace(X)
    dev = device(X)
    N = X.shape[-2]
    batch_shape = X.shape[:-2]  # (..., T)

    # Fortran reshape: x of shape (p,) -> M of shape (b, a)
    # Equivalent to C reshape to (a, b) then swapaxes(-1, -2)
    M_i = xp.reshape(X, (*X.shape[:-1], a, b)).mT  # (..., T, N, b, a)

    eye_a = xp.eye(a, dtype=X.dtype, device=dev)
    eye_b = xp.eye(b, dtype=X.dtype, device=dev)
    A = xp.asarray(xp.broadcast_to(eye_a, batch_shape + (a, a)), copy=True)
    B = xp.asarray(xp.broadcast_to(eye_b, batch_shape + (b, b)), copy=True)

    layouts = _kronecker_layouts(M_i) if _use_mps_layout(X) else None
    converged = xp.zeros(batch_shape, dtype=xp.bool, device=dev)
    for _ in range(iter_max):
        A_new, B_new = _kronecker_mm_step(M_i, A, B, N, a, b, layouts)

        delta_A = xp.linalg.matrix_norm(A_new - A) / xp.linalg.matrix_norm(A)
        delta_B = xp.linalg.matrix_norm(B_new - B) / xp.linalg.matrix_norm(B)
        converged = converged | ((delta_A <= tol) & (delta_B <= tol))
        mask = (~converged)[..., None, None]
        A = xp.where(mask, A_new, A)
        B = xp.where(mask, B_new, B)
        del A_new, B_new, delta_A, delta_B, mask

    iA = batched_inv(A)
    iB = batched_inv(B)
    tau = _kronecker_quadratic_forms(M_i, iA, iB) / (a * b)  # (..., T, N)

    return A, B, tau


def kronecker_mm_h0(
    X: Array,
    a: int,
    b: int,
    tol: float = 1e-4,
    iter_max: int = 30,
) -> Tuple[Array, Array, Array]:
    """Joint Kronecker MM estimator (H0 model).

    Estimates a single (A, B) shared across all T dates by pooling
    all T*N samples together.

    Parameters
    ----------
    X : Array of shape (..., T, N, p) where p = a*b
    a, b : int
        Kronecker factor sizes.
    tol : float
        Convergence tolerance on relative Frobenius norm.
    iter_max : int
        Maximum number of iterations.

    Returns
    -------
    A : Array of shape (..., a, a)
    B : Array of shape (..., b, b)
    tau : Array of shape (..., N)
        Per-sample textures tau_n = mean_t Q_{t,n} / p.
    """
    xp = array_namespace(X)
    dev = device(X)
    T = X.shape[-3]
    N = X.shape[-2]
    batch_shape = X.shape[:-3]  # (...)

    # Fortran reshape: (..., T, N, b, a)
    M_i = xp.reshape(X, (*X.shape[:-1], a, b)).mT

    # Pool T and N into a single dimension for the MM step
    M_i_flat = xp.reshape(M_i, (*batch_shape, T * N, b, a))  # (..., T*N, b, a)

    eye_a = xp.eye(a, dtype=X.dtype, device=dev)
    eye_b = xp.eye(b, dtype=X.dtype, device=dev)
    A = xp.asarray(xp.broadcast_to(eye_a, batch_shape + (a, a)), copy=True)
    B = xp.asarray(xp.broadcast_to(eye_b, batch_shape + (b, b)), copy=True)

    layouts = _kronecker_layouts(M_i_flat) if _use_mps_layout(X) else None
    converged = xp.zeros(batch_shape, dtype=xp.bool, device=dev)
    for _ in range(iter_max):
        A_new, B_new = _kronecker_mm_step(
            M_i_flat, A, B, T * N, a, b, layouts
        )

        delta_A = xp.linalg.matrix_norm(A_new - A) / xp.linalg.matrix_norm(A)
        delta_B = xp.linalg.matrix_norm(B_new - B) / xp.linalg.matrix_norm(B)
        converged = converged | ((delta_A <= tol) & (delta_B <= tol))
        mask = (~converged)[..., None, None]
        A = xp.where(mask, A_new, A)
        B = xp.where(mask, B_new, B)
        del A_new, B_new, delta_A, delta_B, mask

    # tau_n = mean_t Q_{t,n} / p  (average quadratic form over dates)
    iA = batched_inv(A)
    iB = batched_inv(B)
    Q = _kronecker_quadratic_forms(M_i_flat, iA, iB)  # (..., T*N)
    Q = xp.reshape(Q, (*batch_shape, T, N))  # (..., T, N)
    tau = xp.mean(Q, axis=-2) / (a * b)  # mean over T: (..., N)

    return A, B, tau


# -----------------------------------------------------------------------
# Riemannian natural gradient for Kronecker scaled Gaussian model
# -----------------------------------------------------------------------

def _neg_log_likelihood_kronecker_scaled_gaussian(
    X: Array,
    A: Array,
    B: Array,
    tau: Array,
    a: int,
    b: int,
) -> Array:
    """Negative log-likelihood for Kronecker scaled Gaussian (det(A)=det(B)=1).

    Parameters
    ----------
    X : Array of shape (..., N, p) where p = a*b
    A : Array of shape (..., a, a)
    B : Array of shape (..., b, b)
    tau : Array of shape (..., N, 1)
    a, b : int

    Returns
    -------
    Array of shape (...)
    """
    xp = array_namespace(X, A, B, tau)
    N, p = X.shape[-2], X.shape[-1]
    M_i = xp.reshape(X, (*X.shape[:-1], a, b)).mT  # (..., N, b, a)
    iA = batched_inv(A)
    iB = batched_inv(B)
    Q = _kronecker_quadratic_forms(M_i, iA, iB)  # (..., N)
    tau_flat = tau[..., 0]  # (..., N)
    L = p * xp.log(tau_flat) + Q / tau_flat
    return xp.sum(L, axis=-1) / (N * p)


def _rgrad_kronecker_scaled_gaussian(
    X: Array,
    A: Array,
    B: Array,
    tau: Array,
    manifold: KroneckerHermitianPositiveScaledGaussian,
    a: int,
    b: int,
) -> Tuple[Array, Array, Array]:
    """Riemannian gradient of neg-log-likelihood for Kronecker scaled Gaussian.

    Gradient on the product manifold SHPD(a) x SHPD(b) x SPV(N) with FIM
    weights [b/p, a/p, 1/N]. Ported from rgrad_scaledgaussian_kronecker in
    the original non-backend-agnostic implementation.

    Parameters
    ----------
    X : Array of shape (..., N, p)
    A : Array of shape (..., a, a)
    B : Array of shape (..., b, b)
    tau : Array of shape (..., N, 1)
    manifold : KroneckerHermitianPositiveScaledGaussian
    a, b : int

    Returns
    -------
    r_A : Array of shape (..., a, a)
    r_B : Array of shape (..., b, b)
    r_tau : Array of shape (..., N)
    """
    xp = array_namespace(X, A, B, tau)
    N, p = X.shape[-2], X.shape[-1]
    M_i = xp.reshape(X, (*X.shape[:-1], a, b)).mT  # (..., N, b, a)
    M_i_H = herm(M_i)  # (..., N, a, b)

    iA = batched_inv(A)
    iB = batched_inv(B)
    tau_flat = tau[..., 0]  # (..., N)

    if _use_mps_layout(X):
        # Same gradient as below; see the MPS path at the top of the module.
        Lb, La = _kronecker_layouts(M_i)
        Y, U, Q = _kronecker_wide_products(Lb, La, iA, iB)
        S_A, S_B = _kronecker_weighted_sums(Lb, Y, U, 1.0 / xp.real(tau_flat))
        r_A = -manifold.manifolds[0].proj(A, S_A / (b * N))
        r_B = -manifold.manifolds[1].proj(B, S_B / (a * N))
        return r_A, r_B, tau_flat - Q / p

    # Gradient for A: proj_SHPD(A, M_i^H @ iB @ M_i).
    # No conjugation: with q_i = tr(A^-1 M_i^H B^-1 M_i), which is the
    # quadratic form this module actually implements (Sigma = A^T (x) B),
    # D q_i[xi_A] = -tr(A^-1 xi_A A^-1 N_A) = -<N_A, xi_A>_A with
    # N_A = M_i^H B^-1 M_i.  The conjugated form belongs to the Sigma = A (x) B
    # convention of the reference implementation, and mixing the two makes this
    # gradient inconsistent with _neg_log_likelihood_kronecker_scaled_gaussian.
    iB_M = iB[..., None, :, :] @ M_i  # (..., N, b, a)
    M_num_A = M_i_H @ iB_M  # (..., N, a, a) = M_i^H @ iB @ M_i
    weighted_A = xp.sum(M_num_A / (b * tau_flat[..., None, None]), axis=-3) / N
    r_A = -manifold.manifolds[0].proj(A, weighted_A)  # (..., a, a)

    # Gradient for B: proj_SHPD(B, M_i @ iA @ M_i^H), same argument with
    # q_i = tr(B^-1 M_i A^-1 M_i^H).
    M_grad_B = M_i @ iA[..., None, :, :] @ M_i_H  # (..., N, b, b)
    weighted_B = xp.sum(M_grad_B / (a * tau_flat[..., None, None]), axis=-3) / N
    r_B = -manifold.manifolds[1].proj(B, weighted_B)  # (..., b, b)

    # Gradient for tau: tau_n - Q_n/p
    Q = _kronecker_quadratic_forms(M_i, iA, iB)  # (..., N)
    r_tau = tau_flat - Q / p  # (..., N)

    return r_A, r_B, r_tau


def _armijo_backtracking_kronecker_scaled_gaussian(
    X: Array,
    A: Array,
    B: Array,
    tau: Array,
    r_A: Array,
    r_B: Array,
    r_tau: Array,
    manifold: KroneckerHermitianPositiveScaledGaussian,
    a: int,
    b: int,
    alpha_0: float = 1.0,
    c: float = 1e-4,
    rho: float = 0.5,
    max_backtracks: int = 30,
    alpha_0_tau: "float | None" = None,
    max_exp_tau: "float | None" = None,
) -> Tuple[Array, Array, Array, Array]:
    """Per-batch Armijo backtracking line search for Kronecker scaled Gaussian.

    Parameters
    ----------
    X : Array of shape (..., N, p)
    A, B : Arrays of shape (..., a, a) and (..., b, b)
    tau : Array of shape (..., N, 1)
    r_A, r_B : Riemannian gradients (..., a, a) and (..., b, b)
    r_tau : Riemannian gradient (..., N)
    manifold : KroneckerHermitianPositiveScaledGaussian
    a, b : int
    alpha_0_tau : separate initial step size for tau (None → use alpha_0 for all).
    max_exp_tau : if set, caps the tau exp-map argument to this value to prevent
        overshoot when tau << Q/p.  Only applied when alpha_0_tau is given.

    Returns
    -------
    alpha : Array of shape (...)
    A_new, B_new, tau_new : updated parameters
    """
    xp = array_namespace(X, A, B, tau, r_A, r_B, r_tau)
    dev = device(X)
    tau_v = tau[..., 0]  # (..., N)
    f0 = _neg_log_likelihood_kronecker_scaled_gaussian(X, A, B, tau, a, b)
    sq_grad_norm = xp.abs(xp.real(manifold.inner(
        [A, B, tau_v], [r_A, r_B, r_tau], [r_A, r_B, r_tau]
    )))
    grad_norm_finite = xp.isfinite(sq_grad_norm)

    if alpha_0_tau is not None:
        # Separate step sizes for (A, B) and tau.
        # Safety cap: clamp exp argument for tau so tau never overshoots by more
        # than exp(max_exp_tau) in one step (prevents Armijo accepting a
        # numerically huge tau that has moved past the MLE).
        alpha_AB  = xp.ones(f0.shape, dtype=f0.dtype, device=dev) * alpha_0
        alpha_tau = xp.ones(f0.shape, dtype=f0.dtype, device=dev) * alpha_0_tau
        if max_exp_tau is not None:
            # One cap per batch element, over its own N textures. A max over the
            # whole batch made every pixel's step depend on the other pixels
            # processed with it, so the maps changed with the image tiling.
            tau_v_safe = xp.where(tau_v > 1e-12, tau_v, xp.ones_like(tau_v) * 1e-12)
            max_ratio = xp.real(xp.max(xp.abs(r_tau) / tau_v_safe, axis=-1))  # f0.shape
            positive = max_ratio > 0
            cap = max_exp_tau / xp.where(positive, max_ratio, xp.ones_like(max_ratio))
            alpha_tau = xp.where(positive, xp.minimum(alpha_tau, cap), alpha_tau)
        accepted  = xp.zeros(f0.shape, dtype=xp.bool, device=dev)
        last_A, last_B, last_tau = A, B, tau

        for _ in range(max_backtracks):
            result = manifold.retr(
                [A, B, tau_v],
                [
                    -(alpha_AB[..., None, None]  * r_A),
                    -(alpha_AB[..., None, None]  * r_B),
                    -(alpha_tau[..., None] * r_tau),
                ],
            )
            A_new, B_new, tau_v_new = result[0], result[1], result[2]
            tau_new = tau_v_new[..., None]

            # Reject candidates that lost rank instead of inverting them.
            usable = (_usable_hpd(A_new) & _usable_hpd(B_new)
                      & xp.all(xp.isfinite(tau_v_new) & (tau_v_new > 0), axis=-1))
            f_new = _neg_log_likelihood_kronecker_scaled_gaussian(
                X,
                xp.where(usable[..., None, None], A_new, A),
                xp.where(usable[..., None, None], B_new, B),
                xp.where(usable[..., None, None], tau_new, tau),
                a, b,
            )
            f_new = xp.where(usable, f_new, xp.full_like(f_new, float("inf")))
            armijo_ok = xp.isfinite(f_new) & xp.where(
                grad_norm_finite,
                f_new <= f0 - c * alpha_AB * sq_grad_norm,
                f_new < f0,
            )

            newly_accepted = armijo_ok & ~accepted
            last_A    = xp.where(newly_accepted[..., None, None], A_new,   last_A)
            last_B    = xp.where(newly_accepted[..., None, None], B_new,   last_B)
            last_tau  = xp.where(newly_accepted[..., None, None], tau_new, last_tau)
            accepted  = accepted | armijo_ok
            alpha_AB  = xp.where(accepted, alpha_AB,  alpha_AB  * rho)
            alpha_tau = xp.where(accepted, alpha_tau, alpha_tau * rho)

        return alpha_AB, last_A, last_B, last_tau

    # Original joint-alpha path (backward compatible).
    alpha = xp.ones(f0.shape, dtype=f0.dtype, device=dev) * alpha_0
    accepted = xp.zeros(f0.shape, dtype=xp.bool, device=dev)
    last_A, last_B, last_tau = A, B, tau

    for _ in range(max_backtracks):
        result = manifold.retr(
            [A, B, tau_v],
            [
                -(alpha[..., None, None] * r_A),
                -(alpha[..., None, None] * r_B),
                -(alpha[..., None] * r_tau),
            ],
        )
        A_new, B_new, tau_v_new = result[0], result[1], result[2]
        tau_new = tau_v_new[..., None]

        # Reject candidates that lost rank instead of inverting them.
        usable = (_usable_hpd(A_new) & _usable_hpd(B_new)
                  & xp.all(xp.isfinite(tau_v_new) & (tau_v_new > 0), axis=-1))
        f_new = _neg_log_likelihood_kronecker_scaled_gaussian(
            X,
            xp.where(usable[..., None, None], A_new, A),
            xp.where(usable[..., None, None], B_new, B),
            xp.where(usable[..., None, None], tau_new, tau),
            a, b,
        )
        f_new = xp.where(usable, f_new, xp.full_like(f_new, float("inf")))
        armijo_ok = xp.isfinite(f_new) & xp.where(
            grad_norm_finite,
            f_new <= f0 - c * alpha * sq_grad_norm,
            f_new < f0,
        )

        newly_accepted = armijo_ok & ~accepted
        last_A = xp.where(newly_accepted[..., None, None], A_new, last_A)
        last_B = xp.where(newly_accepted[..., None, None], B_new, last_B)
        last_tau = xp.where(newly_accepted[..., None, None], tau_new, last_tau)
        accepted = accepted | armijo_ok
        alpha = xp.where(accepted, alpha, alpha * rho)

    return alpha, last_A, last_B, last_tau


def kronecker_riemannian_gd_h0(
    X: Array,
    a: int,
    b: int,
    iter_max: int = 200,
    tol: float = 1e-8,
    alpha_0: float = 1.0,
    init: "tuple | None" = None,
) -> Tuple[Array, Array, Array]:
    """Offline MLE of (A, B, tau) under H0 by Riemannian gradient descent.

    This is the batch counterpart of OnlineKroneckerEstimator: same manifold,
    same Fisher metric, same gradient, but the gradient is averaged over all T
    dates at every iteration and an Armijo line search sets the step.  It is
    the "GD" reference of the paper below, against which the recursive
    estimator is compared; kronecker_mm_h0 targets the same MLE by a different
    algorithm and can be used instead.

    **Reference**

    A. Mian, G. Ginolhac, F. Bouchard and A. Breloy, "Online change detection in
    SAR time-series with Kronecker product structured scaled Gaussian models",
    *Signal Processing*, 224:109589, 2024.
    [doi:10.1016/j.sigpro.2024.109589](https://doi.org/10.1016/j.sigpro.2024.109589)

    Parameters
    ----------
    X : Array of shape (..., T, N, p)
    a, b : int
    iter_max : int
        Maximum number of gradient iterations.
    tol : float
        Stop when the relative decrease of the negative log-likelihood falls
        below this value.
    alpha_0 : float
        Initial Armijo step.
    init : (A, B, tau) or None
        Starting point; identity and ones when None.

    Returns
    -------
    A : Array of shape (..., a, a)
    B : Array of shape (..., b, b)
    tau : Array of shape (..., N, 1)
    """
    xp = array_namespace(X, *(init if init is not None else ()))
    dev = device(X)
    T, N = X.shape[-3], X.shape[-2]
    batch_shape = X.shape[:-3]
    manifold = KroneckerHermitianPositiveScaledGaussian(a, b, N)

    if init is None:
        A = xp.broadcast_to(xp.eye(a, dtype=X.dtype, device=dev), batch_shape + (a, a)) * 1
        B = xp.broadcast_to(xp.eye(b, dtype=X.dtype, device=dev), batch_shape + (b, b)) * 1
        tau = xp.ones(batch_shape + (N, 1), dtype=xp.abs(X[..., :1, :1, :1]).dtype, device=dev)
    else:
        A, B, tau = init

    # Every batch element (a pixel, or a Monte Carlo trial) has its own step,
    # its own acceptance and its own stopping test. A step accepted only when
    # all elements improved, and a stop on the max over the batch, made each
    # estimate depend on the others it was batched with.
    active = xp.ones(batch_shape, dtype=xp.bool, device=dev)
    for it in range(iter_max):
        # Gradient of the full-data cost: mean over dates of the per-date gradients.
        r_A = r_B = r_tau = None
        for t in range(T):
            g_A, g_B, g_tau = _rgrad_kronecker_scaled_gaussian(
                X[..., t, :, :], A, B, tau, manifold, a, b)
            if r_A is None:
                r_A, r_B, r_tau = g_A, g_B, g_tau
            else:
                r_A, r_B, r_tau = r_A + g_A, r_B + g_B, r_tau + g_tau
        r_A, r_B, r_tau = r_A / T, r_B / T, r_tau / T

        # Armijo on the full-data cost, evaluated as the mean over dates.
        tau_v = tau[..., 0]
        f0 = xp.real(sum(
            _neg_log_likelihood_kronecker_scaled_gaussian(
                X[..., t, :, :], A, B, tau, a, b)
            for t in range(T)
        ) / T)
        alpha = xp.ones_like(f0) * alpha_0
        accepted = xp.zeros_like(active)
        A_acc, B_acc, tau_acc, f_acc = A, B, tau, f0
        for _ in range(40):
            A_new, B_new, tau_v_new = manifold.retr(
                [A, B, tau_v],
                [-alpha[..., None, None] * r_A, -alpha[..., None, None] * r_B,
                 -alpha[..., None] * r_tau])
            tau_new = tau_v_new[..., None]
            f_new = xp.real(sum(
                _neg_log_likelihood_kronecker_scaled_gaussian(
                    X[..., t, :, :], A_new, B_new, tau_new, a, b)
                for t in range(T)
            ) / T)
            ok = xp.isfinite(f_new) & (f_new < f0) & active & ~accepted
            A_acc = xp.where(ok[..., None, None], A_new, A_acc)
            B_acc = xp.where(ok[..., None, None], B_new, B_acc)
            tau_acc = xp.where(ok[..., None, None], tau_new, tau_acc)
            f_acc = xp.where(ok, f_new, f_acc)
            accepted = accepted | ok
            if bool(xp.all(accepted | ~active)):
                break
            alpha = xp.where(accepted, alpha, alpha * 0.5)
        A, B, tau = A_acc, B_acc, tau_acc
        # An element stops when no step decreased its cost, or, from the second
        # iteration on, when the relative decrease falls below tol.
        converged = xp.abs(f0 - f_acc) <= tol * xp.maximum(xp.abs(f0), xp.ones_like(f0))
        active = active & accepted & ~(converged if it > 0 else xp.zeros_like(active))
        if not bool(xp.any(active)):
            break

    return A, B, tau
