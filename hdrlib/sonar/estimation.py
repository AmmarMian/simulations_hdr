"""Two-array Tyler MLE (2TYL) covariance estimator.

Reference: Section 4 / eq. (cov_Tyler) of the sonar paper.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.estimation import Estimator
from ..core.xp import array_namespace, batched_inv, device, to_complex, to_scalar

if TYPE_CHECKING:
    from ..core.backend import Array


def two_array_tyler(
    X: Array,
    m: int,
    tol: float = 1e-6,
    iter_max: int = 500,
    return_history: bool = False,
) -> Array:
    r"""Two-array Tyler MLE fixed-point for MSG covariance estimation.

    Solves

    $$
    \widetilde{\boldsymbol{S}} = \frac{1}{N} \sum_{k=1}^{N}
      \boldsymbol{\Delta}_k^{-1} \boldsymbol{x}_k
      \boldsymbol{x}_k^{\mathrm{H}} \boldsymbol{\Delta}_k^{-1},
    \qquad
    \boldsymbol{\Delta}_k = \operatorname{diag}\!\left(
        \sqrt{\widehat{\tau}_{1k}}, \sqrt{\widehat{\tau}_{2k}}
    \right) \otimes \boldsymbol{I}_m,
    $$

    with $N$ secondary snapshots and $m$ sensors per array, the two textures
    of a snapshot being coupled through the cross term:

    $$
    \begin{aligned}
    \widehat{\tau}_{1k} &= t_1 + \sqrt{t_1 / t_2}\; t_{12}, &
    t_1 &= \boldsymbol{x}_{1k}^{\mathrm{H}}
           \widetilde{\boldsymbol{S}}_{11}^{-1} \boldsymbol{x}_{1k} / m, \\
    \widehat{\tau}_{2k} &= t_2 + \sqrt{t_2 / t_1}\; t_{12}, &
    t_2 &= \boldsymbol{x}_{2k}^{\mathrm{H}}
           \widetilde{\boldsymbol{S}}_{22}^{-1} \boldsymbol{x}_{2k} / m, \\
    & &
    t_{12} &= \operatorname{Re}\!\left(
      \boldsymbol{x}_{1k}^{\mathrm{H}} \widetilde{\boldsymbol{S}}_{12}^{-1}
      \boldsymbol{x}_{2k}\right) / m .
    \end{aligned}
    $$

    The estimate is determinant-normalised to det(M̂) = 1 at each step,
    following TylerMIMO.m; see the comment in the loop for why trace
    normalisation is not usable at this dimension.

    Parameters
    ----------
    X : Array of shape (..., K, 2m)
        Secondary (signal-free) data.
    m : int
        Per-array dimension; total = 2m.
    tol : float
        Convergence threshold on relative Frobenius norm.
    iter_max : int
        Maximum number of iterations.
    return_history : bool
        Also return the per-iteration relative deviation
        ||M^(k) - M^(k-1)||_F / ||M^(k-1)||_F, averaged over the batch. Studying
        the convergence must go through this flag rather than through a second
        copy of the iteration: a duplicate silently keeps the bugs the original
        has been fixed for.

    Returns
    -------
    Array of shape (..., 2m, 2m), and the (iter_max,) deviation history when
    return_history is set (NaN for iterations not run).
    """
    xp = array_namespace(X)

    p = 2 * m
    K = X.shape[-2]
    x1 = X[..., :m]   # (..., K, m)
    x2 = X[..., m:]   # (..., K, m)

    # Initialise M_hat with the same batch shape as X so that diff = M_new - M_hat
    # always has a consistent shape from the very first iteration.
    batch_shape = X.shape[:-2]   # e.g. (n_trials,) or ()
    cdtype = to_complex(X[..., :1, :1]).dtype   # complex dtype of the data's precision
    M_hat = xp.broadcast_to(xp.eye(p, dtype=cdtype, device=device(X)), (*batch_shape, p, p))

    eps = 1e-30  # numerical floor
    history = np.full(iter_max, np.nan)

    for _iter in range(iter_max):
        M_inv = batched_inv(M_hat)   # (..., 2m, 2m) or (2m, 2m)
        iM11 = M_inv[..., :m, :m]
        iM12 = M_inv[..., :m, m:]
        iM22 = M_inv[..., m:, m:]

        # Apply M_inv blocks to x1, x2 across K samples.
        # iMij @ xi for each k:  (2m,2m) @ (..., m, K) → (..., m, K)  → (..., K, m)
        vx1  = (iM11 @ x1.mT).mT   # (..., K, m)
        vx2  = (iM22 @ x2.mT).mT
        vx12 = (iM12 @ x2.mT).mT

        t1  = xp.real(xp.sum(xp.conj(x1) * vx1, axis=-1)) / m    # (..., K)
        t2  = xp.real(xp.sum(xp.conj(x2) * vx2, axis=-1)) / m
        t12 = xp.real(xp.sum(xp.conj(x1) * vx12, axis=-1)) / m

        # Texture estimates — t12 can be negative (Re of complex quadratic
        # form), so abs() before sqrt to guarantee positivity.
        tau1 = xp.abs(t1 + xp.sqrt(t1 / (t2 + eps)) * t12) + eps   # (..., K)
        tau2 = xp.abs(t2 + xp.sqrt(t2 / (t1 + eps)) * t12) + eps

        # T̂_k⁻¹ x_k = [x1 / √τ1 ; x2 / √τ2]
        x1s = x1 / xp.sqrt(tau1[..., None])   # (..., K, m)
        x2s = x2 / xp.sqrt(tau2[..., None])
        xs  = xp.concat([x1s, x2s], axis=-1)  # (..., K, 2m)

        # M̂_new = (1/K) sum_k x̃_k x̃_k^H.  With xs holding x̃_k^T along its
        # last-but-one axis, that is xs^T @ conj(xs); xs^H @ xs would build
        # sum_k conj(x̃_k) x̃_k^T, the conjugate of the wanted matrix.  The two
        # agree in expectation whenever the true covariance is real, which is
        # why this went unnoticed, but they differ on every realisation.
        M_new = xs.mT @ xp.conj(xs) / K    # (..., 2m, 2m)

        # Determinant-normalise: det(M̂) = 1, as TylerMIMO.m does.
        # Trace normalisation would be equally valid for the model -- every
        # detector here is invariant to the scale of M -- but in dimension
        # 2m = 128 it drives the determinant below the double precision floor,
        # so det(M) and slogdet(M) underflow to 0 and -inf. Scaling through the
        # log determinant keeps the whole computation representable.
        logdet = xp.real(xp.linalg.slogdet(M_new)[1])       # (...,) or scalar
        M_new = M_new * xp.exp(-logdet / p)[..., None, None]

        # Relative Frobenius convergence check
        diff = M_new - M_hat
        batch = M_new.shape[:-2]
        frob_d = xp.sqrt(xp.sum(xp.abs(xp.reshape(diff, (*batch, -1))) ** 2, axis=-1))
        frob_M = xp.sqrt(xp.sum(xp.abs(xp.reshape(M_hat, (*batch, -1))) ** 2, axis=-1))
        rel = frob_d / (frob_M + eps)

        history[_iter] = to_scalar(xp.mean(rel))
        M_hat = M_new

        if tol > 0 and to_scalar(xp.max(rel)) < tol:
            break

    return (M_hat, history) if return_history else M_hat


class TwoArrayTylerEstimator(Estimator):
    """Wrapper around :func:`two_array_tyler` following the Estimator ABC.

    Parameters
    ----------
    m : int
        Per-array sensor count.
    tol : float
        Fixed-point convergence tolerance.
    iter_max : int
        Maximum iterations.
    """

    def __init__(
        self,
        m: int,
        tol: float = 1e-6,
        iter_max: int = 500,
    ) -> None:
        self.m = m
        self.tol = tol
        self.iter_max = iter_max

    def compute(self, X: Array) -> Array:
        """Compute M̂_2TYL from secondary data.

        Parameters
        ----------
        X : Array of shape (..., K, 2m)
        Returns
        -------
        Array of shape (..., 2m, 2m)
        """
        return two_array_tyler(X, self.m, self.tol, self.iter_max)
