"""Sonar two-array detectors: known-M and adaptive variants.

All known-M detectors accept an optional ``M_override`` kwarg in ``compute``;
pass a batched covariance estimate (..., 2m, 2m) to run adaptively without
the overhead of instantiating a new object per trial.  The
:class:`AdaptiveSonarDetector` wrapper handles this pattern automatically.

Detector glossary
-----------------
M-NMF-G   : two-array MSG GLRT (proposed, known M)
M-NMF-R   : two-array MSG Rao test (proposed, known M)
M-NMF-I   : uncorrelated-array GLRT (benchmark, known M per array)
NMF-i     : single-array NMF, i ∈ {1,2} (benchmark, known M_ii)
MIMO-MF   : optimal Gaussian detector (benchmark, known C=M)

Adaptive wrappers are built by passing any known-M detector and an
estimator to :class:`AdaptiveSonarDetector`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.detection import Detector
from ..core.estimation import Estimator
from ..core.xp import array_namespace, batched_inv, einsum, herm, to_scalar

if TYPE_CHECKING:
    from ..core.backend import Array


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _quad(x1: Array, A: Array, x2: Array) -> Array:
    """Batched bilinear form x1^H A x2.

    A may be fixed (m,m) or batched (...,m,m); x1, x2 are (...,m).
    """
    xp = array_namespace(x1, A, x2)
    if A.ndim == 2:
        return einsum("...i,ij,...j->...", xp.conj(x1), A, x2)
    return einsum("...i,...ij,...j->...", xp.conj(x1), A, x2)


def _scale_product(x1: Array, x2: Array, iA11, iA12, iA22, m: int) -> Array:
    """Return ŝ_{1_0} · ŝ_{2_0} = sqrt(a1·a2) + a12.

    Used for both H0 (iA = M⁻¹ blocks) and H1 (iA = R⁻¹ = M⁻¹-D⁻¹ blocks).
    """
    xp = array_namespace(x1, x2)
    a1  = xp.real(_quad(x1, iA11, x1)) / m   # (...,)
    a12 = xp.real(_quad(x1, iA12, x2)) / m
    a2  = xp.real(_quad(x2, iA22, x2)) / m
    return xp.sqrt(xp.abs(a1) * xp.abs(a2)) + a12  # (...,)


def _h0_sigmas(x1: Array, x2: Array, iM11, iM12, iM22, m: int):
    """Individual H0 scale estimates ŝ_1, ŝ_2 (eq. in Appendix A).

    Returns (s1, s2) each of shape (...,).
    """
    xp = array_namespace(x1, x2)
    a1  = xp.real(_quad(x1, iM11, x1)) / m
    a12 = xp.real(_quad(x1, iM12, x2)) / m
    a2  = xp.real(_quad(x2, iM22, x2)) / m
    eps = 1e-30
    s1_sq = xp.abs(a1 + xp.sqrt(a1 / (a2 + eps)) * a12)
    s2_sq = xp.abs(a2 + xp.sqrt(a2 / (a1 + eps)) * a12)
    return xp.sqrt(s1_sq), xp.sqrt(s2_sq)


def _compute_R_inv(M_inv: Array, P: Array) -> Array:
    """R⁻¹ = M⁻¹ - D⁻¹ where D⁻¹ = M⁻¹P(P^H M⁻¹P)⁻¹P^H M⁻¹.

    Works for both fixed M_inv (2m,2m) and batched (...,2m,2m).
    """
    Mi_P  = M_inv @ P                                           # (...,2m,2)
    G     = herm(P) @ Mi_P                                     # (...,2,2) or (2,2)
    G_inv = batched_inv(G)
    D_inv = Mi_P @ G_inv @ herm(Mi_P)                          # (...,2m,2m)
    return M_inv - D_inv


def _mimo_mf_stat(x: Array, M_inv: Array, P: Array) -> Array:
    """x^H M⁻¹P (P^H M⁻¹P)⁻¹ P^H M⁻¹x  (MIMO matched-filter statistic)."""
    Mi_P  = M_inv @ P                                       # (...,2m,2) or (2m,2)
    xp = array_namespace(x, M_inv, P)
    G     = herm(P) @ Mi_P                                 # (...,2,2) or (2,2)
    G_inv = batched_inv(G)
    # v = P^H M⁻¹ x = Mi_P^H x
    if Mi_P.ndim == 2:
        v = einsum("ij,...i->...j", xp.conj(Mi_P), x)      # (...,2)
    else:
        v = einsum("...ij,...i->...j", xp.conj(Mi_P), x)   # (...,2)
    return xp.real(_quad(v, G_inv, v))                      # (...,)


# ---------------------------------------------------------------------------
# M-NMF-G: two-array MSG GLRT
# ---------------------------------------------------------------------------

class MNMFGlrt(Detector):
    r"""Two-array MSG GLRT (M-NMF-G) for known scatter matrix
    $\boldsymbol{S}$.

    $$
    \hat{\Lambda}_{\mathrm{glrt}} =
      \frac{\widehat{\sigma}_{1,0}\, \widehat{\sigma}_{2,0}}
           {\widehat{\sigma}_{1,1}\, \widehat{\sigma}_{2,1}},
    $$

    the scale estimates of the two hypotheses being formed with
    $\boldsymbol{S}^{-1}$ under $\mathcal{H}_0$ and with

    $$
    \boldsymbol{R}^{-1} = \boldsymbol{S}^{-1} - \boldsymbol{D}^{-1},
    \qquad
    \boldsymbol{D}^{-1} = \boldsymbol{S}^{-1} \boldsymbol{P}
      \left(\boldsymbol{P}^{\mathrm{H}} \boldsymbol{S}^{-1}
      \boldsymbol{P}\right)^{-1} \boldsymbol{P}^{\mathrm{H}}
      \boldsymbol{S}^{-1},
    $$

    under $\mathcal{H}_1$, where $\boldsymbol{P}$ is the block-diagonal
    matrix of the steering vectors of the two arrays.

    Parameters
    ----------
    m : int
        Per-array sensor count.
    M : array-like (2m, 2m)
        Known covariance.
    P : array-like (2m, 2)
        Steering matrix P = blkdiag(p1, p2).
    """

    def __init__(
        self,
        m: int,
        M: Array,
        P: Array,
    ) -> None:
        self.m = m
        self.P = P
        self.M_inv = batched_inv(M)
        self.R_inv = _compute_R_inv(self.M_inv, P)

    def _stat(self, x: Array, M_inv: Array, R_inv: Array) -> Array:
        m = self.m
        x1, x2 = x[..., :m], x[..., m:]
        s0 = _scale_product(x1, x2, M_inv[..., :m, :m], M_inv[..., :m, m:], M_inv[..., m:, m:], m)
        s1 = _scale_product(x1, x2, R_inv[..., :m, :m], R_inv[..., :m, m:], R_inv[..., m:, m:], m)
        return s0 / (s1 + 1e-60)

    def compute(self, X: Array, *args, M_override=None, **kwargs) -> Array:
        """Compute M-NMF-G statistic.

        Parameters
        ----------
        X : Array (..., 2m)
        M_override : Array (..., 2m, 2m), optional
            If given, use as M̂ instead of the precomputed M.

        Returns
        -------
        Array (...,)
        """
        x = X
        if M_override is None:
            return self._stat(x, self.M_inv, self.R_inv)
        M_inv = batched_inv(M_override)
        R_inv = _compute_R_inv(M_inv, self.P)
        return self._stat(x, M_inv, R_inv)


# ---------------------------------------------------------------------------
# M-NMF-R: two-array MSG Rao test
# ---------------------------------------------------------------------------

class MNMFRao(Detector):
    r"""Two-array MSG Rao test (M-NMF-R) for known scatter matrix
    $\boldsymbol{S}$.

    $$
    \hat{\Lambda}_{\mathrm{rao}} =
      2\, \boldsymbol{x}^{\mathrm{H}} \widetilde{\boldsymbol{C}}_0^{-1}
      \boldsymbol{P} \left(\boldsymbol{P}^{\mathrm{H}}
      \widetilde{\boldsymbol{C}}_0^{-1} \boldsymbol{P}\right)^{-1}
      \boldsymbol{P}^{\mathrm{H}} \widetilde{\boldsymbol{C}}_0^{-1}
      \boldsymbol{x}
      = 2\, \boldsymbol{v}^{\mathrm{H}} \boldsymbol{D}^{-1} \boldsymbol{v},
    $$

    with $\boldsymbol{v} = \boldsymbol{\Delta}_0^{-1} \boldsymbol{x} =
    \left[\boldsymbol{x}_1 / \widehat{\sigma}_1 \;;\;
          \boldsymbol{x}_2 / \widehat{\sigma}_2\right]$ and
    $\boldsymbol{D}^{-1} = \boldsymbol{S}^{-1} \boldsymbol{P}
    \left(\boldsymbol{P}^{\mathrm{H}} \boldsymbol{S}^{-1}
    \boldsymbol{P}\right)^{-1} \boldsymbol{P}^{\mathrm{H}}
    \boldsymbol{S}^{-1}$. Only the $\mathcal{H}_0$ scales are needed, which
    is what makes the Rao test cheaper than the GLRT.

    Parameters
    ----------
    m : int
    M : array-like (2m, 2m)
    P : array-like (2m, 2)
    """

    def __init__(
        self,
        m: int,
        M: Array,
        P: Array,
    ) -> None:
        self.m = m
        self.P = P
        self.M_inv = batched_inv(M)

    def _stat(self, x: Array, M_inv: Array) -> Array:
        m = self.m
        xp = array_namespace(x, M_inv)
        x1, x2 = x[..., :m], x[..., m:]

        # H0 scale estimates
        s1, s2 = _h0_sigmas(x1, x2, M_inv[..., :m, :m], M_inv[..., :m, m:],
                             M_inv[..., m:, m:], m)

        # u = [x1/s1; x2/s2]
        u = xp.concat([x1 / (s1[..., None] + 1e-60),
                       x2 / (s2[..., None] + 1e-60)], axis=-1)  # (..., 2m)

        return 2.0 * _mimo_mf_stat(u, M_inv, self.P)

    def compute(self, X: Array, *args, M_override=None, **kwargs) -> Array:
        if M_override is None:
            return self._stat(X, self.M_inv)
        return self._stat(X, batched_inv(M_override))


# ---------------------------------------------------------------------------
# M-NMF-I: uncorrelated-arrays GLRT
# ---------------------------------------------------------------------------

class MNMFIndependent(Detector):
    r"""GLRT assuming independent arrays (M-NMF-I / MIMO ANMF).

    $$
    \hat{\Lambda}_{\mathrm{anmf}} =
      \prod_{a} \left(1 - \mathrm{NMF}_a\right)^{-m},
    $$

    returned as the log-statistic
    $-m \sum_a \log\left(1 - \mathrm{NMF}_a\right)$, $m$ being the number of
    sensors per array and each $\mathrm{NMF}_a$ the single-array statistic
    of
    :class:`NMFSingleArray`. Ignoring the coupling between the two arrays is
    exactly the approximation this detector is here to measure the cost of.

    Parameters
    ----------
    m : int
    M : array-like (2m, 2m)  — only diagonal blocks M_11, M_22 are used
    P : array-like (2m, 2)
    """

    def __init__(
        self,
        m: int,
        M: Array,
        P: Array,
    ) -> None:
        self.m = m
        # Only diagonal blocks needed
        M11 = M[:m, :m]
        M22 = M[m:, m:]
        self.iM11 = batched_inv(M11)   # (m, m)
        self.iM22 = batched_inv(M22)
        self.p1 = P[:m, 0]               # (m,)
        self.p2 = P[m:, 1]               # (m,)
        # Precompute q_i = p_i^H M_{ii}^{-1} p_i  (real scalar)
        xp = array_namespace(M, P)
        self.q1 = to_scalar(xp.real(_quad(self.p1, self.iM11, self.p1)))
        self.q2 = to_scalar(xp.real(_quad(self.p2, self.iM22, self.p2)))

    def _stat(self, x: Array, iM11, iM22) -> Array:
        m = self.m
        xp = array_namespace(x, iM11, iM22)
        x1, x2 = x[..., :m], x[..., m:]

        a1 = xp.real(_quad(x1, iM11, x1)) / m   # (...,)
        a2 = xp.real(_quad(x2, iM22, x2)) / m

        # p_i^H M_{ii}^{-1} x_i  (complex scalar per batch)
        if iM11.ndim == 2:
            ph1x1 = einsum("i,...i->...", xp.conj(iM11 @ self.p1), x1)
            ph2x2 = einsum("i,...i->...", xp.conj(iM22 @ self.p2), x2)
            q1, q2 = self.q1, self.q2
        else:
            # Batched M
            v1 = iM11 @ self.p1   # (..., m)  — matmul broadcasts p1 (m,)
            v2 = iM22 @ self.p2
            ph1x1 = einsum("...i,...i->...", xp.conj(v1), x1)
            ph2x2 = einsum("...i,...i->...", xp.conj(v2), x2)
            q1 = xp.real(einsum("...i,...i->...", xp.conj(v1), self.p1 + 0 * v1))
            q2 = xp.real(einsum("...i,...i->...", xp.conj(v2), self.p2 + 0 * v2))

        nmf1 = xp.abs(ph1x1) ** 2 / (q1 * m * a1 + 1e-60)   # (...,)
        nmf2 = xp.abs(ph2x2) ** 2 / (q2 * m * a2 + 1e-60)

        # Clip to [0, 1) to keep log well-defined
        nmf1 = xp.abs(nmf1)
        nmf2 = xp.abs(nmf2)
        return -m * (xp.log(1.0 - nmf1 + 1e-15) + xp.log(1.0 - nmf2 + 1e-15))

    def compute(self, X: Array, *args, M_override=None, **kwargs) -> Array:
        x = X
        if M_override is None:
            return self._stat(x, self.iM11, self.iM22)
        iM = batched_inv(M_override)
        return self._stat(x, iM[..., :self.m, :self.m], iM[..., self.m:, self.m:])


# ---------------------------------------------------------------------------
# NMFSingleArray: single-array NMF  (GLRT for one array in PH env.)
# ---------------------------------------------------------------------------

class NMFSingleArray(Detector):
    r"""Single-array Normalised Matched Filter for array ``array_idx``.

    $$
    \mathrm{NMF}_a = \frac{\left| \boldsymbol{p}_a^{\mathrm{H}}
                     \boldsymbol{S}_{aa}^{-1} \boldsymbol{x}_a \right|^2}
                    {q_a \; \boldsymbol{x}_a^{\mathrm{H}}
                     \boldsymbol{S}_{aa}^{-1} \boldsymbol{x}_a},
    \qquad q_a = \boldsymbol{p}_a^{\mathrm{H}} \boldsymbol{S}_{aa}^{-1}
                 \boldsymbol{p}_a ,
    $$

    $a$ indexing the two arrays.

    Normalising by the energy of the observation is what makes the statistic
    invariant to the texture, and so constant-false-alarm-rate under the
    scaled Gaussian model.

    Parameters
    ----------
    m : int
    M : array-like (2m, 2m)
    P : array-like (2m, 2)
    array_idx : int  — 0 for array 1, 1 for array 2
    """

    def __init__(
        self,
        m: int,
        M: Array,
        P: Array,
        array_idx: int = 0,
    ) -> None:
        if array_idx not in (0, 1):
            raise ValueError("array_idx must be 0 (array 1) or 1 (array 2)")
        self.array_idx = array_idx
        self.m = m
        xp = array_namespace(M, P)

        sl = slice(0, m) if array_idx == 0 else slice(m, 2 * m)
        Mii = M[sl, sl]
        self.iMii = batched_inv(Mii)   # (m, m)
        self.pi   = P[sl, array_idx]      # (m,)
        self.q    = to_scalar(xp.real(_quad(self.pi, self.iMii, self.pi)))
        self._sl  = sl

    def _stat(self, xi: Array, iMii) -> Array:
        xp = array_namespace(xi, iMii)
        # p_i^H M_{ii}^{-1} x_i
        if iMii.ndim == 2:
            phx = einsum("i,...i->...", xp.conj(iMii @ self.pi), xi)
            q   = self.q
        else:
            v   = iMii @ self.pi   # (..., m)
            phx = einsum("...i,...i->...", xp.conj(v), xi)
            q   = xp.real(einsum("...i,...i->...", xp.conj(v), self.pi + 0 * v))
        denom = q * xp.real(_quad(xi, iMii, xi)) + 1e-60
        return xp.abs(phx) ** 2 / denom

    def compute(self, X: Array, *args, M_override=None, **kwargs) -> Array:
        xi = X[..., self._sl]
        if M_override is None:
            return self._stat(xi, self.iMii)
        iMii = batched_inv(M_override[..., self._sl, self._sl])
        return self._stat(xi, iMii)


# ---------------------------------------------------------------------------
# MimoMatchedFilter: optimal Gaussian detector with known C = M
# ---------------------------------------------------------------------------

class MimoMatchedFilter(Detector):
    """MIMO Matched Filter / R-MIMO OGD (Gaussian, known C).

    L = x^H C⁻¹P (P^H C⁻¹P)⁻¹ P^H C⁻¹x

    Note: this detector is not scale-invariant; the adaptive 2TYL version is
    not meaningful (see paper Section 5.2).  Adaptive SCM version is valid in
    Gaussian environments.

    Parameters
    ----------
    m : int
    M : array-like (2m, 2m)  — plays the role of C
    P : array-like (2m, 2)
    """

    def __init__(
        self,
        m: int,
        M: Array,
        P: Array,
    ) -> None:
        self.m = m
        self.P = P
        self.M_inv = batched_inv(M)

    def compute(self, X: Array, *args, M_override=None, **kwargs) -> Array:
        M_inv = self.M_inv if M_override is None else batched_inv(M_override)
        return _mimo_mf_stat(X, M_inv, self.P)


# ---------------------------------------------------------------------------
# AdaptiveSonarDetector: wraps any known-M detector + a covariance estimator
# ---------------------------------------------------------------------------

class AdaptiveSonarDetector(Detector):
    """Adaptive wrapper: estimate M from secondary data, then run detector.

    Usage
    -----
    >>> from hdrlib.core.estimation import SCMEstimator
    >>> base = MNMFGlrt(m, M_nominal, P)
    >>> det  = AdaptiveSonarDetector(base, SCMEstimator())
    >>> stat = det.compute(x_primary, X_secondary=x_secondary)

    Parameters
    ----------
    base_detector : Detector
        Any sonar known-M detector that accepts ``M_override`` in ``compute``.
    cov_estimator : Estimator
        Estimator with ``compute(X_secondary) → M_hat``.
        X_secondary shape: (..., K, 2m); output: (..., 2m, 2m).
    """

    def __init__(self, base_detector: Detector, cov_estimator: Estimator) -> None:
        self.base      = base_detector
        self.estimator = cov_estimator

    def compute(self, X: Array, *args, X_secondary: Array = None, **kwargs) -> Array:
        """
        Parameters
        ----------
        X : Array (..., 2m)
            Primary data.
        X_secondary : Array (..., K, 2m)
            Secondary (signal-free) data for covariance estimation.
        """
        if X_secondary is None:
            raise ValueError("X_secondary is required for adaptive detection.")
        M_hat = self.estimator.compute(X_secondary)
        return self.base.compute(X, M_override=M_hat)
