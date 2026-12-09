"""Multi-ping forward-looking sonar (FLS): model, structured estimator, ANMF.

Reproduces the simulated part of JOE26 (Lerda et al., multi-ping detection with
a Kronecker + Toeplitz covariance).

Model
-----
One range cell observed on P coregistered pings by an m-sensor ULA::

    x = [x_1; ...; x_P] in C^{mP}         (ping-major stacking)
    H0: x = z,   H1: x = alpha s + z,     s = 1_P (x) p_theta
    z = sqrt(tau) c,   c ~ CN(0, Sigma),  Sigma = A (x) B

with A (P x P) the ping-to-ping correlation and B (m x m) Hermitian Toeplitz,
and ONE texture tau per mP-vector (ping-invariant after coregistration). With
x = vec(M), M in C^{m x P} (column p is ping p),

    x^H (A (x) B)^{-1} x = tr(A^{-T} M^H B^{-1} M),

which is the quadratic form of JOE26 eq. (L_A_B). Every routine below works on
M, never on the mP x mP product.

Conventions (and how they were settled)
---------------------------------------
* d/lambda = 0.55, the SEAPIX spacing: with it the JOE26 target direction
  28.9 deg is exactly beam 49 of the 64-beam grid of the reference MATLAB
  (theta_i = asin(-lambda/2d + i lambda/(T d))).
* SNR = |alpha|^2 / (tr(Sigma) / mP), the per-element input SNR of the
  reference MATLAB (RocSnrStatSimuMultivarSpace2D.m, snrPA). With unit
  diagonals in A and B, SNR = |alpha|^2.
* B: JOE26 writes [B]_kl = (0.6 e^{j pi/2})^{|k-l|}, which is not Hermitian as
  printed. ``b_phase_sign`` chooses between the two Hermitian readings
  (+1: B_kl = rho^{k-l} for k >= l; -1: its conjugate, which is what MATLAB's
  one-argument toeplitz() builds). It moves the clutter ridge from about
  +27 deg to -27 deg, i.e. next to the target or away from it. Settled at -1
  against JOE26 (2026-12-09): with Sigma known, at Pfa = 1e-3 and SNR = -20 dB,
  -1 gives Pd = 0.49 single-ping and 0.81 multi-ping, where the paper reports
  0.47 and 0.8 for the adaptive detectors; +1 gives 0.15 and 0.29.
"""

from __future__ import annotations

import numpy as np

from ..core.xp import array_namespace, batched_inv, einsum, herm


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def make_fls_covariance(
    m: int,
    P: int,
    rho_a: float = 0.1,
    rho_b: float = 0.6,
    phi_b: float = np.pi / 2,
    b_phase_sign: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (A, B) of JOE26 Section V.A: A_kl = rho_a^|k-l|, B Hermitian Toeplitz."""
    kp = np.arange(P)
    A = (rho_a ** np.abs(kp[:, None] - kp[None, :])).astype(np.complex128)
    k = np.arange(m)
    lag = k[:, None] - k[None, :]                       # k - l
    r = rho_b * np.exp(1j * b_phase_sign * phi_b)
    B = np.where(lag >= 0, r ** np.abs(lag), np.conj(r) ** np.abs(lag))
    return A, B.astype(np.complex128)


def ula_steering(m: int, theta_deg: float, d_over_lambda: float = 0.55) -> np.ndarray:
    """Single-ping ULA steering vector p_theta (m,), sensors at 0..m-1."""
    k = np.arange(m)
    return np.exp(1j * 2 * np.pi * d_over_lambda * np.sin(np.deg2rad(theta_deg)) * k)


def fls_steering(m: int, P: int, theta_deg: float, d_over_lambda: float = 0.55) -> np.ndarray:
    """Multi-ping steering vector s = 1_P (x) p_theta (mP,), phase-aligned target."""
    return np.kron(np.ones(P), ula_steering(m, theta_deg, d_over_lambda))


def generate_fls_clutter(
    shape: tuple,
    A: np.ndarray,
    B: np.ndarray,
    tau_shape: float = 1.0,
    tau_scale: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Clutter vectors z = sqrt(tau) c, c ~ CN(0, A (x) B), shape (*shape, mP).

    One texture per mP-vector: the texture is ping-invariant (JOE26 Sec. III).
    """
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.kron(A, B))
    p = L.shape[0]
    g = (rng.standard_normal((*shape, p)) + 1j * rng.standard_normal((*shape, p))) / np.sqrt(2)
    # Rows are z^T: z = L g has covariance L L^H, hence g @ L.T (NOT L^H: that
    # would give conj(Sigma), invisible when Sigma is real, wrong here since B
    # is complex).
    c = g @ L.T
    if tau_shape == 1.0 and tau_scale == 1.0:
        return c
    tau = rng.gamma(tau_shape, tau_scale, size=(*shape, 1))
    return np.sqrt(tau) * c


def snr_to_alpha(snr_db: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """|alpha| such that |alpha|^2 / (tr(Sigma)/mP) = SNR (input SNR, MATLAB snrPA)."""
    mean_power = float(np.real(np.trace(A) * np.trace(B))) / (A.shape[0] * B.shape[0])
    return np.sqrt(10.0 ** (np.asarray(snr_db) / 10.0) * mean_power)


# ---------------------------------------------------------------------------
# Kronecker + Toeplitz Tyler estimator (JOE26 Algorithms 1-3)
# ---------------------------------------------------------------------------

def _to_matrix_form(X, m: int, P: int):
    """(..., N, mP) ping-major vectors -> (..., N, m, P) matrices, x = vec(M)."""
    xp = array_namespace(X)
    return xp.reshape(X, (*X.shape[:-1], P, m)).mT


def _flatten_pings(Mk):
    """(..., N, m, P) -> (..., m, N*P): the N matrices side by side."""
    xp = array_namespace(Mk)
    N, m, P = Mk.shape[-3:]
    T = xp.moveaxis(Mk, -3, -2)                              # (..., m, N, P)
    return xp.reshape(T, (*T.shape[:-2], N * P))


def _trace_normalise(S):
    xp = array_namespace(S)
    tr = xp.real(xp.sum(xp.linalg.diagonal(S), axis=-1))
    return S / tr[..., None, None]


def _circulant_basis(m: int, n_freq: int | None = None) -> np.ndarray:
    """U = [I_m 0] F_L, L = 2m - 1 (m x L): B = U diag(lambda) U^H is Toeplitz."""
    L = n_freq or 2 * m - 1
    k = np.arange(m)[:, None]
    j = np.arange(L)[None, :]
    return np.exp(-2j * np.pi * k * j / L) / np.sqrt(L)


def kronecker_toeplitz_tyler(
    X,
    m: int,
    P: int,
    tol: float = 1e-4,
    iter_max: int = 100,
    inner_iter: int = 5,
    return_n_iter: bool = False,
):
    """Tyler estimator of Sigma = A (x) B with B Toeplitz (JOE26 Alg. 3).

    Block coordinate descent: ``inner_iter`` fixed-point steps on A for fixed B
    (Alg. 1), then ``inner_iter`` MM steps on the circulant spectrum of B for
    fixed A (Alg. 2, Sun, Babu & Palomar 2016, Sec. IV.B), repeated until the
    relative change of both factors falls below ``tol``. A and B are
    trace-normalised, so Sigma = A (x) B has trace 1 (the scale is not
    identifiable, and the ANMF does not depend on it).

    The BCD converges slowly (over 1000 iterations to 1e-8) but its early
    iterates are already good: at tol = 1e-4 (15 iterations at N = 640) the
    estimate is within 1.3e-3 of the converged one, against an estimation error
    of 2.6e-2, and the 0.99 quantile of the H0 ANMF moves by 2e-4 (2026-12-09).

    JOE26 runs each inner loop to convergence. Warm-started, a few steps per
    block reach the same fixed point (it is the same BCD with an inexact block
    update, each step decreasing the cost), at a fraction of the cost.

    Parameters
    ----------
    X : Array (..., N, mP)
        Secondary data, ping-major. Batched over leading dimensions.

    Returns
    -------
    A : (..., P, P), B : (..., m, m)  [, n_iter]
    """
    xp = array_namespace(X)
    Mk = _to_matrix_form(X, m, P)                          # (..., N, m, P)
    N = Mk.shape[-3]
    batch = Mk.shape[:-3]
    U = xp.asarray(_circulant_basis(m), dtype=X.dtype)     # (m, L)
    Lf = U.shape[-1]

    A = xp.asarray(np.broadcast_to(np.eye(P) / P, (*batch, P, P)), dtype=X.dtype, copy=True)
    lam = xp.ones((*batch, Lf), dtype=xp.float64)
    B = _trace_normalise((U * lam[..., None, :]) @ herm(U))

    n_iter = iter_max
    for it in range(iter_max):
        A_old, B_old = A, B

        # --- A, for fixed B (Alg. 1) ------------------------------------
        iB = batched_inv(B)
        # G_k = M_k^H B^{-1} M_k  (..., N, P, P)
        G = herm(Mk) @ (iB[..., None, :, :] @ Mk)
        # Contractions are written as elementwise sums and matrix products:
        # numpy's einsum runs them unoptimised, ten times slower.
        Mflat_c = xp.conj(_flatten_pings(Mk))                          # (..., m, N P)
        for _ in range(inner_iter):
            iAT = batched_inv(A).mT
            # q_k = tr(A^{-T} G_k) = sum_ij [A^{-T}]_ij [G_k]_ji
            q = xp.real(xp.sum(iAT[..., None, :, :] * G.mT, axis=(-2, -1)))
            A = (P / N) * xp.sum(G.mT / q[..., None, None], axis=-3)
            A = _trace_normalise(A)

        # --- B Toeplitz, for fixed A (Alg. 2) ----------------------------
        iAT = batched_inv(A).mT
        Z = Mk @ iAT[..., None, :, :]                                  # M_k A^{-T}
        for _ in range(inner_iter):
            iB = batched_inv(B)
            # q_k = tr(B^{-1} M_k A^{-T} M_k^H) = sum_ip conj(M_k) * (B^{-1} Z_k)
            q = xp.real(xp.sum(xp.conj(Mk) * (iB[..., None, :, :] @ Z), axis=(-2, -1)))
            # M^(r) = (m/N) sum_k Z_k M_k^H / q_k, one (m x NP)(NP x m) product
            Zw = _flatten_pings(Z / q[..., None, None])
            Mr = (m / N) * (Zw @ Mflat_c.mT)
            iBU = iB @ U                                               # (..., m, L)
            w = xp.real(xp.sum(xp.conj(U) * iBU, axis=-2))             # diag(U^H B^-1 U)
            d = lam ** 2 * xp.real(xp.sum(xp.conj(iBU) * (Mr @ iBU), axis=-2))
            lam = xp.sqrt(xp.abs(d) / w)
            B = (U * lam[..., None, :]) @ herm(U)
            s = xp.real(xp.sum(xp.linalg.diagonal(B), axis=-1))
            B, lam = B / s[..., None, None], lam / s[..., None]

        dA = xp.linalg.matrix_norm(A - A_old) / xp.linalg.matrix_norm(A_old)
        dB = xp.linalg.matrix_norm(B - B_old) / xp.linalg.matrix_norm(B_old)
        if float(xp.max(xp.maximum(dA, dB))) < tol:
            n_iter = it + 1
            break

    return (A, B, n_iter) if return_n_iter else (A, B)


def kron_inverse(A, B):
    """(A (x) B)^{-1} = A^{-1} (x) B^{-1}, batched, as a dense (..., mP, mP)."""
    xp = array_namespace(A, B)
    iA, iB = batched_inv(A), batched_inv(B)
    P, m = A.shape[-1], B.shape[-1]
    K = iA[..., :, None, :, None] * iB[..., None, :, None, :]
    return xp.reshape(K, (*K.shape[:-4], P * m, P * m))


# ---------------------------------------------------------------------------
# ANMF with common random numbers over the SNR grid
# ---------------------------------------------------------------------------

def anmf_snr_sweep(Si, s, z, alphas):
    """ANMF statistic of x = alpha s + z for every alpha, one estimate per trial.

        Lambda = |s^H Si x|^2 / ((s^H Si s)(x^H Si x))

    The same clutter z and the same estimate Si serve every SNR point (common
    random numbers): the H1 cost is one estimate per trial, not one per trial
    and per SNR, and the curve is free of point-to-point Monte-Carlo jitter.

    Parameters
    ----------
    Si : (n, p, p) inverse scatter estimates (or (p, p), known).
    s : (p,) steering vector.
    z : (n, p) clutter.
    alphas : (n_snr,) real amplitudes; alpha = 0 gives the H0 statistic.

    Returns
    -------
    (n, n_snr) statistics.
    """
    xp = array_namespace(Si, z)
    u = Si @ s                                               # (n, p) or (p,)
    a = xp.real(einsum("...i,...i->...", xp.conj(s), u))     # s^H Si s
    c = einsum("...i,...i->...", xp.conj(u), z)              # s^H Si z
    Siz = z @ Si.mT if Si.ndim == 2 else einsum("...ij,...j->...i", Si, z)
    qz = xp.real(einsum("...i,...i->...", xp.conj(z), Siz))  # z^H Si z
    al = xp.asarray(alphas)[None, :]
    a = a[..., None] if a.ndim else a
    num = xp.abs(c[:, None] + al * a) ** 2
    den = a * (qz[:, None] + 2 * al * xp.real(c)[:, None] + al ** 2 * a)
    return num / den
