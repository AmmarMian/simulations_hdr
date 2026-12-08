# SAR detectors: offline and online
# Combines detection_offline.py and detection_online.py from sar_experiments/

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Any, Tuple

from ..core.xp import array_namespace, batched_inv, device, einsum, herm
from ..core.detection import Detector, OnlineDetector
from ..core.estimation import TylerEstimator, StudentTEstimator
from .estimation_kronecker import kronecker_mm_h0, kronecker_mm_h1

if TYPE_CHECKING:
    from ..core.backend import Array

logger = logging.getLogger(__name__)


# Gaussian GLRT
# =============
class GaussianGLRT(Detector):
    def compute(self, X: Array, *args, **kwargs) -> Array:
        """Compute the Gaussian GLRT statistic.

        Parameters
        ----------
        X: Array
            data to compute statistic on. Shape (..., n_times, n_samples, n_features),
            where ... are batches dimensions.

        Returns
        -------
        Array
            result of test statistic over all batches dimensions.

        """
        xp = array_namespace(X)
        covariances = (
            einsum("...ab,...bc->...ac", herm(X), X)
            / X.shape[-2]
        )
        cov_mean = xp.mean(covariances, axis=-3)
        log_det_cov_mean = xp.linalg.slogdet(cov_mean)[1]

        # This solution with vectorized operations seems more efficient only on bigger matrices
        if X.shape[-1] >= 50:
            slogdet_t = xp.linalg.slogdet(covariances)[1]
            res = log_det_cov_mean * X.shape[-3] - xp.sum(slogdet_t, axis=-1)
        else:
            res = log_det_cov_mean * X.shape[-3]
            for t in range(X.shape[-3]):
                cov_t = covariances[..., t, :, :]
                log_det_cov_t = xp.linalg.slogdet(cov_t)[1]
                res = res - log_det_cov_t
        return res


# 2-step Detectors
# ================
class TwoStepStudentGaussianGLRT(Detector):
    def __init__(
        self,
        df: float = 3,
        normalization: Optional[str] = None,
        tol: float = 1e-4,
        iter_max: int = 5,
        verbosity: bool = False,
        debug: bool = False,
        iteration_chunk_size: Optional[int] = None,
        init: Optional[Array] = None,
    ) -> None:
        """Gaussian GLRT on multiple covariance equality testing but with a Student-t
        estimator of covariances.

        Parameters
        -----------
        df: float
            Degrees of freedom of Student-t distribution. By default 3 (Heavy tailed).

        normalization : str or None, optional
            Normalization method. Options: 'trace', 'det', 'diag', or None.
            By default None.

        tol : float, optional
            Convergence tolerance for the fixed-point algorithm. By default 1e-4.

        iter_max : int, optional
            Maximum number of iterations. By default 5.

        verbosity: bool
            Whether to show progress of matrix estimation. By default False.

        debug: bool
            Print debug information during iterations. By default False.

        iteration_chunk_size : int or None, optional
            Process matrices in chunks of this size within each iteration to reduce
            memory usage. Useful for large batches on GPU. By default None (no chunking).

        init : Array or None, optional
            Initial covariance estimate. If None, uses identity matrix. By default None.

        """
        self.df = df
        self.normalization = normalization
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

        self.estimator = StudentTEstimator(
            df=self.df,
            normalization=self.normalization,
            tol=self.tol,
            iter_max=self.iter_max,
            verbosity=self.verbosity,
            debug=self.debug,
            iteration_chunk_size=self.iteration_chunk_size,
            init=self.init,
        )

    def compute(self, X: Array, *args, **kwargs) -> Array:
        """Compute the Gaussian GLRT statistic.

        Parameters
        ----------
        X: Array
            data to compute statistic on. Shape (..., n_times, n_samples, n_features),
            where ... are batches dimensions.

        Returns
        -------
        Array
            result of test statistic over all batches dimensions.

        """
        xp = array_namespace(X)
        if self.verbosity:
            logger.info("Computing covariances for all t")
        covariances = self.estimator.compute(X)
        if self.verbosity:
            logger.info("Computing covariance under H0")
        cov_mean = self.estimator.compute(
            xp.reshape(X, (*X.shape[:-3], X.shape[-3] * X.shape[-2], X.shape[-1]))
        )
        log_det_cov_mean = xp.linalg.slogdet(cov_mean)[1]
        del cov_mean

        # This solution with vectorized operations seems more efficient only on bigger matrices
        if X.shape[-1] >= 50:
            slogdet_t = xp.linalg.slogdet(covariances)[1]
            res = log_det_cov_mean * X.shape[-3] - xp.sum(slogdet_t, axis=-1)
        else:
            res = log_det_cov_mean * X.shape[-3]
            for t in range(X.shape[-3]):
                cov_t = covariances[..., t, :, :]
                log_det_cov_t = xp.linalg.slogdet(cov_t)[1]
                res = res - log_det_cov_t
        return res


class TwoStepTylerGaussianGLRT(Detector):
    def __init__(
        self,
        tol: float = 1e-4,
        iter_max: int = 50,
        verbosity: bool = False,
        debug: bool = False,
        iteration_chunk_size: Optional[int] = None,
        init: Optional[Array] = None,
    ) -> None:
        """Gaussian GLRT on multiple covariance equality testing but with Tyler's
        M-estimator of covariances. Trace normalization is always applied, as it
        is required for Tyler's estimator to converge (det normalization is not
        meaningful for a shape-only estimator).

        Parameters
        -----------
        tol : float, optional
            Convergence tolerance for the fixed-point algorithm. By default 1e-4.

        iter_max : int, optional
            Maximum number of iterations. By default 50.

        verbosity: bool
            Whether to show progress of matrix estimation. By default False.

        debug: bool
            Print debug information during iterations. By default False.

        iteration_chunk_size : int or None, optional
            Process matrices in chunks of this size within each iteration to reduce
            memory usage. Useful for large batches on GPU. By default None (no chunking).

        init : Array or None, optional
            Initial covariance estimate. If None, uses identity matrix. By default None.

        """
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

        self.estimator = TylerEstimator(
            normalization="trace",
            tol=self.tol,
            iter_max=self.iter_max,
            verbosity=self.verbosity,
            debug=self.debug,
            iteration_chunk_size=self.iteration_chunk_size,
            init=self.init,
        )

    def compute(self, X: Array, *args, **kwargs) -> Array:
        """Compute the Tyler-based GLRT statistic.

        Parameters
        ----------
        X: Array
            data to compute statistic on. Shape (..., n_times, n_samples, n_features),
            where ... are batches dimensions.

        Returns
        -------
        Array
            result of test statistic over all batches dimensions.

        """
        xp = array_namespace(X)
        if self.verbosity:
            logger.info("Computing covariances for all t")
        covariances = self.estimator.compute(X)
        if self.verbosity:
            logger.info("Computing covariance under H0")
        cov_mean = self.estimator.compute(
            xp.reshape(X, (*X.shape[:-3], X.shape[-3] * X.shape[-2], X.shape[-1]))
        )
        log_det_cov_mean = xp.linalg.slogdet(cov_mean)[1]
        del cov_mean

        # This solution with vectorized operations seems more efficient only on bigger matrices
        if X.shape[-1] >= 50:
            slogdet_t = xp.linalg.slogdet(covariances)[1]
            res = log_det_cov_mean * X.shape[-3] - xp.sum(slogdet_t, axis=-1)
        else:
            res = log_det_cov_mean * X.shape[-3]
            for t in range(X.shape[-3]):
                cov_t = covariances[..., t, :, :]
                log_det_cov_t = xp.linalg.slogdet(cov_t)[1]
                res = res - log_det_cov_t
        return res


# MatAndText Tyler fixed-point estimator
# =======================================
def _tyler_matandtext_fixed_point(
    X: Array,
    tol: float = 1e-4,
    iter_max: int = 50,
) -> Array:
    """Fixed-point Tyler estimator for the MatAndText model.

    Jointly estimates a single shape matrix Σ with textures τ_n shared across
    all T time steps. This is the H0 estimator for the deterministic compound
    Gaussian GLRT: the model assumes x_{n,t} = sqrt(τ_n) * A * w_{n,t} where
    τ_n is the same deterministic texture for sample n at every date.

    Algorithm per iteration:
        τ_n ← sum_t  x_{n,t}^H Σ^{-1} x_{n,t}          (shared texture)
        Σ   ← (p/N) * sum_t sum_n x_{n,t} x_{n,t}^H / τ_n
        Σ   ← p * Σ / Tr(Σ)                              (trace normalization)

    Parameters
    ----------
    X : Array of shape (batch..., T, N, p)
    tol : float
        Convergence tolerance on relative Frobenius norm. Default 1e-4.
    iter_max : int
        Maximum number of iterations. Default 50.

    Returns
    -------
    Array of shape (batch..., p, p)
        Estimated shape matrix Σ (trace-normalized).
    """
    xp = array_namespace(X)
    _, n_samples, n_features = X.shape[-3], X.shape[-2], X.shape[-1]

    # Initialize Σ = I broadcast to (batch..., p, p)
    cov_shape = X.shape[:-3] + (n_features, n_features)
    eye = xp.eye(n_features, dtype=X.dtype, device=device(X))
    Sigma = xp.asarray(xp.broadcast_to(eye, cov_shape), copy=True)

    for _ in range(iter_max):
        iSigma = batched_inv(Sigma)  # (batch..., p, p)

        # Shared textures: τ_n = sum_t x_{n,t}^H Σ^{-1} x_{n,t}
        # iSigma is (batch..., p, p); insert T dim to broadcast with X (batch..., T, N, p)
        temp = xp.conj(X) @ iSigma[..., None, :, :]  # (batch..., T, N, p)
        tau = xp.sum(xp.sum(xp.real(temp * X), axis=-1), axis=-2)  # sum over p then T → (batch..., N)

        # X_scaled[:,n,:] = X[:,n,:] / sqrt(τ_n), broadcast over T and p
        X_scaled = X / xp.sqrt(tau)[..., None, :, None]  # (batch..., T, N, p)

        # Σ_new = (p/N) * sum_t X_scaled_t^H @ X_scaled_t
        # (batch..., T, p, N) @ (batch..., T, N, p) = (batch..., T, p, p), sum over T
        # sum_n x_n x_n^H, not sum_n conj(x_n) x_n^T: with the samples held
        # along the last-but-one axis, that is X^T @ conj(X). The conjugated
        # form estimates the conjugate of the covariance, which agrees in
        # expectation only when the true one is real -- and is wrong on every
        # realisation otherwise.
        Sigma_new = (n_features / n_samples) * xp.sum(
            X_scaled.mT @ xp.conj(X_scaled), axis=-3
        )

        # Trace normalization: Tr(Σ_new) = p
        trace = xp.sum(xp.linalg.diagonal(Sigma_new), axis=-1)  # (batch...,)
        Sigma_new = Sigma_new * (n_features / trace[..., None, None])

        # Convergence: relative Frobenius norm over all batch elements
        diff = Sigma_new - Sigma
        delta = xp.sqrt(
            xp.real(einsum("...ij,...ij->...", xp.conj(diff), diff))
            / xp.real(einsum("...ij,...ij->...", xp.conj(Sigma), Sigma))
        )
        Sigma = Sigma_new
        if xp.all(delta <= tol):
            break

    return Sigma


# Deterministic Compound Gaussian GLRT
# ====================================
class DeterministicCompoundGaussianGLRT(Detector):
    def __init__(
        self,
        tol: float = 1e-4,
        iter_max: int = 50,
        verbosity: bool = False,
        debug: bool = False,
        iteration_chunk_size: Optional[int] = None,
        init: Optional[Array] = None,
    ) -> None:
        r"""GLRT for testing equality of scale and shape in a deterministic
        compound Gaussian (SIRV) model.

        Under $\mathcal{H}_0$ a single shape matrix $\boldsymbol{\Sigma}_0$ and
        per-sample textures $\tau_k$ are shared across all $T$ dates (the
        MatAndText model); under $\mathcal{H}_1$ each date $t$ has its own
        shape $\boldsymbol{\Sigma}_t$ and textures $\tau_{t,k}$, estimated
        independently by Tyler. The generalised likelihood ratio then reduces
        to

        $$
        \hat{\Lambda} = T N \log \operatorname{det}
          \widehat{\boldsymbol{\Sigma}}_0
        - N \sum_{t=1}^{T} \log \operatorname{det}
          \widehat{\boldsymbol{\Sigma}}_t
        + T d \sum_{k=1}^{N} \log \widehat{\tau}_{0,k}
        - d \sum_{t=1}^{T} \sum_{k=1}^{N} \log \widehat{\tau}_{t,k},
        $$

        with $d$ the number of channels and $N$ the number of secondary
        samples. Only determinants and textures survive: the quadratic forms
        of the two hypotheses cancel, which is what makes the statistic
        cheap.

        **Reference**

        A. Mian, G. Ginolhac, J.-P. Ovarlez and A. M. Atto, "New robust
        statistics for change detection in time series of multivariate SAR
        images", *IEEE Transactions on Signal Processing*, 67(2):520-534, 2019.
        [doi:10.1109/TSP.2018.2883011](https://doi.org/10.1109/TSP.2018.2883011)

        Parameters
        ----------
        tol : float
            Convergence tolerance for Tyler fixed-point algorithms. Default 1e-4.
        iter_max : int
            Maximum iterations for Tyler algorithms. Default 50.
        verbosity : bool
            Print progress. Default False.
        debug : bool
            Print debug information. Default False.
        iteration_chunk_size : int or None
            Chunk size for the per-date Tyler estimator (H1). Default None.
        init : Array or None
            Initial covariance estimate. Default None (identity).
        """
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

        # Standard Tyler for per-date shape matrices (H1)
        # TylerEstimator.compute(X) treats (batch..., T) as batch dims
        self.tyler_estimator = TylerEstimator(
            normalization="trace",
            tol=self.tol,
            iter_max=self.iter_max,
            verbosity=False,
            debug=self.debug,
            iteration_chunk_size=self.iteration_chunk_size,
            init=self.init,
        )

    def compute(self, X: Array, *args, **kwargs) -> Array:
        """Compute the deterministic compound Gaussian GLRT statistic.

        Parameters
        ----------
        X : Array of shape (..., T, N, p)

        Returns
        -------
        Array of shape (...,)
            Log-likelihood ratio statistic per spatial position.
        """
        xp = array_namespace(X)
        n_times, n_samples, n_features = X.shape[-3], X.shape[-2], X.shape[-1]

        # --- H0: MatAndText Tyler ---
        if self.verbosity:
            logger.info("Computing Σ_0 via MatAndText Tyler (H0)...")
        Sigma_0 = _tyler_matandtext_fixed_point(
            X, tol=self.tol, iter_max=self.iter_max
        )  # (batch..., p, p)
        iSigma_0 = batched_inv(Sigma_0)  # (batch..., p, p)

        # Texture under H0: τ_0n = (1/T) * sum_t x_{n,t}^H Σ_0^{-1} x_{n,t}
        # iSigma_0 is (batch..., p, p); insert T dim to broadcast with X (batch..., T, N, p)
        temp_0 = xp.conj(X) @ iSigma_0[..., None, :, :]  # (batch..., T, N, p)
        tau_0 = xp.sum(xp.sum(xp.real(temp_0 * X), axis=-1), axis=-2) / n_times  # (batch..., N)

        log_det_Sigma_0 = xp.real(
            xp.linalg.slogdet(Sigma_0)[1]
        )  # (batch...,)

        # --- H1: Standard Tyler per date ---
        if self.verbosity:
            logger.info("Computing Σ_t via standard Tyler (H1)...")
        Sigma_t = self.tyler_estimator.compute(X)  # (batch..., T, p, p)
        iSigma_t = batched_inv(Sigma_t)  # (batch..., T, p, p)

        # Texture under H1: τ_{t,n} = x_{n,t}^H Σ_t^{-1} x_{n,t}
        # (batch..., T, N, p) @ (batch..., T, p, p) → (batch..., T, N, p)
        temp_t = xp.conj(X) @ iSigma_t
        tau_t = xp.sum(xp.real(temp_t * X), axis=-1)  # (batch..., T, N)

        log_det_Sigma_t = xp.real(
            xp.linalg.slogdet(Sigma_t)[1]
        )  # (batch..., T)

        # --- Log-quadratic terms ---
        log_tau_0_sum = xp.sum(xp.log(xp.abs(tau_0)), axis=-1)  # (batch...,)
        log_tau_t_sum = xp.sum(xp.sum(xp.log(xp.abs(tau_t)), axis=-1), axis=-1)  # (batch...,)

        # λ = T·N·log|Σ_0| - N·Σ_t log|Σ_t| + T·p·Σ_n log(τ_0n) - p·Σ_t Σ_n log(τ_tn)
        return (
            n_times * n_samples * log_det_Sigma_0
            - n_samples * xp.sum(log_det_Sigma_t, axis=-1)
            + n_times * n_features * log_tau_0_sum
            - n_features * log_tau_t_sum
        )


# Scale-and-Shape Kronecker GLRT
# ==============================
class ScaleAndShapeKroneckerGLRT(Detector):
    def __init__(
        self,
        a: int,
        b: int,
        tol: float = 1e-4,
        iter_max: int = 30,
        verbosity: bool = False,
    ) -> None:
        r"""GLRT for testing a change in scale or shape in a deterministic SIRV
        model with Kronecker-structured covariance $A \otimes B$.

        Under $\mathcal{H}_0$ a single pair $(\boldsymbol{A}_0,
        \boldsymbol{B}_0)$ is shared across all $T$ dates, with per-sample
        textures $\tau_k$; under $\mathcal{H}_1$ each date has its own
        $(\boldsymbol{A}_t, \boldsymbol{B}_t)$ and textures $\tau_{t,k}$. The
        statistic is that of :class:`ScaleAndShapeGLRT`, but the identity

        $$
        \log \operatorname{det}\left(\boldsymbol{A} \otimes \boldsymbol{B}
        \right) = b \log \operatorname{det} \boldsymbol{A}
                + a \log \operatorname{det} \boldsymbol{B},
        \qquad \boldsymbol{A} \in \mathbb{C}^{a \times a},\;
               \boldsymbol{B} \in \mathbb{C}^{b \times b},\; d = ab,
        $$

        lets every determinant be read off the two factors, so the full
        $d \times d$ Kronecker product is never materialised. The factors
        themselves are estimated by the majorization-minimization iteration of
        the reference below.

        **Reference**

        Y. Sun, P. Babu and D. P. Palomar, "Robust estimation of structured
        covariance matrix for heavy-tailed elliptical distributions", *IEEE
        Transactions on Signal Processing*, 64(14):3576-3590, 2016.
        [doi:10.1109/TSP.2016.2546222](https://doi.org/10.1109/TSP.2016.2546222)

        Parameters
        ----------
        a, b : int
            Sizes of the Kronecker factors (p = a*b).
        tol : float
            Convergence tolerance for the MM algorithms. Default 1e-4.
        iter_max : int
            Maximum MM iterations. Default 30.
        verbosity : bool
            Print progress. Default False.
        """
        self.a = a
        self.b = b
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity

    def compute(self, X: Array, *args, **kwargs) -> Array:
        """Compute the Kronecker GLRT statistic.

        Parameters
        ----------
        X : Array of shape (..., T, N, p) where p = a*b

        Returns
        -------
        Array of shape (...,)
            Log-likelihood ratio statistic per batch element.
        """
        xp = array_namespace(X)
        n_times, n_samples, p = X.shape[-3], X.shape[-2], X.shape[-1]
        a, b = self.a, self.b

        if self.verbosity:
            logger.info("Estimating H0 (joint Kronecker MM)...")
        A0, B0, tau0 = kronecker_mm_h0(
            X, a, b, self.tol, self.iter_max
        )  # A0: (..., a, a), B0: (..., b, b), tau0: (..., N)

        if self.verbosity:
            logger.info("Estimating H1 (per-date Kronecker MM)...")
        At, Bt, tau_t = kronecker_mm_h1(
            X, a, b, self.tol, self.iter_max
        )  # At: (..., T, a, a), Bt: (..., T, b, b), tau_t: (..., T, N)

        # log|kron(A,B)| = b*log|A| + a*log|B|  (avoids forming p×p matrix)
        log_det_A0 = xp.real(xp.linalg.slogdet(A0)[1])  # (...,)
        log_det_B0 = xp.real(xp.linalg.slogdet(B0)[1])  # (...,)
        log_det_At = xp.real(xp.linalg.slogdet(At)[1])  # (..., T)
        log_det_Bt = xp.real(xp.linalg.slogdet(Bt)[1])  # (..., T)
        log_det_Sigma0 = b * log_det_A0 + a * log_det_B0  # (...,)
        log_det_Sigma_t = b * log_det_At + a * log_det_Bt  # (..., T)

        # Texture log-sum terms
        log_tau0_sum = xp.sum(xp.log(xp.abs(tau0)), axis=-1)  # (...,)
        log_tau_t_sum = xp.sum(xp.sum(xp.log(xp.abs(tau_t)), axis=-1), axis=-1)  # (...,)

        # λ = T*N*log|Σ0| - N*Σ_t log|Σ_t| + T*p*Σ_n log(τ0_n) - p*Σ_{n,t} log(τ_{t,n})
        return (
            n_times * n_samples * log_det_Sigma0
            - n_samples * xp.sum(log_det_Sigma_t, axis=-1)
            + n_times * p * log_tau0_sum
            - p * log_tau_t_sum
        )


# -----------------------------------------------------------------------
# Online detectors
# -----------------------------------------------------------------------

# Gaussian GLRT State
# -------------------
@dataclass
class GaussianGLRTOnlineState:
    """State for OnlineGaussianGLRT detector.

    Attributes
    ----------
    sum_St : Array
        Accumulated sum of sample covariance matrices S_1 + ... + S_T
    logdet_mean_St : Array
        Log determinant of the *mean* covariance (1/T)(S_1 + ... + S_T),
        i.e. logdet_sum_St - p*log(T). Stored normalised so that the
        accumulated statistic matches the offline GaussianGLRT exactly.
    n_times : int
        Number of time steps processed
    """
    sum_St: Array
    logdet_mean_St: Array
    n_times: int


# Gaussian GLRT Online
# --------------------
class OnlineGaussianGLRT(OnlineDetector):
    def __init__(self) -> None:
        self.state = None

    def initialize(self, X: Array) -> Array:
        """Initialize detector state with two first dates.

        Parameters
        ----------
        X : Array
            Shape (..., 2, n_samples, n_features)

        Returns
        -------
        Array
            Initial detection statistic
        """
        assert X.shape[-3] == 2, "Only two dates to initialize state"
        n_features = X.shape[-1]
        xp = array_namespace(X)
        S_matrices = einsum("...ab,...bc->...ac", herm(X), X)
        sum_St = xp.sum(S_matrices, axis=-3)
        # log|(1/2)(S0+S1)| = log|S0+S1| - p*log(2) — matches offline GaussianGLRT
        logdet_mean_St = xp.linalg.slogdet(sum_St)[1] - n_features * math.log(2)
        res = (
            2 * logdet_mean_St
            - xp.linalg.slogdet(S_matrices[..., 0, :, :])[1]
            - xp.linalg.slogdet(S_matrices[..., 1, :, :])[1]
        )

        state = GaussianGLRTOnlineState(
            sum_St=sum_St,
            logdet_mean_St=logdet_mean_St,
            n_times=2,
        )

        self.state = state

        return res

    def compute(
        self, past_value: Array, X: Array, state: Any, *args, **kwargs
    ) -> Tuple[Array, Any]:
        """Compute next statistic given current state.

        Parameters
        ----------
        past_value: Array
            past values of test statistic of shape (...), where ... are batches dimensions

        X: Array
            data to compute statistic on. Shape (..., n_samples, n_features),
            where ... are batches dimensions. This is the data for 1 time only

        state: GaussianGLRTOnlineState
            Current detector state

        Returns
        -------
        Tuple[Array, GaussianGLRTOnlineState]
            result of test statistic and updated state over all batches dimensions.
        """
        n_features = X.shape[-1]
        xp = array_namespace(X, state.sum_St)
        S_Tplusone = einsum("...ab,...bc->...ac", herm(X), X)
        sum_STplusone = state.sum_St + S_Tplusone
        T = state.n_times
        new_T = T + 1
        # log|(1/new_T) Σ S_t| — matches offline GaussianGLRT at each step
        logdet_mean_STplusone = (
            xp.linalg.slogdet(sum_STplusone)[1] - n_features * math.log(new_T)
        )

        new_state = GaussianGLRTOnlineState(
            sum_St=sum_STplusone,
            logdet_mean_St=logdet_mean_STplusone,
            n_times=new_T,
        )

        return (
            past_value
            + new_T * logdet_mean_STplusone
            - T * state.logdet_mean_St
            - xp.linalg.slogdet(S_Tplusone)[1]
        ), new_state
