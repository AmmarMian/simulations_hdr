# SAR detectors: offline and online
# Combines detection_offline.py and detection_online.py from sar_experiments/

import logging
import math
from dataclasses import dataclass
from typing import Optional, Union, Any, Tuple

from ..core.backend import (
    batched_inv,
    Backend,
    get_backend_module,
    get_data_on_device,
    batched_trace,
    make_writable_copy,
    Array,
)
from ..core.detection import Detector, OnlineDetector
from ..core.estimation import TylerEstimator, StudentTEstimator
from .estimation_kronecker import kronecker_mm_h0, kronecker_mm_h1

logger = logging.getLogger(__name__)


# Gaussian GLRT
# =============
class GaussianGLRT(Detector):
    def __init__(self, backend_name: Union[str, Backend] = "numpy") -> None:
        """Gaussian GLRT on multiple covariance equality testing

        Parameters
        -----------
        backend_name: str or Backend
            Backend specification. Can be a string ('numpy', 'torch-cpu', 'torch-cuda')
            or a Backend object.
        """
        self.backend_name = backend_name
        self.be = get_backend_module(backend_name)

    def compute(self, X: Array, *args, **kwargs) -> Array:
        """Compute the Gaussian GLRT statistic.

        Parameters
        ----------
        X: Array (torch or numpy)
            data to compute statistic on. Shape (..., n_times, n_samples, n_features),
            where ... are batches dimensions.

        Returns
        -------
        Array (torch or numpy)
            result of test statistic over all batches dimensions.

        """
        X = get_data_on_device(X, self.backend_name)
        covariances = (
            self.be.einsum("...ab,...bc->...ac", self.be.swapaxes(X, -1, -2).conj(), X)
            / X.shape[-2]
        )
        cov_mean = covariances.mean(axis=-3)
        log_det_cov_mean = self.be.linalg.slogdet(cov_mean)[1]

        # This solution with vectorized operations seems more efficient only on bigger matrices
        if X.shape[-1] >= 50:
            slogdet_t = self.be.linalg.slogdet(covariances)[1]
            res = log_det_cov_mean * X.shape[-3] - slogdet_t.sum(-1)
        else:
            res = log_det_cov_mean * X.shape[-3]
            for t in range(X.shape[-3]):
                cov_t = covariances[..., t, :, :]
                log_det_cov_t = self.be.linalg.slogdet(cov_t)[1]
                res -= log_det_cov_t
        return res


# 2-step Detectors
# ================
class TwoStepStudentGaussianGLRT(Detector):
    def __init__(
        self,
        backend_name: Union[str, Backend] = "numpy",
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
        backend_name: str or Backend
            Backend specification. Can be a string ('numpy', 'torch-cpu', 'torch-cuda')
            or a Backend object.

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
        self.backend_name = backend_name
        self.be = get_backend_module(backend_name)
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
            backend_name=self.backend_name,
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
        X: Array (torch or numpy)
            data to compute statistic on. Shape (..., n_times, n_samples, n_features),
            where ... are batches dimensions.

        Returns
        -------
        Array (torch or numpy)
            result of test statistic over all batches dimensions.

        """
        X = get_data_on_device(X, self.backend_name)
        if self.verbosity:
            logger.info("Computing covariances for all t")
        covariances = self.estimator.compute(X)
        if self.verbosity:
            logger.info("Computing covariance under H0")
        cov_mean = self.estimator.compute(
            self.be.reshape(X, (*X.shape[:-3], X.shape[-3] * X.shape[-2], X.shape[-1]))
        )
        log_det_cov_mean = self.be.linalg.slogdet(cov_mean)[1]
        del cov_mean

        # This solution with vectorized operations seems more efficient only on bigger matrices
        if X.shape[-1] >= 50:
            slogdet_t = self.be.linalg.slogdet(covariances)[1]
            res = log_det_cov_mean * X.shape[-3] - slogdet_t.sum(-1)
        else:
            res = log_det_cov_mean * X.shape[-3]
            for t in range(X.shape[-3]):
                cov_t = covariances[..., t, :, :]
                log_det_cov_t = self.be.linalg.slogdet(cov_t)[1]
                res -= log_det_cov_t
        return res


class TwoStepTylerGaussianGLRT(Detector):
    def __init__(
        self,
        backend_name: Union[str, Backend] = "numpy",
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
        backend_name: str or Backend
            Backend specification. Can be a string ('numpy', 'torch-cpu', 'torch-cuda')
            or a Backend object.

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
        self.backend_name = backend_name
        self.be = get_backend_module(backend_name)
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

        self.estimator = TylerEstimator(
            normalization="trace",
            backend_name=self.backend_name,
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
        X: Array (torch or numpy)
            data to compute statistic on. Shape (..., n_times, n_samples, n_features),
            where ... are batches dimensions.

        Returns
        -------
        Array (torch or numpy)
            result of test statistic over all batches dimensions.

        """
        X = get_data_on_device(X, self.backend_name)
        if self.verbosity:
            logger.info("Computing covariances for all t")
        covariances = self.estimator.compute(X)
        if self.verbosity:
            logger.info("Computing covariance under H0")
        cov_mean = self.estimator.compute(
            self.be.reshape(X, (*X.shape[:-3], X.shape[-3] * X.shape[-2], X.shape[-1]))
        )
        log_det_cov_mean = self.be.linalg.slogdet(cov_mean)[1]
        del cov_mean

        # This solution with vectorized operations seems more efficient only on bigger matrices
        if X.shape[-1] >= 50:
            slogdet_t = self.be.linalg.slogdet(covariances)[1]
            res = log_det_cov_mean * X.shape[-3] - slogdet_t.sum(-1)
        else:
            res = log_det_cov_mean * X.shape[-3]
            for t in range(X.shape[-3]):
                cov_t = covariances[..., t, :, :]
                log_det_cov_t = self.be.linalg.slogdet(cov_t)[1]
                res -= log_det_cov_t
        return res


# MatAndText Tyler fixed-point estimator
# =======================================
def _tyler_matandtext_fixed_point(
    X: Array,
    tol: float = 1e-4,
    iter_max: int = 50,
    backend_name: Union[str, Backend] = "numpy",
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
    backend_name : str or Backend
        Backend specification. Can be a string ('numpy', 'torch-cpu', 'torch-cuda')
        or a Backend object.

    Returns
    -------
    Array of shape (batch..., p, p)
        Estimated shape matrix Σ (trace-normalized).
    """
    be = get_backend_module(backend_name)
    _, n_samples, n_features = X.shape[-3], X.shape[-2], X.shape[-1]

    # Initialize Σ = I broadcast to (batch..., p, p)
    cov_shape = X.shape[:-3] + (n_features, n_features)
    eye = be.eye(n_features, dtype=X.dtype)
    eye = get_data_on_device(eye, backend_name)
    Sigma = make_writable_copy(backend_name, be.broadcast_to(eye, cov_shape))

    for _ in range(iter_max):
        iSigma = batched_inv(Sigma)  # (batch..., p, p)

        # Shared textures: τ_n = sum_t x_{n,t}^H Σ^{-1} x_{n,t}
        # iSigma is (batch..., p, p); insert T dim to broadcast with X (batch..., T, N, p)
        temp = X.conj() @ iSigma[..., None, :, :]  # (batch..., T, N, p)
        tau = be.real(temp * X).sum(-1).sum(-2)  # sum over p then T → (batch..., N)

        # X_scaled[:,n,:] = X[:,n,:] / sqrt(τ_n), broadcast over T and p
        X_scaled = X / be.sqrt(tau)[..., None, :, None]  # (batch..., T, N, p)

        # Σ_new = (p/N) * sum_t X_scaled_t^H @ X_scaled_t
        # (batch..., T, p, N) @ (batch..., T, N, p) = (batch..., T, p, p), sum over T
        # sum_n x_n x_n^H, not sum_n conj(x_n) x_n^T: with the samples held
        # along the last-but-one axis, that is X^T @ conj(X). The conjugated
        # form estimates the conjugate of the covariance, which agrees in
        # expectation only when the true one is real -- and is wrong on every
        # realisation otherwise.
        Sigma_new = (n_features / n_samples) * (
            be.swapaxes(X_scaled, -1, -2) @ X_scaled.conj()
        ).sum(-3)

        # Trace normalization: Tr(Σ_new) = p
        trace = batched_trace(backend_name, Sigma_new)  # (batch...,)
        Sigma_new = Sigma_new * (n_features / trace[..., None, None])

        # Convergence: relative Frobenius norm over all batch elements
        diff = Sigma_new - Sigma
        delta = be.sqrt(
            be.real(be.einsum("...ij,...ij->...", diff.conj(), diff))
            / be.real(be.einsum("...ij,...ij->...", Sigma.conj(), Sigma))
        )
        Sigma = Sigma_new
        if be.all(delta <= tol):
            break

    return Sigma


# Deterministic Compound Gaussian GLRT
# ====================================
class DeterministicCompoundGaussianGLRT(Detector):
    def __init__(
        self,
        backend_name: Union[str, Backend] = "numpy",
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
        backend_name : str
            Backend to use. Choices are: numpy, torch-cpu, torch-cuda.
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
        self.backend_name = backend_name
        self.be = get_backend_module(backend_name)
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
            backend_name=self.backend_name,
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
        X = get_data_on_device(X, self.backend_name)
        n_times, n_samples, n_features = X.shape[-3], X.shape[-2], X.shape[-1]

        # --- H0: MatAndText Tyler ---
        if self.verbosity:
            logger.info("Computing Σ_0 via MatAndText Tyler (H0)...")
        Sigma_0 = _tyler_matandtext_fixed_point(
            X, tol=self.tol, iter_max=self.iter_max, backend_name=self.backend_name
        )  # (batch..., p, p)
        iSigma_0 = batched_inv(Sigma_0)  # (batch..., p, p)

        # Texture under H0: τ_0n = (1/T) * sum_t x_{n,t}^H Σ_0^{-1} x_{n,t}
        # iSigma_0 is (batch..., p, p); insert T dim to broadcast with X (batch..., T, N, p)
        temp_0 = X.conj() @ iSigma_0[..., None, :, :]  # (batch..., T, N, p)
        tau_0 = self.be.real(temp_0 * X).sum(-1).sum(-2) / n_times  # (batch..., N)

        log_det_Sigma_0 = self.be.real(
            self.be.linalg.slogdet(Sigma_0)[1]
        )  # (batch...,)

        # --- H1: Standard Tyler per date ---
        if self.verbosity:
            logger.info("Computing Σ_t via standard Tyler (H1)...")
        Sigma_t = self.tyler_estimator.compute(X)  # (batch..., T, p, p)
        iSigma_t = batched_inv(Sigma_t)  # (batch..., T, p, p)

        # Texture under H1: τ_{t,n} = x_{n,t}^H Σ_t^{-1} x_{n,t}
        # (batch..., T, N, p) @ (batch..., T, p, p) → (batch..., T, N, p)
        temp_t = X.conj() @ iSigma_t
        tau_t = self.be.real(temp_t * X).sum(-1)  # (batch..., T, N)

        log_det_Sigma_t = self.be.real(
            self.be.linalg.slogdet(Sigma_t)[1]
        )  # (batch..., T)

        # --- Log-quadratic terms ---
        log_tau_0_sum = self.be.log(self.be.abs(tau_0)).sum(-1)  # (batch...,)
        log_tau_t_sum = self.be.log(self.be.abs(tau_t)).sum(-1).sum(-1)  # (batch...,)

        # λ = T·N·log|Σ_0| - N·Σ_t log|Σ_t| + T·p·Σ_n log(τ_0n) - p·Σ_t Σ_n log(τ_tn)
        return (
            n_times * n_samples * log_det_Sigma_0
            - n_samples * log_det_Sigma_t.sum(-1)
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
        backend_name: Union[str, Backend] = "numpy",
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
        backend_name : str or Backend
            Backend specification. Can be a string ('numpy', 'torch-cpu', 'torch-cuda')
            or a Backend object.
        tol : float
            Convergence tolerance for the MM algorithms. Default 1e-4.
        iter_max : int
            Maximum MM iterations. Default 30.
        verbosity : bool
            Print progress. Default False.
        """
        self.a = a
        self.b = b
        self.backend_name = backend_name
        self.be = get_backend_module(backend_name)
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
        X = get_data_on_device(X, self.backend_name)
        n_times, n_samples, p = X.shape[-3], X.shape[-2], X.shape[-1]
        a, b = self.a, self.b

        if self.verbosity:
            logger.info("Estimating H0 (joint Kronecker MM)...")
        A0, B0, tau0 = kronecker_mm_h0(
            X, a, b, self.tol, self.iter_max, self.backend_name
        )  # A0: (..., a, a), B0: (..., b, b), tau0: (..., N)

        if self.verbosity:
            logger.info("Estimating H1 (per-date Kronecker MM)...")
        At, Bt, tau_t = kronecker_mm_h1(
            X, a, b, self.tol, self.iter_max, self.backend_name
        )  # At: (..., T, a, a), Bt: (..., T, b, b), tau_t: (..., T, N)

        # log|kron(A,B)| = b*log|A| + a*log|B|  (avoids forming p×p matrix)
        log_det_A0 = self.be.real(self.be.linalg.slogdet(A0)[1])  # (...,)
        log_det_B0 = self.be.real(self.be.linalg.slogdet(B0)[1])  # (...,)
        log_det_At = self.be.real(self.be.linalg.slogdet(At)[1])  # (..., T)
        log_det_Bt = self.be.real(self.be.linalg.slogdet(Bt)[1])  # (..., T)
        log_det_Sigma0 = b * log_det_A0 + a * log_det_B0  # (...,)
        log_det_Sigma_t = b * log_det_At + a * log_det_Bt  # (..., T)

        # Texture log-sum terms
        log_tau0_sum = self.be.log(self.be.abs(tau0)).sum(-1)  # (...,)
        log_tau_t_sum = self.be.log(self.be.abs(tau_t)).sum(-1).sum(-1)  # (...,)

        # λ = T*N*log|Σ0| - N*Σ_t log|Σ_t| + T*p*Σ_n log(τ0_n) - p*Σ_{n,t} log(τ_{t,n})
        return (
            n_times * n_samples * log_det_Sigma0
            - n_samples * log_det_Sigma_t.sum(-1)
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
    def __init__(self, backend_name: Union[str, Backend] = "numpy") -> None:
        self.backend_name = backend_name
        self.be = get_backend_module(backend_name)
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
        S_matrices = self.be.einsum(
            "...ab,...bc->...ac", self.be.swapaxes(X, -1, -2).conj(), X
        )
        sum_St = self.be.sum(S_matrices, axis=-3)
        # log|(1/2)(S0+S1)| = log|S0+S1| - p*log(2) — matches offline GaussianGLRT
        logdet_mean_St = self.be.linalg.slogdet(sum_St)[1] - n_features * math.log(2)
        res = (
            2 * logdet_mean_St
            - self.be.linalg.slogdet(S_matrices[..., 0, :, :])[1]
            - self.be.linalg.slogdet(S_matrices[..., 1, :, :])[1]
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

        X: Array (torch or numpy)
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
        S_Tplusone = self.be.einsum(
            "...ab,...bc->...ac", self.be.swapaxes(X, -1, -2).conj(), X
        )
        sum_STplusone = state.sum_St + S_Tplusone
        T = state.n_times
        new_T = T + 1
        # log|(1/new_T) Σ S_t| — matches offline GaussianGLRT at each step
        logdet_mean_STplusone = (
            self.be.linalg.slogdet(sum_STplusone)[1] - n_features * math.log(new_T)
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
            - self.be.linalg.slogdet(S_Tplusone)[1]
        ), new_state
