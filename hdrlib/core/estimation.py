# Common estimation utilities
# Author: Ammar Mian
# Date: 22/10/2025

from __future__ import annotations

import logging
import math
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

from .xp import (
    array_namespace,
    batched_eigh,
    batched_inv,
    device,
    diag_embed,
    einsum,
    herm,
    to_scalar,
    xpx,
)
from .manifolds import (
    invsqrtm_psd,
    logm_psd,
    multiherm,
    HermitianPositiveDefinite,
    ScaledGaussianFIM,
)
from abc import ABC, abstractmethod
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    TaskProgressColumn,
)

if TYPE_CHECKING:
    from .xp import Array

logger = logging.getLogger(__name__)


def _real_dtype(X):
    """Real floating dtype matching the precision of *X* (itself if real)."""
    xp = array_namespace(X)
    return xp.abs(xp.empty((1,), dtype=X.dtype, device=device(X))).dtype


def normalize_covariance(cov: Array, normalization: Optional[str]) -> Array:
    """Normalize covariance matrices.

    Parameters
    ----------
    cov : Array
        Covariance matrices of shape ``(..., n_features, n_features)``.
    normalization : str or None
        ``None`` / ``"none"`` -- no normalization.
        ``"diag"`` -- normalize so ``cov[..., 0, 0] == 1``.
        ``"trace"`` -- normalize so ``trace(cov) == n_features``.
        ``"det"`` -- normalize so ``det(cov) == 1``.

    Returns
    -------
    Array
    """
    if normalization is None or normalization == "none":
        return cov

    xp = array_namespace(cov)
    n_features = cov.shape[-1]

    if normalization == "diag":
        scale = cov[..., 0, 0]
    elif normalization == "trace":
        scale = xp.sum(xp.linalg.diagonal(cov), axis=-1) / n_features
    elif normalization == "det":
        scale = xp.pow(xp.linalg.det(cov), 1.0 / n_features)
    else:
        raise ValueError(
            f"Unknown normalization method: {normalization!r}. "
            f"Must be one of: None, 'none', 'diag', 'trace', 'det'"
        )

    return cov / scale[..., None, None]


# ------------------------------------------------------------------------
# Abstract Estimator class
# ------------------------------------------------------------------------
class Estimator(ABC):
    """Abstract class for estimators over data."""

    @abstractmethod
    def compute(self, X: Array) -> Any:
        """Compute the estimator on the data.

        Parameters
        ----------
        X: Array
            data to compute the estimator on. Usually would be of shape
            (..., n_samples, n_features), where ... are batch dimensions.
            Data is assumed to be centered (zero mean).

        Returns
        -------
        Any
            Estimated parameters. Return type depends on the estimator:
            - Single Array: covariance matrices of shape (..., n_features, n_features)
            - Tuple[Array, Array]: (Sigma, tau) for models with texture parameter

        """
        pass


# -----------------------------------------------------------------------
# SCM-estimators
# -----------------------------------------------------------------------
class SCMEstimator(Estimator):
    def __init__(self, assume_centered: bool = True):
        self.assume_centered = assume_centered

    def compute(self, X: Array) -> Array:
        xp = array_namespace(X)
        if not self.assume_centered:
            # Mean over samples (axis=-2), keeping dims for broadcasting.
            n_samples = X.shape[-2]
            mean = xp.sum(X, axis=-2, keepdims=True) / n_samples
            X = X - mean
        # Rows are samples x_n^T, so sum_n x_n x_n^H is X^T conj(X). The former
        # herm(X) @ X gave its conjugate -- harmless while the true covariance is
        # real (the two-array sonar runs), wrong as soon as it is complex.
        return (1 / X.shape[-2]) * X.mT @ xp.conj(X)


# -----------------------------------------------------------------------
# M-estimators
# -----------------------------------------------------------------------
def _student_t_m_estimator_function(
    x: Array, df: float = 3, n_features: int = 1, **kwargs
):
    r"""Student-t MLE M-estimator function,
    $u(t) = (d + \nu/2) / (t + \nu/2)$.

    Parameters
    ----------
    x : Array
        input data
    df : int, optional
        degrees of freedom of Student-t law, by default 3
    n_features : int, optional
        optional for compatibility with kwargs but nut so much
        optional, by default 1

    Returns
    -------
    Array
        result of m-estimator function
    """
    return (n_features + df / 2) / (x + df / 2)


def _huber_m_estimator_function(
    x: Array,
    lbda: float = float("inf"),
    beta: float = 1,
    **kwargs,
):
    r"""Huber M-estimator function, for a threshold $\gamma$ (``lbda``) and a
    real $\beta$:

    $$
    u(t) = \frac{1}{\beta} \min\!\left(1, \gamma / t\right).
    $$

    **Reference**

    G. Draskovic, "Statistiques des estimateurs robustes pour le traitement du
    signal et des images", PhD thesis, CentraleSupelec, Universite Paris-Saclay,
    2019, p. 16. [theses.fr/2019SACLC069](https://theses.fr/2019SACLC069)

    Parameters
    ----------
    x : Array
        input data
    lbda : float, optional
        value at which we shift from no ponderation to inverse ponderation.
        By default inf.
    beta : float, optional
        a tuning parameter. By default, 1.

    Returns
    -------
    Array
        array of the same shape as input with values that have been scaled depending
        on the tuning parameters

    """
    if lbda <= 0 or beta <= 0:
        raise AssertionError(
            f"Error, lambda or beta can't be negative or null : lambda={lbda}, beta={beta}"
        )
    xp = array_namespace(x)
    # Use ones_like to create an array of 1s with same shape, dtype, device as x
    ones = xp.ones_like(x)
    return (1 / beta) * xp.minimum(ones, lbda / x)


def _tyler_m_estimator_function(x, n_features=1, **kwargs):
    r"""Tyler M-estimator function, $u(t) = d / t$.

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        quadratic form
    n_features : int, optional
        optional for compatibility with kwargs but nut so much
        optional, by default 1

    Returns
    -------
    array-like of shape (n_samples,)
        scaled quadratic form to have Tyler's estimator
    """
    return n_features / x


# Alias for backward compatibility: use invsqrtm_psd from manifolds
invsqrtm = invsqrtm_psd


def _compute_covariance_update(
    X_batch: Array,
    cov_batch: Array,
    m_estimator_function: Callable,
    debug: bool = False,
    **kwargs,
) -> Tuple[Array, Array]:
    """Compute covariance update for a batch of matrices.

    Parameters
    ----------
    X_batch : Array
        Data batch of shape (n_batch, n_samples, n_features)
    cov_batch : Array
        Current covariance estimates of shape (n_batch, n_features, n_features)
    m_estimator_function : Callable
        M-estimator function
    debug : bool, optional
        Print debug information, by default False
    **kwargs : dict
        Additional arguments for m_estimator_function

    Returns
    -------
    Tuple[Array, Array]
        New covariance estimates and errors
    """
    xp = array_namespace(X_batch, cov_batch)
    log_debug = logger.isEnabledFor(logging.DEBUG)

    # Compute new covariance estimates
    if log_debug:
        logger.debug(
            "    cov_batch eigenvalues (sample 0): %s",
            xp.linalg.eigvalsh(cov_batch[0]),
        )

    inv_sqrt_cov = invsqrtm(cov_batch)
    if log_debug:
        logger.debug("    invsqrtm any NaN: %s", xp.any(xp.isnan(inv_sqrt_cov)))

    temp = inv_sqrt_cov @ X_batch.mT
    if log_debug:
        logger.debug(
            "    temp shape: %s, any NaN: %s", temp.shape, xp.any(xp.isnan(temp))
        )

    # x_n^H Sigma^{-1} x_n = ||Sigma^{-1/2} x_n||^2, column n of temp. Written as
    # an elementwise sum: numpy's einsum "...ij,...ji->...i" on these transposed
    # operands takes a slow path (6.5 s per call at p = 320, N = 640).
    quadratic = xp.sum(xp.conj(temp) * temp, axis=-2)
    if log_debug:
        logger.debug(
            "    quadratic shape: %s, any NaN: %s",
            quadratic.shape,
            xp.any(xp.isnan(quadratic)),
        )
        logger.debug(
            "    quadratic range: min=%.4e, max=%.4e",
            to_scalar(xp.min(xp.real(quadratic))),
            to_scalar(xp.max(xp.real(quadratic))),
        )

    weights = m_estimator_function(xp.real(quadratic), **kwargs)
    if log_debug:
        logger.debug("    weights any NaN: %s", xp.any(xp.isnan(weights)))
        logger.debug(
            "    weights range: min=%.4e, max=%.4e",
            to_scalar(xp.min(weights)),
            to_scalar(xp.max(weights)),
        )

    # Expand weights dimensions for broadcasting: (..., n_samples) -> (..., 1, n_samples)
    weights_expanded = xp.sqrt(weights)[..., None, :]
    temp = X_batch.mT * weights_expanded
    cov_new_batch = (1 / X_batch.shape[-2]) * temp @ herm(temp)
    if log_debug:
        logger.debug("    cov_new_batch any NaN: %s", xp.any(xp.isnan(cov_new_batch)))

    # Condition for stopping
    err_batch = xp.linalg.matrix_norm(cov_new_batch - cov_batch) / xp.linalg.matrix_norm(
        cov_batch
    )

    return cov_new_batch, err_batch


def fixed_point_m_estimation_centered(
    X: Array,
    m_estimator_function: Callable = _tyler_m_estimator_function,
    init: Optional[Array] = None,
    tol: float = 1e-4,
    iter_max: int = 10,
    verbosity: bool = False,
    debug: bool = False,
    iteration_chunk_size: Optional[int] = None,
    normalization: Optional[str] = None,
    **kwargs,
) -> Array:
    r"""Fixed-point algorithm for M-estimators of the covariance matrix.

    An M-estimator of scatter is a solution of

    $$
    \widetilde{\boldsymbol{S}} = \frac{1}{N} \sum_{k=1}^{N}
    u\!\left(\boldsymbol{x}_k^{\mathrm{T}}
             \widetilde{\boldsymbol{S}}^{-1} \boldsymbol{x}_k\right)
    \boldsymbol{x}_k \boldsymbol{x}_k^{\mathrm{T}},
    $$

    the weight $u$ being what distinguishes one estimator from another: it
    decides how much a sample far from the current ellipsoid still counts.
    The equation is solved by iterating its right-hand side,

    $$
    \widetilde{\boldsymbol{S}}_{n+1} = \frac{1}{N} \sum_{k=1}^{N}
    u\!\left(\boldsymbol{x}_k^{\mathrm{T}}
             \widetilde{\boldsymbol{S}}_{n}^{-1} \boldsymbol{x}_k\right)
    \boldsymbol{x}_k \boldsymbol{x}_k^{\mathrm{T}},
    $$

    from $\widetilde{\boldsymbol{S}}_0 = \boldsymbol{I}_d$, until
    $\|\widetilde{\boldsymbol{S}}_{n+1} - \widetilde{\boldsymbol{S}}_n
    \|_{\mathbb{F}} / \|\widetilde{\boldsymbol{S}}_n\|_{\mathbb{F}}$ falls
    under ``tol``.
    Batched inputs converge independently: a matrix that has met the tolerance
    stops being updated while the others continue.

    Data is assumed to be centered.

    Parameters
    ----------
    X : Array of shape (..., n_samples, n_features)
        data, where n_samples is the number of samples and
          n_features is the number of features and ... are batch dimensions.
    m_estimator_function : function
        function to compute the scaling to apply to the quadratic form.
        it has to be vectorized. By default Tyler's function.
    init : Array, optional
        initial point of algorithm, by default Identity matrix.
    tol : float, optional
        tolerance for convergence of algorithm, by default 1e-4.
    iter_max : int, optional
        number of maximum iterations, by default 10.
    verbosity : bool, optional
        show progress of algorithm at each iteration, by default False
    debug : bool, optional
        Print debug information during iterations, by default False
    iteration_chunk_size : int, optional
        Process matrices in chunks of this size within each iteration to reduce memory usage.
        Useful for large batches on GPU. By default None (no chunking).
    normalization : str or None, optional
        Normalization to apply at each iteration. Required for Tyler's estimator.
        Options are:
        - None or 'none': no normalization (default)
        - 'diag': normalize so first diagonal element = 1
        - 'trace': normalize so trace(Sigma) = n_features
        - 'det': normalize so det(Sigma) = 1
    **kwargs :
        Arguments to m_estimator_function

    Returns
    -------
    Array
        estimated covariances matrix
    """

    xp = array_namespace(X, init)
    dev = device(X)

    # Initialisation (always a private copy: the loop below updates it)
    cov_shape = X.shape[:-2] + (X.shape[-1], X.shape[-1])
    if init is None:
        eye_matrix = xp.eye(X.shape[-1], dtype=X.dtype, device=dev)
        covariances = xp.asarray(xp.broadcast_to(eye_matrix, cov_shape), copy=True)
        del eye_matrix
    else:
        if init.ndim == 2:
            init = xp.broadcast_to(init, cov_shape)
        covariances = xp.asarray(init, copy=True)

    # Fixed-point loop
    pbar = None
    if verbosity:
        pbar = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )
        pbar.start()
        task_id = pbar.add_task("Estimating covariance...", total=iter_max)

    # To keep track of converged matrices in batch and not update them anymore.
    # With no batch dimension these are 0-d arrays.
    batch_shape = covariances.shape[:-2]
    err = xp.full(batch_shape, xp.inf, dtype=_real_dtype(X), device=dev)

    iteration = 0
    mask_notconverged = xp.ones(batch_shape, dtype=xp.bool, device=dev)

    try:
        while (xp.any(err > tol)) and (iteration < iter_max):
            if debug:
                logger.debug(f"Iteration {iteration}")
                logger.debug(f"  mask_notconverged: {mask_notconverged}")
                logger.debug(f"  err: {err}")
                logger.debug(
                    f"  n_batches to process: {xp.sum(mask_notconverged)}"
                )

            # Apply mask to avoid updating converged matrices
            X_batch = X[mask_notconverged]
            cov_batch = covariances[mask_notconverged]
            n_matrices_to_process = X_batch.shape[0]

            if debug:
                logger.debug(f"  X_batch.shape: {X_batch.shape}")
                logger.debug(f"  cov_batch.shape: {cov_batch.shape}")

            # Check if we need to chunk the iteration for memory efficiency
            if (
                iteration_chunk_size is not None
                and n_matrices_to_process > iteration_chunk_size
            ):
                if debug:
                    logger.debug(f"  Chunking into batches of {iteration_chunk_size}")

                # Process in chunks
                cov_new_batch_list = []
                err_batch_list = []

                for chunk_start in range(
                    0, n_matrices_to_process, iteration_chunk_size
                ):
                    chunk_end = min(
                        chunk_start + iteration_chunk_size, n_matrices_to_process
                    )
                    X_chunk = X_batch[chunk_start:chunk_end, ...]
                    cov_chunk = cov_batch[chunk_start:chunk_end, ...]

                    cov_new_chunk, err_chunk = _compute_covariance_update(
                        X_chunk,
                        cov_chunk,
                        m_estimator_function,
                        debug=debug,
                        **kwargs,
                    )

                    cov_new_batch_list.append(cov_new_chunk)
                    err_batch_list.append(err_chunk)

                # Concatenate results
                cov_new_batch = xp.concat(cov_new_batch_list, axis=0)
                err_batch = xp.concat(err_batch_list, axis=0)
            else:
                # Process all at once (no chunking)
                cov_new_batch, err_batch = _compute_covariance_update(
                    X_batch,
                    cov_batch,
                    m_estimator_function,
                    debug=debug,
                    **kwargs,
                )

            iteration += 1

            if debug:
                logger.debug(f"  err_batch: {err_batch}")
                logger.debug(
                    f"  cov_new_batch[0,0,0]: {cov_new_batch[0, 0, 0] if cov_new_batch.shape[0] > 0 else 'N/A'}"
                )

            # Updating covariances and err
            covariances = xpx.at(covariances)[mask_notconverged].set(cov_new_batch)
            err = xpx.at(err)[mask_notconverged].set(xp.astype(err_batch, err.dtype))

            # Apply normalization if specified
            if normalization is not None:
                covariances = normalize_covariance(covariances, normalization)

            # Update mask to exclude converged matrices
            mask_notconverged = err > tol

            if debug:
                logger.debug(f"  After update - err: {err}")
                logger.debug(f"  After update - mask_notconverged: {mask_notconverged}")

            if verbosity:
                pbar.update(
                    task_id,
                    advance=1,
                    description=f"Iteration {iteration}, max err {to_scalar(xp.max(err)):.2e}",
                )
    finally:
        # Ensure progress bar is stopped even on keyboard interrupt
        if pbar is not None:
            pbar.stop()

    return covariances


# -----------------------------------------------------------------------
# Concrete M-Estimator Classes
# -----------------------------------------------------------------------
class TylerEstimator(Estimator):
    r"""Tyler's M-estimator of scatter matrix.

    The fixed point of :func:`fixed_point_m_estimation_centered` with the
    weight

    $$
    u(t) = \frac{d}{t},
    $$

    which makes the estimator depend on the directions of the samples alone.
    It is therefore distribution-free over the whole elliptical family and
    insensitive to the scale of the data — and, for the same reason, it
    determines the shape only up to a positive factor, so a normalisation has
    to be applied at every iteration to pin that factor down.

    **Reference**

    D. E. Tyler, "A distribution-free M-estimator of multivariate scatter", *The Annals of Statistics*, 15(1):234-251, 1987.
    [doi:10.1214/aos/1176350263](https://doi.org/10.1214/aos/1176350263)

    Parameters
    ----------
    normalization : str, optional
        Normalization method to apply at each iteration. Required for Tyler's estimator.
        Options:
        - 'trace': normalize so trace(Sigma) = n_features (recommended)
        - 'det': normalize so det(Sigma) = 1
        - 'diag': normalize so Sigma[0, 0] = 1
        By default 'trace'.

    tol : float, optional
        Convergence tolerance for the fixed-point algorithm. By default 1e-4.

    iter_max : int, optional
        Maximum number of iterations. By default 50.

    verbosity : bool, optional
        Show progress bar during iterations. By default False.

    debug : bool, optional
        Print debug information during iterations. By default False.

    iteration_chunk_size : int or None, optional
        Process matrices in chunks of this size within each iteration to reduce
        memory usage. Useful for large batches on GPU. By default None (no chunking).

    init : Array or None, optional
        Initial covariance estimate. If None, uses identity matrix. By default None.

    Examples
    --------
    >>> import numpy as np
    >>> from hdrlib.core.estimation import TylerEstimator
    >>> # Generate centered data
    >>> X = np.random.randn(100, 5)  # 100 samples, 5 features
    >>> X = X - X.mean(axis=0)  # Center the data
    >>> # Create estimator
    >>> estimator = TylerEstimator(normalization='trace', tol=1e-4, iter_max=50)
    >>> # Compute covariance
    >>> cov = estimator.compute(X)
    >>> print(cov.shape)  # (5, 5)

    """

    def __init__(
        self,
        normalization: str = "trace",
        tol: float = 1e-4,
        iter_max: int = 50,
        verbosity: bool = False,
        debug: bool = False,
        iteration_chunk_size: Optional[int] = None,
        init: Optional[Array] = None,
    ):
        self.normalization = normalization
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

    def compute(self, X: Array) -> Array:
        """Compute Tyler's M-estimator of scatter matrix.

        Parameters
        ----------
        X : Array of shape (..., n_samples, n_features)
            Centered data, where n_samples is the number of samples,
            n_features is the number of features, and ... are batch dimensions.
            Data must be centered (zero mean).

        Returns
        -------
        Array of shape (..., n_features, n_features)
            Estimated scatter matrices.
        """
        n_features = X.shape[-1]

        return fixed_point_m_estimation_centered(
            X=X,
            m_estimator_function=_tyler_m_estimator_function,
            init=self.init,
            tol=self.tol,
            iter_max=self.iter_max,
            verbosity=self.verbosity,
            debug=self.debug,
            iteration_chunk_size=self.iteration_chunk_size,
            normalization=self.normalization,
            n_features=n_features,
        )


class StudentTEstimator(Estimator):
    r"""Student-t M-estimator of covariance matrix.

    Maximum-likelihood estimator under a multivariate Student-t distribution
    with $\nu$ degrees of freedom, which is the fixed point of
    :func:`fixed_point_m_estimation_centered` with the weight

    $$
    u(t) = \frac{d + \nu / 2}{t + \nu / 2}.
    $$

    Where Tyler ignores the magnitude of a sample entirely, this one merely
    discounts it: $\nu$ sets how fast. Low $\nu$ (say 3) gives strong
    robustness and shrinkage, high $\nu$ (say 300) sends $u(x) \to 1$ and
    recovers the Gaussian maximum likelihood, that is, the sample covariance.

    **Reference**

    R. A. Maronna, "Robust M-estimators of multivariate location and scatter", *The Annals of Statistics*, 4(1):51-67, 1976.
    [doi:10.1214/aos/1176343347](https://doi.org/10.1214/aos/1176343347)

    Parameters
    ----------
    df : float, optional
        Degrees of freedom of the Student-t distribution. Lower values (e.g., 3)
        provide stronger robustness to outliers but more shrinkage. Higher values
        (e.g., 300) approach Gaussian behavior. By default 3.

    normalization : str or None, optional
        Normalization method to apply at each iteration. Unlike Tyler, normalization
        is optional for Student-t. Options: 'trace', 'det', 'diag', or None.
        By default None.

    tol : float, optional
        Convergence tolerance for the fixed-point algorithm. By default 1e-4.

    iter_max : int, optional
        Maximum number of iterations. By default 50.

    verbosity : bool, optional
        Show progress bar during iterations. By default False.

    debug : bool, optional
        Print debug information during iterations. By default False.

    iteration_chunk_size : int or None, optional
        Process matrices in chunks of this size within each iteration to reduce
        memory usage. Useful for large batches on GPU. By default None (no chunking).

    init : Array or None, optional
        Initial covariance estimate. If None, uses identity matrix. By default None.

    Examples
    --------
    >>> import numpy as np
    >>> from hdrlib.core.estimation import StudentTEstimator
    >>> # Generate centered data
    >>> X = np.random.randn(100, 5)  # 100 samples, 5 features
    >>> X = X - X.mean(axis=0)  # Center the data
    >>> # Create estimator with df=3 for robustness
    >>> estimator = StudentTEstimator(df=3, tol=1e-4, iter_max=50)
    >>> # Compute covariance
    >>> cov = estimator.compute(X)
    >>> print(cov.shape)  # (5, 5)

    """

    def __init__(
        self,
        df: float = 3,
        normalization: Optional[str] = None,
        tol: float = 1e-4,
        iter_max: int = 50,
        verbosity: bool = False,
        debug: bool = False,
        iteration_chunk_size: Optional[int] = None,
        init: Optional[Array] = None,
    ):
        self.df = df
        self.normalization = normalization
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

    def compute(self, X: Array) -> Array:
        """Compute Student-t M-estimator of covariance matrix.

        Parameters
        ----------
        X : Array of shape (..., n_samples, n_features)
            Centered data, where n_samples is the number of samples,
            n_features is the number of features, and ... are batch dimensions.
            Data must be centered (zero mean).

        Returns
        -------
        Array of shape (..., n_features, n_features)
            Estimated covariance matrices.
        """
        n_features = X.shape[-1]

        return fixed_point_m_estimation_centered(
            X=X,
            m_estimator_function=_student_t_m_estimator_function,
            init=self.init,
            tol=self.tol,
            iter_max=self.iter_max,
            verbosity=self.verbosity,
            debug=self.debug,
            iteration_chunk_size=self.iteration_chunk_size,
            normalization=self.normalization,
            df=self.df,
            n_features=n_features,
        )


class HuberEstimator(Estimator):
    r"""Huber M-estimator of covariance matrix.

    A compromise between efficiency and robustness: the fixed point of
    :func:`fixed_point_m_estimation_centered` with the piecewise weight

    $$
    u(t) = \frac{1}{\beta} \min\!\left(1, \frac{\gamma}{t}\right),
    $$

    which leaves a sample alone while its quadratic form stays under the
    threshold $\gamma$ — there the estimator is the sample covariance — and
    downweights it as $\gamma / t$ beyond, as Tyler does. Setting
    $\gamma = \infty$ recovers the sample covariance exactly. ($\gamma$ is
    ``lbda`` in the signature; the symbol $\lambda$ is reserved for
    eigenvalues.)

    **Reference**

    G. Draskovic, "Statistiques des estimateurs robustes pour le traitement du
    signal et des images", PhD thesis, CentraleSupelec, Universite Paris-Saclay,
    2019, p. 16. [theses.fr/2019SACLC069](https://theses.fr/2019SACLC069)

    Parameters
    ----------
    lbda : float, optional
        Threshold parameter. Values below lambda are not downweighted, values above
        are inversely weighted. By default inf (no downweighting, equivalent to sample cov).

    beta : float, optional
        Tuning parameter that controls the overall scaling of weights. By default 1.0.

    normalization : str or None, optional
        Normalization method to apply at each iteration. Options: 'trace', 'det',
        'diag', or None. By default None.

    tol : float, optional
        Convergence tolerance for the fixed-point algorithm. By default 1e-4.

    iter_max : int, optional
        Maximum number of iterations. By default 50.

    verbosity : bool, optional
        Show progress bar during iterations. By default False.

    debug : bool, optional
        Print debug information during iterations. By default False.

    iteration_chunk_size : int or None, optional
        Process matrices in chunks of this size within each iteration to reduce
        memory usage. Useful for large batches on GPU. By default None (no chunking).

    init : Array or None, optional
        Initial covariance estimate. If None, uses identity matrix. By default None.

    Examples
    --------
    >>> import numpy as np
    >>> from hdrlib.core.estimation import HuberEstimator
    >>> # Generate centered data
    >>> X = np.random.randn(100, 5)  # 100 samples, 5 features
    >>> X = X - X.mean(axis=0)  # Center the data
    >>> # Create estimator with threshold
    >>> estimator = HuberEstimator(lbda=2.0, beta=1.0, tol=1e-4, iter_max=50)
    >>> # Compute covariance
    >>> cov = estimator.compute(X)
    >>> print(cov.shape)  # (5, 5)

    """

    def __init__(
        self,
        lbda: float = float("inf"),
        beta: float = 1.0,
        normalization: Optional[str] = None,
        tol: float = 1e-4,
        iter_max: int = 50,
        verbosity: bool = False,
        debug: bool = False,
        iteration_chunk_size: Optional[int] = None,
        init: Optional[Array] = None,
    ):
        self.lbda = lbda
        self.beta = beta
        self.normalization = normalization
        self.tol = tol
        self.iter_max = iter_max
        self.verbosity = verbosity
        self.debug = debug
        self.iteration_chunk_size = iteration_chunk_size
        self.init = init

    def compute(self, X: Array) -> Array:
        """Compute Huber M-estimator of covariance matrix.

        Parameters
        ----------
        X : Array of shape (..., n_samples, n_features)
            Centered data, where n_samples is the number of samples,
            n_features is the number of features, and ... are batch dimensions.
            Data must be centered (zero mean).

        Returns
        -------
        Array of shape (..., n_features, n_features)
            Estimated covariance matrices.
        """

        return fixed_point_m_estimation_centered(
            X=X,
            m_estimator_function=_huber_m_estimator_function,
            init=self.init,
            tol=self.tol,
            iter_max=self.iter_max,
            verbosity=self.verbosity,
            debug=self.debug,
            iteration_chunk_size=self.iteration_chunk_size,
            normalization=self.normalization,
            lbda=self.lbda,
            beta=self.beta,
        )


# -----------------------------------------------------------------------
# Scaled Gaussian Natural Gradient Estimator
# -----------------------------------------------------------------------
def _neg_log_likelihood_scaled_gaussian(
    X: Array, Sigma: Array, tau: Array
) -> Array:
    """Negative log-likelihood of scaled Gaussian (det-normalized Sigma).

    Supports batched input. Returns scalar or per-batch values.

    L = (1/np) * sum_i [ p*log(tau_i) + x_i^H Sigma^{-1} x_i / tau_i ]

    Parameters
    ----------
    X : Array of shape (..., n_samples, n_features)
    Sigma : Array of shape (..., n_features, n_features)
    tau : Array of shape (..., n_samples, 1)

    Returns
    -------
    Array of shape (...,) or scalar if input has no batch dims
        Per-batch negative log-likelihood
    """
    xp = array_namespace(X, Sigma, tau)
    n, p = X.shape[-2], X.shape[-1]
    i_Sigma = batched_inv(Sigma)
    q = xp.real(einsum("...ni,...ij,...nj->...n", xp.conj(X), i_Sigma, X))  # (..., n)
    tau_flat = tau[..., 0]   # (..., n) — squeeze last dim
    L = p * xp.log(tau_flat) + q / tau_flat
    return xp.sum(L, axis=-1) / (n * p)  # (...,)


def _rgrad_scaled_gaussian(
    X: Array, Sigma: Array, tau: Array, manifold: ScaledGaussianFIM
):
    """Riemannian gradient of neg log-likelihood for scaled Gaussian model.

    Supports batched input.

    Parameters
    ----------
    X : Array of shape (..., n_samples, n_features)
    Sigma : Array of shape (..., n_features, n_features), SHPD
    tau : Array of shape (..., n_samples, 1), strictly positive
    manifold : ScaledGaussianFIM

    Returns
    -------
    r_Sigma : Array of shape (..., n_features, n_features) — normalized by n
    r_tau   : Array of shape (..., n_samples, 1) — equals tau - q/p
    """
    xp = array_namespace(X, Sigma, tau)
    n, p = X.shape[-2], X.shape[-1]
    i_Sigma = batched_inv(Sigma)
    q = xp.real(einsum("...ni,...ij,...nj->...n", xp.conj(X), i_Sigma, X))  # (..., n)
    r_tau = tau - q[..., None] / p  # (..., n, 1)

    X_T = X.mT  # (..., p, n)
    sqrt_tau_inv = 1 / xp.sqrt(tau.mT)  # (..., 1, n)
    temp = X_T * sqrt_tau_inv  # (..., p, n)
    S = temp @ herm(temp)  # (..., p, p)
    r_Sigma = -manifold.manifolds[0].proj(Sigma, S) / n  # (..., p, p)
    return r_Sigma, r_tau


def _usable_hpd(S: Array) -> Array:
    """Per-matrix check that a candidate (..., p, p) can be inverted safely.

    True when every eigenvalue is finite and the smallest exceeds
    100 * eps times the largest. Used by the Armijo line searches to reject a
    trial step instead of letting the likelihood evaluation raise on a
    singular matrix: a large first step of an online update can push the
    exponential retraction so far that the candidate loses rank.
    """
    xp = array_namespace(S)
    ev = xp.real(batched_eigh(herm(S))[0])                 # (..., p)
    finite = xp.all(xp.isfinite(ev), axis=-1)
    ev = xp.where(xp.isfinite(ev), ev, xp.zeros_like(ev))
    eps = xp.finfo(ev.dtype).eps
    return finite & (xp.min(ev, axis=-1) > 100 * eps * xp.max(xp.abs(ev), axis=-1))


def _armijo_backtracking_scaled_gaussian(
    X: Array,
    Sigma: Array,
    tau: Array,
    r_Sigma: Array,
    r_tau: Array,
    manifold: ScaledGaussianFIM,
    alpha_0: float = 1.0,
    c: float = 1e-4,
    rho: float = 0.5,
    max_backtracks: int = 30,
):
    """Armijo backtracking line search on ScaledGaussianFIM with per-element step sizes.

    Each batch element finds its own step size independently with no CPU-GPU sync.
    NaN propagation into f_new naturally keeps armijo_ok False, so no explicit
    NaN guards are needed.

    Parameters
    ----------
    X : Array of shape (..., n_samples, n_features)
    Sigma : Array of shape (..., n_features, n_features)
    tau : Array of shape (..., n_samples, 1)
    r_Sigma, r_tau : Array gradients of matching shapes
    manifold : ScaledGaussianFIM
    """
    xp = array_namespace(X, Sigma, tau, r_Sigma, r_tau)
    tau_v   = tau[..., 0]       # (..., n)
    r_tau_v = r_tau[..., 0]     # (..., n)
    f0 = _neg_log_likelihood_scaled_gaussian(X, Sigma, tau)  # (...,)
    sq_grad_norm = xp.abs(xp.real(manifold.inner(
        [Sigma, tau_v], [r_Sigma, r_tau_v], [r_Sigma, r_tau_v])))  # (...,)

    # When the gradient norm overflows (very large gradient, far from optimum),
    # the standard Armijo slope condition f_new <= f0 - c*alpha*inf = -inf can
    # never be satisfied, so no step is accepted.  Fall back to plain sufficient
    # decrease f_new < f0 for those elements.
    grad_norm_finite = xp.isfinite(sq_grad_norm)  # (...,)

    # Per-element step sizes and acceptance mask, kept on device
    alpha    = xp.ones(f0.shape, dtype=f0.dtype, device=device(f0)) * alpha_0
    accepted = xp.zeros(f0.shape, dtype=xp.bool, device=device(f0))
    last_Sigma, last_tau = Sigma, tau

    for _ in range(max_backtracks):
        Sigma_new, tau_new_v = manifold.retr(
            [Sigma, tau_v],
            [-(alpha[..., None, None] * r_Sigma), -(alpha[..., None] * r_tau_v)],
        )
        tau_new = tau_new_v[..., None]  # (..., n, 1)

        # A candidate that lost rank (or overflowed) is rejected and the step
        # shortened, rather than inverted: the evaluation runs on the current
        # point for those elements and their cost is set to +inf.
        usable = _usable_hpd(Sigma_new) & xp.all(
            xp.isfinite(tau_new_v) & (tau_new_v > 0), axis=-1)
        Sigma_eval = xp.where(usable[..., None, None], Sigma_new, Sigma)
        tau_eval = xp.where(usable[..., None, None], tau_new, tau)
        f_new = _neg_log_likelihood_scaled_gaussian(X, Sigma_eval, tau_eval)
        f_new = xp.where(usable, f_new, xp.full_like(f_new, math.inf))
        armijo_ok = xp.isfinite(f_new) & xp.where(
            grad_norm_finite,
            f_new <= f0 - c * alpha * sq_grad_norm,
            f_new < f0,
        )

        newly_accepted = armijo_ok & ~accepted
        last_Sigma = xp.where(newly_accepted[..., None, None], Sigma_new, last_Sigma)
        last_tau   = xp.where(newly_accepted[..., None, None], tau_new,   last_tau)
        accepted   = accepted | armijo_ok
        alpha      = xp.where(accepted, alpha, alpha * rho)

    return alpha, last_Sigma, last_tau


def natural_gradient_scaled_gaussian(
    X: Array,
    tol: float = 1e-8,
    iter_max: int = 200,
    alpha_0: float = 1.0,
    armijo_c: float = 1e-4,
    armijo_rho: float = 0.5,
    armijo_max_backtracks: int = 30,
    init_Sigma: Optional[Array] = None,
    init_tau: Optional[Array] = None,
    verbosity: bool = False,
) -> Tuple[Array, Array]:
    """Riemannian gradient descent for scaled Gaussian MLE (vectorized for batches).

    Jointly estimates shape matrix Sigma (SHPD) and texture vector tau
    via natural gradient descent with Armijo backtracking line search.
    Natively supports batch dimensions; processes all batches efficiently.

    Model: x_i ~ CN(0, tau_i * Sigma), det(Sigma) = 1.

    Parameters
    ----------
    X : Array of shape (..., n_samples, n_features)
        Centered complex data. Batch dimensions (...) processed simultaneously.
    tol : float
        Convergence tolerance on the Riemannian gradient norm.
    iter_max : int
        Maximum number of gradient steps.
    alpha_0 : float
        Initial step size for Armijo backtracking.
    armijo_c : float
        Sufficient decrease constant (Armijo condition).
    armijo_rho : float
        Step reduction factor for backtracking.
    armijo_max_backtracks : int
        Maximum number of backtracking steps.
    init_Sigma : Array or None
        Initial shape matrix (broadcast to batch shape). Defaults to identity.
    init_tau : Array or None
        Initial texture vector (broadcast to batch shape). Defaults to ones.
    verbosity : bool
        Print convergence info.

    Returns
    -------
    Sigma : Array of shape (..., n_features, n_features)
    tau   : Array of shape (..., n_samples, 1)
    """
    xp = array_namespace(X, init_Sigma, init_tau)
    dev = device(X)

    # Ensure at least one batch dim to simplify mask handling
    squeezed = X.ndim == 2
    if squeezed:
        X = X[None, ...]

    batch_shape = X.shape[:-2]
    n_samples, n_features = X.shape[-2], X.shape[-1]

    manifold = ScaledGaussianFIM(n_features, n_samples)

    # Initialize Sigma and tau with batch dims
    eye_matrix = xp.eye(n_features, dtype=X.dtype, device=dev)
    Sigma = xp.asarray(
        xp.broadcast_to(eye_matrix, batch_shape + (n_features, n_features)), copy=True
    )

    ones_vector = xp.ones((n_samples, 1), dtype=_real_dtype(X), device=dev)
    tau = xp.asarray(xp.broadcast_to(ones_vector, batch_shape + (n_samples, 1)), copy=True)

    if init_Sigma is not None:
        Sigma = xp.asarray(init_Sigma, copy=True)
    if init_tau is not None:
        tau = xp.asarray(init_tau, copy=True)

    pbar = None
    if verbosity:
        pbar = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )
        pbar.start()
        task_id = pbar.add_task("Gradient steps", total=iter_max)

    for k in range(iter_max):
        r_Sigma, r_tau = _rgrad_scaled_gaussian(X, Sigma, tau, manifold)

        norms = xp.sqrt(xp.abs(xp.real(manifold.inner(
            [Sigma, tau[..., 0]],
            [r_Sigma, r_tau[..., 0]],
            [r_Sigma, r_tau[..., 0]]))))

        # Convergence mask stays on device — no CPU sync
        not_converged = norms > tol  # (...,) bool tensor on device

        if verbosity:
            pbar.update(task_id, advance=1)

        _, Sigma_new, tau_new = _armijo_backtracking_scaled_gaussian(
            X, Sigma, tau, r_Sigma, r_tau, manifold,
            alpha_0=alpha_0,
            c=armijo_c,
            rho=armijo_rho,
            max_backtracks=armijo_max_backtracks,
        )

        # Freeze converged elements without leaving the device
        nc = not_converged[..., None, None]
        Sigma = xp.where(nc, Sigma_new, Sigma)
        tau   = xp.where(nc, tau_new,   tau)

    if verbosity:
        pbar.stop()

    if squeezed:
        Sigma = Sigma[0, ...]
        tau = tau[0, ...]

    return Sigma, tau


class ScaledGaussianNaturalGradientEstimator(Estimator):
    """MLE estimator for scaled Gaussian shape matrix via Riemannian gradient descent.

    Jointly estimates shape matrix Sigma (SHPD, det=1) and texture vector tau
    using natural gradient descent with Armijo backtracking.

    Model: x_i ~ CN(0, tau_i * Sigma).

    Parameters
    ----------
    tol : float
        Convergence tolerance on Riemannian gradient norm. Default 1e-8.
    iter_max : int
        Maximum gradient steps per batch element. Default 200.
    alpha_0 : float
        Initial Armijo step size. Default 1.0.
    armijo_c : float
        Sufficient decrease constant. Default 1e-4.
    armijo_rho : float
        Backtracking reduction factor. Default 0.5.
    armijo_max_backtracks : int
        Max backtracking steps. Default 30.
    init_Sigma : Array or None
        Initial shape matrix. Default identity.
    init_tau : Array or None
        Initial texture vector. Default ones.
    verbosity : bool
        Show progress bar. Default False.
    """

    def __init__(
        self,
        tol: float = 1e-8,
        iter_max: int = 200,
        alpha_0: float = 1.0,
        armijo_c: float = 1e-4,
        armijo_rho: float = 0.5,
        armijo_max_backtracks: int = 30,
        init_Sigma: Optional[Array] = None,
        init_tau: Optional[Array] = None,
        verbosity: bool = False,
    ):
        self.tol = tol
        self.iter_max = iter_max
        self.alpha_0 = alpha_0
        self.armijo_c = armijo_c
        self.armijo_rho = armijo_rho
        self.armijo_max_backtracks = armijo_max_backtracks
        self.init_Sigma = init_Sigma
        self.init_tau = init_tau
        self.verbosity = verbosity

    def compute(self, X: Array) -> Tuple[Array, Array]:
        """Compute shape matrix Sigma and texture vector tau.

        Parameters
        ----------
        X : Array of shape (..., n_samples, n_features)
            Centered complex data.

        Returns
        -------
        Sigma : Array of shape (..., n_features, n_features)
            Estimated shape matrices (det = 1).
        tau : Array of shape (..., n_samples, 1)
            Estimated texture parameters.
        """
        return natural_gradient_scaled_gaussian(
            X,
            tol=self.tol,
            iter_max=self.iter_max,
            alpha_0=self.alpha_0,
            armijo_c=self.armijo_c,
            armijo_rho=self.armijo_rho,
            armijo_max_backtracks=self.armijo_max_backtracks,
            init_Sigma=self.init_Sigma,
            init_tau=self.init_tau,
            verbosity=self.verbosity,
        )


# ============================================================================
# Affine-invariant geometry of the cone: hand-written minimisers
#
# What the illustrations of the Riemannian chapter show is the *algorithm*
# rather than its result, so the routines below record a history — cost,
# gradient norm and elapsed time at every iteration — and none of them
# delegates the optimisation to a manifold library: the gradient, the step
# rule and the retraction are written out explicitly.
#
# They all work on a single matrix (no batch dimension) and on any array library,
# and they are equally valid for real symmetric and complex Hermitian data.
# ============================================================================


def _tyler_quadratic_forms(X: Array, Sigma: Array) -> Array:
    """Quadratic forms ``q_i = x_i^H Sigma^{-1} x_i``, of shape (n_samples,)."""
    xp = array_namespace(X, Sigma)
    i_Sigma = batched_inv(Sigma)
    return xp.real(einsum("ni,ij,nj->n", xp.conj(X), i_Sigma, X))


def _project_on_cone(Sigma: Array, floor: float = 1e-10) -> Array:
    """Nearest point of the cone: symmetrise, then floor the eigenvalues.

    This is the projection a Euclidean method has to apply after each step to
    stay in ``SPD(d)``, and the operation the Riemannian methods never need.
    """
    xp = array_namespace(Sigma)
    Sigma = multiherm(Sigma)
    eigenvalues, eigenvectors = batched_eigh(Sigma)
    clipped = xp.clip(xp.real(eigenvalues), min=floor)
    if xp.isdtype(Sigma.dtype, "complex floating"):
        clipped = xp.astype(clipped, eigenvectors.dtype)
    return multiherm(
        einsum("ab,bc,cd->ad", eigenvectors, diag_embed(clipped), herm(eigenvectors))
    )


def tyler_cost(X: Array, Sigma: Array) -> float:
    r"""Tyler's cost function, evaluated at a single scatter matrix.

    $$
    \mathcal{L}(\boldsymbol{\Sigma}) =
      \log \operatorname{det} \boldsymbol{\Sigma}
      + \frac{d}{N}\sum_{k=1}^{N}\log\!\left(
        \boldsymbol{x}_k^{\mathrm{H}} \boldsymbol{\Sigma}^{-1}
        \boldsymbol{x}_k\right).
    $$

    This is the negative log-likelihood of the angular central Gaussian up to
    an affine transformation, the scaling being chosen so that the fixed-point
    iteration of :func:`minimize_tyler_fixed_point` is a Riemannian gradient
    step of unit length. Like the estimator itself, the cost is invariant under
    ``Sigma -> c Sigma`` for ``c > 0``.

    Parameters
    ----------
    X : Array of shape (n_samples, n_features)
        Centered data.
    Sigma : Array of shape (n_features, n_features)
        Point of the cone where the cost is evaluated.

    Returns
    -------
    float
        Value of the cost.
    """
    xp = array_namespace(X, Sigma)
    n_samples, n_features = X.shape[-2], X.shape[-1]
    q = _tyler_quadratic_forms(X, Sigma)
    log_det = xp.linalg.slogdet(Sigma)[1]
    return to_scalar(log_det + n_features * xp.sum(xp.log(q)) / n_samples)


def tyler_riemannian_gradient(X: Array, Sigma: Array) -> Array:
    r"""Riemannian gradient of :func:`tyler_cost` for the affine-invariant metric.

    $$
    \operatorname{grad} \mathcal{L}(\boldsymbol{\Sigma}) =
      \boldsymbol{\Sigma}
      - \frac{d}{N}\sum_{k=1}^{N}
        \frac{\boldsymbol{x}_k \boldsymbol{x}_k^{\mathrm{H}}}
             {\boldsymbol{x}_k^{\mathrm{H}} \boldsymbol{\Sigma}^{-1}
              \boldsymbol{x}_k}.
    $$

    The conversion from the Euclidean gradient to the Riemannian one for the
    affine-invariant metric is the congruence
    $\boldsymbol{\Sigma} \, \nabla \mathcal{L}(\boldsymbol{\Sigma}) \,
    \boldsymbol{\Sigma}$, already carried out here: what
    remains is the difference between the current point and the fixed-point
    map, which is why a unit step recovers Tyler's iteration exactly.

    Parameters
    ----------
    X : Array of shape (n_samples, n_features)
    Sigma : Array of shape (n_features, n_features)

    Returns
    -------
    Array of shape (n_features, n_features)
    """
    xp = array_namespace(X, Sigma)
    n_samples, n_features = X.shape[-2], X.shape[-1]
    q = _tyler_quadratic_forms(X, Sigma)
    weights = xp.astype(1.0 / q, X.dtype)
    weighted = X * weights[:, None]
    fixed_point = n_features * (herm(X) @ weighted) / n_samples
    return multiherm(Sigma - fixed_point)


def _tyler_history_entry(
    history: dict, X: Array, Sigma: Array, manifold, start: float
) -> None:
    """Append cost, Riemannian gradient norm and elapsed time to a history."""
    gradient = tyler_riemannian_gradient(X, Sigma)
    history["cost"].append(tyler_cost(X, Sigma))
    history["gradient_norm"].append(to_scalar(manifold.norm(Sigma, gradient)))
    history["time"].append(perf_counter() - start)


def _initial_scatter(X: Array, init: Optional[Array]) -> Array:
    """Starting point of the Tyler minimisers: the identity unless given."""
    xp = array_namespace(X, init)
    n_features = X.shape[-1]
    if init is not None:
        return normalize_covariance(init, "det")
    return xp.eye(n_features, dtype=X.dtype, device=device(X))


def minimize_tyler_fixed_point(
    X: Array,
    init: Optional[Array] = None,
    iter_max: int = 50,
    tol: float = 1e-10,

) -> Tuple[Array, dict]:
    r"""Tyler's fixed-point iteration, unrolled so that its history is kept.

    The update is ``Sigma <- (d/N) sum_i x_i x_i^H / (x_i^H Sigma^{-1} x_i)``,
    which is exactly ``Sigma - grad L(Sigma)``: a Riemannian gradient step of
    unit length taken with the first-order retraction. The iterates are
    normalised to unit determinant, which the cost is blind to, and which
    fixes the scale Tyler's estimator leaves free.

    Parameters
    ----------
    X : Array of shape (n_samples, n_features)
    init : Array, optional
        Starting point, identity by default.
    iter_max : int, optional
    tol : float, optional
        Stop when the Riemannian gradient norm falls below this value.

    Returns
    -------
    Sigma : Array of shape (n_features, n_features)
    history : dict
        Lists ``cost``, ``gradient_norm`` and ``time``, one entry per iterate,
        starting at the initial point.
    """
    n_features = X.shape[-1]
    manifold = HermitianPositiveDefinite(n_features)

    Sigma = _initial_scatter(X, init)
    history = {"cost": [], "gradient_norm": [], "time": []}
    start = perf_counter()
    _tyler_history_entry(history, X, Sigma, manifold, start)

    for _ in range(iter_max):
        gradient = tyler_riemannian_gradient(X, Sigma)
        Sigma = normalize_covariance(Sigma - gradient, "det")
        _tyler_history_entry(history, X, Sigma, manifold, start)
        if history["gradient_norm"][-1] < tol:
            break

    return Sigma, history


def minimize_tyler_riemannian(
    X: Array,
    init: Optional[Array] = None,
    iter_max: int = 50,
    tol: float = 1e-10,
    alpha_0: float = 1.0,
    armijo_c: float = 1e-4,
    armijo_rho: float = 0.5,
    armijo_max_backtracks: int = 30,
    retraction: str = "second_order",

) -> Tuple[Array, dict]:
    r"""Riemannian gradient descent on :func:`tyler_cost`, with backtracking.

    Same descent direction as :func:`minimize_tyler_fixed_point` — there is
    only one gradient — but the step length is chosen by an Armijo line
    search instead of being fixed to one, and the iterate is brought back onto
    the cone by a genuine retraction.

    Parameters
    ----------
    X : Array of shape (n_samples, n_features)
    init : Array, optional
    iter_max : int, optional
    tol : float, optional
        Stop when the Riemannian gradient norm falls below this value.
    alpha_0 : float, optional
        Initial step length of the line search.
    armijo_c, armijo_rho : float, optional
        Sufficient-decrease constant and backtracking factor.
    armijo_max_backtracks : int, optional
    retraction : str, optional
        ``"second_order"`` for ``Sigma + xi + xi Sigma^{-1} xi / 2``,
        ``"exp"`` for the Riemannian exponential, ``"first_order"`` for the
        plain sum, which is the one the fixed point uses.

    Returns
    -------
    Sigma : Array
    history : dict
        As in :func:`minimize_tyler_fixed_point`, plus ``step`` — the step
        length accepted at each iteration.
    """
    n_features = X.shape[-1]
    manifold = HermitianPositiveDefinite(n_features)
    retractions = {
        "second_order": manifold.retr,
        "exp": manifold.exp,
        "first_order": lambda x, u: x + u,
    }
    if retraction not in retractions:
        raise ValueError(
            f"Unknown retraction {retraction!r}; "
            f"expected one of {sorted(retractions)}"
        )
    move = retractions[retraction]

    Sigma = _initial_scatter(X, init)
    history = {"cost": [], "gradient_norm": [], "time": [], "step": []}
    start = perf_counter()
    _tyler_history_entry(history, X, Sigma, manifold, start)

    for _ in range(iter_max):
        gradient = tyler_riemannian_gradient(X, Sigma)
        squared_norm = to_scalar(manifold.inner(Sigma, gradient, gradient))
        cost = history["cost"][-1]

        # Armijo backtracking, written out: halve the step until the decrease
        # is at least a fraction of what the gradient promises.
        alpha, accepted = alpha_0, None
        for _ in range(armijo_max_backtracks):
            candidate = normalize_covariance(move(Sigma, -alpha * gradient), "det")
            candidate_cost = tyler_cost(X, candidate)
            if math.isfinite(candidate_cost) and (
                candidate_cost <= cost - armijo_c * alpha * squared_norm
            ):
                accepted = candidate
                break
            alpha *= armijo_rho

        if accepted is None:
            break

        Sigma = accepted
        _tyler_history_entry(history, X, Sigma, manifold, start)
        history["step"].append(alpha)
        if history["gradient_norm"][-1] < tol:
            break

    return Sigma, history


def minimize_tyler_euclidean(
    X: Array,
    init: Optional[Array] = None,
    iter_max: int = 50,
    tol: float = 1e-10,
    alpha_0: float = 1.0,
    armijo_c: float = 1e-4,
    armijo_rho: float = 0.5,
    armijo_max_backtracks: int = 60,
    floor: float = 1e-10,

) -> Tuple[Array, dict]:
    r"""Euclidean gradient descent on :func:`tyler_cost`, with projection.

    The comparison point of the Riemannian methods: the same cost is minimised
    with the Euclidean gradient
    ``Sigma^{-1} - (d/N) sum_i Sigma^{-1} x_i x_i^H Sigma^{-1} / q_i``,
    a straight step, and a projection back onto the cone — symmetrisation
    followed by an eigenvalue floor — since nothing prevents the step from
    leaving it. The stopping criterion remains the *Riemannian* gradient norm,
    so that the three methods are compared on the same quantity.

    Parameters
    ----------
    X : Array of shape (n_samples, n_features)
    init : Array, optional
    iter_max, tol, alpha_0, armijo_c, armijo_rho, armijo_max_backtracks
        As in :func:`minimize_tyler_riemannian`.
    floor : float, optional
        Smallest eigenvalue the projection allows.

    Returns
    -------
    Sigma : Array
    history : dict
    """
    xp = array_namespace(X, init)
    n_features = X.shape[-1]
    manifold = HermitianPositiveDefinite(n_features)

    Sigma = _initial_scatter(X, init)
    history = {"cost": [], "gradient_norm": [], "time": [], "step": []}
    start = perf_counter()
    _tyler_history_entry(history, X, Sigma, manifold, start)

    for _ in range(iter_max):
        i_Sigma = batched_inv(Sigma)
        gradient = i_Sigma @ tyler_riemannian_gradient(X, Sigma) @ i_Sigma
        squared_norm = to_scalar(xp.real(xp.sum(gradient * xp.conj(gradient))))
        cost = history["cost"][-1]

        alpha, accepted = alpha_0, None
        for _ in range(armijo_max_backtracks):
            candidate = normalize_covariance(
                _project_on_cone(Sigma - alpha * gradient, floor), "det"
            )
            candidate_cost = tyler_cost(X, candidate)
            if math.isfinite(candidate_cost) and (
                candidate_cost <= cost - armijo_c * alpha * squared_norm
            ):
                accepted = candidate
                break
            alpha *= armijo_rho

        if accepted is None:
            break

        Sigma = accepted
        _tyler_history_entry(history, X, Sigma, manifold, start)
        history["step"].append(alpha)
        if history["gradient_norm"][-1] < tol:
            break

    return Sigma, history


def frechet_mean_affine_invariant(
    covariances: Array,
    init: Optional[Array] = None,
    iter_max: int = 100,
    tol: float = 1e-10,
    step: float = 1.0,

) -> Tuple[Array, dict]:
    r"""Fréchet mean of a set of scatter matrices, by Riemannian descent.

    Minimises the Fréchet variance for the affine-invariant distance,

    $$
    F(\boldsymbol{\Sigma}) = \frac{1}{K}\sum_{k=1}^{K}
      \delta^2(\boldsymbol{\Sigma}, \boldsymbol{\Sigma}_k),
    \qquad
    \operatorname{grad} F(\boldsymbol{\Sigma}) = -\frac{2}{K}
      \sum_{k=1}^{K} \log_{\boldsymbol{\Sigma}}(\boldsymbol{\Sigma}_k),
    $$

    so that the iteration on the running mean
    $\overline{\boldsymbol{\Sigma}}$ is

    $$
    \overline{\boldsymbol{\Sigma}} \leftarrow
      \exp_{\overline{\boldsymbol{\Sigma}}}\!\left(
        \frac{\eta}{K}\sum_{k=1}^{K}
        \log_{\overline{\boldsymbol{\Sigma}}}(\boldsymbol{\Sigma}_k)
      \right),
    $$

    a gradient step of length $\eta / 2$, $K$ being the number of matrices
    averaged. The initial point is the log-Euclidean mean, which is exact when
    the matrices commute and a good starting guess otherwise.

    Parameters
    ----------
    covariances : Array of shape (n_matrices, n_features, n_features)
    init : Array, optional
        Starting point; log-Euclidean mean by default.
    iter_max : int, optional
    tol : float, optional
        Stop when the norm of the mean logarithm falls below this value.
    step : float, optional
        $\eta$ above. One is the usual choice and converges in a handful of
        iterations on well-conditioned sets.

    Returns
    -------
    mean : Array of shape (n_features, n_features)
    history : dict
        Lists ``variance``, ``gradient_norm`` and ``time``.
    """
    xp = array_namespace(covariances, init)
    n_features = covariances.shape[-1]
    manifold = HermitianPositiveDefinite(n_features)

    if init is None:
        mean = logm_psd(covariances)
        mean = xp.sum(mean, axis=0) / covariances.shape[0]
        eigenvalues, eigenvectors = batched_eigh(multiherm(mean))
        exp_eigenvalues = xp.exp(xp.real(eigenvalues))
        if xp.isdtype(covariances.dtype, "complex floating"):
            exp_eigenvalues = xp.astype(exp_eigenvalues, eigenvectors.dtype)
        mean = multiherm(
            einsum(
                "ab,bc,cd->ad",
                eigenvectors,
                diag_embed(exp_eigenvalues),
                herm(eigenvectors),
            )
        )
    else:
        mean = init

    history = {"variance": [], "gradient_norm": [], "time": []}
    start = perf_counter()

    for _ in range(iter_max + 1):
        broadcast = xp.broadcast_to(mean, covariances.shape)
        logarithms = manifold.log(broadcast, covariances)
        direction = multiherm(xp.sum(logarithms, axis=0) / covariances.shape[0])
        distances = manifold.dist(broadcast, covariances)

        history["variance"].append(
            to_scalar(xp.sum(distances**2) / covariances.shape[0])
        )
        history["gradient_norm"].append(to_scalar(manifold.norm(mean, direction)))
        history["time"].append(perf_counter() - start)

        if history["gradient_norm"][-1] < tol:
            break
        mean = manifold.exp(mean, step * direction)

    return mean, history


def scaled_gaussian_riemannian_gd_h0(
    X: Array,
    iter_max: int = 200,
    tol: float = 1e-8,
    alpha_0: float = 1.0,
) -> Tuple[Array, Array]:
    """Offline MLE of (Sigma, tau) under H0 across T dates, unstructured.

    Same model and same estimation scheme as
    sar.estimation_kronecker.kronecker_riemannian_gd_h0, but without the
    Kronecker constraint on the shape matrix: the T dates share one Sigma in
    sH++(p) and one texture vector tau in R++^n.  Written to make the
    structured and unstructured estimators comparable term for term -- same
    manifold geometry, same gradient, same line search, only the parameter
    space differs.

    Parameters
    ----------
    X : Array of shape (..., T, n_samples, n_features)
    iter_max, tol, alpha_0 : optimisation controls

    Returns
    -------
    Sigma : Array of shape (..., n_features, n_features), |Sigma| = 1
    tau : Array of shape (..., n_samples, 1)
    """
    xp = array_namespace(X)
    dev = device(X)
    T, n, p = X.shape[-3], X.shape[-2], X.shape[-1]
    batch_shape = X.shape[:-3]
    manifold = ScaledGaussianFIM(p, n)

    eye = xp.eye(p, dtype=X.dtype, device=dev)
    Sigma = xp.asarray(xp.broadcast_to(eye, batch_shape + (p, p)), copy=True)
    tau = xp.ones(batch_shape + (n, 1), dtype=_real_dtype(X), device=dev)

    f_prev = None
    for _ in range(iter_max):
        r_Sigma = r_tau = None
        for t in range(T):
            g_S, g_t = _rgrad_scaled_gaussian(X[..., t, :, :], Sigma, tau, manifold)
            r_Sigma, r_tau = (g_S, g_t) if r_Sigma is None else (r_Sigma + g_S, r_tau + g_t)
        r_Sigma, r_tau = r_Sigma / T, r_tau / T

        f0 = sum(_neg_log_likelihood_scaled_gaussian(X[..., t, :, :], Sigma, tau)
                 for t in range(T)) / T
        alpha, accepted = alpha_0, False
        for _ in range(40):
            Sigma_new, tau_new = manifold.retr(
                [Sigma, tau[..., 0]], [-alpha * r_Sigma, -alpha * r_tau[..., 0]])
            tau_new = tau_new[..., None]
            f_new = sum(_neg_log_likelihood_scaled_gaussian(X[..., t, :, :], Sigma_new, tau_new)
                        for t in range(T)) / T
            if bool(xp.all(xp.isfinite(f_new) & (f_new < f0))):
                Sigma, tau = Sigma_new, tau_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        f_cur = to_scalar(xp.max(f_new))
        if f_prev is not None and abs(f_prev - f_cur) <= tol * max(abs(f_prev), 1.0):
            break
        f_prev = f_cur

    return Sigma, tau
