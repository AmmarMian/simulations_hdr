# Riemannian manifolds, written against the Python Array API standard
# Author: Ammar Mian
# Ported from older pymanopt-based code
#
# Nothing here knows about numpy or torch: every function takes its namespace
# from its arguments (``array_namespace``).  Functions that draw random numbers
# (``rand``) take a ``device``; ``randvec`` takes it from the point ``x``.

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Optional, Tuple

from .devices import DeviceLike, device_of, standard_normal, uniform
from .xp import (
    array_namespace,
    batched_eigh,
    batched_inv,
    diag_embed,
    einsum,
    herm,
)

if TYPE_CHECKING:
    from .xp import Array


def _trace(X):
    """Trace of a stack of square matrices ``(..., n, n) -> (...,)``."""
    xp = array_namespace(X)
    return xp.sum(xp.linalg.diagonal(X), axis=-1)


def _is_complex(X) -> bool:
    xp = array_namespace(X)
    return xp.isdtype(X.dtype, "complex floating")


def _conjugate_by(Q, d):
    """``Q diag(d) Q^H`` for eigenvectors ``Q`` and eigenvalue-like ``d``.

    Scaling the columns of Q, then one product: O(n^3). The former three-operand
    einsum through diag_embed(d) ran without a contraction order, in O(n^4)
    (12 s per call at n = 320, which made Tyler at that size take minutes).
    """
    xp = array_namespace(Q)
    return (Q * xp.astype(d, Q.dtype)[..., None, :]) @ herm(Q)


# ============================================================================
# Helper Functions (Module-level)
# ============================================================================
def multiherm(A: Array) -> Array:
    """Hermitian symmetrization: (A + A^H) / 2

    Parameters
    ----------
    A : Array
        Input array of shape (..., n, n)

    Returns
    -------
    Array
        Hermitian symmetrized array
    """
    xp = array_namespace(A)
    return 0.5 * (A + xp.conj(A.mT))


def eigh_psd(X: Array):
    """Symmetrize then eigh. Returns (eigenvalues, eigenvectors)."""
    xp = array_namespace(X)
    X = 0.5 * (X + xp.conj(X.mT))
    return batched_eigh(X)


def sqrtm_invsqrtm_psd(X: Array) -> Tuple[Array, Array]:
    """Compute sqrtm and invsqrtm without computing EVD two times"""
    xp = array_namespace(X)
    eigenvalues, eigenvectors = eigh_psd(X)
    s = xp.sqrt(xp.abs(eigenvalues))
    sqrt_eigvals = s
    inv_sqrt_eigvals = 1.0 / s
    if _is_complex(X):
        inv_sqrt_eigvals = xp.astype(inv_sqrt_eigvals, eigenvectors.dtype)
        sqrt_eigvals = xp.astype(sqrt_eigvals, eigenvectors.dtype)

    sqrtm = _conjugate_by(eigenvectors, sqrt_eigvals)
    invsqrtm = _conjugate_by(eigenvectors, inv_sqrt_eigvals)
    return sqrtm, invsqrtm


def inv_sqrtm_invsqrtm_psd(X: Array) -> Tuple[Array, Array, Array]:
    """Compute inv, sqrtm and invsqrtm without computing EVD three times"""
    xp = array_namespace(X)
    eigenvalues, eigenvectors = eigh_psd(X)
    sqrt_eigvals = xp.sqrt(xp.abs(eigenvalues))
    inv_sqrt_eigvals = 1.0 / xp.sqrt(xp.abs(eigenvalues))
    inv_eigvals = 1.0 / xp.abs(eigenvalues)
    if _is_complex(X):
        inv_sqrt_eigvals = xp.astype(inv_sqrt_eigvals, eigenvectors.dtype)
        sqrt_eigvals = xp.astype(sqrt_eigvals, eigenvectors.dtype)
        inv_eigvals = xp.astype(inv_eigvals, eigenvectors.dtype)

    inv = _conjugate_by(eigenvectors, inv_eigvals)
    sqrtm = _conjugate_by(eigenvectors, sqrt_eigvals)
    invsqrtm = _conjugate_by(eigenvectors, inv_sqrt_eigvals)
    return inv, sqrtm, invsqrtm


def sqrtm_psd(X: Array) -> Array:
    """Matrix square root of positive semi-definite matrix via eigendecomposition.

    For Hermitian PSD X, computes X^{1/2} = Q @ diag(sqrt(d)) @ Q^H where
    X = Q @ diag(d) @ Q^H from eigendecomposition.

    Parameters
    ----------
    X : Array
        Hermitian PSD matrices of shape (..., n, n)

    Returns
    -------
    Array
        Square root of X, same shape as input
    """
    xp = array_namespace(X)
    eigenvalues, eigenvectors = batched_eigh(X)
    sqrt_eigvals = xp.sqrt(xp.abs(eigenvalues))
    if _is_complex(X):
        sqrt_eigvals = xp.astype(sqrt_eigvals, eigenvectors.dtype)
    return _conjugate_by(eigenvectors, sqrt_eigvals)


def invsqrtm_psd(X: Array) -> Array:
    """Matrix inverse square root of PSD matrix via eigendecomposition.

    For Hermitian PSD X, computes X^{-1/2} = Q^H @ diag(1/sqrt(d)) @ Q where
    X = Q @ diag(d) @ Q^H from eigendecomposition.

    Parameters
    ----------
    X : Array
        Hermitian PSD matrices of shape (..., n, n)

    Returns
    -------
    Array
        Inverse square root of X, same shape as input
    """
    xp = array_namespace(X)
    eigenvalues, eigenvectors = batched_eigh(X)
    inv_sqrt_eigvals = 1.0 / xp.sqrt(xp.abs(eigenvalues))
    if _is_complex(X):
        inv_sqrt_eigvals = xp.astype(inv_sqrt_eigvals, eigenvectors.dtype)
    return _conjugate_by(eigenvectors, inv_sqrt_eigvals)


def logm_psd(X: Array) -> Array:
    """Matrix logarithm of positive definite matrix via eigendecomposition.

    For Hermitian PD X, computes log(X) = Q @ diag(log(d)) @ Q^H where
    X = Q @ diag(d) @ Q^H from eigendecomposition.

    Parameters
    ----------
    X : Array
        Hermitian PD matrices of shape (..., n, n)

    Returns
    -------
    Array
        Matrix logarithm of X, same shape as input
    """
    xp = array_namespace(X)
    eigenvalues, eigenvectors = batched_eigh(X)
    log_eigvals = xp.log(xp.abs(eigenvalues))
    if _is_complex(X):
        log_eigvals = xp.astype(log_eigvals, eigenvectors.dtype)
    return _conjugate_by(eigenvectors, log_eigvals)



# ============================================================================
# Base Class
# ============================================================================
class Manifold(ABC):
    """Abstract base class for Riemannian manifolds.

    All manifolds work on any Array API library: the namespace comes from the
    arrays passed in.
    """

    @abstractmethod
    def inner(self, x: Array, u: Array, v: Array) -> Array:
        """Inner product of tangent vectors u, v at point x.

        Parameters
        ----------
        x : Array
            Point on manifold
        u : Array
            Tangent vector at x
        v : Array
            Tangent vector at x

        Returns
        -------
        Array
            Inner product (scalar or batch of scalars)
        """
        pass

    @abstractmethod
    def proj(self, x: Array, u: Array) -> Array:
        """Orthogonal projection onto tangent space at x.

        Parameters
        ----------
        x : Array
            Point on manifold
        u : Array
            Vector to project

        Returns
        -------
        Array
            Projected tangent vector
        """
        pass

    @abstractmethod
    def exp(self, x: Array, u: Array) -> Array:
        """Exponential map: curve from x along tangent vector u.

        Parameters
        ----------
        x : Array
            Base point on manifold
        u : Array
            Tangent vector at x

        Returns
        -------
        Array
            exp_x(u) on manifold
        """
        pass

    @abstractmethod
    def log(self, x: Array, y: Array) -> Array:
        """Logarithmic map: tangent vector from x to y.

        Parameters
        ----------
        x : Array
            Base point on manifold
        y : Array
            Target point on manifold

        Returns
        -------
        Array
            Tangent vector u such that exp_x(u) ≈ y
        """
        pass

    @abstractmethod
    def dist(self, x: Array, y: Array) -> Array:
        """Riemannian distance between points x and y.

        Parameters
        ----------
        x : Array
            Point on manifold
        y : Array
            Point on manifold

        Returns
        -------
        Array
            Distance (scalar or batch of scalars)
        """
        pass

    @abstractmethod
    def rand(self, batch_shape: Tuple = (), *, device: DeviceLike) -> Array:
        """Sample random point on manifold.

        Parameters
        ----------
        batch_shape : Tuple, optional
            Batch dimensions. Default empty (single point).
        device : str or Device
            Where to draw the point (see :mod:`hdrlib.core.devices`).

        Returns
        -------
        Array
            Random point of shape (*batch_shape, *manifold_shape)
        """
        pass

    def norm(self, x: Array, u: Array) -> Array:
        """Norm of tangent vector u at point x.

        Parameters
        ----------
        x : Array
            Point on manifold
        u : Array
            Tangent vector at x

        Returns
        -------
        Array
            Norm (scalar or batch of scalars)
        """
        xp = array_namespace(x, u)
        return xp.sqrt(self.inner(x, u, u))

    @abstractmethod
    def zerovec(self, x: Array) -> Array:
        """Zero tangent vector at point x."""
        pass

    @abstractmethod
    def randvec(self, x: Array) -> Array:
        """Random unit tangent vector at point x."""
        pass

    def retr(self, x: Array, u: Array) -> Array:
        """Retraction: approximate exponential map (cheaper, manifold-specific).

        Defaults to NotImplementedError; override in subclasses where a
        cheaper retraction than exp is available.
        """
        raise NotImplementedError()

    def egrad2rgrad(self, x: Array, egrad: Array) -> Array:
        """Convert Euclidean gradient to Riemannian gradient.

        For submanifolds, this involves projection and metric conversion.

        Parameters
        ----------
        x : Array
            Point on manifold
        egrad : Array
            Euclidean gradient at x

        Returns
        -------
        Array
            Riemannian gradient at x
        """
        raise NotImplementedError()

    def ehess2rhess(self, x: Array, egrad: Array, ehess: Array, u: Array) -> Array:
        """Convert Euclidean Hessian to Riemannian Hessian.

        Parameters
        ----------
        x : Array
            Point on manifold
        egrad : Array
            Euclidean gradient at x
        ehess : Array
            Euclidean Hessian at x
        u : Array
            Tangent direction (used in second-order derivative)

        Returns
        -------
        Array
            Riemannian Hessian at x in direction u
        """
        raise NotImplementedError()

    def transp(self, x1: Array, x2: Array, d: Array) -> Array:
        """Parallel transport of tangent vector d from x1 to x2.

        Parameters
        ----------
        x1 : Array
            Base point (where d lives)
        x2 : Array
            Target point
        d : Array
            Tangent vector at x1

        Returns
        -------
        Array
            Transported tangent vector at x2
        """
        raise NotImplementedError()


# ============================================================================
# Hermitian Positive Definite Manifold
# ============================================================================
class HermitianPositiveDefinite(Manifold):
    """Manifold of Hermitian positive definite matrices.

    Points are (..., n, n) complex Hermitian PD matrices.
    Tangent vectors are Hermitian matrices.
    Uses canonical geometry (generalized eigenvalue problem) and retraction via matrix exponential.
    """

    def __init__(self, n: int):
        """Initialize HPD manifold.

        Parameters
        ----------
        n : int
            Size of matrices (n x n)
        """
        self.n = n

    def inner(self, x: Array, u: Array, v: Array) -> Array:
        r"""Affine-invariant metric on the tangent space at
        $\boldsymbol{\Sigma}$:

        $$
        \left\langle \boldsymbol{\zeta}, \boldsymbol{\eta}
        \right\rangle_{\boldsymbol{\Sigma}} =
        \operatorname{Tr}\!\left\{ \boldsymbol{\Sigma}^{-1}
        \boldsymbol{\zeta} \, \boldsymbol{\Sigma}^{-1}
        \boldsymbol{\eta}^{\mathrm{H}} \right\}.
        $$
        """
        xp = array_namespace(x, u, v)
        sol_u = xp.linalg.solve(x, u)
        sol_v = xp.linalg.solve(x, v)
        return xp.real(einsum("...ij,...ij->...", sol_u, herm(sol_v)))

    def norm(self, x: Array, u: Array) -> Array:
        r"""Norm of a tangent vector, through the Cholesky factor
        $\boldsymbol{\Sigma} = \boldsymbol{L} \boldsymbol{L}^{\mathrm{H}}$:

        $$
        \left\lVert \boldsymbol{\zeta}
        \right\rVert_{\boldsymbol{\Sigma}} =
        \left\lVert \boldsymbol{L}^{-1} \boldsymbol{\zeta} \,
        \boldsymbol{L}^{-\mathrm{H}} \right\rVert_{\mathbb{F}} .
        $$
        """
        xp = array_namespace(x, u)
        c = xp.linalg.cholesky(x)
        c_inv = batched_inv(c)
        temp = c_inv @ u @ herm(c_inv)
        return xp.linalg.matrix_norm(temp)

    def proj(self, x: Array, u: Array) -> Array:
        """Project u onto tangent space: multiherm(u)"""
        return multiherm(u)

    def egrad2rgrad(self, x: Array, egrad: Array) -> Array:
        r"""Euclidean to Riemannian gradient,
        $\operatorname{grad} f(\boldsymbol{\Sigma}) = \boldsymbol{\Sigma} \,
        \nabla f(\boldsymbol{\Sigma}) \, \boldsymbol{\Sigma}$,
        symmetrised."""
        return x @ multiherm(egrad) @ x

    def exp(self, x: Array, u: Array) -> Array:
        r"""Exponential map of the affine-invariant metric:

        $$
        \exp_{\boldsymbol{\Sigma}}(\boldsymbol{\zeta}) =
        \boldsymbol{\Sigma}^{1/2} \operatorname{expm}\!\left(
        \boldsymbol{\Sigma}^{-1/2} \boldsymbol{\zeta} \,
        \boldsymbol{\Sigma}^{-1/2}\right) \boldsymbol{\Sigma}^{1/2} .
        $$

        where X = x.
        """
        xp = array_namespace(x, u)
        x_sqrt = sqrtm_psd(x)
        x_isqrt = invsqrtm_psd(x)

        # Compute exponent argument
        exp_arg = x_isqrt @ u @ x_isqrt
        eigvals, eigvecs = batched_eigh(exp_arg)
        exp_eigvals = xp.exp(eigvals)
        diag_exp = diag_embed(exp_eigvals)

        exp_mat = einsum("...ab,...bc,...cd->...ad", eigvecs, diag_exp, herm(eigvecs))

        # exp_x(u) = sqrtm @ exp_mat @ sqrtm
        result = x_sqrt @ exp_mat @ x_sqrt
        return multiherm(result)

    def log(self, x: Array, y: Array) -> Array:
        r"""Logarithmic map, the inverse of :meth:`exp`:

        $$
        \log_{\boldsymbol{\Sigma}_1}(\boldsymbol{\Sigma}_2) =
        \boldsymbol{\Sigma}_1^{1/2} \operatorname{logm}\!\left(
        \boldsymbol{\Sigma}_1^{-1/2} \boldsymbol{\Sigma}_2 \,
        \boldsymbol{\Sigma}_1^{-1/2}\right) \boldsymbol{\Sigma}_1^{1/2} .
        $$
        """
        x_sqrt, x_isqrt = sqrtm_invsqrtm_psd(x)

        # Argument for logarithm
        log_arg = x_isqrt @ y @ x_isqrt
        log_mat = logm_psd(log_arg)

        # log_x(y) = sqrtm @ log_mat @ sqrtm
        result = x_sqrt @ log_mat @ x_sqrt
        return multiherm(result)

    def dist(self, x: Array, y: Array) -> Array:
        r"""Affine-invariant distance, computed through a Cholesky factor:

        $$
        \delta(\boldsymbol{\Sigma}_1, \boldsymbol{\Sigma}_2) =
        \left\lVert \operatorname{logm}\!\left(
        \boldsymbol{\Sigma}_1^{-1/2} \boldsymbol{\Sigma}_2 \,
        \boldsymbol{\Sigma}_1^{-1/2}\right) \right\rVert_{\mathbb{F}} .
        $$
        """
        xp = array_namespace(x, y)
        c = xp.linalg.cholesky(x)
        c_inv = batched_inv(c)
        logm = logm_psd(c_inv @ y @ herm(c_inv))
        return xp.linalg.matrix_norm(logm)

    def rand(self, batch_shape: Tuple = (), *, device: DeviceLike) -> Array:
        """Random HPD via Gaussian QR decomposition.

        Generates Q from QR of random complex Gaussian, then X = Q @ diag(1+rand) @ Q^H.
        """
        # Eigenvalues uniformly in [1, 2]
        d_shape = tuple(batch_shape) + (self.n,)
        r = uniform(d_shape, device, low=1.0, high=2.0)
        xp = array_namespace(r)
        # r shape is now d_shape, values in [1, 2]

        # Random orthogonal matrix via QR
        z_shape = tuple(batch_shape) + (self.n, self.n)
        z = standard_normal(z_shape, device)
        q, _ = xp.linalg.qr(z)

        # X = Q @ diag(r) @ Q^H
        return _conjugate_by(q, r)

    def zerovec(self, x: Array) -> Array:
        """Zero tangent vector at point x."""
        return array_namespace(x).zeros_like(x)

    def randvec(self, x: Array) -> Array:
        """Random unit tangent vector at point x."""
        xp = array_namespace(x)
        u = standard_normal(x.shape, device_of(x))
        u = multiherm(xp.astype(u, x.dtype))
        u = u / self.norm(x, u)
        return u

    def retr(self, x: Array, u: Array) -> Array:
        r"""Second-order retraction,
        $\mathcal{R}_{\boldsymbol{\Sigma}}(\boldsymbol{\zeta}) =
        \boldsymbol{\Sigma} + \boldsymbol{\zeta} + \tfrac{1}{2}
        \boldsymbol{\zeta} \boldsymbol{\Sigma}^{-1} \boldsymbol{\zeta}$,
        which agrees with :meth:`exp` to second order and costs no
        eigendecomposition."""
        return x + u + 0.5 * u @ array_namespace(x, u).linalg.solve(x, u)

    def transp(self, x1: Array, x2: Array, d: Array) -> Array:
        """Parallel transport via scaled geodesic (not standard)."""
        return self.proj(x2, d)


# ============================================================================
# Special Hermitian Positive Definite Manifold (unit determinant)
# ============================================================================


class SpecialHermitianPositiveDefinite(Manifold):
    """Manifold of Hermitian positive definite matrices with unit determinant.

    Points are (..., n, n) Hermitian PD with det(X) = 1.
    This is a totally geodesic submanifold of HPD.
    """

    def __init__(self, n: int):
        """Initialize SHPD manifold.

        Parameters
        ----------
        n : int
            Size of matrices (n x n)
        """
        self.n = n
        self._hpd = HermitianPositiveDefinite(n)

    def inner(self, x: Array, u: Array, v: Array) -> Array:
        """Same as HPD"""
        return self._hpd.inner(x, u, v)

    def norm(self, x: Array, u: Array) -> Array:
        """Same as HPD"""
        return self._hpd.norm(x, u)

    def proj(self, x: Array, u: Array) -> Array:
        r"""Project onto the SHPD tangent space: the HPD projection, minus a
        trace term.

        $$
        \mathrm{T}_{\boldsymbol{\Sigma}} = \left\{
        \boldsymbol{\zeta} = \boldsymbol{\zeta}^{\mathrm{H}} \;:\;
        \operatorname{Tr}\!\left\{ \boldsymbol{\Sigma}^{-1}
        \boldsymbol{\zeta} \right\} = 0 \right\},
        $$

        the trace condition being the derivative of the constraint
        $\operatorname{det} \boldsymbol{\Sigma} = 1$.
        """
        xp = array_namespace(x, u)
        u = multiherm(u)
        # Compute trace of x^{-1} @ u
        trace_term = _trace(xp.linalg.solve(x, u))
        # Subtract (1/n) * tr * x to make trace zero
        return u - (1 / self.n) * xp.real(trace_term)[..., None, None] * x

    def egrad2rgrad(self, x: Array, egrad: Array) -> Array:
        """Convert Euclidean to Riemannian gradient, then project."""
        rgrad = self._hpd.egrad2rgrad(x, egrad)
        return self.proj(x, rgrad)

    def exp(self, x: Array, u: Array) -> Array:
        """Exponential map with normalization."""
        xp = array_namespace(x, u)
        exp_hpd = self._hpd.exp(x, u)
        # Normalize determinant to 1
        det_val = xp.real(xp.linalg.slogdet(exp_hpd)[1])
        scale = xp.exp(-det_val / self.n)
        return scale[..., None, None] * exp_hpd

    def log(self, x: Array, y: Array) -> Array:
        """Same as HPD"""
        return self._hpd.log(x, y)

    def dist(self, x: Array, y: Array) -> Array:
        """Same as HPD"""
        return self._hpd.dist(x, y)

    def rand(self, batch_shape: Tuple = (), *, device: DeviceLike) -> Array:
        """Random SHPD: HPD random with det normalized to 1."""
        x = self._hpd.rand(batch_shape, device=device)
        xp = array_namespace(x)
        det_val = xp.real(xp.linalg.slogdet(x)[1])
        scale = xp.exp(-det_val / self.n)
        return scale[..., None, None] * x

    def zerovec(self, x: Array) -> Array:
        """Zero tangent vector at point x."""
        return array_namespace(x).zeros_like(x)

    def randvec(self, x: Array) -> Array:
        """Random unit tangent vector at point x."""
        xp = array_namespace(x)
        u = standard_normal(x.shape, device_of(x))
        u = xp.astype(u, x.dtype)
        u = self.proj(x, u)
        u = u / self.norm(x, u)
        return u

    def retr(self, x: Array, u: Array) -> Array:
        """Retraction: HPD second-order retr, then det-normalize."""
        r = self._hpd.retr(x, u)
        xp = array_namespace(x, u)
        det_val = xp.real(xp.linalg.det(r))
        return r / det_val[..., None, None] ** (1.0 / self.n)

    def transp(self, x1: Array, x2: Array, d: Array) -> Array:
        """Transport with projection back to SHPD tangent space."""
        transp_d = self._hpd.transp(x1, x2, d)
        return self.proj(x2, transp_d)


# ============================================================================
# Strictly Positive Vectors Manifold
# ============================================================================


class StrictlyPositiveVectors(Manifold):
    """Manifold of strictly positive real vectors with Euclidean-Fisher metric.

    Points are (..., n) strictly positive real vectors.
    Inner product: <u, v>_x = sum(u_i * v_i / x_i^2)
    """

    def __init__(self, n: int):
        """Initialize StrictlyPositiveVectors manifold.

        Parameters
        ----------
        n : int
            Dimension of vectors
        """
        self.n = n

    def inner(self, x: Array, u: Array, v: Array) -> Array:
        r"""Fisher metric on the cone of positive vectors,
        $\left\langle \boldsymbol{\zeta}, \boldsymbol{\eta}
        \right\rangle_{\boldsymbol{\tau}} =
        \sum_i \zeta_i \eta_i / \tau_i^2$."""
        xp = array_namespace(x, u, v)
        return xp.sum((u * v) / (x * x), axis=-1)

    def norm(self, x: Array, u: Array) -> Array:
        r"""Norm induced by :meth:`inner`,
        $\left\lVert \boldsymbol{\zeta} \right\rVert_{\boldsymbol{\tau}} =
        \left(\sum_i \zeta_i^2 / \tau_i^2\right)^{1/2}$."""
        xp = array_namespace(x, u)
        return xp.sqrt(xp.sum((u * u) / (x * x), axis=-1))

    def proj(self, x: Array, u: Array) -> Array:
        """Projection onto positive orthant: just return u (no constraint)"""
        return u

    def egrad2rgrad(self, x: Array, egrad: Array) -> Array:
        r"""Euclidean to Riemannian gradient,
        $\operatorname{grad} f(\boldsymbol{\tau}) = \boldsymbol{\tau}^2 \odot
        \nabla f(\boldsymbol{\tau})$, the inverse of the metric applied
        entrywise."""
        return egrad * x * x

    def exp(self, x: Array, u: Array) -> Array:
        """Exponential map: element-wise exp(x) @ exp(u/x)"""
        return x * array_namespace(x, u).exp(u / x)

    def log(self, x: Array, y: Array) -> Array:
        """Logarithmic map: x * log(y/x)"""
        return x * array_namespace(x, y).log(y / x)

    def dist(self, x: Array, y: Array) -> Array:
        """Distance: norm(log(y/x))"""
        xp = array_namespace(x, y)
        log_ratio = xp.log(y / x)
        return xp.linalg.vector_norm(log_ratio, axis=-1)

    def rand(self, batch_shape: Tuple = (), *, device: DeviceLike) -> Array:
        """Random strictly positive vector: exp(randn)"""
        z = standard_normal(tuple(batch_shape) + (self.n,), device)
        return array_namespace(z).exp(z)

    def zerovec(self, x: Array) -> Array:
        """Zero tangent vector at point x."""
        return array_namespace(x).zeros_like(x)

    def randvec(self, x: Array) -> Array:
        """Random unit tangent vector at point x."""
        xp = array_namespace(x)
        u = xp.astype(standard_normal(x.shape, device_of(x)), x.dtype)
        u = u / self.norm(x, u)
        return u

    def retr(self, x: Array, u: Array) -> Array:
        """Retraction: same as exp (x * exp(u/x)), always positive."""
        return self.exp(x, u)


# ============================================================================
# Product Manifold
# ============================================================================


class ProductManifold(ABC):
    """Product of multiple manifolds.

    Points are tuples of points, one from each component manifold.
    Inner product is sum of component inner products (unweighted).
    """

    def __init__(
        self,
        manifolds: List[Manifold],
    ):
        """Initialize product manifold.

        Parameters
        ----------
        manifolds : List[Manifold]
            List of component manifolds
        """
        self.manifolds = manifolds

    def inner(self, x: List[Array], u: List[Array], v: List[Array]) -> Array:
        """Inner product: sum of component inner products"""
        terms = [m.inner(x[i], u[i], v[i]) for i, m in enumerate(self.manifolds)]
        xp = array_namespace(*x, *u, *v)
        return xp.sum(xp.stack(terms, axis=-1), axis=-1)

    def norm(self, x: List[Array], u: List[Array]) -> Array:
        """Norm: sqrt(sum of component norms squared)"""
        norms = [m.norm(x[i], u[i]) for i, m in enumerate(self.manifolds)]
        xp = array_namespace(*x, *u)
        return xp.sqrt(xp.sum(xp.stack([n**2 for n in norms], axis=-1), axis=-1))

    def proj(self, x: List[Array], u: List[Array]) -> List[Array]:
        """Project each component"""
        return [m.proj(x[i], u[i]) for i, m in enumerate(self.manifolds)]

    def exp(self, x: List[Array], u: List[Array]) -> List[Array]:
        """Exponential map: apply component-wise"""
        return [m.exp(x[i], u[i]) for i, m in enumerate(self.manifolds)]

    def retr(self, x: List[Array], u: List[Array]) -> List[Array]:
        """Retraction: apply component-wise"""
        return [m.retr(x[i], u[i]) for i, m in enumerate(self.manifolds)]

    def log(self, x: List[Array], y: List[Array]) -> List[Array]:
        """Logarithmic map: apply component-wise"""
        return [m.log(x[i], y[i]) for i, m in enumerate(self.manifolds)]

    def dist(self, x: List[Array], y: List[Array]) -> Array:
        """Distance: sqrt(sum of component distances squared)"""
        dists = [m.dist(x[i], y[i]) for i, m in enumerate(self.manifolds)]
        xp = array_namespace(*x, *y)
        return xp.sqrt(xp.sum(xp.stack([d**2 for d in dists], axis=-1), axis=-1))

    def rand(self, batch_shape: Tuple = (), *, device: DeviceLike) -> List[Array]:
        """Random point: sample each component"""
        return [m.rand(batch_shape, device=device) for m in self.manifolds]

    def randvec(self, x: List[Array]) -> List[Array]:
        """Random tangent vector: sample each component"""
        return [m.randvec(x[i]) for i, m in enumerate(self.manifolds)]

    def zerovec(self, x: List[Array]) -> List[Array]:
        """Zero vector: zero in each component"""
        return [m.zerovec(x[i]) for i, m in enumerate(self.manifolds)]

    def egrad2rgrad(self, x: List[Array], egrad: List[Array]) -> List[Array]:
        """Riemannian gradient: apply component-wise"""
        return [m.egrad2rgrad(x[i], egrad[i]) for i, m in enumerate(self.manifolds)]

    def transp(self, x1: List[Array], x2: List[Array], d: List[Array]) -> List[Array]:
        """Transport: apply component-wise"""
        return [m.transp(x1[i], x2[i], d[i]) for i, m in enumerate(self.manifolds)]


# ============================================================================
# Weighted Product Manifold
# ============================================================================
class WeightedProductManifold(ProductManifold):
    """Product manifold with weighted metrics.

    Inner product: weighted sum of component inner products.
    Distance: sqrt(weighted sum of squared distances).
    """

    def __init__(
        self,
        manifolds: List[Manifold],
        weights: Optional[List[float]] = None,
    ):
        """Initialize weighted product manifold.

        Parameters
        ----------
        manifolds : List[Manifold]
            List of component manifolds
        weights : List[float], optional
            Weights for each component. Default: uniform (all ones).
        """
        super().__init__(manifolds)
        if weights is None:
            weights = [1.0] * len(manifolds)
        self.weights = tuple(weights)

    def inner(self, x: List[Array], u: List[Array], v: List[Array]) -> Array:
        """Weighted inner product"""
        terms = [
            w * m.inner(x[i], u[i], v[i])
            for i, (m, w) in enumerate(zip(self.manifolds, self.weights))
        ]
        xp = array_namespace(*x, *u, *v)
        return xp.sum(xp.stack(terms, axis=-1), axis=-1)

    def dist(self, x: List[Array], y: List[Array]) -> Array:
        """Weighted distance"""
        dists = [
            w * m.dist(x[i], y[i]) ** 2
            for i, (m, w) in enumerate(zip(self.manifolds, self.weights))
        ]
        xp = array_namespace(*x, *y)
        return xp.sqrt(xp.sum(xp.stack(dists, axis=-1), axis=-1))

    def egrad2rgrad(self, x: List[Array], egrad: List[Array]) -> List[Array]:
        """Weighted Riemannian gradient: (1/w_k) * rgrad_k"""
        return [
            (1 / w) * m.egrad2rgrad(x[i], egrad[i])
            for i, (m, w) in enumerate(zip(self.manifolds, self.weights))
        ]


# ============================================================================
# Concrete Product Manifolds
# ============================================================================
class ScaledGaussianFIM(WeightedProductManifold):
    """Product of SHPD_d and StrictlyPositiveVectors_n for scaled Gaussian with Fisher metric.

    Parameters are (Sigma, tau) where Sigma is shape matrix and tau are texture parameters.
    Weights are (1/d, 1/n).
    """

    def __init__(
        self,
        d: int,
        n: int,
    ):
        """Initialize ScaledGaussianFIM manifold.

        Parameters
        ----------
        d : int
            Size of covariance matrix (d x d)
        n : int
            Number of texture parameters
        """
        self._d = d
        self._n = n
        manifolds = [
            SpecialHermitianPositiveDefinite(d),
            StrictlyPositiveVectors(n),
        ]
        weights = [1.0 / d, 1.0 / n]
        super().__init__(manifolds, weights)


class KroneckerHermitianPositiveElliptical(WeightedProductManifold):
    """Kronecker product manifold for elliptical models.

    Covariance model: Sigma = A kron B where A is SHPD_a and B is HPD_b (sized such that ab = n).
    The Fisher metric includes an elliptical coupling term (alpha parameter).
    """

    def __init__(
        self,
        a: int,
        b: int,
        alpha: float = 1.0,
    ):
        """Initialize KroneckerHermitianPositiveElliptical manifold.

        Parameters
        ----------
        a : int
            Size of first Kronecker factor (a x a)
        b : int
            Size of second Kronecker factor (b x b)
        alpha : float, optional
            Elliptical coupling parameter. Default 1.0.
        """
        self._a = a
        self._b = b
        self._alpha = alpha
        manifolds = [
            SpecialHermitianPositiveDefinite(a),
            HermitianPositiveDefinite(b),
        ]
        weights = [alpha * b, alpha * a]
        super().__init__(manifolds, weights)


class KroneckerHermitianPositiveScaledGaussian(WeightedProductManifold):
    """Product manifold for Kronecker structured scaled Gaussian model.

    Parameters are (A, B, tau) where A is SHPD_a, B is SHPD_b, and tau are texture parameters.
    Kronecker structure: Sigma = A kron B with det(A) = det(B) = 1.
    """

    def __init__(
        self,
        a: int,
        b: int,
        n: int,
    ):
        """Initialize KroneckerHermitianPositiveScaledGaussian manifold.

        Parameters
        ----------
        a : int
            Size of first Kronecker factor (a x a)
        b : int
            Size of second Kronecker factor (b x b)
        n : int
            Number of texture parameters
        """
        self._a = a
        self._b = b
        self._n = n
        manifolds = [
            SpecialHermitianPositiveDefinite(a),
            SpecialHermitianPositiveDefinite(b),
            StrictlyPositiveVectors(n),
        ]
        weights = [b / (a * b), a / (a * b), 1.0 / n]
        super().__init__(manifolds, weights)
