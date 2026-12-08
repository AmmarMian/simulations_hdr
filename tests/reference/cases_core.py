"""Reference cases for ``hdrlib.core``: estimation, manifolds, elliptical,
simulation, detection and the numerical helpers of the backend layer."""

from __future__ import annotations

import numpy as np

from hdrlib.core import backend as B
from hdrlib.core import elliptical as E
from hdrlib.core import estimation as EST
from hdrlib.core import manifolds as M
from hdrlib.core import simulation as S
from hdrlib.core.detection import Detector, OnlineDetector
from tests.reference.harness import case, crandn, hpd, put, rng


# ── numpy-side input builders ────────────────────────────────────────────────


def _data(seed, batch, n, p, cplx=True):
    shape = tuple(batch) + (n, p)
    if cplx:
        return crandn(seed, shape)
    return rng(seed).standard_normal(shape)


def _textured(seed, batch, n, p, cplx=True):
    """Centered heavy-tailed data, so robust estimators differ from the SCM."""
    X = _data(seed, batch, n, p, cplx)
    tau = rng(seed + 1000).gamma(1.0, 1.0, size=tuple(batch) + (n, 1)) + 0.1
    return X * np.sqrt(tau)


def _shpd(seed, p, batch=(), cplx=True):
    h = hpd(seed, p, batch, cplx)
    det = np.linalg.det(h).real
    return h / (det ** (1.0 / p))[..., None, None]


def _herm(seed, p, batch=(), cplx=True):
    shape = tuple(batch) + (p, p)
    A = crandn(seed, shape) if cplx else rng(seed).standard_normal(shape)
    return 0.5 * (A + np.conj(np.swapaxes(A, -1, -2)))


def _spv(seed, n, batch=()):
    return np.exp(0.5 * rng(seed).standard_normal(tuple(batch) + (n,)))


# ═════════════════════════════════════════════════════════════════════════════
# backend.py helpers
# ═════════════════════════════════════════════════════════════════════════════


@case("core.backend.sample_standard_normal")
def _(backend):
    return {
        "a": B.sample_standard_normal(4, [3, 2], backend, seed=7),
        "b": B.sample_standard_normal(5, [], backend, seed=7),
    }


@case("core.backend.sample_uniform")
def _(backend):
    return {
        "unit": B.sample_uniform(4, [3, 2], backend, seed=11),
        "ranged": B.sample_uniform(6, [2], backend, seed=11, low=-2.0, high=3.0),
    }


@case("core.backend.batched_inv.complex_batched")
def _(backend):
    return {"inv": B.batched_inv(put(hpd(0, 4, (2, 3)), backend))}


@case("core.backend.batched_inv.real_single")
def _(backend):
    return {"inv": B.batched_inv(put(hpd(1, 5, (), complex_=False), backend))}


@case("core.backend.batched_eigh.complex_batched")
def _(backend):
    w, v = B.batched_eigh(backend, put(hpd(2, 4, (2, 3)), backend))
    # eigenvectors are defined up to a phase: record the invariant projector
    proj = (v[..., :, :1] @ B.get_backend_module(backend).swapaxes(v[..., :, :1], -1, -2).conj())
    return {"w": w, "proj0": proj}


@case("core.backend.batched_eigh.real_single")
def _(backend):
    w, v = B.batched_eigh(backend, put(hpd(3, 5, (), complex_=False), backend))
    xp = B.get_backend_module(backend)
    return {"w": w, "proj0": v[:, :1] @ xp.swapaxes(v[:, :1], -1, -2)}


@case("core.backend.get_diagembed")
def _(backend):
    return {
        "real": B.get_diagembed(backend, put(rng(4).standard_normal((2, 3, 4)), backend)),
        "complex": B.get_diagembed(backend, put(crandn(5, (3, 4)), backend)),
    }


@case("core.backend.batched_trace")
def _(backend):
    return {
        "complex_batched": B.batched_trace(backend, put(crandn(6, (2, 3, 4, 4)), backend)),
        "real_single": B.batched_trace(backend, put(rng(7).standard_normal((5, 5)), backend)),
    }


@case("core.backend.batched_det")
def _(backend):
    return {
        "complex_batched": B.batched_det(backend, put(hpd(8, 4, (2, 3)), backend)),
        "real_single": B.batched_det(backend, put(hpd(9, 4, (), complex_=False), backend)),
    }


def _norm_case(mode, cplx, batch):
    @case(f"core.backend.normalize_covariance.{mode}.{'complex' if cplx else 'real'}"
          f"{'_batched' if batch else '_single'}")
    def _(backend):
        S_ = hpd(10, 4, batch, cplx)
        return {"cov": B.normalize_covariance(put(S_, backend), mode if mode != "None" else None, backend, 4)}


for _mode in ("None", "none", "diag", "trace", "det"):
    _norm_case(_mode, True, (2, 3))
for _mode in ("diag", "trace", "det"):
    _norm_case(_mode, False, ())


@case("core.backend.normalize_covariance.invalid")
def _(backend):
    return {"cov": B.normalize_covariance(put(hpd(0, 3), backend), "bogus", backend, 3)}


@case("core.backend.to_complex")
def _(backend):
    return {
        "real": B.to_complex(put(rng(11).standard_normal((2, 3)), backend), backend),
        "complex": B.to_complex(put(crandn(12, (2, 3)), backend), backend),
    }


@case("core.backend.to_dtype")
def _(backend):
    x = put(rng(13).standard_normal((2, 3)) * 3, backend)
    z = put(crandn(14, (2, 3)), backend)
    f32 = np.dtype("float32")
    return {
        "f64_to_f32": _safe(lambda: B.to_dtype(x, f32, backend)),
        "f32_to_f64": _safe(lambda: B.to_dtype(B.to_dtype(x, f32, backend), np.dtype("float64"), backend)),
        "to_complex": _safe(lambda: B.to_dtype(x, np.dtype("complex64"), backend)),
        "c_to_c64": _safe(lambda: B.to_dtype(z, np.dtype("complex64"), backend)),
    }


@case("core.backend.unfold2d.stride1")
def _(backend):
    x = put(rng(15).standard_normal((3, 2, 6, 5)), backend)
    return {"patches": B.Unfold2D(3, stride=1)(x, backend)}


@case("core.backend.unfold2d.stride2")
def _(backend):
    x = put(rng(16).standard_normal((2, 3, 7, 7)), backend)
    return {"patches": B.Unfold2D(3, stride=2)(x, backend)}


@case("core.backend.unfold2d.complex")
def _(backend):
    x = put(crandn(17, (2, 2, 5, 5)), backend)
    return {"patches": B.Unfold2D(3, stride=1)(x, backend)}


@case("core.backend.masked_set")
def _(backend):
    x = put(rng(18).standard_normal((4, 3)), backend)
    mask = put(rng(19).standard_normal((4, 3)) > 0, backend)
    nvals = int(np.sum(rng(19).standard_normal((4, 3)) > 0))
    values = put(np.arange(nvals, dtype=np.float64) + 100.0, backend)
    return {"x": B.masked_set(x, mask, values, backend)}


@case("core.backend.masked_set.complex_scalar")
def _(backend):
    x = put(crandn(20, (3, 3)), backend)
    mask = put(np.eye(3, dtype=bool), backend)
    return {"x": B.masked_set(x, mask, put(np.array(2.0 + 1.0j), backend), backend)}


@case("core.backend.expand_dims")
def _(backend):
    x = put(rng(21).standard_normal((2, 3)), backend)
    return {
        "a0": B.expand_dims(backend, x, 0),
        "a1": B.expand_dims(backend, x, 1),
        "am1": B.expand_dims(backend, x, -1),
    }


@case("core.backend.permute")
def _(backend):
    x = put(rng(22).standard_normal((2, 3, 4)), backend)
    return {"p": B.permute(backend, x, (2, 0, 1)), "q": B.permute(backend, x, (0, 2, 1))}


@case("core.backend.concatenate")
def _(backend):
    a = put(rng(23).standard_normal((2, 3)), backend)
    b = put(rng(24).standard_normal((4, 3)), backend)
    c = put(rng(25).standard_normal((2, 5)), backend)
    return {"ax0": B.concatenate(backend, [a, b], axis=0), "ax1": B.concatenate(backend, [a, c], axis=1)}


# ═════════════════════════════════════════════════════════════════════════════
# estimation.py
# ═════════════════════════════════════════════════════════════════════════════


@case("core.estimation.scm.complex_batched")
def _(backend):
    X = put(_data(0, (2, 3), 40, 4), backend)
    return {
        "centered": EST.SCMEstimator(backend_name=backend).compute(X),
        "uncentered": EST.SCMEstimator(assume_centered=False, backend_name=backend).compute(X),
    }


@case("core.estimation.scm.real_single")
def _(backend):
    X = put(_data(1, (), 30, 3, cplx=False), backend)
    return {
        "centered": EST.SCMEstimator(backend_name=backend).compute(X),
        "uncentered": EST.SCMEstimator(assume_centered=False, backend_name=backend).compute(X),
    }


@case("core.estimation.weights.m_estimator_functions")
def _(backend):
    q = put(np.linspace(0.2, 6.0, 12).reshape(2, 6), backend)
    return {
        "tyler": EST._tyler_m_estimator_function(q, n_features=4),
        "student": EST._student_t_m_estimator_function(q, df=5, n_features=4),
        "student_default": EST._student_t_m_estimator_function(q),
        "huber": EST._huber_m_estimator_function(q, lbda=2.0, beta=1.5, backend_name=backend),
        "huber_default": EST._huber_m_estimator_function(q, backend_name=backend),
    }


@case("core.estimation.weights.huber_invalid")
def _(backend):
    q = put(np.linspace(0.2, 6.0, 6), backend)
    return {"w": EST._huber_m_estimator_function(q, lbda=-1.0, backend_name=backend)}


@case("core.estimation.fixed_point.tyler_complex_batched")
def _(backend):
    X = put(_textured(2, (2, 3), 40, 4), backend)
    return {
        "trace": EST.fixed_point_m_estimation_centered(
            X, iter_max=15, tol=1e-12, backend_name=backend, normalization="trace", n_features=4
        ),
        "det_short": EST.fixed_point_m_estimation_centered(
            X, iter_max=3, tol=1e-12, backend_name=backend, normalization="det", n_features=4
        ),
    }


@case("core.estimation.fixed_point.init_given")
def _(backend):
    X = put(_textured(3, (2,), 40, 4), backend)
    init2d = put(hpd(30, 4), backend)
    init_b = put(hpd(31, 4, (2,)), backend)
    kw = dict(iter_max=8, tol=1e-12, backend_name=backend, normalization="trace", n_features=4)
    return {
        "init2d": EST.fixed_point_m_estimation_centered(X, init=init2d, **kw),
        "init_batched": EST.fixed_point_m_estimation_centered(X, init=init_b, **kw),
    }


@case("core.estimation.fixed_point.normalizations")
def _(backend):
    X = put(_textured(4, (3,), 30, 3), backend)
    out = {}
    for norm in (None, "none", "diag", "trace", "det"):
        out[str(norm)] = EST.fixed_point_m_estimation_centered(
            X, iter_max=6, tol=1e-12, backend_name=backend, normalization=norm, n_features=3
        )
    return out


@case("core.estimation.fixed_point.tol_early_stop")
def _(backend):
    X = put(_textured(5, (2, 3), 50, 3), backend)
    return {
        "loose": EST.fixed_point_m_estimation_centered(
            X, iter_max=50, tol=1e-2, backend_name=backend, normalization="trace", n_features=3
        ),
    }


@case("core.estimation.fixed_point.chunked")
def _(backend):
    X = put(_textured(6, (2, 3), 30, 3), backend)
    return {
        "chunked": EST.fixed_point_m_estimation_centered(
            X, iter_max=6, tol=1e-12, backend_name=backend, normalization="trace",
            iteration_chunk_size=4, n_features=3,
        ),
    }


@case("core.estimation.fixed_point.student_weight_real_data")
def _(backend):
    X = put(_textured(7, (2,), 40, 3, cplx=False), backend)
    return {
        "real_student": EST.fixed_point_m_estimation_centered(
            X, m_estimator_function=E.student_t_weight_real, df=4, n_features=3,
            iter_max=8, tol=1e-12, backend_name=backend,
        ),
        "gaussian_weight": EST.fixed_point_m_estimation_centered(
            X, m_estimator_function=lambda x, **kw: x * 0 + 1, iter_max=2, tol=1e-12,
            backend_name=backend,
        ),
    }


@case("core.estimation.tyler.complex_batched")
def _(backend):
    X = put(_textured(8, (2, 3), 50, 4), backend)
    return {"cov": EST.TylerEstimator(backend_name=backend, tol=1e-12, iter_max=20).compute(X)}


@case("core.estimation.tyler.real_single")
def _(backend):
    X = put(_textured(9, (), 40, 3, cplx=False), backend)
    return {"cov": EST.TylerEstimator(backend_name=backend, tol=1e-12, iter_max=15).compute(X)}


@case("core.estimation.tyler.options")
def _(backend):
    X = put(_textured(10, (2,), 40, 3), backend)
    init = put(hpd(32, 3), backend)
    out = {}
    for norm in ("det", "diag", None):
        out[f"norm_{norm}"] = EST.TylerEstimator(
            normalization=norm, backend_name=backend, tol=1e-12, iter_max=5
        ).compute(X)
    out["init"] = EST.TylerEstimator(backend_name=backend, tol=1e-12, iter_max=5, init=init).compute(X)
    out["iter1"] = EST.TylerEstimator(backend_name=backend, tol=1e-12, iter_max=1).compute(X)
    return out


@case("core.estimation.student_t.complex_batched")
def _(backend):
    X = put(_textured(11, (2, 3), 50, 4), backend)
    return {
        "df3": EST.StudentTEstimator(backend_name=backend, tol=1e-12, iter_max=15).compute(X),
        "df8_trace": EST.StudentTEstimator(
            df=8, normalization="trace", backend_name=backend, tol=1e-12, iter_max=15
        ).compute(X),
    }


@case("core.estimation.student_t.real_single_init")
def _(backend):
    X = put(_textured(12, (), 40, 3, cplx=False), backend)
    init = put(hpd(33, 3, complex_=False), backend)
    return {
        "cov": EST.StudentTEstimator(
            df=5, backend_name=backend, tol=1e-12, iter_max=10, init=init
        ).compute(X),
    }


@case("core.estimation.huber.complex_batched")
def _(backend):
    X = put(_textured(13, (2, 3), 50, 4), backend)
    return {
        "default": EST.HuberEstimator(backend_name=backend, tol=1e-12, iter_max=10).compute(X),
        "clipped": EST.HuberEstimator(
            lbda=3.0, beta=1.2, backend_name=backend, tol=1e-12, iter_max=12
        ).compute(X),
        "det": EST.HuberEstimator(
            lbda=3.0, normalization="det", backend_name=backend, tol=1e-12, iter_max=12
        ).compute(X),
    }


@case("core.estimation.huber.real_single")
def _(backend):
    X = put(_textured(14, (), 40, 3, cplx=False), backend)
    return {"cov": EST.HuberEstimator(lbda=2.5, backend_name=backend, tol=1e-12, iter_max=10).compute(X)}


@case("core.estimation.scaled_gaussian_natural_gradient.complex_batched")
def _(backend):
    X = put(_textured(15, (2, 2), 30, 3), backend)
    Sigma, tau = EST.natural_gradient_scaled_gaussian(X, tol=1e-10, iter_max=10, backend_name=backend)
    return {"Sigma": Sigma, "tau": tau}


@case("core.estimation.scaled_gaussian_natural_gradient.single_init")
def _(backend):
    X = put(_textured(16, (), 30, 3), backend)
    Sigma, tau = EST.natural_gradient_scaled_gaussian(
        X, tol=1e-10, iter_max=8, alpha_0=0.5, armijo_rho=0.6,
        init_Sigma=put(_shpd(34, 3), backend), init_tau=put(np.ones((30, 1)) * 1.5, backend),
        backend_name=backend,
    )
    return {"Sigma": Sigma, "tau": tau}


@case("core.estimation.scaled_gaussian_natural_gradient.estimator")
def _(backend):
    X = put(_textured(17, (2,), 30, 3), backend)
    Sigma, tau = EST.ScaledGaussianNaturalGradientEstimator(
        tol=1e-10, iter_max=6, backend_name=backend
    ).compute(X)
    return {"Sigma": Sigma, "tau": tau}


@case("core.estimation.tyler_cost_gradient.complex")
def _(backend):
    X = put(_textured(18, (), 40, 4), backend)
    Sigma = put(hpd(35, 4), backend)
    return {
        "cost": EST.tyler_cost(X, Sigma, backend),
        "grad": EST.tyler_riemannian_gradient(X, Sigma, backend),
    }


@case("core.estimation.tyler_cost_gradient.real")
def _(backend):
    X = put(_textured(19, (), 40, 3, cplx=False), backend)
    Sigma = put(hpd(36, 3, complex_=False), backend)
    return {
        "cost": EST.tyler_cost(X, Sigma, backend),
        "grad": EST.tyler_riemannian_gradient(X, Sigma, backend),
    }


def _history(h):
    return {k: np.asarray(v) for k, v in h.items() if k != "time"} | {"n_time": len(h["time"])}


@case("core.estimation.minimize_tyler.fixed_point")
def _(backend):
    X = put(_textured(20, (), 50, 4), backend)
    S1, h1 = EST.minimize_tyler_fixed_point(X, iter_max=12, tol=1e-12, backend_name=backend)
    S2, h2 = EST.minimize_tyler_fixed_point(
        X, init=put(hpd(37, 4), backend), iter_max=4, tol=1e-12, backend_name=backend
    )
    return {"Sigma": S1, "hist": _history(h1), "Sigma_init": S2, "hist_init": _history(h2)}


@case("core.estimation.minimize_tyler.fixed_point_real_early_stop")
def _(backend):
    X = put(_textured(21, (), 60, 3, cplx=False), backend)
    S1, h1 = EST.minimize_tyler_fixed_point(X, iter_max=100, tol=1e-3, backend_name=backend)
    return {"Sigma": S1, "hist": _history(h1)}


@case("core.estimation.minimize_tyler.riemannian")
def _(backend):
    X = put(_textured(22, (), 50, 4), backend)
    out = {}
    for retr in ("second_order", "exp"):
        def run(retr=retr):
            S1, h1 = EST.minimize_tyler_riemannian(
                X, iter_max=10, tol=1e-12, retraction=retr, backend_name=backend
            )
            return {"Sigma": S1, "hist": _history(h1)}

        out[retr] = _safe(run)
    return out


@case("core.estimation.minimize_tyler.riemannian_first_order_real")
def _(backend):
    X = put(_textured(23, (), 50, 3, cplx=False), backend)
    S1, h1 = EST.minimize_tyler_riemannian(
        X, init=put(hpd(38, 3, complex_=False), backend), iter_max=8, tol=1e-12, alpha_0=0.8,
        retraction="first_order", backend_name=backend,
    )
    return {"Sigma": S1, "hist": _history(h1)}


@case("core.estimation.minimize_tyler.riemannian_bad_retraction")
def _(backend):
    X = put(_textured(24, (), 30, 3), backend)
    return {"r": EST.minimize_tyler_riemannian(X, retraction="bogus", backend_name=backend)[0]}


@case("core.estimation.minimize_tyler.euclidean")
def _(backend):
    X = put(_textured(25, (), 50, 4), backend)
    S1, h1 = EST.minimize_tyler_euclidean(X, iter_max=10, tol=1e-12, backend_name=backend)
    return {"Sigma": S1, "hist": _history(h1)}


@case("core.estimation.minimize_tyler.euclidean_real_init")
def _(backend):
    X = put(_textured(26, (), 50, 3, cplx=False), backend)
    S1, h1 = EST.minimize_tyler_euclidean(
        X, init=put(hpd(39, 3, complex_=False), backend), iter_max=6, tol=1e-12,
        alpha_0=0.5, backend_name=backend,
    )
    return {"Sigma": S1, "hist": _history(h1)}


@case("core.estimation.frechet_mean_affine_invariant.complex")
def _(backend):
    covs = put(hpd(40, 4, (6,)), backend)
    init = put(hpd(41, 4), backend)

    def run1():
        m1, h1 = EST.frechet_mean_affine_invariant(covs, iter_max=15, tol=1e-12, backend_name=backend)
        return {"mean": m1, "hist": _history(h1)}

    def run2():
        m2, h2 = EST.frechet_mean_affine_invariant(
            covs, init=init, iter_max=5, tol=1e-12, step=0.7, backend_name=backend
        )
        return {"mean": m2, "hist": _history(h2)}

    return {"default": _safe(run1), "init": _safe(run2)}


@case("core.estimation.frechet_mean_affine_invariant.real")
def _(backend):
    covs = put(hpd(42, 3, (5,), complex_=False), backend)
    m1, h1 = EST.frechet_mean_affine_invariant(covs, iter_max=10, tol=1e-12, backend_name=backend)
    return {"mean": m1, "hist": _history(h1)}


@case("core.estimation.scaled_gaussian_riemannian_gd_h0.complex")
def _(backend):
    X = put(_textured(27, (), 20, 3).reshape(2, 10, 3), backend)
    Sigma, tau = EST.scaled_gaussian_riemannian_gd_h0(X, iter_max=6, tol=1e-10, backend_name=backend)
    return {"Sigma": Sigma, "tau": tau}


@case("core.estimation.scaled_gaussian_riemannian_gd_h0.batched")
def _(backend):
    X = put(_textured(28, (), 2 * 3 * 12, 3).reshape(2, 3, 12, 3)[:, :, :, :], backend)
    Sigma, tau = EST.scaled_gaussian_riemannian_gd_h0(
        X, iter_max=5, tol=1e-10, alpha_0=0.5, backend_name=backend
    )
    return {"Sigma": Sigma, "tau": tau}


# ═════════════════════════════════════════════════════════════════════════════
# manifolds.py
# ═════════════════════════════════════════════════════════════════════════════


@case("core.manifolds.multiherm")
def _(backend):
    return {
        "complex": M.multiherm(put(crandn(0, (2, 3, 4, 4)), backend), backend),
        "real": M.multiherm(put(rng(1).standard_normal((4, 4)), backend), backend),
    }


@case("core.manifolds.eigh_psd")
def _(backend):
    # slightly non-Hermitian input, symmetrised internally
    A = hpd(2, 4, (2, 3)) + 1e-3 * crandn(3, (2, 3, 4, 4))
    w, v = M.eigh_psd(put(A, backend), backend)
    xp = B.get_backend_module(backend)
    return {"w": w, "proj0": v[..., :, :1] @ xp.swapaxes(v[..., :, :1], -1, -2).conj()}


def _matfun_case(name, fn, batch, cplx, p=4):
    @case(f"core.manifolds.{name}.{'complex' if cplx else 'real'}{'_batched' if batch else '_single'}")
    def _(backend):
        return {"out": fn(put(hpd(4, p, batch, cplx), backend), backend)}


for _batch, _cplx in (((2, 3), True), ((), False)):
    _matfun_case("sqrtm_psd", M.sqrtm_psd, _batch, _cplx)
    _matfun_case("invsqrtm_psd", M.invsqrtm_psd, _batch, _cplx)
    _matfun_case("logm_psd", M.logm_psd, _batch, _cplx)


@case("core.manifolds.sqrtm_invsqrtm_psd")
def _(backend):
    out = {}
    for tag, cplx, batch in (("complex", True, (2, 3)), ("real", False, ())):
        s, i = M.sqrtm_invsqrtm_psd(put(hpd(5, 4, batch, cplx), backend), backend)
        out[tag] = {"sqrtm": s, "invsqrtm": i}
    return out


@case("core.manifolds.inv_sqrtm_invsqrtm_psd")
def _(backend):
    out = {}
    for tag, cplx, batch in (("complex", True, (2, 3)), ("real", False, ())):
        a, s, i = M.inv_sqrtm_invsqrtm_psd(put(hpd(6, 4, batch, cplx), backend), backend)
        out[tag] = {"inv": a, "sqrtm": s, "invsqrtm": i}
    return out


def _safe(fn):
    """Run one manifold method; an exception is recorded by name, so one
    unsupported method does not hide the others."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return f"raised:{type(exc).__name__}"


def _manifold_ops(Mf, x, y, u, v, eg, backend):
    """Every deterministic method of a single-manifold object."""
    rg = _safe(lambda: Mf.egrad2rgrad(x, eg))
    return {
        "inner": _safe(lambda: Mf.inner(x, u, v)),
        "norm": _safe(lambda: Mf.norm(x, u)),
        "proj": _safe(lambda: Mf.proj(x, eg)),
        "egrad2rgrad": rg,
        "exp": _safe(lambda: Mf.exp(x, u)),
        "log": _safe(lambda: Mf.log(x, y)),
        "dist": _safe(lambda: Mf.dist(x, y)),
        "retr": _safe(lambda: Mf.retr(x, u)),
        "transp": _safe(lambda: Mf.transp(x, y, u)),
        "zerovec": _safe(lambda: Mf.zerovec(x)),
        "log_exp": _safe(lambda: Mf.log(x, Mf.exp(x, u))),
    }


def _hpd_manifold_case(name, cplx, batch):
    @case(f"core.manifolds.hpd.{name}")
    def _(backend):
        p = 4
        Mf = M.HermitianPositiveDefinite(p, backend_name=backend)
        x = put(hpd(10, p, batch, cplx), backend)
        y = put(hpd(11, p, batch, cplx), backend)
        u = put(_herm(12, p, batch, cplx), backend)
        v = put(_herm(13, p, batch, cplx), backend)
        eg = put(_herm(14, p, batch, cplx) + (0.1 * crandn(15, tuple(batch) + (p, p)) if cplx else 0), backend)
        return _manifold_ops(Mf, x, y, u, v, eg, backend)


_hpd_manifold_case("complex_batched", True, (2, 3))
_hpd_manifold_case("complex_single", True, ())
_hpd_manifold_case("real_batched", False, (2, 3))
_hpd_manifold_case("real_single", False, ())


def _shpd_manifold_case(name, cplx, batch):
    @case(f"core.manifolds.shpd.{name}")
    def _(backend):
        p = 3
        Mf = M.SpecialHermitianPositiveDefinite(p, backend_name=backend)
        x = put(_shpd(20, p, batch, cplx), backend)
        y = put(_shpd(21, p, batch, cplx), backend)
        eg = put(_herm(24, p, batch, cplx), backend)
        u = Mf.proj(x, put(_herm(22, p, batch, cplx), backend))
        v = Mf.proj(x, put(_herm(23, p, batch, cplx), backend))
        return _manifold_ops(Mf, x, y, u, v, eg, backend)


_shpd_manifold_case("complex_batched", True, (2, 3))
_shpd_manifold_case("complex_single", True, ())
_shpd_manifold_case("real_batched", False, (2,))


def _spv_manifold_case(name, batch):
    @case(f"core.manifolds.spv.{name}")
    def _(backend):
        n = 5
        Mf = M.StrictlyPositiveVectors(n, backend_name=backend)
        x = put(_spv(30, n, batch), backend)
        y = put(_spv(31, n, batch), backend)
        u = put(rng(32).standard_normal(tuple(batch) + (n,)), backend)
        v = put(rng(33).standard_normal(tuple(batch) + (n,)), backend)
        eg = put(rng(34).standard_normal(tuple(batch) + (n,)), backend)
        return _manifold_ops(Mf, x, y, u, v, eg, backend)


_spv_manifold_case("batched", (2, 3))
_spv_manifold_case("single", ())


@case("core.manifolds.hpd.ehess2rhess")
def _(backend):
    Mf = M.HermitianPositiveDefinite(3, backend_name=backend)
    x = put(hpd(40, 3), backend)
    return {"r": _safe(lambda: Mf.ehess2rhess(
        x, put(_herm(41, 3), backend), put(_herm(42, 3), backend), put(_herm(43, 3), backend)))}


def _rand_checks_hpd(Mf, batch, p, backend):
    x = Mf.rand(batch)
    xn = B.to_numpy(x)
    herm = np.max(np.abs(xn - np.conj(np.swapaxes(xn, -1, -2))))
    ev = np.linalg.eigvalsh(xn)
    return x, {"shape": np.array(xn.shape), "hermitian": bool(herm < 1e-5), "min_eig_ge_1": bool(ev.min() > 1 - 1e-4),
               "max_eig_le_2": bool(ev.max() < 2 + 1e-4)}


@case("core.manifolds.rand.properties")
def _(backend):
    # rand() takes no seed, so only seed-independent properties are recorded.
    out = {}
    Mh = M.HermitianPositiveDefinite(4, backend_name=backend)
    _, out["hpd"] = _rand_checks_hpd(Mh, (2, 3), 4, backend)
    _, out["hpd_single"] = _rand_checks_hpd(Mh, (), 4, backend)
    Ms = M.SpecialHermitianPositiveDefinite(3, backend_name=backend)
    xs = B.to_numpy(Ms.rand((2,)))
    out["shpd"] = {"shape": np.array(xs.shape), "det_one": bool(np.max(np.abs(np.linalg.det(xs) - 1)) < 1e-4)}
    Mv = M.StrictlyPositiveVectors(5, backend_name=backend)
    xv = B.to_numpy(Mv.rand((2, 3)))
    out["spv"] = {"shape": np.array(xv.shape), "positive": bool(xv.min() > 0)}
    # randvec: unit norm in the manifold metric
    x = put(hpd(50, 4), backend)
    out["hpd_randvec_unit_norm"] = _safe(
        lambda: bool(abs(float(B.to_numpy(Mh.norm(x, Mh.randvec(x)))) - 1) < 1e-4)
    )
    return out


@case("core.manifolds.product.scaled_gaussian_fim")
def _(backend):
    d, n = 3, 6
    Mf = M.ScaledGaussianFIM(d, n, backend_name=backend)
    out = {}
    for tag, batch in (("batched", (2,)), ("single", ())):
        x = [put(_shpd(60, d, batch), backend), put(_spv(61, n, batch), backend)]
        y = [put(_shpd(62, d, batch), backend), put(_spv(63, n, batch), backend)]
        eg = [put(_herm(64, d, batch), backend), put(rng(65).standard_normal(batch + (n,)), backend)]
        u = Mf.proj(x, eg)
        v = Mf.proj(x, [put(_herm(66, d, batch), backend), put(rng(67).standard_normal(batch + (n,)), backend)])
        out[tag] = _product_ops(Mf, x, y, u, v, eg)
    return out


@case("core.manifolds.product.kronecker_elliptical")
def _(backend):
    a, b = 2, 3
    Mf = M.KroneckerHermitianPositiveElliptical(a, b, alpha=1.5, backend_name=backend)
    batch = (2,)
    x = [put(_shpd(70, a, batch), backend), put(hpd(71, b, batch), backend)]
    y = [put(_shpd(72, a, batch), backend), put(hpd(73, b, batch), backend)]
    eg = [put(_herm(74, a, batch), backend), put(_herm(75, b, batch), backend)]
    u = Mf.proj(x, eg)
    v = Mf.proj(x, [put(_herm(76, a, batch), backend), put(_herm(77, b, batch), backend)])
    return _product_ops(Mf, x, y, u, v, eg)


@case("core.manifolds.product.kronecker_scaled_gaussian")
def _(backend):
    a, b, n = 2, 3, 5
    Mf = M.KroneckerHermitianPositiveScaledGaussian(a, b, n, backend_name=backend)
    batch = (2,)
    x = [put(_shpd(80, a, batch), backend), put(_shpd(81, b, batch), backend), put(_spv(82, n, batch), backend)]
    y = [put(_shpd(83, a, batch), backend), put(_shpd(84, b, batch), backend), put(_spv(85, n, batch), backend)]
    eg = [put(_herm(86, a, batch), backend), put(_herm(87, b, batch), backend),
          put(rng(88).standard_normal(batch + (n,)), backend)]
    u = Mf.proj(x, eg)
    v = Mf.proj(x, [put(_herm(89, a, batch), backend), put(_herm(90, b, batch), backend),
                    put(rng(91).standard_normal(batch + (n,)), backend)])
    return _product_ops(Mf, x, y, u, v, eg)


def _product_ops(Mf, x, y, u, v, eg):
    return {
        "inner": _safe(lambda: Mf.inner(x, u, v)),
        "norm": _safe(lambda: Mf.norm(x, u)),
        "proj": _safe(lambda: Mf.proj(x, eg)),
        "egrad2rgrad": _safe(lambda: Mf.egrad2rgrad(x, eg)),
        "exp": _safe(lambda: Mf.exp(x, u)),
        "retr": _safe(lambda: Mf.retr(x, u)),
        "log": _safe(lambda: Mf.log(x, y)),
        "dist": _safe(lambda: Mf.dist(x, y)),
        "transp": _safe(lambda: Mf.transp(x, y, u)),
        "zerovec": _safe(lambda: Mf.zerovec(x)),
    }


# ═════════════════════════════════════════════════════════════════════════════
# elliptical.py
# ═════════════════════════════════════════════════════════════════════════════


@case("core.elliptical.sample_gamma")
def _(backend):
    return {
        "shape_gt1": E.sample_gamma(2.5, 50, backend, seed=3, scale=0.5),
        "shape_lt1": E.sample_gamma(0.6, 50, backend, seed=3),
        "shape_1": E.sample_gamma(1.0, 20, backend, seed=4),
    }


@case("core.elliptical.sample_chi2")
def _(backend):
    return {
        "int_df": E.sample_chi2(4, 40, backend, seed=5),
        "frac_df": E.sample_chi2(3.5, 40, backend, seed=5),
    }


@case("core.elliptical.sample_uniform_sphere")
def _(backend):
    return {"s": E.sample_uniform_sphere(10, 3, backend, seed=6)}


def _dists(backend):
    return {
        "gaussian": E.GaussianDistribution(3, backend_name=backend),
        "student": E.StudentTDistribution(3, dof=5.0, backend_name=backend),
        "student_raw": E.StudentTDistribution(3, dof=1.5, normalize=False, backend_name=backend),
        "k": E.KDistribution(3, dof=2.5, backend_name=backend),
        "gg": E.GeneralizedGaussianDistribution(3, shape=0.6, backend_name=backend),
        "gg_scale": E.GeneralizedGaussianDistribution(3, shape=1.5, scale=2.0, normalize=False, backend_name=backend),
    }


@case("core.elliptical.modular_variate")
def _(backend):
    return {k: d.sample_modular_variate(30, seed=9) for k, d in _dists(backend).items()}


@case("core.elliptical.modular_quantile")
def _(backend):
    return {k: d.modular_quantile(0.9) for k, d in _dists(backend).items()}


@case("core.elliptical.distribution_scale")
def _(backend):
    d = _dists(backend)
    return {k: v._scale for k, v in d.items()}


@case("core.elliptical.student_nonnormalizable")
def _(backend):
    E.StudentTDistribution(3, dof=2.0, backend_name=backend)
    return {}


@case("core.elliptical.density_generator")
def _(backend):
    t = np.linspace(0.1, 8.0, 9)
    return {k: d.density_generator(t) for k, d in _dists(backend).items()}


@case("core.elliptical.weight_function")
def _(backend):
    t = np.linspace(0.5, 8.0, 8)
    out = {}
    for k, d in _dists(backend).items():
        out[k] = d.weight_function(t)
    return out


@case("core.elliptical.weights.standalone")
def _(backend):
    t = np.linspace(0.5, 8.0, 8)
    return {
        "student_np": E.student_t_weight_real(t, df=4, n_features=3),
        "student_backend": E.student_t_weight_real(put(t, backend), df=4, n_features=3),
        "gaussian": E.gaussian_weight(t),
        "gg": E.generalized_gaussian_weight_real(t, shape=0.7, scale=1.3),
        "k": E.k_distribution_weight_real(t, df=2.5, n_features=3),
    }


@case("core.elliptical.sample_elliptical")
def _(backend):
    scatter = put(hpd(100, 3, complex_=False), backend)
    mean = put(np.array([0.5, -1.0, 2.0]), backend)
    return {k: E.sample_elliptical(25, mean, scatter, d, seed=13) for k, d in _dists(backend).items()}


@case("core.elliptical.isodensity_ellipse")
def _(backend):
    scatter = hpd(101, 2, complex_=False)
    out = {}
    for k, cls in (("gaussian", E.GaussianDistribution), ("student", lambda n, **kw: E.StudentTDistribution(n, dof=5.0, **kw)),
                   ("k", lambda n, **kw: E.KDistribution(n, dof=2.5, **kw)),
                   ("gg", lambda n, **kw: E.GeneralizedGaussianDistribution(n, shape=0.6, **kw))):
        out[k] = E.isodensity_ellipse(scatter, cls(2, backend_name=backend), 0.9, n_points=20)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# simulation.py (numpy-only generators)
# ═════════════════════════════════════════════════════════════════════════════


@case("core.simulation.make_sigma_true")
def _(backend):
    return {m: S.make_sigma_true(4, 3, normalize=m) for m in ("trace", "det", "none")}


@case("core.simulation.generate_gaussian_data")
def _(backend):
    Sig = S.make_sigma_true(3, 0)
    return {"X": S.generate_gaussian_data(2, 3, 5, 3, Sig, seed=4)}


@case("core.simulation.generate_dcg_data")
def _(backend):
    Sig = S.make_sigma_true(3, 0)
    return {
        "default": S.generate_dcg_data(2, 3, 5, 3, Sig, seed=4),
        "tau": S.generate_dcg_data(2, 3, 5, 3, Sig, seed=4, tau_shape=2.0, tau_scale=0.5),
    }


@case("core.simulation.T_vec_logspace")
def _(backend):
    return {"T": np.array(S.T_vec_logspace(2, 100, 8))}


# ═════════════════════════════════════════════════════════════════════════════
# detection.py (abstract bases: only the state bookkeeping is computable)
# ═════════════════════════════════════════════════════════════════════════════


@case("core.detection.online_detector_state")
def _(backend):
    class _Cumsum(OnlineDetector):
        def __init__(self, backend_name):
            self.backend_name = backend_name
            self.state = None

        def initialize(self, X):
            self.save_state(X.sum(axis=-1))
            return self.state

        def compute(self, past_value, X, state):
            new_state = state + X.sum(axis=-1)
            return past_value + new_state, new_state

    class _Energy(Detector):
        backend_name = "numpy"

        def compute(self, X, *args, **kwargs):
            return (X * X.conj()).real.sum(axis=-1)

    det = _Cumsum(backend)
    X0 = put(crandn(110, (2, 4)), backend)
    X1 = put(crandn(111, (2, 4)), backend)
    r0 = det.initialize(X0)
    r1 = det.update(r0, X1)
    out = {"r0": r0, "r1": r1, "state": det.state}
    det.reset_state()
    out["reset_is_none"] = det.state is None
    out["energy"] = _Energy().compute(B.to_numpy(X0))
    out["threshold_raises"] = _safe(lambda: _Energy().get_threshold(0.01))
    return out
