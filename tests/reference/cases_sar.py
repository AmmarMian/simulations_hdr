"""Reference cases for hdrlib.sar (detectors, estimators, simulation) and the tiling managers."""

from __future__ import annotations

import numpy as np

from hdrlib.core.hardware_ressources import (
    ImageCPURessourceManager,
    ImageGPURessourceManager,
    OnlineImageGPURessourceManager,
    OnlineImageResourceManager,
    compute_splits_auto,
    compute_splitting_coordinates,
)
from hdrlib.sar import icrb, simulation, wavelets
from hdrlib.sar.detection_online import OnlineDCGDetector, OnlineKroneckerDetector
from hdrlib.sar.detectors import (
    DeterministicCompoundGaussianGLRT,
    GaussianGLRT,
    OnlineGaussianGLRT,
    ScaleAndShapeKroneckerGLRT,
    TwoStepStudentGaussianGLRT,
    TwoStepTylerGaussianGLRT,
)
from hdrlib.sar.estimation_kronecker import (
    kronecker_mm_h0,
    kronecker_mm_h1,
    kronecker_riemannian_gd_h0,
)
from hdrlib.sar.estimation_online import (
    OnlineKroneckerEstimator,
    OnlineScaledGaussianEstimator,
    online_natural_gradient_scaled_gaussian,
)
from tests.reference.harness import case, crandn, hpd, put, rng

# ── Data helpers (numpy only) ─────────────────────────────────────────────────


def _gauss(seed, batch, T, N, p, change=None):
    """Complex Gaussian (batch, T, N, p) data; dates >= change get another covariance."""
    X = crandn(seed, tuple(batch) + (T, N, p))
    S1 = hpd(seed + 100, p)
    L1 = np.linalg.cholesky(S1)
    X = X @ L1.T.conj()
    if change is not None:
        L2 = np.linalg.cholesky(hpd(seed + 200, p) * 2.0)
        X[..., change:, :, :] = crandn(seed + 1, X[..., change:, :, :].shape) @ L2.T.conj()
    return X


def _dcg(seed, batch, T, N, p, change=None):
    """Compound-Gaussian data: per-sample textures shared across dates."""
    X = _gauss(seed, batch, T, N, p, change)
    tau = rng(seed + 300).gamma(1.0, 1.0, size=tuple(batch) + (1, N, 1)) + 0.1
    return X * np.sqrt(tau)


def _kron(seed, batch, T, N, a, b, change=None):
    A, B = simulation.make_ab_toeplitz(a, b)
    if change is None:
        X = simulation.generate_kronecker_data(1, T, N, a, b, A, B, seed=seed)
    else:
        A2, B2 = simulation.make_ab_true(a, b, 3, 4)
        X = simulation.generate_kronecker_data_h1(
            1, T, N, a, b, A, B, A2, B2, seed=seed, n_change_dates=change
        )
    X = X[0]
    if batch:
        X = np.stack([X * (1 + 0.1 * i) for i in range(int(np.prod(batch)))]).reshape(
            tuple(batch) + X.shape
        )
    return X


# ── Offline detectors ─────────────────────────────────────────────────────────


@case("sar.detectors.gaussian_glrt.h0")
def _(backend):
    X = _gauss(0, (4,), 3, 20, 3)
    return {"stat": GaussianGLRT(backend).compute(put(X, backend))}


@case("sar.detectors.gaussian_glrt.h1_T4")
def _(backend):
    X = _gauss(1, (2, 3), 4, 20, 3, change=2)
    return {"stat": GaussianGLRT(backend).compute(put(X, backend))}


@case("sar.detectors.gaussian_glrt.nobatch_T2")
def _(backend):
    X = _gauss(2, (), 2, 25, 4)
    return {"stat": GaussianGLRT(backend).compute(put(X, backend))}


@case("sar.detectors.gaussian_glrt.p_ge_50_vectorised")
def _(backend):
    X = _gauss(3, (), 2, 80, 50)
    return {"stat": GaussianGLRT(backend).compute(put(X, backend))}


@case("sar.detectors.student_glrt.default")
def _(backend):
    X = _gauss(4, (3,), 3, 20, 3)
    return {"stat": TwoStepStudentGaussianGLRT(backend).compute(put(X, backend))}


@case("sar.detectors.student_glrt.trace_df5")
def _(backend):
    X = _gauss(5, (2, 2), 3, 20, 3, change=1)
    det = TwoStepStudentGaussianGLRT(
        backend, df=5, normalization="trace", iter_max=8, tol=1e-6
    )
    return {"stat": det.compute(put(X, backend))}


@case("sar.detectors.student_glrt.chunked")
def _(backend):
    X = _gauss(6, (5,), 3, 20, 3)
    det = TwoStepStudentGaussianGLRT(backend, iter_max=4, iteration_chunk_size=2)
    return {"stat": det.compute(put(X, backend))}


@case("sar.detectors.tyler_glrt.h0")
def _(backend):
    X = _dcg(7, (3,), 3, 20, 3)
    return {"stat": TwoStepTylerGaussianGLRT(backend, iter_max=10).compute(put(X, backend))}


@case("sar.detectors.tyler_glrt.h1_T2")
def _(backend):
    X = _dcg(8, (2, 2), 2, 20, 3, change=1)
    return {"stat": TwoStepTylerGaussianGLRT(backend, iter_max=10, tol=1e-8).compute(put(X, backend))}


@case("sar.detectors.dcg_glrt.h0")
def _(backend):
    X = _dcg(9, (3,), 3, 20, 3)
    return {"stat": DeterministicCompoundGaussianGLRT(backend, iter_max=10).compute(put(X, backend))}


@case("sar.detectors.dcg_glrt.h1_T4")
def _(backend):
    X = _dcg(10, (2, 2), 4, 20, 3, change=2)
    det = DeterministicCompoundGaussianGLRT(backend, iter_max=8, tol=1e-8)
    return {"stat": det.compute(put(X, backend))}


@case("sar.detectors.dcg_glrt.chunked_nobatch")
def _(backend):
    X = _dcg(11, (), 3, 24, 3)
    det = DeterministicCompoundGaussianGLRT(backend, iter_max=6, iteration_chunk_size=1)
    return {"stat": det.compute(put(X, backend))}


@case("sar.detectors.dcg_glrt.matandtext_helper")
def _(backend):
    from hdrlib.sar.detectors import _tyler_matandtext_fixed_point

    X = _dcg(12, (2,), 3, 20, 3)
    return {"sigma": _tyler_matandtext_fixed_point(put(X, backend), iter_max=10, backend_name=backend)}


@case("sar.detectors.kronecker_glrt.h0")
def _(backend):
    X = _kron(13, (), 3, 12, 2, 2)
    det = ScaleAndShapeKroneckerGLRT(2, 2, backend, iter_max=8)
    return {"stat": det.compute(put(X, backend))}


@case("sar.detectors.kronecker_glrt.h1_batch")
def _(backend):
    X = _kron(14, (3,), 4, 12, 2, 3, change=2)
    det = ScaleAndShapeKroneckerGLRT(2, 3, backend, iter_max=6, tol=1e-8)
    return {"stat": det.compute(put(X, backend))}


# ── Online Gaussian detector ──────────────────────────────────────────────────


@case("sar.detectors.online_gaussian.stream")
def _(backend):
    X = _gauss(15, (3,), 5, 20, 3, change=3)
    Xb = put(X, backend)
    det = OnlineGaussianGLRT(backend)
    res = det.initialize(Xb[..., :2, :, :])
    out = {"init": res, "sum_St": det.state.sum_St, "logdet": det.state.logdet_mean_St}
    for t in range(2, 5):
        res = det.update(res, Xb[..., t, :, :])
        out[f"t{t}"] = res
    out["n_times"] = det.state.n_times
    det.reset_state()
    out["reset_is_none"] = det.state is None
    out["offline"] = GaussianGLRT(backend).compute(Xb)
    return out


@case("sar.detectors.online_gaussian.compute_direct")
def _(backend):
    X = _gauss(16, (), 3, 20, 4)
    Xb = put(X, backend)
    det = OnlineGaussianGLRT(backend)
    res = det.initialize(Xb[..., :2, :, :])
    new, state = det.compute(res, Xb[..., 2, :, :], det.state)
    return {"res": new, "sum_St": state.sum_St, "n_times": state.n_times}


# ── Online DCG / Kronecker detectors ──────────────────────────────────────────


@case("sar.detection_online.dcg.stream")
def _(backend):
    X = _dcg(17, (2,), 4, 16, 3, change=2)
    Xb = put(X, backend)
    det = OnlineDCGDetector(backend, iter_max=10, tol=1e-6)
    res = det.initialize(Xb[..., :2, :, :])
    out = {"init": res, "scatter": det.state.scatter_h0, "ll_h1": det.state.log_likelihood_h1_total}
    for t in range(2, 4):
        res = det.update(res, Xb[..., t, :, :])
        out[f"t{t}"] = res
    out["n_times"] = det.state.n_times
    out["Sigma_h0"] = det.state.h0_estimator.Sigma
    out["tau_h0"] = det.state.h0_estimator.tau
    return out


@case("sar.detection_online.dcg.fixed_rule_reset")
def _(backend):
    X = _dcg(18, (), 4, 16, 3)
    Xb = put(X, backend)
    det = OnlineDCGDetector(backend, iter_max=8, tol=1e-6, h0_step_rule="fixed", h0_alpha_0=0.5)
    out = {}
    for rep in range(2):  # a reset must give identical sequences
        det.reset_state()
        res = det.initialize(Xb[..., :2, :, :])
        for t in range(2, 4):
            res = det.update(res, Xb[..., t, :, :])
        out[f"rep{rep}"] = res
    return out


@case("sar.detection_online.kronecker.stream")
def _(backend):
    X = _kron(19, (2,), 4, 12, 2, 2, change=2)
    Xb = put(X, backend)
    det = OnlineKroneckerDetector(2, 2, backend, iter_max=8, tol=1e-6)
    res = det.initialize(Xb[..., :2, :, :])
    out = {"init": res, "scatter": det.state.scatter_h0, "ll_h1": det.state.log_likelihood_h1_total}
    for t in range(2, 4):
        res = det.update(res, Xb[..., t, :, :])
        out[f"t{t}"] = res
    out["n_times"] = det.state.n_times
    return out


@case("sar.detection_online.kronecker.identity_init_fixed")
def _(backend):
    X = _kron(20, (), 4, 12, 2, 3)
    Xb = put(X, backend)
    det = OnlineKroneckerDetector(
        2, 3, backend, iter_max=6, h0_step_rule="fixed", h0_init_mode="identity"
    )
    res = det.initialize(Xb[..., :2, :, :])
    out = {"init": res}
    for t in range(2, 4):
        res = det.update(res, Xb[..., t, :, :])
        out[f"t{t}"] = res
    det.reset_state()
    out["reset_is_none"] = det.state is None
    return out


# ── Kronecker estimators ──────────────────────────────────────────────────────


@case("sar.estimation_kronecker.mm_h1")
def _(backend):
    X = _kron(21, (3,), 3, 14, 2, 3)
    A, B, tau = kronecker_mm_h1(put(X, backend), 2, 3, tol=1e-8, iter_max=10, backend_name=backend)
    return {"A": A, "B": B, "tau": tau}


@case("sar.estimation_kronecker.mm_h1.nobatch_square")
def _(backend):
    X = _kron(22, (), 2, 10, 2, 2)
    A, B, tau = kronecker_mm_h1(put(X, backend), 2, 2, iter_max=5, backend_name=backend)
    return {"A": A, "B": B, "tau": tau}


@case("sar.estimation_kronecker.mm_h0")
def _(backend):
    X = _kron(23, (3,), 3, 14, 2, 3)
    A, B, tau = kronecker_mm_h0(put(X, backend), 2, 3, tol=1e-8, iter_max=10, backend_name=backend)
    return {"A": A, "B": B, "tau": tau}


@case("sar.estimation_kronecker.mm_h0.T1_nobatch")
def _(backend):
    X = _kron(24, (), 1, 14, 3, 2)
    A, B, tau = kronecker_mm_h0(put(X, backend), 3, 2, iter_max=6, backend_name=backend)
    return {"A": A, "B": B, "tau": tau}


@case("sar.estimation_kronecker.riemannian_gd_h0")
def _(backend):
    X = _kron(25, (2,), 3, 12, 2, 2)
    A, B, tau = kronecker_riemannian_gd_h0(put(X, backend), 2, 2, iter_max=6, backend_name=backend)
    return {"A": A, "B": B, "tau": tau}


@case("sar.estimation_kronecker.riemannian_gd_h0.init_nobatch")
def _(backend):
    X = _kron(26, (), 3, 12, 2, 3)
    Xb = put(X, backend)
    A0, B0, t0 = kronecker_mm_h0(Xb, 2, 3, iter_max=4, backend_name=backend)
    A, B, tau = kronecker_riemannian_gd_h0(
        Xb, 2, 3, iter_max=5, alpha_0=0.5, backend_name=backend, init=(A0, B0, t0[..., None])
    )
    return {"A": A, "B": B, "tau": tau}


# ── Online estimators ─────────────────────────────────────────────────────────


# Warm start is hard-wired to iter_max=200, tol=1e-8: never converges in complex64, so
# on MPS it costs ~10 s (latency-bound). Recorded on the float64 backends only; the
# MPS path is covered by the scaled_gaussian_estimator cases (explicit iter_max).
@case("sar.estimation_online.natural_gradient_scaled_gaussian", backends=("numpy", "torch-cpu"))
def _(backend):
    X = _gauss(27, (2,), 3, 8, 3)  # (batch, T, N, p) -> (T, batch, N, p)
    Xb = put(np.ascontiguousarray(np.swapaxes(X, 0, 1)), backend)
    Sigma, tau, hist = online_natural_gradient_scaled_gaussian(Xb, backend_name=backend)
    return {"Sigma": Sigma, "tau": tau, "history": [h for pair in hist for h in pair]}


@case("sar.estimation_online.scaled_gaussian_estimator.armijo")
def _(backend):
    X = _dcg(28, (2,), 4, 16, 3)
    Xb = put(X, backend)
    est = OnlineScaledGaussianEstimator(3, 16, iter_max=15, backend_name=backend)
    out = {}
    for t in range(4):
        S, tau = est.update(Xb[:, t])
        out[f"S{t}"] = S
        out[f"tau{t}"] = tau
    est.reset()
    S, tau = est.update(Xb[:, 0])
    out["after_reset"] = S
    return out


@case("sar.estimation_online.scaled_gaussian_estimator.fixed_set_state")
def _(backend):
    X = _dcg(29, (), 4, 16, 3)
    Xb = put(X, backend)
    est = OnlineScaledGaussianEstimator(3, 16, iter_max=15, step_rule="fixed", alpha_0=0.05, backend_name=backend)
    est.set_state(put(hpd(1, 3) / 1.0, backend), put(np.ones((16, 1)), backend), 1)
    out = {}
    for t in range(1, 4):
        S, tau = est.update(Xb[t])
        out[f"S{t}"] = S
        out[f"tau{t}"] = tau
    return out


@case("sar.estimation_online.kronecker_estimator.mm_init")
def _(backend):
    X = _kron(30, (2,), 4, 12, 2, 3)
    Xb = put(X, backend)
    est = OnlineKroneckerEstimator(2, 3, 12, iter_max=8, backend_name=backend)
    out = {}
    for t in range(4):
        A, B, tau = est.update(Xb[:, t])
        out[f"A{t}"], out[f"B{t}"], out[f"tau{t}"] = A, B, tau
    return out


@case("sar.estimation_online.kronecker_estimator.identity_fixed")
def _(backend):
    X = _kron(31, (), 4, 12, 2, 2)
    Xb = put(X, backend)
    est = OnlineKroneckerEstimator(
        2, 2, 12, step_rule="fixed", init_mode="identity", backend_name=backend
    )
    out = {}
    for t in range(4):
        A, B, tau = est.update(Xb[t])
        out[f"A{t}"], out[f"B{t}"], out[f"tau{t}"] = A, B, tau
    est.reset()
    out["reset_t"] = est._t
    return out


# ── ICRB ──────────────────────────────────────────────────────────────────────


@case("sar.icrb.bounds")
def _(backend):
    T = np.array([2, 4, 8])
    return {
        "kron": icrb.icrb_kronecker_scaled_gaussian(2, 3, 12, T),
        "kron_scalar": icrb.icrb_kronecker_scaled_gaussian(2, 3, 12, 5),
        "sg": icrb.icrb_scaled_gaussian(6, 12, T),
    }


@case("sar.icrb.normalize_det1")
def _(backend):
    A, B = hpd(40, 2, (2,)), hpd(41, 3, (2,))
    tau = rng(42).gamma(2.0, 1.0, size=(2, 12, 1)) + 0.1
    An, Bn, tn = icrb.normalize_det1(put(A, backend), put(B, backend), put(tau, backend), 2, 3, backend)
    return {"A": An, "B": Bn, "tau": tn}


@case("sar.icrb.kronecker_component_errors")
def _(backend):
    A, B = hpd(43, 2, (3,)), hpd(44, 3, (3,))
    At, Bt = simulation.make_ab_toeplitz(2, 3)
    tau = rng(45).gamma(2.0, 1.0, size=(3, 12)) + 0.1
    tau_t = rng(46).gamma(2.0, 1.0, size=(3, 12)) + 0.1
    args = [put(x, backend) for x in (A, B, tau, At, Bt, tau_t)]
    out = icrb.kronecker_component_errors(*args, 2, 3, 12, backend_name=backend)
    out2 = icrb.kronecker_component_errors(
        *args, 2, 3, 12, backend_name=backend, normalize=False, conjugate_A_true=False
    )
    return {"norm": out, "raw": out2}


@case("sar.icrb.scaled_gaussian_component_errors")
def _(backend):
    S = hpd(47, 4, (3,))
    St = hpd(48, 4)
    tau = rng(49).gamma(2.0, 1.0, size=(3, 12, 1)) + 0.1
    tau_t = rng(50).gamma(2.0, 1.0, size=(12,)) + 0.1
    args = [put(x, backend) for x in (S, tau, St, tau_t)]
    return icrb.scaled_gaussian_component_errors(*args, 4, 12, backend_name=backend)


# ── Simulation (numpy generators, fixed seeds) ────────────────────────────────


@case("sar.simulation.gaussian_dcg_h1")
def _(backend):
    S1, S2 = hpd(51, 3), hpd(52, 3) * 2
    return {
        "gauss": simulation.generate_gaussian_data_h1(2, 4, 6, 3, S1, S2, seed=3, n_change_dates=1),
        "dcg": simulation.generate_dcg_data_h1(
            2, 4, 6, 3, S1, S2, seed=4, n_change_dates=2, tau_shape=2.0, tau_scale=0.5
        ),
    }


@case("sar.simulation.ab_factors")
def _(backend):
    A, B = simulation.make_ab_true(2, 3, seed_a=5, seed_b=6)
    At, Bt = simulation.make_ab_toeplitz(2, 3)
    At2, Bt2 = simulation.make_ab_toeplitz(3, 2, rho_a=0.5 + 0.1j, rho_b=0.2 - 0.4j)
    return {"A": A, "B": B, "At": At, "Bt": Bt, "At2": At2, "Bt2": Bt2}


@case("sar.simulation.kronecker_data")
def _(backend):
    A, B = simulation.make_ab_toeplitz(2, 3)
    X, tau = simulation.generate_kronecker_data(2, 3, 5, 2, 3, A, B, seed=7, return_tau=True)
    Xg = simulation.generate_kronecker_data(1, 3, 5, 2, 3, A, B, seed=8, tau_shape=None)
    Xd = simulation.generate_kronecker_data(1, 3, 5, 2, 3, A, B, seed=9, tau_per_date=True)
    A2, B2 = simulation.make_ab_true(2, 3, 1, 2)
    Xh1 = simulation.generate_kronecker_data_h1(2, 4, 5, 2, 3, A, B, A2, B2, seed=10, n_change_dates=2)
    Xh1g = simulation.generate_kronecker_data_h1(
        1, 3, 5, 2, 3, A, B, A2, B2, seed=11, n_change_dates=1, tau_shape=None
    )
    Xh1d = simulation.generate_kronecker_data_h1(
        1, 3, 5, 2, 3, A, B, A2, B2, seed=12, n_change_dates=1, tau_per_date=True
    )
    return {"X": X, "tau": tau, "Xg": Xg, "Xd": Xd, "Xh1": Xh1, "Xh1g": Xh1g, "Xh1d": Xh1d}


# ── Wavelets (numerical parts only) ───────────────────────────────────────────


@case("sar.wavelets.gbellmf")
def _(backend):
    return {"y": wavelets.gbellmf(np.linspace(-3, 3, 13), 1.5, 2.0, 0.5)}


@case("sar.wavelets.decompose_image")
def _(backend):
    img = crandn(60, (12, 10))
    kw = dict(
        bandwidth=wavelets.DEFAULT_BANDWIDTH,
        range_resolution=wavelets.DEFAULT_RANGE_RESOLUTION,
        azimuth_resolution=wavelets.DEFAULT_AZIMUTH_RESOLUTION,
        center_frequency=wavelets.DEFAULT_CENTER_FREQUENCY,
        R=2, L=2, d_1=5.0, d_2=5.0,
    )
    return {
        "shift": wavelets.decompose_image_wavelet(img, **kw),
        "noshift": wavelets.decompose_image_wavelet(img, shift=False, **kw),
    }


@case("sar.wavelets.apply_to_sits")
def _(backend):
    sits = crandn(61, (12, 12, 2, 3))
    return {
        "dec": wavelets.apply_wavelet_to_sits(sits, R=2, L=3, verbose=False),
        "full": wavelets.apply_wavelet_to_sits(sits, R=2, L=2, decimate=False, verbose=False),
        "c64": wavelets.apply_wavelet_to_sits(sits.astype(np.complex64), R=2, L=2, verbose=False),
    }


# ── Tiling managers ───────────────────────────────────────────────────────────
# Image (T, C, H, W) for offline managers, (T, H, W, C) "memmap" for online ones.
_T, _C, _H, _W, _WIN = 4, 3, 24, 20, 5


def _image(seed=70, T=_T):
    """(T, H, W, C) complex image with date-dependent scaling, plus a changed second half."""
    X = crandn(seed, (T, _H, _W, _C))
    X[T // 2:] *= 1.8
    return X


@case("tiling.splitting_coordinates")
def _(backend):
    out = {}
    for (h, w, r, c, k) in [(24, 20, 1, 1, 5), (24, 20, 2, 2, 5), (24, 20, 3, 2, 5), (25, 21, 2, 3, 7)]:
        out[f"{h}x{w}_{r}x{c}_k{k}"] = np.array(compute_splitting_coordinates(h, w, r, c, k))
    return out


@case("tiling.splits_auto")
def _(backend):
    out = {}
    for name, dt in (("c128", np.complex128), ("c64", np.complex64), ("f32", np.float32)):
        out[name] = [
            np.array(compute_splits_auto(h, w, dt, vram, k, s, c))
            for (h, w, vram, k, s, c) in [
                (24, 20, 1.0, 5, 1, 3), (24, 20, 0.05, 5, 1, 3),
                (24, 20, 0.05, 5, 2, 3), (240, 200, 4.0, 7, 1, 1),
            ]
        ]
    return out


def _offline(backend, cls, stride, splitting, extra=None, det="gaussian", seed=70):
    X = np.ascontiguousarray(_image(seed).transpose(0, 3, 1, 2))
    if det == "gaussian":
        proc = GaussianGLRT(backend).compute
    elif det == "dcg":
        proc = DeterministicCompoundGaussianGLRT(backend, iter_max=5).compute
    else:
        proc = ScaleAndShapeKroneckerGLRT(3, 1, backend, iter_max=4).compute
    kw = dict(extra or {})
    m = cls(
        image_data=X,
        window_size=_WIN, stride=stride, process_one_split=proc,
        splitting=splitting, backend=backend, verbose=0, **kw,
    )
    return {"map": m.process_all_data(), "n_splits": np.array([m.n_rows, m.n_cols]),
            "coords": np.array(m.splits_coordinates)}


@case("tiling.cpu.gaussian.s1_full")
def _(backend):
    return _offline(backend, ImageCPURessourceManager, 1, (1, 1))


@case("tiling.cpu.gaussian.s1_2x2")
def _(backend):
    return _offline(backend, ImageCPURessourceManager, 1, (2, 2))


@case("tiling.cpu.gaussian.s2_2x2")
def _(backend):
    return _offline(backend, ImageCPURessourceManager, 2, (2, 2))


@case("tiling.cpu.gaussian.s2_3x2_uneven")
def _(backend):
    return _offline(backend, ImageCPURessourceManager, 2, (3, 2))


@case("tiling.cpu.dcg.s1_2x1")
def _(backend):
    return _offline(backend, ImageCPURessourceManager, 1, (2, 1), det="dcg")


@case("tiling.cpu.kronecker.s2_2x2")
def _(backend):
    return _offline(backend, ImageCPURessourceManager, 2, (2, 2), det="kron")


@case("tiling.cpu.input_on_backend")
def _(backend):
    # Image already placed on the backend (the experiment scripts keep it as numpy).
    X = put(np.ascontiguousarray(_image(71).transpose(0, 3, 1, 2)), backend)
    m = ImageCPURessourceManager(
        image_data=X, window_size=_WIN, stride=1,
        process_one_split=GaussianGLRT(backend).compute,
        splitting=(2, 2), backend=backend, verbose=0,
    )
    return {"map": m.process_all_data(), "split0": m.get_split(0)}


@case("tiling.gpu.gaussian.explicit_2x2")
def _(backend):
    return _offline(backend, ImageGPURessourceManager, 1, (2, 2), extra={"vram": 64.0})


@case("tiling.gpu.gaussian.explicit_1x1_s2")
def _(backend):
    return _offline(backend, ImageGPURessourceManager, 2, (1, 1), extra={"vram": 64.0})


@case("tiling.gpu.gaussian.auto_vram")
def _(backend):
    # 0.5 MB -> 100 kB usable: forces a 4-tile grid deterministically
    # (the grid depends on the backend's itemsize: complex128 vs complex64).
    return _offline(backend, ImageGPURessourceManager, 1, "auto", extra={"vram": 0.5})


@case("tiling.gpu.gaussian.auto_vram_s2")
def _(backend):
    return _offline(backend, ImageGPURessourceManager, 2, "auto", extra={"vram": 0.08})


@case("tiling.gpu.dcg.explicit_2x2")
def _(backend):
    return _offline(backend, ImageGPURessourceManager, 1, (2, 2), extra={"vram": 64.0}, det="dcg")


@case("tiling.gpu.kronecker.auto_vram")
def _(backend):
    return _offline(backend, ImageGPURessourceManager, 2, "auto", extra={"vram": 0.08}, det="kron")


def _online(backend, cls, detector, stride, splitting, extra=None, T=_T, seed=72):
    X = _image(seed, T)
    m = cls(
        image_data=X, window_size=_WIN, stride=stride, detector=detector,
        splitting=splitting, backend=backend, verbose=0, **(extra or {}),
    )
    return {"map": m.process_all_data(), "n_splits": np.array([m.n_rows, m.n_cols]),
            "coords": np.array(m.splits_coordinates)}


@case("tiling.online_cpu.gaussian.s1_1x1")
def _(backend):
    return _online(backend, OnlineImageResourceManager, OnlineGaussianGLRT(backend), 1, (1, 1))


@case("tiling.online_cpu.gaussian.s1_2x2")
def _(backend):
    return _online(backend, OnlineImageResourceManager, OnlineGaussianGLRT(backend), 1, (2, 2))


@case("tiling.online_cpu.gaussian.s2_2x2_T3")
def _(backend):
    return _online(backend, OnlineImageResourceManager, OnlineGaussianGLRT(backend), 2, (2, 2), T=3)


@case("tiling.online_cpu.dcg.s2_2x1")
def _(backend):
    det = OnlineDCGDetector(backend, iter_max=6, tol=1e-6)
    return _online(backend, OnlineImageResourceManager, det, 2, (2, 1), T=3)


@case("tiling.online_cpu.kronecker.s2_2x2")
def _(backend):
    det = OnlineKroneckerDetector(3, 1, backend, iter_max=5)
    return _online(backend, OnlineImageResourceManager, det, 2, (2, 2), T=3)


@case("tiling.online_gpu.gaussian.explicit_2x2")
def _(backend):
    return _online(backend, OnlineImageGPURessourceManager, OnlineGaussianGLRT(backend), 1, (2, 2),
                   extra={"vram": 64.0})


@case("tiling.online_gpu.gaussian.auto_vram_s2")
def _(backend):
    return _online(backend, OnlineImageGPURessourceManager, OnlineGaussianGLRT(backend), 2, "auto",
                   extra={"vram": 0.05})


@case("tiling.online_gpu.dcg.explicit_2x2_s2")
def _(backend):
    det = OnlineDCGDetector(backend, iter_max=6, tol=1e-6)
    return _online(backend, OnlineImageGPURessourceManager, det, 2, (2, 2), extra={"vram": 64.0}, T=3)


@case("tiling.online_gpu.kronecker.auto_vram")
def _(backend):
    det = OnlineKroneckerDetector(3, 1, backend, iter_max=5)
    return _online(backend, OnlineImageGPURessourceManager, det, 2, "auto", extra={"vram": 0.08}, T=3)
