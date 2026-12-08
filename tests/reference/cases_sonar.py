"""Reference cases for ``hdrlib.sonar``: detectors, 2TYL, simulation, MC helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hdrlib.core.estimation import SCMEstimator
from hdrlib.sonar import detectors as det
from hdrlib.sonar import estimation as est
from hdrlib.sonar import mc as smc
from hdrlib.sonar import simulation as sim
from tests.reference.harness import case, put


def _setup(m, th1=30.0, th2=45.0):
    return sim.make_sonar_covariance(m), sim.make_steering_matrix(m, th1, th2)


def _data(m, M, P, n=24, K=None, nu=None, alpha=0.8, seed=0):
    ts, tc = (1.0, 1.0) if nu is None else (nu, 1.0 / nu)
    X0 = sim.generate_sonar_data_h0(n, m, M, ts, tc, seed=seed)
    X1 = sim.generate_sonar_data_h1(n, m, M, P, alpha, ts, tc, seed=seed + 1)
    Xs = None if K is None else sim.generate_secondary_data(n, K, m, M, ts, tc, seed=seed + 2)
    return X0, X1, Xs


# -- simulation ---------------------------------------------------------------


@case("sonar.simulation.covariance")
def _(backend):
    return {
        "m4": sim.make_sonar_covariance(4),
        "m8": sim.make_sonar_covariance(8),
        "m8_params": sim.make_sonar_covariance(8, beta=1.0, rho1=0.2, rho2=0.7),
        "m8_zero_cross": sim.make_sonar_covariance(8, zero_cross_blocks=True),
    }


@case("sonar.simulation.covariance_odd_m", backends=("numpy",))
def _(backend):
    # Odd m: the two arrays get different sensor counts (see report).
    return {"m7": sim.make_sonar_covariance(7)}


@case("sonar.simulation.positions_steering")
def _(backend):
    x1, x2 = sim.sensor_positions(8)
    return {
        "x1": x1, "x2": x2,
        "P_30_45": sim.make_steering_matrix(8, 30.0, 45.0),
        "P_0_0": sim.make_steering_matrix(4, 0.0, 0.0),
        "P_m5_60_dl05": sim.make_steering_matrix(6, -5.0, 60.0, d_over_lambda=0.5),
    }


@case("sonar.simulation.data_h0")
def _(backend):
    m = 8
    M, _ = _setup(m)
    return {
        "gauss": sim.generate_sonar_data_h0(20, m, M, seed=3),
        "gauss_seed4": sim.generate_sonar_data_h0(20, m, M, seed=4),
        "k_nu05": sim.generate_sonar_data_h0(20, m, M, 0.5, 2.0, seed=3),
        "k_nu3": sim.generate_sonar_data_h0(20, m, M, 3.0, 1.0 / 3.0, seed=5),
    }


@case("sonar.simulation.data_h1")
def _(backend):
    m = 8
    M, P = _setup(m)
    return {
        "gauss": sim.generate_sonar_data_h1(20, m, M, P, 0.5, seed=1),
        "k_nu05": sim.generate_sonar_data_h1(20, m, M, P, 1.5, 0.5, 2.0, seed=2),
    }


@case("sonar.simulation.secondary")
def _(backend):
    m = 4
    M, _ = _setup(m)
    return {
        "gauss": sim.generate_secondary_data(5, 12, m, M, seed=100),
        "k_nu05": sim.generate_secondary_data(5, 12, m, M, 0.5, 2.0, seed=101),
    }


@case("sonar.simulation.snr_alpha_sweep")
def _(backend):
    out = {}
    for m in (4, 8):
        M, P = _setup(m)
        snr, alphas = sim.snr_alpha_sweep(m, M, P, -20.0, 0.0, 9)
        out[f"m{m}"] = {"snr": snr, "alphas": alphas}
    M, P = _setup(8)
    snr, alphas = sim.snr_alpha_sweep(8, M, P)
    out["default"] = {"snr": snr, "alphas": alphas}
    return out


# -- detectors ----------------------------------------------------------------


def _known(cls, m, M, P, backend, **kw):
    return cls(m, M, P, backend_name=backend, **kw)


def _known_case(cls, name, **kw):
    @case(f"sonar.detectors.{name}")
    def _(backend):
        out = {}
        for m, th in ((4, (30.0, 45.0)), (8, (0.0, 20.0)), (8, (-10.0, 60.0))):
            M, P = _setup(m, *th)
            X0, X1, _s = _data(m, M, P, seed=10 + m)
            d = _known(cls, m, M, P, backend, **kw)
            tag = f"m{m}_{int(th[0])}_{int(th[1])}"
            out[f"{tag}/h0"] = d.compute(put(X0, backend))
            out[f"{tag}/h1"] = d.compute(put(X1, backend))
        # heavy-tailed clutter
        M, P = _setup(8)
        X0, X1, _s = _data(8, M, P, nu=0.5, seed=40)
        d = _known(cls, 8, M, P, backend, **kw)
        out["k/h0"] = d.compute(put(X0, backend))
        out["k/h1"] = d.compute(put(X1, backend))
        # single snapshot (no batch axis)
        out["single"] = d.compute(put(X1[0], backend))
        return out


_known_case(det.MNMFGlrt, "mnmf_glrt")
_known_case(det.MNMFRao, "mnmf_rao")
_known_case(det.MNMFIndependent, "mnmf_independent")
_known_case(det.NMFSingleArray, "nmf_single_array.array1", array_idx=0)
_known_case(det.NMFSingleArray, "nmf_single_array.array2", array_idx=1)
_known_case(det.MimoMatchedFilter, "mimo_matched_filter")


@case("sonar.detectors.nmf_single_array.bad_index", backends=("numpy",))
def _(backend):
    M, P = _setup(4)
    try:
        det.NMFSingleArray(4, M, P, array_idx=2, backend_name=backend)
    except ValueError as e:
        return {"msg_len": len(str(e))}
    return {"no_raise": 1}


@case("sonar.detectors.m_override")
def _(backend):
    m = 6
    M, P = _setup(m)
    X0, X1, Xs = _data(m, M, P, n=12, K=24, seed=60)
    # a batched covariance estimate, one per trial
    Mh = SCMEstimator(backend_name=backend).compute(put(Xs, backend))
    out = {"Mh": Mh}
    for name, cls, kw in (
        ("glrt", det.MNMFGlrt, {}),
        ("rao", det.MNMFRao, {}),
        ("indep", det.MNMFIndependent, {}),
        ("sa1", det.NMFSingleArray, {"array_idx": 0}),
        ("sa2", det.NMFSingleArray, {"array_idx": 1}),
        ("mf", det.MimoMatchedFilter, {}),
    ):
        d = cls(m, M, P, backend_name=backend, **kw)
        out[name] = d.compute(put(X1, backend), M_override=Mh)
    return out


def _adaptive_dets(m, M, P, backend, estimator):
    return {
        "glrt": det.AdaptiveSonarDetector(det.MNMFGlrt(m, M, P, backend_name=backend), estimator),
        "rao": det.AdaptiveSonarDetector(det.MNMFRao(m, M, P, backend_name=backend), estimator),
        "indep": det.AdaptiveSonarDetector(det.MNMFIndependent(m, M, P, backend_name=backend), estimator),
        "sa1": det.AdaptiveSonarDetector(det.NMFSingleArray(m, M, P, 0, backend_name=backend), estimator),
        "mf": det.AdaptiveSonarDetector(det.MimoMatchedFilter(m, M, P, backend_name=backend), estimator),
    }


@case("sonar.detectors.adaptive_scm")
def _(backend):
    m = 6
    M, P = _setup(m)
    X0, X1, Xs = _data(m, M, P, n=16, K=4 * m, seed=70)
    ds = _adaptive_dets(m, M, P, backend, SCMEstimator(backend_name=backend))
    out = {}
    for name, d in ds.items():
        out[f"{name}/h0"] = d.compute(put(X0, backend), X_secondary=put(Xs, backend))
        out[f"{name}/h1"] = d.compute(put(X1, backend), X_secondary=put(Xs, backend))
    return out


@case("sonar.detectors.adaptive_tyler")
def _(backend):
    m = 6
    M, P = _setup(m)
    X0, X1, Xs = _data(m, M, P, n=16, K=4 * m, nu=0.5, seed=80)
    tyl = est.TwoArrayTylerEstimator(m, tol=0.0, iter_max=15, backend_name=backend)
    ds = _adaptive_dets(m, M, P, backend, tyl)
    out = {}
    for name, d in ds.items():
        out[f"{name}/h0"] = d.compute(put(X0, backend), X_secondary=put(Xs, backend))
        out[f"{name}/h1"] = d.compute(put(X1, backend), X_secondary=put(Xs, backend))
    return out


@case("sonar.detectors.adaptive_no_secondary", backends=("numpy",))
def _(backend):
    m = 4
    M, P = _setup(m)
    X0, _x1, _xs = _data(m, M, P, n=4)
    d = det.AdaptiveSonarDetector(det.MNMFGlrt(m, M, P, backend_name=backend),
                                  SCMEstimator(backend_name=backend))
    try:
        d.compute(X0)
    except ValueError as e:
        return {"msg_len": len(str(e))}
    return {"no_raise": 1}


# -- estimation ---------------------------------------------------------------


@case("sonar.estimation.two_array_tyler")
def _(backend):
    out = {}
    for m, K, nu in ((4, 16, None), (6, 24, 0.5)):
        M, P = _setup(m)
        _a, _b, Xs = _data(m, M, P, n=5, K=K, nu=nu, seed=90 + m)
        X = put(Xs, backend)
        out[f"m{m}/iter3"] = est.two_array_tyler(X, m, tol=0.0, iter_max=3, backend_name=backend)
        out[f"m{m}/iter20"] = est.two_array_tyler(X, m, tol=0.0, iter_max=20, backend_name=backend)
        out[f"m{m}/tol"] = est.two_array_tyler(X, m, tol=1e-6, iter_max=60, backend_name=backend)
    # unbatched input
    M, P = _setup(4)
    _a, _b, Xs = _data(4, M, P, n=2, K=16, seed=95)
    out["unbatched"] = est.two_array_tyler(put(Xs[0], backend), 4, tol=0.0, iter_max=10,
                                           backend_name=backend)
    return out


@case("sonar.estimation.two_array_tyler.history")
def _(backend):
    m = 4
    M, P = _setup(m)
    _a, _b, Xs = _data(m, M, P, n=4, K=16, nu=1.0, seed=96)
    Mh, hist = est.two_array_tyler(put(Xs, backend), m, tol=0.0, iter_max=12,
                                   backend_name=backend, return_history=True)
    Mh2, hist2 = est.two_array_tyler(put(Xs, backend), m, tol=1e-3, iter_max=40,
                                     backend_name=backend, return_history=True)
    return {"M": Mh, "history": hist, "M_tol": Mh2, "history_tol": hist2}


@case("sonar.estimation.tyler_estimator")
def _(backend):
    m = 6
    M, P = _setup(m)
    _a, _b, Xs = _data(m, M, P, n=6, K=24, nu=0.5, seed=97)
    e = est.TwoArrayTylerEstimator(m, tol=0.0, iter_max=10, backend_name=backend)
    e2 = est.TwoArrayTylerEstimator(m, backend_name=backend)
    return {"fixed": e.compute(put(Xs, backend)), "default": e2.compute(put(Xs, backend))}


# -- mc helpers ---------------------------------------------------------------


@case("sonar.mc.clutter_resolve")
def _(backend):
    g = SimpleNamespace(clutter="gaussian", nu=0.5, K_secondary=None, m=16)
    k = SimpleNamespace(clutter="k", nu=0.25, K_secondary=33, m=16)
    return {
        "gauss": np.array(smc.clutter_params(g)),
        "k": np.array(smc.clutter_params(k)),
        "K_default": smc.resolve_K(g),
        "K_given": smc.resolve_K(k),
    }


@case("sonar.mc.aggregation")
def _(backend):
    r = np.random.default_rng(5)
    h0 = r.standard_normal(200) ** 2
    h1s = [r.standard_normal(60) ** 2 + s for s in (0.0, 1.0, 3.0)]
    thr = np.linspace(0.0, 6.0, 7)
    thresholds, pfa = smc.aggregate_pfa_threshold(h0, n_thresh=25)
    return {
        "empirical_pfa": smc.empirical_pfa(h0, thr),
        "thr_01": smc.threshold_at_pfa(h0, 0.1),
        "thr_001": smc.threshold_at_pfa(h0, 0.01),
        "pd": smc.empirical_pd(h1s[2], smc.threshold_at_pfa(h0, 0.1)),
        "pd_snr": smc.aggregate_pd_snr(h0, h1s, 0.05),
        "agg_thresholds": thresholds,
        "agg_pfa": pfa,
    }


@case("sonar.mc.tyler_relative_deviations")
def _(backend):
    m = 4
    M, P = _setup(m)
    _a, _b, Xs = _data(m, M, P, n=4, K=16, nu=0.5, seed=98)
    X = put(Xs, backend)
    return {
        "batched": smc.tyler_relative_deviations(X, m, iter_max=15, backend_name=backend),
        "unbatched": smc.tyler_relative_deviations(put(Xs[0], backend), m, iter_max=15,
                                                   backend_name=backend),
        "tol": smc.tyler_relative_deviations(X, m, iter_max=30, tol=1e-3, backend_name=backend),
    }


@case("sonar.mc.run_detectors")
def _(backend):
    m = 6
    M, P = _setup(m)
    X0, X1, Xs = _data(m, M, P, n=16, K=24, seed=99)
    tyl = est.TwoArrayTylerEstimator(m, tol=0.0, iter_max=10, backend_name=backend)
    dets = {
        "M-NMF-G": det.MNMFGlrt(m, M, P, backend_name=backend),
        "M-NMF-R": det.MNMFRao(m, M, P, backend_name=backend),
        "M-NMF-I": det.MNMFIndependent(m, M, P, backend_name=backend),
        "SA-1": det.NMFSingleArray(m, M, P, 0, backend_name=backend),
        "MIMO-MF": det.MimoMatchedFilter(m, M, P, backend_name=backend),
        "Ada-G-SCM": det.AdaptiveSonarDetector(
            det.MNMFGlrt(m, M, P, backend_name=backend), SCMEstimator(backend_name=backend)),
        "Ada-R-TYL": det.AdaptiveSonarDetector(
            det.MNMFRao(m, M, P, backend_name=backend), tyl),
    }
    out = {
        "h0": smc.run_detectors(put(X0, backend), dets, X_secondary=put(Xs, backend)),
        "h1": smc.run_detectors(put(X1, backend), dets, X_secondary=put(Xs, backend)),
    }
    known = {k: v for k, v in dets.items() if not k.startswith("Ada")}
    out["known_only"] = smc.run_detectors(put(X1, backend), known)
    return out


@case("sonar.mc.run_detectors.missing_secondary", backends=("numpy",))
def _(backend):
    m = 4
    M, P = _setup(m)
    X0, _x1, _xs = _data(m, M, P, n=4)
    d = {"a": det.AdaptiveSonarDetector(det.MNMFGlrt(m, M, P, backend_name=backend),
                                        SCMEstimator(backend_name=backend))}
    try:
        smc.run_detectors(X0, d)
    except ValueError as e:
        return {"msg_len": len(str(e))}
    return {"no_raise": 1}
