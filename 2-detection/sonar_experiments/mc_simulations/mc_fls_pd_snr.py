#!/usr/bin/env python
"""MC detection probability vs SNR, multi-ping forward-looking sonar (JOE26).

Compares, at a fixed nominal PFA and for several numbers N of secondary data:

  NMF-P5       multi-ping NMF, Sigma known (reference)
  ANMF-P5-KT   multi-ping ANMF, Kronecker + Toeplitz Tyler estimator
  ANMF-P5-TYL  multi-ping ANMF, unstructured Tyler (needs N >= mP)
  ANMF-P1-TYL  single-ping ANMF on ping 1, Tyler (needs N >= m)

A detector whose estimator is not defined at a given N is skipped there and
stored as NaN: that absence is the point of the small-N panel.

Common random numbers: every H1 trial draws one set of secondary data, one
estimate and one clutter vector, and evaluates the statistic for the whole SNR
grid (hdrlib.sonar.fls.anmf_snr_sweep). The H1 cost is n_trials_h1 estimates,
not n_trials_h1 x n_snr, and the curves carry no point-to-point jitter.

numpy backend only (multiprocessing.Pool over trial chunks).
"""

from __future__ import annotations

import logging
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from hdrlib.core.estimation import TylerEstimator
from hdrlib.core.mc import MCResultExporter, Progress, add_mc_base_args, make_mc_parser
from hdrlib.sonar import fls
from hdrlib.sonar import mc as smc

logger = logging.getLogger(__name__)

DETECTORS = ("NMF-P5", "ANMF-P5-KT", "ANMF-P5-TYL", "ANMF-P1-TYL")
_TASK_TRIALS = 40     # trials per Pool task (load balancing)


def _defined(name: str, N: int, m: int, P: int) -> bool:
    if name == "ANMF-P5-TYL":
        return N >= m * P
    if name == "ANMF-P1-TYL":
        return N >= m
    return True


def _seed(*key) -> int:
    """Independent stream per (seed, N, phase, task, role)."""
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0])


# ---------------------------------------------------------------------------
# Pool worker: one chunk of trials, all detectors, whole SNR grid
# ---------------------------------------------------------------------------

def _worker(task):
    (seed, N, phase, idx, n, cfg, alphas) = task
    m, P = cfg["m"], cfg["P"]
    A, B = fls.make_fls_covariance(m, P, cfg["rho_a"], cfg["rho_b"],
                                   b_phase_sign=cfg["b_phase_sign"])
    s = fls.fls_steering(m, P, cfg["theta"], cfg["d_over_lambda"])
    s1 = s[:m]
    Si_true = fls.kron_inverse(A, B)
    tyl = TylerEstimator(normalization="trace", tol=cfg["tol"], iter_max=cfg["iter_max"])
    ph = 0 if phase == "h0" else 1

    out = {name: [] for name in DETECTORS if _defined(name, N, m, P)}
    bs = cfg["batch"]
    for b0 in range(0, n, bs):
        nb = min(bs, n - b0)
        Xs = fls.generate_fls_clutter((nb, N), A, B, cfg["tau_shape"], cfg["tau_scale"],
                                      seed=_seed(seed, N, ph, idx, b0, 0))
        z = fls.generate_fls_clutter((nb,), A, B, cfg["tau_shape"], cfg["tau_scale"],
                                     seed=_seed(seed, N, ph, idx, b0, 1))
        out["NMF-P5"].append(fls.anmf_snr_sweep(Si_true, s, z, alphas))
        Ah, Bh = fls.kronecker_toeplitz_tyler(Xs, m, P, tol=cfg["tol"],
                                              iter_max=cfg["iter_max"],
                                              inner_iter=cfg["inner_iter"])
        out["ANMF-P5-KT"].append(fls.anmf_snr_sweep(fls.kron_inverse(Ah, Bh), s, z, alphas))
        if "ANMF-P5-TYL" in out:
            Si = np.linalg.inv(tyl.compute(Xs))
            out["ANMF-P5-TYL"].append(fls.anmf_snr_sweep(Si, s, z, alphas))
        if "ANMF-P1-TYL" in out:
            Si1 = np.linalg.inv(tyl.compute(Xs[..., :m]))
            out["ANMF-P1-TYL"].append(fls.anmf_snr_sweep(Si1, s1, z[:, :m], alphas))
    return N, phase, {k: np.concatenate(v) for k, v in out.items()}


def _tasks(seed, N, phase, n_trials, cfg, alphas):
    return [(seed, N, phase, i, min(_TASK_TRIALS, n_trials - c), cfg, alphas)
            for i, c in enumerate(range(0, n_trials, _TASK_TRIALS))]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = make_mc_parser(__doc__)
    add_mc_base_args(parser)
    g = parser.add_argument_group("FLS model (JOE26 Sec. V.A)")
    g.add_argument("--m", type=int, default=64, help="Sensors per ping (default 64).")
    g.add_argument("--P", type=int, default=5, help="Number of pings (default 5).")
    g.add_argument("--rho-a", type=float, default=0.1, help="Ping-to-ping correlation (0.1).")
    g.add_argument("--rho-b", type=float, default=0.6, help="Sensor correlation modulus (0.6).")
    g.add_argument("--b-phase-sign", type=int, default=-1, choices=(1, -1),
        help="Hermitian reading of B (see hdrlib.sonar.fls). Default -1, "
             "the one that reproduces JOE26.")
    g.add_argument("--theta", type=float, default=28.9, help="Target direction, deg (28.9).")
    g.add_argument("--d-over-lambda", type=float, default=0.55, help="Spacing (0.55, SEAPIX).")
    g.add_argument("--n-secondary", type=int, nargs="+", default=[128, 640],
        help="Numbers N of secondary data, one panel each (default 128 640).")
    g2 = parser.add_argument_group("clutter model")
    g2.add_argument("--gaussian", dest="clutter", action="store_const", const="gaussian",
        default="k", help="Gaussian clutter.")
    g2.add_argument("--k-dist", dest="clutter", action="store_const", const="k",
        help="K-distributed clutter (default, as in JOE26).")
    g2.add_argument("--nu", type=float, default=0.5, help="K shape parameter (0.5).")
    g3 = parser.add_argument_group("SNR sweep and Monte Carlo")
    g3.add_argument("--snr-min", type=float, default=-40.0)
    g3.add_argument("--snr-max", type=float, default=0.0)
    g3.add_argument("--n-snr", type=int, default=41)
    g3.add_argument("--pfa", type=float, default=1e-2)
    g3.add_argument("--n-trials-h0", type=int, default=10000)
    g3.add_argument("--n-trials-h1", type=int, default=2000)
    g3.add_argument("--batch", type=int, default=1,
        help="Trials stacked per estimate call (default 1: a batch waits for its slowest trial).")
    g3.add_argument("--tol", type=float, default=1e-4,
        help="Estimator tolerance (default 1e-4: the estimate is then within 1e-3 of the\n"
             "converged one, 20x below its error to the truth; the H0 quantile moves by 2e-4).")
    g3.add_argument("--iter-max", type=int, default=100, help="Estimator iterations.")
    g3.add_argument("--inner-iter", type=int, default=5, help="KT inner steps per block.")
    parser.add_argument("--debug", action="store_true",
        help="Pipeline check in a minute: fewer trials and SNR points, NOT a result.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.debug:
        smc.apply_debug(args, logger, n_trials_h0=400, n_trials_h1=200, n_snr=11)
    if args.backend != "numpy":
        parser.error("mc_fls_pd_snr runs on the numpy backend only (Pool over trials).")

    m, P = args.m, args.P
    tau_shape, tau_scale = smc.clutter_params(args)
    cfg = dict(m=m, P=P, rho_a=args.rho_a, rho_b=args.rho_b, b_phase_sign=args.b_phase_sign,
               theta=args.theta, d_over_lambda=args.d_over_lambda, tau_shape=tau_shape,
               tau_scale=tau_scale, tol=args.tol, iter_max=args.iter_max,
               inner_iter=args.inner_iter, batch=args.batch)
    A, B = fls.make_fls_covariance(m, P, args.rho_a, args.rho_b, b_phase_sign=args.b_phase_sign)
    snr_db = np.linspace(args.snr_min, args.snr_max, args.n_snr)
    alphas = fls.snr_to_alpha(snr_db, A, B)
    Ns = sorted(args.n_secondary)
    logger.info(f"FLS PD-vs-SNR: m={m}, P={P}, N={Ns}, clutter={args.clutter} (nu={args.nu}), "
                f"pfa={args.pfa}, n_h0={args.n_trials_h0}, n_h1={args.n_trials_h1}, "
                f"n_snr={args.n_snr}, B sign={args.b_phase_sign}")

    tasks = []
    for N in Ns:
        tasks += _tasks(args.seed, N, "h0", args.n_trials_h0, cfg, np.zeros(1))
        tasks += _tasks(args.seed, N, "h1", args.n_trials_h1, cfg, alphas)
    # Large N first: the longest tasks start early, the pool drains evenly.
    tasks.sort(key=lambda t: -t[1])
    total = sum(t[4] for t in tasks)

    acc: dict = {(N, ph): {} for N in Ns for ph in ("h0", "h1")}
    t0 = time.perf_counter()
    with Progress(args.export_path, total, description="FLS trials", unit="trials") as progress:
        with Pool(processes=args.n_workers) as pool:
            for N, phase, stats in pool.imap_unordered(_worker, tasks):
                for k, v in stats.items():
                    acc[(N, phase)].setdefault(k, []).append(v)
                progress.step(len(next(iter(stats.values()))))
    elapsed = time.perf_counter() - t0
    logger.info(f"Done in {elapsed:.1f}s")

    export = {"snr_db": snr_db, "n_secondary": np.array(Ns),
              "detector_names": np.array(DETECTORS), "pfa": np.array(args.pfa)}
    for N in Ns:
        for name in DETECTORS:
            key = f"{name}_N{N}"
            if name not in acc[(N, "h0")]:
                export[f"pd_{key}"] = np.full(args.n_snr, np.nan)
                continue
            h0 = np.concatenate(acc[(N, "h0")][name])[:, 0]
            h1 = np.concatenate(acc[(N, "h1")][name])
            thr = smc.threshold_at_pfa(h0, args.pfa)
            export[f"h0_{key}"] = h0
            export[f"thr_{key}"] = np.array(thr)
            export[f"pd_{key}"] = np.mean(h1 > thr, axis=0)
            i = np.searchsorted(export[f"pd_{key}"], 0.8)
            logger.info(f"N={N:4d} {name:12s} PD(max)={export[f'pd_{key}'].max():.3f}"
                        + (f"  SNR@0.8≈{snr_db[i]:.1f} dB" if i < args.n_snr else ""))

    clutter_tag = args.clutter if args.clutter == "gaussian" else f"k_nu{args.nu}"
    stem_tag = f"m{m}_P{P}_{clutter_tag}_pfa{args.pfa:g}_n{args.n_trials_h1}"
    exporter = MCResultExporter(args, Path(args.export_path), stem_tag,
                                plot_template=smc._MC_FLS_PD_SNR_TEMPLATE)
    title = f"PD vs SNR — FLS multi-pings (m={m}, P={P}, {args.clutter}, PFA={args.pfa:g})"
    exporter.save(export, "sonar_fls_pd_snr", elapsed, title)


if __name__ == "__main__":
    main()
