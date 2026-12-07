#!/usr/bin/env python
"""MC PD vs (theta1, theta2) angle map for sonar two-array detectors.

Sweeps over a 2-D grid of steering angles at a fixed SNR (--snr-db) and
fixed nominal PFA.  Threshold is calibrated from H0 trials with the
nominal steering direction.  Produces one PD heatmap per detector.

The angle grid is symmetric and covers both arrays simultaneously.

Backend selection:
  numpy     → multiprocessing.Pool for H0 (trial chunks) and H1 (angle grid cells)
  all other → chunked batched path on device
"""

from __future__ import annotations

import logging
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rich.progress import BarColumn, Progress as RichProgress, TextColumn, TimeElapsedColumn

from hdrlib.core.backend import get_data_on_device
from hdrlib.core.estimation import SCMEstimator
from hdrlib.core.mc import (
    Progress,
    MCResultExporter,
    chunk_trial_ranges,
    make_mc_parser,
    maybe_empty_cache,
    timed_run,
)
from hdrlib.sonar import detectors as det
from hdrlib.sonar import estimation as est
from hdrlib.sonar import mc as smc
from hdrlib.sonar import simulation as sim

logger = logging.getLogger(__name__)

_CHUNK = 200


# ---------------------------------------------------------------------------
# Detector registry
# ---------------------------------------------------------------------------

# Known-covariance detectors only by default: the map measures the angular
# selectivity of each test, and the adaptive variants (a 2m x 2m Tyler fixed
# point per trial and per cell) would multiply the cost by ~100 for a question
# the figure does not ask.
DEFAULT_DETECTORS = ("SA-1", "SA-2", "M-NMF-G", "M-NMF-R")

_FACTORIES = {
    "SA-1":    lambda m, M, P, b: det.NMFSingleArray(m, M, P, array_idx=0, backend_name=b),
    "SA-2":    lambda m, M, P, b: det.NMFSingleArray(m, M, P, array_idx=1, backend_name=b),
    "M-NMF-G": lambda m, M, P, b: det.MNMFGlrt(m, M, P, b),
    "M-NMF-R": lambda m, M, P, b: det.MNMFRao(m, M, P, b),
    "M-NMF-I": lambda m, M, P, b: det.MNMFIndependent(m, M, P, b),
    "MIMO-MF": lambda m, M, P, b: det.MimoMatchedFilter(m, M, P, b),
    "M-ANMF-G-TYL": lambda m, M, P, b: det.AdaptiveSonarDetector(
        det.MNMFGlrt(m, M, P, b), est.TwoArrayTylerEstimator(m, backend_name=b)),
    "M-ANMF-R-TYL": lambda m, M, P, b: det.AdaptiveSonarDetector(
        det.MNMFRao(m, M, P, b), est.TwoArrayTylerEstimator(m, backend_name=b)),
    "M-ANMF-G-SCM": lambda m, M, P, b: det.AdaptiveSonarDetector(
        det.MNMFGlrt(m, M, P, b), SCMEstimator(backend_name=b)),
}


def _build_detectors(m, M, P_nominal, backend_name="numpy", names=DEFAULT_DETECTORS):
    """Detectors steered to P_nominal -- never to the true direction of the cell."""
    return {name: _FACTORIES[name](m, M, P_nominal, backend_name) for name in names}


def _cell_seeds(seed, i, j, n_ang, c):
    """Primary and secondary seeds of chunk c in cell (i, j), disjoint across cells.

    The former scheme (seed + c + i*1e5 + j*1e3, secondary at +1e4) handed the
    secondary data of cell (i, j) to cell (i, j+10) as its primary data.
    """
    base = seed + 1_000_000 * (i * n_ang + j) + c
    return base, base + 500_000


# ---------------------------------------------------------------------------
# Pool worker: H0 trial chunk
# ---------------------------------------------------------------------------

def _worker_h0(args):
    chunk_seed, n, m, K, M, P_nominal, tau_shape, tau_scale, names = args
    dets = _build_detectors(m, M, P_nominal, "numpy", names)
    x    = sim.generate_sonar_data_h0(n, m, M, tau_shape, tau_scale, seed=chunk_seed)
    xsec = sim.generate_secondary_data(n, K, m, M, tau_shape, tau_scale, seed=chunk_seed + 10000)
    return smc.run_detectors(x, dets, X_secondary=xsec)


def _run_pool_h0(n_trials, chunk_size, m, K, M, P_nominal, tau_shape, tau_scale, seed, n_workers,
                 names=DEFAULT_DETECTORS):
    # One task per worker — chunk_size is for GPU batching only.
    n_w = n_workers or os.cpu_count() or 1
    worker_chunk = math.ceil(n_trials / n_w)
    c_starts, chunk, n_chunks = chunk_trial_ranges(n_trials, worker_chunk)
    worker_args = [
        (seed + c, min(chunk, n_trials - c), m, K, M, P_nominal, tau_shape, tau_scale, names)
        for c in c_starts
    ]
    all_stats: list[dict] = []

    logger.info(f"H0: {n_trials} trials via Pool ({n_chunks} workers, ≤{chunk} trials each)...")
    with RichProgress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} workers"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task("[cyan]H0 trials (Pool)...", total=n_chunks)
        with Pool(processes=n_workers) as pool:
            for result in pool.imap_unordered(_worker_h0, worker_args):
                all_stats.append(result)
                progress.advance(task)

    return {name: np.concatenate([d[name] for d in all_stats]) for name in all_stats[0]}


# ---------------------------------------------------------------------------
# Pool worker: H1 angle — one (theta1, theta2) cell per worker
# ---------------------------------------------------------------------------

def _worker_angle(args):
    i, j, n_ang, th1, th2, alpha_fixed, n_trials, chunk_size, m, K, M, P_nominal, \
        tau_shape, tau_scale, seed, thresholds = args
    P_ij = sim.make_steering_matrix(m, float(th1), float(th2))
    dets = _build_detectors(m, M, P_nominal, "numpy", tuple(thresholds))
    h1_stats: dict[str, list] = {name: [] for name in dets}
    c_starts, chunk, _ = chunk_trial_ranges(n_trials, chunk_size)
    for c in c_starts:
        n = min(chunk, n_trials - c)
        s_x, s_sec = _cell_seeds(seed, i, j, n_ang, c)
        x    = sim.generate_sonar_data_h1(n, m, M, P_ij, alpha_fixed, tau_shape, tau_scale,
                                           seed=s_x)
        xsec = sim.generate_secondary_data(n, K, m, M, tau_shape, tau_scale, seed=s_sec)
        cs = smc.run_detectors(x, dets, X_secondary=xsec)
        for name, s in cs.items():
            h1_stats[name].append(s)
    h1_stats = {name: np.concatenate(v) for name, v in h1_stats.items()}
    return i, j, {name: smc.empirical_pd(h1_stats[name], thresholds[name]) for name in dets}


def _run_pool_angles(theta_grid, alpha_fixed, n_trials, chunk_size, m, K, M, P_nominal,
                     tau_shape, tau_scale, seed, thresholds, n_workers,
                     storage_path=None):
    n_ang = len(theta_grid)
    n_tasks = n_ang * n_ang
    worker_args = [
        (i, j, n_ang, theta_grid[i], theta_grid[j], alpha_fixed, n_trials, chunk_size,
         m, K, M, P_nominal, tau_shape, tau_scale, seed, thresholds)
        for i in range(n_ang) for j in range(n_ang)
    ]
    det_names = list(thresholds.keys())
    pd_maps = {name: np.zeros((n_ang, n_ang)) for name in det_names}

    logger.info(f"H1 angle grid: {n_ang}×{n_ang}={n_tasks} cells via Pool...")
    with Progress(storage_path, n_tasks,
                  description="Angle grid (Pool)", unit="cells") as progress:
        with Pool(processes=n_workers) as pool:
            for i, j, pd_dict in pool.imap_unordered(_worker_angle, worker_args):
                for name, pd_val in pd_dict.items():
                    pd_maps[name][i, j] = pd_val
                progress.step()

    return pd_maps


# ---------------------------------------------------------------------------
# Batched path (non-numpy backends)
# ---------------------------------------------------------------------------

def _run_batched_h0(n_trials, chunk_size, backend, m, K, M, P_nominal, tau_shape, tau_scale, seed,
                    names=DEFAULT_DETECTORS):
    dets = _build_detectors(m, M, P_nominal, backend, names)
    c_starts, chunk, n_chunks = chunk_trial_ranges(n_trials, chunk_size)
    all_stats: dict[str, list] = {name: [] for name in dets}

    logger.info(f"H0: {n_trials} trials on {backend} ({n_chunks} chunks of ≤{chunk})...")
    with RichProgress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} chunks"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task(f"[cyan]H0 batched ({backend})...", total=n_chunks)
        for c in c_starts:
            n = min(chunk, n_trials - c)
            x    = sim.generate_sonar_data_h0(n, m, M, tau_shape, tau_scale, seed=seed + c)
            xsec = sim.generate_secondary_data(n, K, m, M, tau_shape, tau_scale, seed=seed + c + 10000)
            cs = smc.run_detectors(get_data_on_device(x, backend), dets,
                                   X_secondary=get_data_on_device(xsec, backend))
            for name, s in cs.items():
                all_stats[name].append(s)
            maybe_empty_cache(backend)
            progress.advance(task)

    return {name: np.concatenate(v) for name, v in all_stats.items()}


def _run_batched_angles(theta_grid, alpha_fixed, n_trials, chunk_size, backend,
                        m, K, M, P_nominal, tau_shape, tau_scale, seed, thresholds):
    n_ang = len(theta_grid)
    det_names = list(thresholds.keys())
    pd_maps = {name: np.zeros((n_ang, n_ang)) for name in det_names}
    c_starts, chunk, _ = chunk_trial_ranges(n_trials, chunk_size)
    # Steered to the nominal direction once for all cells. Building them with
    # P_ij, as before, matched every detector to the true direction: a flat map.
    dets = _build_detectors(m, M, P_nominal, backend, tuple(det_names))

    logger.info(f"H1 angle grid: {n_ang}×{n_ang} cells on {backend}...")
    with RichProgress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} cells"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task(f"[green]Angle grid ({backend})...", total=n_ang * n_ang)
        for i, th1 in enumerate(theta_grid):
            for j, th2 in enumerate(theta_grid):
                P_ij = sim.make_steering_matrix(m, float(th1), float(th2))
                h1_stats: dict[str, list] = {name: [] for name in dets}
                for c in c_starts:
                    n = min(chunk, n_trials - c)
                    s_x, s_sec = _cell_seeds(seed, i, j, n_ang, c)
                    x    = sim.generate_sonar_data_h1(n, m, M, P_ij, alpha_fixed, tau_shape, tau_scale,
                                                       seed=s_x)
                    xsec = sim.generate_secondary_data(n, K, m, M, tau_shape, tau_scale, seed=s_sec)
                    cs = smc.run_detectors(get_data_on_device(x, backend), dets,
                                           X_secondary=get_data_on_device(xsec, backend))
                    for name, s in cs.items():
                        h1_stats[name].append(s)
                    maybe_empty_cache(backend)
                for name in det_names:
                    s_h1 = np.concatenate(h1_stats[name])
                    pd_maps[name][i, j] = smc.empirical_pd(s_h1, thresholds[name])
                progress.advance(task)

    return pd_maps


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = make_mc_parser(__doc__)
    smc.add_mc_args(parser)
    smc.add_angle_args(parser)
    parser.add_argument("--n-trials-h0", type=int, default=1000,
        help="Trials for H0 threshold calibration (default 1000).")
    parser.add_argument("--chunk-size", type=int, default=_CHUNK,
        help=f"Trials per worker chunk (numpy/Pool) or per GPU memory batch (non-numpy). "
             f"Default {_CHUNK}.")
    parser.add_argument("--detectors", default=",".join(DEFAULT_DETECTORS),
        help=f"Comma-separated detectors among {sorted(_FACTORIES)} "
             f"(default {','.join(DEFAULT_DETECTORS)}).")
    args = parser.parse_args()
    names = tuple(d.strip() for d in args.detectors.split(",") if d.strip())
    unknown = [d for d in names if d not in _FACTORIES]
    if unknown:
        parser.error(f"unknown detectors {unknown}; choose among {sorted(_FACTORIES)}")

    if args.debug:
        smc.apply_debug(args, logger, n_trials_h0=200, n_trials=200, n_theta=7)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    m = args.m
    K = smc.resolve_K(args)
    tau_shape, tau_scale = smc.clutter_params(args)

    logger.info(f"Sonar PD-vs-angle: m={m}, K={K}, clutter={args.clutter}, "
                f"snr={args.snr_db} dB, n_angles={args.n_theta}×{args.n_theta}, "
                f"n_trials={args.n_trials}, backend={args.backend}")

    M = sim.make_sonar_covariance(m, args.beta, args.rho1, args.rho2)
    P_nominal = sim.make_steering_matrix(m, args.theta1, args.theta2)

    # Calibrate thresholds from H0 (nominal steering, no signal)
    logger.info("Calibrating thresholds from H0...")
    stats_h0, t_h0 = timed_run(
        args,
        lambda: _run_pool_h0(args.n_trials_h0, args.chunk_size, m, K, M, P_nominal,
                             tau_shape, tau_scale, args.seed, args.n_workers, names),
        lambda: _run_batched_h0(args.n_trials_h0, args.chunk_size, args.backend, m, K, M, P_nominal,
                                tau_shape, tau_scale, args.seed, names),
    )
    thresholds = {name: smc.threshold_at_pfa(stats_h0[name], args.pfa) for name in stats_h0}
    logger.info(f"Thresholds: { {k: f'{v:.4f}' for k, v in thresholds.items()} }")

    # Signal amplitude for fixed SNR
    _, alphas = sim.snr_alpha_sweep(m, M, P_nominal,
                                    snr_min_db=args.snr_db, snr_max_db=args.snr_db, n_snr=1)
    alpha_fixed = float(alphas[0])
    logger.info(f"Alpha for SNR={args.snr_db} dB: {alpha_fixed:.6f}")

    theta_grid = np.linspace(args.theta_min, args.theta_max, args.n_theta)

    # H1 angle grid
    pd_maps, t_h1 = timed_run(
        args,
        lambda: _run_pool_angles(theta_grid, alpha_fixed, args.n_trials, args.chunk_size,
                                 m, K, M, P_nominal, tau_shape, tau_scale,
                                 args.seed + 10**9, thresholds, args.n_workers,
                                 args.export_path),
        lambda: _run_batched_angles(theta_grid, alpha_fixed, args.n_trials, args.chunk_size,
                                    args.backend, m, K, M, P_nominal, tau_shape, tau_scale,
                                    args.seed + 10**9, thresholds),
    )

    elapsed = t_h0 + t_h1
    logger.info(f"Done in {elapsed:.1f}s (H0: {t_h0:.1f}s, H1: {t_h1:.1f}s)")

    detector_names = list(pd_maps.keys())
    export_stats = {
        "theta_grid":     theta_grid,
        "detector_names": np.array(detector_names),
        "snr_db":         np.array([args.snr_db]),
    }
    for name in detector_names:
        export_stats[f"pd_map_{name}"] = pd_maps[name]

    clutter_tag = args.clutter if args.clutter == "gaussian" else f"k_nu{args.nu}"
    stem_tag = f"m{m}_K{K}_{clutter_tag}_snr{args.snr_db:.0f}dB_n{args.n_trials}"

    exporter = MCResultExporter(args, Path(args.export_path), stem_tag,
                                plot_template=smc._MC_PD_ANGLE_TEMPLATE)
    title = (f"PD angle map — sonar (m={m}, K={K}, {args.clutter}, SNR={args.snr_db} dB)")
    exporter.save(export_stats, "sonar_pd_angle", elapsed, title)


if __name__ == "__main__":
    main()
