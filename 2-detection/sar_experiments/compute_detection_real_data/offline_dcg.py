# Offline DCG (Deterministic Compound Gaussian) GLRT change detection on CPU or GPU.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import argparse
import logging
import matplotlib.pyplot as plt
from time import perf_counter

from hdrlib.sar.detectors import DeterministicCompoundGaussianGLRT
from utils import (
    add_common_args,
    setup_run,
    load_sits,
    DetectionMapExporter,
    plot_glrt_map,
)
from hdrlib.core.devices import (
    to_numpy,
    reset_peak_memory,
    peak_memory_bytes,
    oom_errors,
)
from hdrlib.core.tiling import TiledImageProcessor
from hdrlib.core.logging_config import setup_logging, log_arguments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Offline DCG GLRT change detection on CPU or GPU backend."
    )
    add_common_args(parser)
    parser.add_argument(
        "--iter-max",
        type=int,
        default=10,
        help="Maximum iterations for fixed-point estimator (default 10).",
    )
    parser.add_argument(
        "--iteration-chunk",
        type=int,
        default=4096,
        help="Chunk size for DCG detector iterations (default 4096).",
    )
    args = parser.parse_args()
    setup_logging(quiet=args.quiet, debug=args.log_debug)
    logger = logging.getLogger(__name__)
    log_arguments(args)

    cfg = setup_run(args)
    exporter = DetectionMapExporter(args, cfg)

    logger.info("Loading SITS data...")
    sits_np = load_sits(args)  # (n_times, n_rows, n_cols, n_features)
    sits_data = np.ascontiguousarray(
        sits_np.transpose(0, 3, 1, 2)
    )  # (T, p, H, W) — CPU, splits moved to GPU on demand
    sits_np = None
    logger.info(
        f"Data loaded: image size {sits_data.shape[-2]}×{sits_data.shape[-1]}, "
        f"time steps {sits_data.shape[0]}, splitting {cfg.splitting}"
    )

    logger.info("Starting DCG GLRT detection...")

    dcg_detector = DeterministicCompoundGaussianGLRT(
        verbosity=False,
        iteration_chunk_size=args.iteration_chunk,
        iter_max=args.iter_max,
    )
    processor = TiledImageProcessor(
        sits_data,
        window_size=args.window_size,
        stride=1,
        fn=dcg_detector.compute,
        device=cfg.device,
        splitting=cfg.splitting,
        output="host",
        verbose=0 if args.quiet else 1,
    )

    reset_peak_memory(cfg.device)
    t0 = perf_counter()
    try:
        results = processor.run()
    except oom_errors(cfg.device):
        logger.error(
            "Out of memory for DCG GLRT. "
            "Try increasing --splitting (e.g. --splitting '(8,8)') "
            "or decreasing --iteration-chunk."
        )
        sys.exit(1)
    elapsed = perf_counter() - t0

    logger.info(f"Detection completed in {elapsed:.2f}s.")

    results_np = to_numpy(results)
    exporter.save(results_np, f"dcg_{args.backend}", elapsed, title="DCG GLRT")
    if args.show_interactive:
        plot_glrt_map(results_np, "DCG GLRT")

    if args.report_memory and cfg.is_gpu:
        mem = peak_memory_bytes(cfg.device)
        if mem is not None:
            print(f"PEAK_GPU_MEMORY_BYTES={mem}")

    if args.show_interactive:
        plt.show()

    logger.info("Done.")
