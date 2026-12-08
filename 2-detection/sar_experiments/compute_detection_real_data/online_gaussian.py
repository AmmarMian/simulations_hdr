# Online Gaussian GLRT change detection on CPU or GPU.
# Processes all dates sequentially while maintaining state per spatial split.
# Memory-efficient for large images (even when 2+ dates don't fit in RAM).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import argparse
import logging
import matplotlib.pyplot as plt
from time import perf_counter

from hdrlib.sar.detectors import OnlineGaussianGLRT
from utils import (
    add_common_args,
    setup_run,
    load_sits,
    DetectionMapExporter,
    plot_glrt_map,
)
from hdrlib.core.devices import to_numpy, reset_peak_memory, peak_memory_bytes
from hdrlib.core.logging_config import setup_logging, log_arguments
from hdrlib.core.tiling import OnlineTiledImageProcessor


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Online Gaussian GLRT change detection.")
    add_common_args(parser)
    args = parser.parse_args()
    setup_logging(quiet=args.quiet, debug=args.log_debug)
    logger = logging.getLogger(__name__)
    log_arguments(args)

    cfg = setup_run(args)
    exporter = DetectionMapExporter(args, cfg)

    logger.info("Loading SITS data...")
    sits_np = load_sits(args)  # (n_times, n_rows, n_cols, n_features)
    logger.info(
        f"Data loaded: image size {sits_np.shape[1]}×{sits_np.shape[2]}, "
        f"time steps {sits_np.shape[0]}, splitting {cfg.splitting}"
    )

    logger.info("Starting online Gaussian GLRT detection...")

    detector = OnlineGaussianGLRT()
    reset_peak_memory(cfg.device)
    manager = OnlineTiledImageProcessor(
        sits_np,
        window_size=args.window_size,
        stride=1,
        detector=detector,
        device=cfg.device,
        splitting=cfg.splitting,
        output="host",
        verbose=0 if args.quiet else 1,
    )

    t0 = perf_counter()
    results = manager.run()
    elapsed = perf_counter() - t0

    logger.info(f"Detection completed in {elapsed:.2f}s.")

    results_np = to_numpy(results)
    exporter.save(results_np, f"gaussian_online_{args.backend}", elapsed, title="Online Gaussian GLRT")
    if args.show_interactive:
        plot_glrt_map(results_np, "Online Gaussian GLRT")

    if args.report_memory and cfg.is_gpu:
        mem = peak_memory_bytes(cfg.device)
        if mem is not None:
            print(f"PEAK_GPU_MEMORY_BYTES={mem}")

    if args.show_interactive:
        plt.show()

    logger.info("Done.")
