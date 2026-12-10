"""Compare change-detection maps: against an offline map, or against a ground truth.

Used for the start-point table of the dissertation (online Kronecker detector
started from the fixed point of the first date or from the identity). Two kinds
of rows:

  --against-offline OFFLINE.npy MAP.npy ...
      Spearman rank correlation with the offline map, and the share of the
      1 % most suspicious offline pixels that are also among the 1 % most
      suspicious pixels of the map.
  --against-truth GT.npy MAP.npy ...
      Empirical ROC against a change ground truth: AUC and Pd at Pfa = 5 %.
      Maps computed on wavelet images are at half resolution: the ground truth
      is taken as gt[::2, ::2] (the decimation of hdrlib.sar.wavelets) and
      cropped by half a window (3 pixels for a 7x7 window) on each side.

Each map is the .npy written by offline_*.py / online_*.py. Output: one line
per map, tab separated, to stdout (and to --out if given).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def _load(path):
    path = Path(path)
    if path.is_dir():
        path = next(path.glob("*.npy"))
    return np.load(path).astype(float)


def top_overlap(a, b, q):
    k = int(q * a.size)
    ia = np.argsort(a.ravel())[-k:]
    ib = np.argsort(b.ravel())[-k:]
    return len(np.intersect1d(ia, ib)) / k


def roc(stat, changed):
    s = stat.ravel()
    y = changed.ravel().astype(bool)
    y = y[np.argsort(-s)]
    pd = np.cumsum(y) / y.sum()
    pfa = np.cumsum(~y) / (~y).sum()
    return np.trapezoid(pd, pfa), pd[np.searchsorted(pfa, 0.05)]


def truth_for(gt, shape, half_window):
    g = gt[::2, ::2]
    h, w = shape
    return g[half_window:half_window + h, half_window:half_window + w]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--against-offline", metavar="OFFLINE")
    g.add_argument("--against-truth", metavar="GT")
    p.add_argument("maps", nargs="+")
    p.add_argument("--half-window", type=int, default=3)
    p.add_argument("--label", nargs="*", help="One label per map (default: path).")
    p.add_argument("--out", help="Append the rows to this file.")
    args = p.parse_args()
    labels = args.label or args.maps
    rows = []
    if args.against_offline:
        ref = _load(args.against_offline)
        for lab, m in zip(labels, args.maps):
            a = _load(m)
            rows.append(f"{lab}\trho\t{spearmanr(a.ravel(), ref.ravel())[0]:.4f}"
                        f"\ttop1\t{top_overlap(a, ref, 0.01):.3f}")
    else:
        gt = np.load(args.against_truth)
        for lab, m in zip(labels, args.maps):
            a = _load(m)
            auc, pd5 = roc(a, truth_for(gt, a.shape, args.half_window))
            rows.append(f"{lab}\tauc\t{auc:.4f}\tpd5\t{pd5:.3f}")
    print("\n".join(rows))
    if args.out:
        with open(args.out, "a") as f:
            f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
