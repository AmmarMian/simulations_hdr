"""WHU-Hi maps, 5x5 windows, centred or not: ground truth, SCM and corrected means.

    python collect_whuhi_maps.py <reference grid> <5x5 variants> <out>

The first directory holds the reference chain (<scene>_d<d>_w5/results.npz),
the second one the same runs with centred windows (<scene>_centred/results.npz).
Writes one PNG per map, one pixel per window, turned a quarter so that the long
side of the scenes is horizontal, and ``maps.dat`` with the accuracies
recomputed from the maps. Colours as in collect_maps.py.
"""
import sys
from pathlib import Path

import numpy as np

from collect_maps import PALETTE as BASE, UNMATCHED

SCENES = ("longkou", "hanchuan", "honghu")
PALETTE = [*BASE, "#e6399b", "#93a1b0", "#b5651d", "#00a3c4", "#f4b6c2", "#1f2a44"]     # HongHu: 22 classes


def load(reference: Path, variants: Path):
    """{scene: (truth, [(method, centred, map, accuracy), ...])}"""
    out = {}
    for scene in SCENES:
        truth, maps = None, []
        for centred, pattern, root in ((0, f"{scene}_d*_w5", reference), (1, f"{scene}_centred", variants)):
            path, = Path(root).glob(f"{pattern}/results.npz")
            with np.load(path) as r:
                t = r["truth"]
                if truth is not None and not np.array_equal(t, truth):
                    sys.exit(f"{path}: ground truth differs from the other run")
                truth = t
                for m in ("SCM", "RMT"):
                    p = r[f"map_{m}"]
                    maps.append((m, centred, p, float((p == t)[t > 0].mean())))
        out[scene] = (truth, maps)
    return out


def colour(labels, truth):
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in [*PALETTE, UNMATCHED]], np.uint8)
    index = np.where(truth == 0, 0, np.where(labels == 0, len(PALETTE), labels))
    return np.rot90(rgb[index])


if __name__ == "__main__":
    from PIL import Image
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "maps.dat", "w") as f:
        f.write("scene\tmethod\tcentred\tacc\n")
        for scene, (truth, maps) in load(sys.argv[1], sys.argv[2]).items():
            Image.fromarray(colour(truth, truth)).save(out / f"{scene}-truth.png")
            for m, centred, p, acc in maps:
                Image.fromarray(colour(p, truth)).save(out / f"{scene}-{m}-{'centred' if centred else 'raw'}.png")
                f.write(f"{scene}\t{m}\t{centred}\t{acc:.3f}\n")
                print(scene, m, centred, f"{acc:.3f}")
