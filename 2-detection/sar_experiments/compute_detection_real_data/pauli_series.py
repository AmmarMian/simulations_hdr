r"""Série UAVSAR en représentation de Pauli -> PNG + prov.json (figure fig:example_its).

Usage : uv run python 2-detection/sar_experiments/compute_detection_real_data/pauli_series.py <Scene4_cropped.npy> [n_dates] [dossier]

Porté de scripts/sar_its.py du dépôt du mémoire, qui a tracé la figure.

Rouge |HH-VV|, vert |HV|, bleu |HH+VV|. Une même normalisation pour toutes
les dates (centile 99 de chaque canal sur toute la série, puis gamma 0,7),
pour que les changements d'une date à l'autre restent comparables.
Un pixel d'image = un pixel RSO.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "outputs/serie-uavsar")
GAMMA = 0.7
PCT = 99


def pauli(x):
    hh, hv, vv = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([np.abs(hh - vv), np.abs(hv), np.abs(hh + vv)], -1)


def main(path: Path, n_dates: int):
    a = np.load(path, mmap_mode="r")  # (rows, cols, 3, T)
    T = a.shape[-1]
    dates = np.unique(np.linspace(0, T - 1, n_dates).round().astype(int))
    # normalisation commune : centile par canal sur toutes les dates
    sample = np.concatenate([pauli(np.asarray(a[::4, ::4, :, t])).reshape(-1, 3)
                             for t in range(T)])
    hi = np.percentile(sample, PCT, axis=0)
    OUT.mkdir(parents=True, exist_ok=True)
    for t in dates:
        rgb = np.clip(pauli(np.asarray(a[..., t])) / hi, 0, 1) ** GAMMA
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(OUT / f"date_{t + 1:02d}.png")
    (OUT / "dates.tex").write_text(
        "\\def\\seriedates{" + ",".join(str(t + 1) for t in dates) + "}\n")
    sha = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    prov = {
        "git_sha": sha, "script": "scripts/sar_its.py",
        "args": {"scene": "SDelta_28518_02 seg. 1", "dates": f"{len(dates)}/{T}",
                 "norm": f"centile {PCT}, gamma {GAMMA}".replace(".", ",")},
        "hdr": {"id": "serie-uavsar", "exp": "sar_det_uavsar", "run_id": "20261209",
                "commit_sha": sha, "sha_short": sha[:7], "run_date": "2026-12-09",
                "run_month": "2026-12", "seed": "deterministic", "embed_npy": False},
    }
    (OUT / "prov.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False))
    print(a.shape, "dates", (dates + 1).tolist(), "hi", hi.round(3))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
