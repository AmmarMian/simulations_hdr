# Cost of the batch-norm backward pass, drawn for the SPDnet chapter.
#
# Reads the four sweeps of spdnet_batchnorm_cost (qanat runs 76 to 79, ame, CUDA,
# float64): memory retained by the autograd graph (saved_tensors_hooks) for the
# geometric (affine-invariant) and GAH means, explicit backward against automatic
# differentiation, along the matrix size, the batch size, the depth and the number
# of fixed-point iterations of the geometric mean. Writes one .dat per sweep
# (MiB, absolute values) and a prov.json for the dissertation.
#
# Usage: uv run python 4-deeplearning/batchnorm_cost/collect_cost.py <out dir>

import json
import os
import subprocess
import sys

import numpy as np

RUNS = {"size": 76, "batch": 77, "depth": 78, "iterations": 79}
MEANS = [("ai", "affine_invariant"), ("gah", "geometric_arithmetic_harmonic")]
ROOT = "results/spdnet_batchnorm_cost"


def main(out):
    os.makedirs(out, exist_ok=True)
    for sweep, run in RUNS.items():
        z = np.load(f"{ROOT}/run_{run}/results.npz")
        values = sorted(set(int(v) for v in z["values"]))
        cols, header = [values], ["x"]
        for key, mean in MEANS:
            for tag, autograd in (("man", False), ("auto", True)):
                sel = (z["mean_types"] == mean) & (z["use_autograd"] == autograd)
                if not sel.any():
                    continue
                by_value = dict(zip(z["values"][sel].tolist(), z["graph_bytes"][sel].tolist()))
                cols.append([by_value[v] / 2**20 for v in values])
                header.append(f"{key}_{tag}")
        with open(f"{out}/{sweep}.dat", "w") as f:
            f.write(" ".join(header) + "\n")
            for row in zip(*cols):
                f.write(" ".join(f"{v:.6g}" for v in row) + "\n")
        print(sweep, header, len(values))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    info = json.load(open(f"{ROOT}/run_76/batchnorm_cost_size.json"))
    prov = {
        "git_sha": info["git_sha"],
        "script": "4-deeplearning/batchnorm_cost/main.py ; collect_cost.py",
        "args": {
            "runs": "qanat 76 (taille), 77 (batch), 78 (profondeur), 79 (itérations)",
            "machine": "ame, CUDA, float64",
            "defauts": "p = 64, batch 64, 1 couche, 5 itérations, conditionnement 1e5",
            "mesure": "mémoire retenue par le graphe (saved_tensors_hooks), moyenne de 5 répétitions",
        },
        "hdr": {
            "id": "cout-bn",
            "exp": "spdnet_batchnorm_cost",
            "run_id": "76-79",
            "commit_sha": "959b9b75cf90a390503c44680a010b7c25b5ea4f",
            "sha_short": info["git_sha"],
            "run_date": "2026-12-14",
            "run_month": "2026-12",
            "seed": "graine 42, 5 répétitions",
            "embed_npy": False,
            "collect_sha": sha[:7],
        },
    }
    json.dump(prov, open(f"{out}/prov.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
