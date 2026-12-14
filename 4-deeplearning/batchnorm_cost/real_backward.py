# Does automatic differentiation fail at the sizes of the real datasets?
#
# The chapter states that on HyperLeaf (and on Rices90, dropped since) the
# batch-norm network could only be trained with the hand-written backward,
# automatic differentiation "failing". main.py measures what autograd retains on
# random matrices; this script settles what "failing" means on the real data:
# NaN or infinite gradients, an out-of-memory error, or neither.
#
# Model: the first stage of the 2-BiMap SPDnet of the benchmark,
# BiMap(p -> h) -> BatchNorm(mean) -> ReEig -> LogEig -> Linear, one forward and
# one backward pass per batch, on --n-batches batches drawn from the dataset,
# with every layer either on its manual backward (use_autograd=False) or on
# autograd (use_autograd=True), same weights, same batch. Recorded per
# (dataset, dtype, width h, mean, path): outcome (ok / nan / oom / error), CUDA
# allocator peak, time, and the relative difference between the two gradients
# of the BiMap weight when both paths succeed.
#
# Data through spdnet_datasets (main): fetch_hdm05(source="eth") downloads the
# ETH SPDNet matrices (603 MB); fetch_hyperleaf needs a Kaggle token and the
# competition rules accepted.

import argparse
import json
import os
import time
import traceback

import numpy as np
import torch

from yetanotherspdnet.nn import BatchNormSPDMean, BatchNormSPDMeanScalarVariance, BiMap, LogEig, ReEig

MEANS = ["arithmetic", "harmonic", "geometric_arithmetic_harmonic", "log_euclidean",
         "affine_invariant", "bures_wasserstein"]


def load(name, data_root):
    if name == "hdm05":
        from spdnet_datasets.skeleton.hdm05 import fetch_hdm05
        bunch = fetch_hdm05(data_dir=data_root, source="eth")
    elif name == "hyperleaf":
        from spdnet_datasets.hyperspectral.hyperleaf import fetch_hyperleaf
        bunch = fetch_hyperleaf(data_dir=data_root)
    else:
        raise ValueError(name)
    return torch.as_tensor(np.asarray(bunch.covariances))


class Stage(torch.nn.Module):
    def __init__(self, p, h, mean, autograd, device, dtype, seed):
        super().__init__()
        generator = torch.Generator(device=device).manual_seed(seed)
        self.bimap = BiMap(p, h, use_autograd=autograd, device=device, dtype=dtype, generator=generator)
        layer = BatchNormSPDMeanScalarVariance if mean == "bures_wasserstein" else BatchNormSPDMean
        self.bn = layer(h, mean_type=mean, use_autograd=autograd, device=device, dtype=dtype)
        self.reeig = ReEig(use_autograd=autograd)
        self.logeig = LogEig(use_autograd=autograd)
        self.linear = torch.nn.Linear(h * h, 10, dtype=dtype, device=device)

    def forward(self, x):
        x = self.logeig(self.reeig(self.bn(self.bimap(x))))
        return self.linear(x.reshape(x.shape[0], -1))


def one_pass(batch, p, h, mean, autograd, device, dtype, seed):
    torch.manual_seed(seed)
    model = Stage(p, h, mean, autograd, device, dtype, seed)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        out = model(batch.to(device=device, dtype=dtype))
        loss = out.square().mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        return {"outcome": "oom"}, None
    except Exception as exc:  # recorded, not hidden: the outcome is the measurement
        return {"outcome": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}, None
    elapsed = time.perf_counter() - start
    grads = [prm.grad for prm in model.parameters() if prm.grad is not None]
    finite = all(torch.isfinite(g).all().item() for g in grads) and torch.isfinite(loss).item()
    record = {
        "outcome": "ok" if finite else "nan",
        "seconds": elapsed,
        "peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
    }
    bimap_grad = next(model.bimap.parameters()).grad
    return record, (None if bimap_grad is None else bimap_grad.detach().cpu().double())


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Manual against automatic backward at the sizes of the real datasets.")
    parser.add_argument("--datasets", nargs="+", default=["hdm05", "hyperleaf"])
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--means", nargs="+", default=MEANS)
    parser.add_argument("--widths", type=float, nargs="+", default=[1.0, 0.5],
                        help="BiMap output size as a fraction of p.")
    parser.add_argument("--dtypes", nargs="+", default=["float64", "float32"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-batches", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--storage_path", type=str, default="outputs/real_backward")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.storage_path, exist_ok=True)
    device = torch.device(args.device)
    rows = []
    out = open(os.path.join(args.storage_path, "passes.jsonl"), "w")
    for name in args.datasets:
        try:
            data = load(name, args.data_root)
        except Exception as exc:
            print(f"{name}: not loaded ({type(exc).__name__}: {exc})", flush=True)
            traceback.print_exc()
            continue
        n, p = data.shape[0], data.shape[-1]
        print(f"{name}: {n} matrices {p}x{p}", flush=True)
        rng = np.random.default_rng(args.seed)
        batches = [data[rng.choice(n, args.batch_size, replace=False)] for _ in range(args.n_batches)]
        for dtype_name in args.dtypes:
            dtype = getattr(torch, dtype_name)
            for width in args.widths:
                h = max(2, int(round(width * p)))
                for mean in args.means:
                    for b, batch in enumerate(batches):
                        grads = {}
                        for autograd in (False, True):
                            record, grad = one_pass(batch, p, h, mean, autograd, device, dtype, args.seed + b)
                            grads[autograd] = grad
                            record.update(dataset=name, p=p, h=h, dtype=dtype_name, mean=mean,
                                          path="autograd" if autograd else "manual", batch=b)
                            rows.append(record)
                        if grads[False] is not None and grads[True] is not None and rows[-1]["outcome"] == rows[-2]["outcome"] == "ok":
                            diff = (grads[True] - grads[False]).norm() / grads[False].norm().clamp_min(1e-300)
                            rows[-1]["rel_grad_diff"] = rows[-2]["rel_grad_diff"] = float(diff)
                        for r in rows[-2:]:
                            out.write(json.dumps(r) + "\n")
                        out.flush()
                    summary = {}
                    for path in ("manual", "autograd"):
                        sel = [r for r in rows if (r["dataset"], r["dtype"], r["h"], r["mean"], r["path"]) == (name, dtype_name, h, mean, path)]
                        counts = {k: sum(r["outcome"] == k for r in sel) for k in ("ok", "nan", "oom", "error")}
                        peaks = [r["peak_bytes"] for r in sel if r.get("peak_bytes")]
                        summary[path] = (counts, max(peaks) / 2**20 if peaks else float("nan"))
                    print(f"  {dtype_name:8s} h={h:4d} {mean:32s} manuel {summary['manual'][0]} {summary['manual'][1]:9.1f} Mo"
                          f" | auto {summary['autograd'][0]} {summary['autograd'][1]:9.1f} Mo", flush=True)
    out.close()
