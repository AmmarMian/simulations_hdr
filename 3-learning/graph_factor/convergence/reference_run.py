"""Stage 1: run the ECML23 estimators exactly as published, and log every iteration.

Runs in the *reference* environment, not in the simulations one: Python 3.10
(the version of the repository's README), numpy < 1.24, scipy < 1.11, and the
published repository checked out at commit c9489d3 (the state of the paper).
pymanopt is the copy vendored in that commit (``pymanopt/``, a development
version labelled 0.2.5 that differs from the 0.2.5 release on PyPI: the latter
has neither ``pymanopt.function`` nor ``EuclideanEmbeddedSubmanifold``). ``main.py`` builds that environment
with ``uv run --isolated`` and calls this file; it is not meant to be called
by hand, but can be:

    uv run --isolated --no-project --python 3.10 \
        --with "numpy<1.24" --with "scipy<1.11" \
        python reference_run.py <repo at c9489d3> <out.npz>

The first eight configurations are those of ``benchmark_animal.py`` and
``benchmark_gps.py`` at that commit (geometry, rank, degrees of freedom,
lambda sequence, preprocessing); the ninth, ``GGMzero``, is GGM on animals with
the lambda sequence of the earlier version of the script. Only ``EllipticalGL._learn_graph`` is
re-written here, line for line, so that the solver can be asked for its log
(``logverbosity=2``); the costs, gradients, manifolds and solver settings are
imported from the repository unchanged.

Output: one npz with, for each configuration and each lambda of its sequence,
the cost and Riemannian gradient norm at every iteration, the stopping reason,
the final point, and the preprocessed data (so that stage 2 continues on
exactly the same problem).
"""
import json
import sys
from functools import partial

import numpy as np
import scipy.io

REPO, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, f"{REPO}/pymanopt")  # the vendored pymanopt, not any installed one
sys.path.insert(0, REPO)

from pymanopt import Problem  # noqa: E402
from pymanopt.function import Callable  # noqa: E402
from pymanopt.solvers import ConjugateGradient  # noqa: E402
from src.elliptical_estimation import t_cost, t_egrad  # noqa: E402
from src.manifold import SPD, egradSPD2egradFactor, manFactorModel, mapFactor2SPD  # noqa: E402
from src.sparse_penalties import (  # noqa: E402
    smooth_l1, smooth_l1_deriv, sparse_SPD_cost, sparse_SPD_egrad)

EPS = 1e-12      # EllipticalGL default, used by every published configuration
MAXITER = 1000   # idem

# (data set, method): geometry, rank, df, lambda sequence -- from the benchmark scripts at c9489d3
CONFIGS = {
    ("animals", "GGM"): ("SPD", None, 1e3, [0.075]),
    ("animals", "EGM"): ("SPD", None, 5, [0, 0.1, 0.2]),
    ("animals", "GGFM"): ("factor", 10, 1e3, [3.5]),
    ("animals", "EGFM"): ("factor", 10, 5, [10]),
    ("gnss", "GGM"): ("SPD", None, 1e3, [0.0, 1]),
    ("gnss", "EGM"): ("SPD", None, 5, [0, 0.56]),
    ("gnss", "GGFM"): ("factor", 4, 1e3, [0.5]),
    ("gnss", "EGFM"): ("factor", 4, 5, [1.5]),
    # GGM as in benchmark_animal.py before commit 2f43227 (2023-04-07): first stage at lambda = 0
    ("animals", "GGMzero"): ("SPD", None, 1e3, [0, 0.075]),
}


def load(name):
    if name == "animals":
        # benchmark_animal.py: X = data['data'].T, StandardScaler(with_mean=True, with_std=False)
        X = scipy.io.loadmat(f"{REPO}/data/animals.mat")["data"].T.astype(float)
        return X - X.mean(axis=0)
    # benchmark_gps.py: drop all-NaN days, X = data.T, StandardScaler(with_mean, with_std)
    # (NaN ignored in the fit and kept), then SimpleImputer(mean) -- the mean is 0 after scaling.
    data = np.load(f"{REPO}/data/gps_up.npy")
    data = data[:, ~np.all(np.isnan(data), axis=0)]
    X = data.T.astype(float)
    X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
    return np.where(np.isnan(X), 0.0, X)


def initial_point(X, geometry, k):
    # EllipticalGL._compute_initial_matrix
    n, p = X.shape
    if geometry == "SPD":
        return np.eye(p)
    _, Us = np.linalg.eigh(X.T @ X / n)
    return [Us[:, p - k:], np.eye(k), np.ones(p)]


def run(X, geometry, k, df, lambdas):
    # EllipticalGL._learn_graph, with logverbosity=2 instead of 0
    n, p = X.shape
    cost_model = partial(t_cost, x=X.T, df=df)
    egrad_model = partial(t_egrad, x=X.T, df=df)
    cost_penalty = partial(sparse_SPD_cost, h=partial(smooth_l1, eps=EPS))
    egrad_penalty = partial(sparse_SPD_egrad, dh=partial(smooth_l1_deriv, eps=EPS))
    x = initial_point(X, geometry, k)
    manifold = SPD(p) if geometry == "SPD" else manFactorModel(p, k)
    solver = ConjugateGradient(logverbosity=2, maxiter=MAXITER)
    segments = []
    for lamb in lambdas:
        @Callable
        def cost_SPD(R, lamb=lamb):
            return cost_model(R) + lamb * cost_penalty(R)

        @Callable
        def egrad_SPD(R, lamb=lamb):
            return egrad_model(R) + lamb * egrad_penalty(R)

        if geometry == "SPD":
            cost, egrad = cost_SPD, egrad_SPD
        else:
            @Callable
            def cost(theta, cost_SPD=cost_SPD):
                return cost_SPD(mapFactor2SPD(theta))

            @Callable
            def egrad(theta, egrad_SPD=egrad_SPD):
                return egradSPD2egradFactor(theta, egrad_SPD(mapFactor2SPD(theta)))

        problem = Problem(manifold=manifold, cost=cost, egrad=egrad, verbosity=0)
        x, log = solver.solve(problem, x=x)
        it = log["iterations"]
        segments.append({
            "lambda": lamb,
            "cost": np.asarray(it["f(x)"], dtype=float),
            "gradnorm": np.asarray(it["gradnorm"], dtype=float),
            "reason": log["stoppingreason"],
        })
    return x, segments


out, meta = {}, {}
for (name, method), (geometry, k, df, lambdas) in CONFIGS.items():
    X = load(name)
    out[f"{name}_X"] = X
    x, segments = run(X, geometry, k, df, lambdas)
    tag = f"{name}_{method}"
    if geometry == "SPD":
        out[f"{tag}_sigma"] = x
    else:
        for i, part in enumerate(x):
            out[f"{tag}_theta{i}"] = np.asarray(part)
    for j, s in enumerate(segments):
        out[f"{tag}_seg{j}_cost"] = s["cost"]
        out[f"{tag}_seg{j}_gradnorm"] = s["gradnorm"]
    meta[tag] = {"geometry": geometry, "rank": k, "df": df, "lambdas": lambdas, "eps": EPS,
                 "maxiter": MAXITER, "reasons": [s["reason"] for s in segments],
                 "iterations": [len(s["cost"]) - 1 for s in segments]}
    last = segments[-1]
    print(f"{tag:14s} lambda={last['lambda']:<6} it={len(last['cost']) - 1:4d} "
          f"f={last['cost'][-1]:.6f} |grad|={last['gradnorm'][-1]:.2e}  {last['reason'].strip()}")
out["meta"] = np.array(json.dumps(meta))
np.savez(OUT, **out)
