"""Clean protocol for ECML23 graph models under nested cross-validation.

One *job* fits one lambda path for one (data set, fold, geometry, nu, k) and
writes its raw results to ``<out>/<job id>.pkl``. Selection and scoring are done
afterwards by ``aggregate.py`` from validation scores only.

    python protocol.py list  gnss|synth                 # print the job count
    python protocol.py run   gnss|synth OUT --workers 20 [--limit N] [--shard i/m]
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from hdrlib.learning.graphs import learn_graph

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "graphs"

LAMBDAS = [0.0] + list(np.geomspace(1e-3, 0.3, 7))
EPS = 1e-3
MAX_IT = 20000
GRAD_TOL = 1e-6
# Factor models are solved as Sigma = L L^T + diag(exp(s)) by L-BFGS
# (hdrlib geometry "lowrank"): same model and cost as the quotient manifold,
# 2 to 10 times faster. From k = 10 on the cost has several local minima, so
# the path is run from N_STARTS starting points (PCA + random) and, for each
# lambda, the point with the lowest training cost is kept.
MULTI_START_MIN_RANK = 10
N_STARTS = 5

GNSS = dict(nus=[math.inf, 30.0, 10.0, 5.0, 3.0], ranks=[1, 2, 3, 4, 6, 8, 12, 16],
            outer=5, inner=4, gap=10, max_missing=0.20)
SYNTH = dict(nus=[math.inf, 10.0, 3.0], ranks=[5, 10, 20], inner=4,
             graphs=["BA", "ER", "WS", "RG"], dists=["gauss", "t3"], ns=[105, 500],
             trials=10, p=50)


# ── densities ─────────────────────────────────────────────────────────────────


def logpdf_marginal(X, sigma, nu):
    """Log-density of each row of X (NaN = unobserved) under N(0, Sigma) or
    t_nu(0, Sigma), marginalised on the observed coordinates (exact for both)."""
    out = np.full(X.shape[0], np.nan)
    observed = ~np.isnan(X)
    patterns = {}
    for i, row in enumerate(observed):
        patterns.setdefault(row.tobytes(), []).append(i)
    for key, rows in patterns.items():
        o = np.frombuffer(key, dtype=bool)
        if not o.any():
            continue
        x = X[np.ix_(rows, np.flatnonzero(o))]
        s = sigma[np.ix_(o, o)]
        q = o.sum()
        _, ld = np.linalg.slogdet(s)
        a = np.sum(np.linalg.solve(s, x.T).T * x, axis=1)
        if math.isinf(nu):
            out[rows] = -0.5 * (q * np.log(2 * np.pi) + ld + a)
        else:
            out[rows] = (gammaln((nu + q) / 2) - gammaln(nu / 2) - q / 2 * np.log(nu * np.pi)
                         - 0.5 * ld - (nu + q) / 2 * np.log1p(a / nu))
    return out


# ── GNSS ──────────────────────────────────────────────────────────────────────


def gnss_increments():
    """Daily increments (days x stations), NaN where either day is missing;
    stations with more than ``max_missing`` missing increments dropped."""
    pos = np.load(DATA / "gps_up.npy")              # stations x days (incl. empty days)
    inc = (pos[:, 1:] - pos[:, :-1]).T              # NaN propagates
    keep_days = ~np.all(np.isnan(inc), axis=1)
    inc = inc[keep_days]
    keep = np.isnan(inc).mean(axis=0) <= GNSS["max_missing"]
    return inc[:, keep], np.flatnonzero(keep)


def blocked_folds(index, n_folds, gap):
    """Contiguous folds of ``index``; training excludes ``gap`` positions on each side."""
    blocks = np.array_split(index, n_folds)
    folds = []
    for b in blocks:
        lo, hi = b[0] - gap, b[-1] + gap
        train = index[(index < lo) | (index > hi)]
        folds.append((train, b))
    return folds


def standardise(train, *others):
    complete = train[~np.isnan(train).any(axis=1)]
    mu, sd = complete.mean(axis=0), complete.std(axis=0)
    return [(z - mu) / sd for z in (train,) + others]


# ── synthetic ─────────────────────────────────────────────────────────────────


def synth_dataset(graph, dist, n, trial):
    import networkx as nx
    p = SYNTH["p"]
    rng = np.random.default_rng([["BA", "ER", "WS", "RG"].index(graph), ["gauss", "t3"].index(dist), n, trial])
    seed = int(rng.integers(1 << 31))
    g = {"BA": lambda: nx.barabasi_albert_graph(p, 1, seed=seed),
         "ER": lambda: nx.erdos_renyi_graph(p, 0.1, seed=seed),
         "WS": lambda: nx.watts_strogatz_graph(p, 5, 0.1, seed=seed),
         "RG": lambda: nx.random_geometric_graph(p, 0.2, seed=seed)}[graph]()
    for e in g.edges:
        g.edges[e]["weight"] = rng.uniform(2, 5)
    theta = nx.laplacian_matrix(g).toarray().astype(float) + 0.1 * np.eye(p)
    X = rng.standard_normal((n, p)) @ np.linalg.cholesky(np.linalg.inv(theta)).T
    if dist == "t3":
        X = X / np.sqrt(rng.chisquare(3, size=(n, 1)) / 3)
    return X, nx.to_numpy_array(g) > 0


def edge_scores(P, adj):
    d = 1 / np.sqrt(np.abs(np.diag(P)))
    iu = np.triu_indices(P.shape[0], 1)
    s = np.abs((P * np.outer(d, d))[iu])
    y = adj[iu]
    order = np.argsort(-s)
    ranks = np.empty(len(s))
    ranks[order[::-1]] = np.arange(1, len(s) + 1)
    npos = y.sum()
    auc = (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))
    top = np.zeros(len(s), bool)
    top[order[:npos]] = True
    return float(auc), float(2 * (top & y).sum() / (2 * npos))


# ── jobs ──────────────────────────────────────────────────────────────────────


def models(cfg):
    """(geometry, nu, k) combinations; nu = inf gives the Gaussian methods."""
    out = [("spd", nu, None) for nu in cfg["nus"]]
    out += [("factor", nu, k) for nu in cfg["nus"] for k in cfg["ranks"]]
    return out


def jobs(kind):
    if kind == "gnss":
        folds = [(o, i) for o in range(GNSS["outer"]) for i in list(range(GNSS["inner"])) + ["refit"]]
        return [("gnss", None, o, i, g, nu, k) for (o, i) in folds for (g, nu, k) in models(GNSS)]
    data = itertools.product(SYNTH["graphs"], SYNTH["dists"], SYNTH["ns"], range(SYNTH["trials"]))
    folds = list(range(SYNTH["inner"])) + ["refit"]
    return [("synth", d, None, f, g, nu, k) for d in data for f in folds for (g, nu, k) in models(SYNTH)]


def job_id(job):
    kind, d, o, i, g, nu, k = job
    ds = "gnss" if kind == "gnss" else "_".join(map(str, d))
    return f"{kind}__{ds}__o{o}__f{i}__{g}__nu{nu}__k{k}"


def _starts(Xtr, k, n_starts, seed=0):
    """PCA start first, then random L ~ N(0, 1/k); d = 1 throughout."""
    p = Xtr.shape[1]
    vectors = np.linalg.eigh(Xtr.T @ Xtr / Xtr.shape[0])[1]
    rng = np.random.default_rng(seed)
    out = [[vectors[:, p - k:].copy(), np.ones(p)]]
    out += [[rng.standard_normal((p, k)) / np.sqrt(k), np.ones(p)] for _ in range(n_starts - 1)]
    return out


def _path_from(Xtr, geometry, nu, k, x):
    res = []
    for lam in LAMBDAS:
        o = learn_graph(Xtr, geometry=geometry, rank=k, df=nu, lambdas=[lam], eps=EPS,
                        max_iterations=MAX_IT, grad_tol=GRAD_TOL, init=x)
        x = o["point"]
        h = o["histories"][-1]
        res.append(dict(lam=lam, sigma=o["covariance"], precision=o["precision"], cost=h["cost"][-1],
                        grad=h["final_grad_norm"], reason=h["reason"], iterations=h["iterations"]))
    return res


def fit_path(Xtr, geometry, nu, k):
    if geometry == "spd":
        return _path_from(Xtr, "spd", nu, None, None)
    n_starts = N_STARTS if k >= MULTI_START_MIN_RANK else 1
    paths = [_path_from(Xtr, "lowrank", nu, k, x0) for x0 in _starts(Xtr, k, n_starts)]
    res = []
    for j in range(len(LAMBDAS)):
        costs = np.array([pth[j]["cost"] for pth in paths])
        r = dict(paths[int(np.argmin(costs))][j])
        r.update(start=int(np.argmin(costs)), start_costs=costs)
        res.append(r)
    return res


def run_job(job, out_dir):
    path = Path(out_dir) / f"{job_id(job)}.pkl"
    if path.exists():
        return job_id(job), "skip", 0.0
    t0 = time.time()
    kind, d, o, i, g, nu, k = job
    rec = dict(job=job, lambdas=LAMBDAS)
    if kind == "gnss":
        inc, stations = gnss_increments()
        idx = np.arange(inc.shape[0])
        train, test = blocked_folds(idx, GNSS["outer"], GNSS["gap"])[o]
        if i != "refit":
            train, test = blocked_folds(train, GNSS["inner"], GNSS["gap"])[i]
        tr, te = standardise(inc[train], inc[test])
        tr = tr[~np.isnan(tr).any(axis=1)]
        path_res = fit_path(tr, g, nu, k)
        for r in path_res:
            ll = logpdf_marginal(te, r["sigma"], nu)
            r["score_mean"] = float(np.nanmean(ll))
            if i == "refit":
                r["loglik"] = ll
            else:
                del r["precision"]
            del r["sigma"]
        rec.update(stations=stations, test_index=test, path=path_res)
    else:
        X, adj = synth_dataset(*d)
        n = X.shape[0]
        if i == "refit":
            tr, te = X, None
        else:
            perm = np.random.default_rng(1234).permutation(n)
            val = np.sort(np.array_split(perm, SYNTH["inner"])[i])
            tr, te = np.delete(X, val, axis=0), X[val]
        mu = tr.mean(axis=0)
        tr = tr - mu
        te = None if te is None else te - mu
        path_res = fit_path(tr, g, nu, k)
        for r in path_res:
            if te is None:
                r["auc"], r["f1"] = edge_scores(r["precision"], adj)
            else:
                r["score_mean"] = float(np.mean(logpdf_marginal(te, r["sigma"], nu)))
                del r["precision"]
            del r["sigma"]
        rec["path"] = path_res
    rec["seconds"] = time.time() - t0
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f)
    os.replace(tmp, path)
    return job_id(job), "done", rec["seconds"]


def _worker(args):
    return run_job(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "run"])
    ap.add_argument("kind", choices=["gnss", "synth"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    js = jobs(a.kind)
    s, m = map(int, a.shard.split("/"))
    js = js[s::m]
    if a.limit:
        js = js[: a.limit]
    if a.action == "list":
        print(len(js), "jobs")
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.workers) as pool:
        for n_done, (jid, status, sec) in enumerate(pool.imap_unordered(_worker, [(j, a.out) for j in js]), 1):
            print(f"{n_done}/{len(js)} {status} {sec:6.1f}s {time.time() - t0:7.0f}s {jid}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
