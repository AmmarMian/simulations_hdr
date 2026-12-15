"""Animals graphs at a converged minimum, for the four methods.

    python converged_graphs.py RUN_DIR TABLES

Same data as the article (``reference.npz`` of the convergence run) and same
extraction rule for every method: an edge is a partial correlation above
EDGE_TOL in absolute value. The cost is smoothed with eps = 1e-3, so that the
conjugate gradient reaches a stationary point. lambda follows a decreasing
warm-started geometric path from the value above which the graph is empty;
the factor models follow one path per starting point and keep, at each lambda,
the lowest cost. There is no hold-out criterion here (binary features, not
independent draws), so lambda is set by a descriptive rule, the same for the
four methods: the largest one of the path that leaves no animal isolated.

Writes ``converged_<method>_edges.dat`` (node pairs, weight relative to the
largest of the graph), ``converged_nodes.dat`` (French name, position shared by
the four graphs, community for each method, greedy modularity) and
``converged_summary.tsv`` (the whole path: lambda, cost, gradient norm, edges,
modularity, components, isolated nodes, and the chosen row).
"""
from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.io
from networkx.algorithms import community as nx_comm

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import graph_tables as T  # noqa: E402
import protocol as P  # noqa: E402
from hdrlib.learning.graphs import learn_graph  # noqa: E402

METHODS = {"GGM": ("spd", math.inf), "GGFM": ("lowrank", math.inf), "EGM": ("spd", 5), "EGFM": ("lowrank", 5)}
RANK, EPS, EDGE_TOL, N_LAMBDA, RATIO, N_STARTS = 10, 1e-3, 1e-2, 25, 30, 5
MATFILE = HERE.parents[2] / "data" / "graphs" / "animals.mat"


def adjacency(precision):
    d = 1 / np.sqrt(np.diag(precision))
    A = np.abs(precision * np.outer(d, d))
    np.fill_diagonal(A, 0)
    A[A < EDGE_TOL] = 0
    return A


def path(job):
    """One warm-started path: [(cost, gradient norm, precision)] along lambda."""
    X, geometry, df, lambdas, x = job
    out = []
    for lam in lambdas:
        o = learn_graph(X, geometry=geometry, rank=None if geometry == "spd" else RANK, df=df, lambdas=[lam],
                        eps=EPS, max_iterations=20000, init=x)
        x, h = o["point"], o["histories"][-1]
        out.append((h["cost"][-1], h["final_grad_norm"], o["precision"]))
    return out


def main(run_dir, tables):
    X = np.load(Path(run_dir) / "reference.npz")["animals_X"]
    tables = Path(tables)
    tables.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in np.hstack(np.hstack(scipy.io.loadmat(MATFILE)["names"]))]
    french = [T.FRENCH.get(n, n) for n in names]
    S = X.T @ X / len(X)
    top = np.abs(S - np.diag(np.diag(S))).max() / 2
    lambdas = np.geomspace(top, top / RATIO, N_LAMBDA)
    jobs = [(m, (X, g, nu, lambdas, x)) for m, (g, nu) in METHODS.items()
            for x in ([None] if g == "spd" else P._starts(X, RANK, N_STARTS))]
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(path, [j for _, j in jobs]))
    chosen, rows = {}, []
    for m in METHODS:
        runs = [r for (mm, _), r in zip(jobs, done) if mm == m]
        for i, lam in enumerate(lambdas):
            cost, grad, precision = min((r[i] for r in runs), key=lambda r: r[0])
            A = adjacency(precision)
            G = nx.from_numpy_array(A)
            edges, alone = G.number_of_edges(), nx.number_of_isolates(G)
            groups = [sorted(c) for c in nx_comm.greedy_modularity_communities(G, weight="weight")] if edges else []
            q = nx_comm.modularity(G, groups) if edges else math.nan
            pick = m not in chosen and alone == 0
            if pick:
                chosen[m] = (A, [c for c in groups if len(c) > 1])
            parts = sum(len(c) > 1 for c in nx.connected_components(G))
            rows.append((m, lam, cost, grad, edges, q, parts, alone, int(pick)))
            if pick:
                print(f"{m}: lambda {lam:.4f}, gradient {grad:.1e}, {edges} edges, modularity {q:.2f}, {parts} component(s)")
                for c in chosen[m][1]:
                    print("   ", ", ".join(french[v] for v in c))
    with open(tables / "converged_summary.tsv", "w") as f:
        f.write("method\tlambda\tcost\tgradient\tedges\tmodularity\tcomponents\tisolated\tchosen\n")
        f.writelines("\t".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n" for r in rows)
    labels = {}
    for m, (A, groups) in chosen.items():
        labels[m] = np.zeros(len(names), int)
        for g, c in enumerate(sorted(groups, key=lambda c: (-len(c), c)), start=1):
            labels[m][c] = g
    reference = labels["EGFM"]
    labels = {m: reference if m == "EGFM" else T.rename(v, reference) for m, v in labels.items()}
    shared = sum((A > 0).astype(int) for A, _ in chosen.values())       # positions from the edges most methods share
    pos = T.layout((shared >= 3).astype(float), french)
    with open(tables / "converged_nodes.dat", "w") as f:
        f.write("node\tnom\tx\ty\t" + "\t".join(METHODS) + "\n")
        for i, n in enumerate(french):
            f.write(f"{i}\t{n}\t{pos[i, 0]:.3f}\t{pos[i, 1]:.3f}\t" + "\t".join(str(labels[m][i]) for m in METHODS) + "\n")
    for m, (A, _) in chosen.items():
        with open(tables / f"converged_{m}_edges.dat", "w") as f:
            f.write("i\tj\tweight\n")
            for i, j in sorted(zip(*np.nonzero(np.triu(A))), key=lambda e: A[e]):          # strongest drawn last
                f.write(f"{i}\t{j}\t{A[i, j] / A.max():.4f}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
