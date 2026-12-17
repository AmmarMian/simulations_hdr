"""Did the ECML23 optimiser converge? Loss along the published run, then beyond it.

For each of the eight configurations of the article (animals and GNSS, times
GGM, EGM, GGFM, EGFM, with their published hyperparameters), this experiment

1. runs the published code itself (repository ``ahippert/graphfactormodel`` at
   commit c9489d3, with the pymanopt copy vendored in that commit) and records
   the cost and the Riemannian gradient norm at every iteration, and why the
   solver stopped (``reference_run.py``, in its own pinned environment);
2. restarts from the point where it stopped, on **the same cost** (same data,
   same df, same lambda, same eps = 1e-12), with the conjugate gradient of
   hdrlib (corrected horizontal projection for the factor model), and records
   how much further the cost goes down;
3. computes a best known value of that cost by an eps-homotopy (eps = 1e-3,
   1e-5, ..., 1e-12, each stage warm-started from the previous one), the only
   way to get a converged run on a penalty that is non-smooth in practice.

If the published run had converged, step 2 would not move and step 3 would
not find anything lower. Outputs (in ``--storage_path``):

- ``reference.npz``, ``reference_stdout.txt``: raw output of step 1;
- ``trajectories.npz``: every recorded cost and gradient norm;
- ``<data>_<method>.dat``: one table per configuration for pgfplots
  (iteration, cost minus best known value, gradient norm, phase: 0 published
  run, 1 continuation on the exact cost);
- ``<data>_<method>_homotopy.dat``: the published end point, then one row per
  homotopy stage (cumulative iteration, exact cost minus best known value,
  final gradient norm of the stage's smoothed problem, its eps);
- ``summary.tsv``: one row per configuration (iterations, stopping reasons,
  costs, gap, gradient norms, number of edges at each end point, and the
  graph as the article builds it -- edges, modularity -- next to the
  modularity printed in the article);
- ``communities.json``: communities (label propagation, as in the benchmark
  scripts) of the graph at the published end point and at the best point;
- ``covariances.npz``: Sigma at the published end point and at the best point;
- ``graph_animals_<method>_*.dat``: nodes and edges of the two animals graphs,
  ready to draw (see ``graph_tables.py``);
- ``convergence.tex`` + ``convergence.json``: a PGFPlots preview and its
  provenance sidecar, for the ``register`` action.

The cost of hdrlib and the published cost are compared at the published end
point; a relative difference above 1e-9 aborts the run, since the
continuation would then not be on the same problem.

    uv run python 3-learning/graph_factor/convergence/main.py --storage_path <dir>
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from hdrlib.core.devices import Device, to_device, to_numpy
from hdrlib.core.mc import make_mc_parser
from hdrlib.core.manifolds import HermitianPositiveDefinite
from hdrlib.core.optim import riemannian_conjugate_gradient
import graph_tables
from hdrlib.learning.graphs import (
    FactorModelManifold, factor_to_covariance, graph_cost, graph_egrad)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPO_URL = "https://github.com/ahippert/graphfactormodel"
REF_COMMIT = "c9489d3"
REF_ENV = ["--python", "3.10", "--with", "numpy<1.24", "--with", "scipy<1.11"]
HOMOTOPY = [1e-3, 1e-5, 1e-7, 1e-9, 1e-12]


def parse_args():
    p = make_mc_parser(__doc__)
    p.add_argument("--storage_path", "--storage-path", dest="storage_path", required=True)
    p.add_argument("--backend", default="numpy",
                   help="hdrlib device for steps 2 and 3, e.g. numpy, torch-cpu, torch-cuda (float64 only).")
    p.add_argument("--ref-cache", default=str(ROOT / "data" / "graphs" / f"graphfactormodel-{REF_COMMIT}"),
                   help="Where the published repository is checked out (cloned if absent).")
    p.add_argument("--max-iterations", type=int, default=20000,
                   help="Budget of the continuation and of each homotopy stage.")
    p.add_argument("--edge-tol", type=float, default=1e-2,
                   help="An edge is |partial correlation| above this value.")
    return p.parse_args()


def fetch_reference(path: Path) -> Path:
    if not (path / ".git").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "-q", REF_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if not head.startswith(REF_COMMIT):
        sys.exit(f"reference checkout is at {head}, expected {REF_COMMIT}")
    return path


def run_reference(repo: Path, out: Path) -> None:
    cmd = ["uv", "run", "-q", "--isolated", "--no-project", *REF_ENV,
           "python", "-u", str(HERE / "reference_run.py"), str(repo), str(out / "reference.npz")]
    with open(out / "reference_stdout.txt", "w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


# Modularity printed under each graph of the article (Fig. 1 animals, Fig. 2 GNSS)
PAPER_MODULARITY = {
    "animals_GGM": 0.54, "animals_EGM": 0.44, "animals_GGFM": 0.79, "animals_EGFM": 0.80,
    "animals_GGMzero": 0.54,  # GGM again, earlier version of the script
    "gnss_GGM": 0.51, "gnss_EGM": 0.59, "gnss_GGFM": 0.61, "gnss_EGFM": 0.60,
}
GNSS_STATIONS = ("BOMG BORG CASG CRAG DERG DSRG ENCG ENOG FERG FJAG FOAG FREG GBNG GBSG "
                 "GITG GPNG GPSG HDLG PRAG RVLG SNEG TRCG").split()


def paper_adjacency(sigma, geometry, name):
    """Weighted adjacency of the article's graph, see paper_graph."""
    A = np.linalg.inv(sigma) if geometry == "SPD" else np.linalg.pinv(sigma)
    if name == "animals":
        A = np.abs(A)  # benchmark_gps.py keeps the sign of the coefficients
    tol = 1e-2 if geometry != "SPD" else {"animals": 1e-1, "gnss": 2.5e-2}[name]
    A[np.abs(A) < tol] = 0.0
    np.fill_diagonal(A, 0.0)
    return A


def paper_graph(sigma, geometry, name):
    """The graph as benchmark_animal.py / benchmark_gps.py build it at c9489d3:
    P = inv(Sigma) (pinv for the factor model), entries of |P| below 1e-2 (factor),
    1e-1 (SPD, animals) or 2.5e-2 (SPD, GNSS) set to zero, no diagonal, weighted by
    |P_ij| for animals and by P_ij, with its sign, for GNSS; modularity of the
    greedy communities (networkx), communities by label propagation."""
    import networkx as nx
    from networkx.algorithms import community as nx_comm

    A = paper_adjacency(sigma, geometry, name)
    G = nx.from_numpy_array(A)
    m = nx_comm.modularity(G, nx_comm.greedy_modularity_communities(G)) if G.number_of_edges() else float("nan")
    return G.number_of_edges(), m, [sorted(c) for c in nx_comm.label_propagation_communities(G)]


def n_edges(sigma, tol):
    P = np.linalg.inv(sigma)
    d = np.sqrt(np.diag(P))
    rho = -P / np.outer(d, d)
    off = ~np.eye(len(d), dtype=bool)
    return int((np.abs(rho[off]) > tol).sum() // 2)


def problem(geometry, p, k, X, df, lam, eps):
    if geometry == "SPD":
        manifold = HermitianPositiveDefinite(p)
        return manifold, (lambda s: graph_cost(s, X, df, lam, eps)), (lambda s: graph_egrad(s, X, df, lam, eps))
    manifold = FactorModelManifold(p, k)

    def cost(t):
        return graph_cost(factor_to_covariance(t), X, df, lam, eps)

    def egrad(t):
        return manifold.differential_adjoint(t, graph_egrad(factor_to_covariance(t), X, df, lam, eps))
    return manifold, cost, egrad


def covariance(geometry, x):
    return to_numpy(x if geometry == "SPD" else factor_to_covariance(x))


def main():
    args = parse_args()
    out = Path(args.storage_path)
    out.mkdir(parents=True, exist_ok=True)
    device = Device.from_str(args.backend)
    dev = lambda a: to_device(np.asarray(a, dtype=np.float64), device)  # noqa: E731

    repo = fetch_reference(Path(args.ref_cache))
    if not (out / "reference.npz").exists():
        run_reference(repo, out)
    ref = np.load(out / "reference.npz")
    meta = json.loads(str(ref["meta"]))

    traj, rows, communities, covariances = {}, [], {}, {}
    import scipy.io
    names = {"animals": [str(n) for n in np.hstack(np.hstack(  # as in benchmark_animal.py
                 scipy.io.loadmat(repo / "data" / "animals.mat")["names"]))],
             "gnss": GNSS_STATIONS}
    for tag, m in meta.items():
        name, method = tag.split("_")
        X = dev(ref[f"{name}_X"])
        p = X.shape[1]
        geometry, k, df, lam, eps = m["geometry"], m["rank"], m["df"], m["lambdas"][-1], m["eps"]
        last = len(m["lambdas"]) - 1
        pub_cost = ref[f"{tag}_seg{last}_cost"]
        pub_grad = ref[f"{tag}_seg{last}_gradnorm"]
        x_pub = (dev(ref[f"{tag}_sigma"]) if geometry == "SPD"
                 else [dev(ref[f"{tag}_theta{i}"]) for i in range(3)])

        # same problem? (hdrlib cost vs published cost at the published end point)
        manifold, cost, egrad = problem(geometry, p, k, X, df, lam, eps)
        f0 = float(to_numpy(cost(x_pub)))
        rel = abs(f0 - pub_cost[-1]) / abs(pub_cost[-1])
        if rel > 1e-9:
            sys.exit(f"{tag}: hdrlib cost {f0!r} != published {pub_cost[-1]!r} (rel {rel:.1e})")

        # step 2: continue on the same cost
        x_cont, h_cont = riemannian_conjugate_gradient(manifold, cost, egrad, x_pub,
                                                       max_iterations=args.max_iterations)
        # step 3: eps-homotopy from the published end point, scored on the exact cost
        x_hom, reasons, stages, done = x_pub, [], [], len(pub_cost) - 1
        for e in HOMOTOPY:
            man_e, cost_e, egrad_e = problem(geometry, p, k, X, df, lam, e)
            x_hom, h = riemannian_conjugate_gradient(man_e, cost_e, egrad_e, x_hom,
                                                     max_iterations=args.max_iterations)
            done += h["iterations"]
            # exact cost (eps of the article) at the end of the stage
            stages.append((done, float(to_numpy(cost(x_hom))), h["final_grad_norm"], e))
            reasons.append(f"{e:g}:{h['reason']}:{h['iterations']}:{h['final_grad_norm']:.1e}")
        f_hom = float(to_numpy(cost(x_hom)))
        f_cont = h_cont["cost"][-1]
        f_best = min(f_cont, f_hom, float(pub_cost.min()))

        c = np.concatenate([pub_cost, np.asarray(h_cont["cost"][1:])])
        g = np.concatenate([pub_grad, np.asarray(h_cont["grad_norm"][1:])])
        phase = np.r_[np.zeros(len(pub_cost), int), np.ones(len(h_cont["cost"]) - 1, int)]
        traj[f"{tag}_cost"], traj[f"{tag}_grad"], traj[f"{tag}_phase"] = c, g, phase
        with open(out / f"{tag}.dat", "w") as f:
            f.write("it\tgap\tgrad\tphase\n")
            for i, (ci, gi, ph) in enumerate(zip(c, g, phase)):
                f.write(f"{i}\t{max(ci - f_best, 1e-16):.6e}\t{gi:.6e}\t{ph}\n")
        # homotopy: one row per stage end, exact cost; grad = final gradient norm of the
        # smoothed problem of that stage (eps in the last column)
        with open(out / f"{tag}_homotopy.dat", "w") as f:
            f.write("it\tgap\tgrad\teps\n")
            f.write(f"{len(pub_cost) - 1}\t{max(float(pub_cost[-1]) - f_best, 1e-16):.6e}\t{float(pub_grad[-1]):.6e}\tnan\n")
            for it, fe, ge, e in stages:
                f.write(f"{it}\t{max(fe - f_best, 1e-16):.6e}\t{ge:.6e}\t{e:g}\n")
        rows.append({
            "config": tag, "geometry": geometry, "rank": k, "df": df, "lambda": lam,
            "pub_iterations": m["iterations"][-1], "pub_reason": m["reasons"][-1].strip(),
            "pub_cost": float(pub_cost[-1]), "pub_grad": float(pub_grad[-1]),
            "cont_iterations": h_cont["iterations"], "cont_reason": h_cont["reason"],
            "cont_cost": f_cont, "cont_grad": h_cont["final_grad_norm"],
            "homotopy_cost": f_hom, "homotopy": " ".join(reasons), "best_cost": f_best,
            "gap_pub": float(pub_cost[-1]) - f_best,
            "edges_pub": n_edges(covariance(geometry, x_pub), args.edge_tol),
            "edges_cont": n_edges(covariance(geometry, x_cont), args.edge_tol),
            "edges_best": n_edges(covariance(geometry, x_hom if f_hom <= f_cont else x_cont), args.edge_tol),
            "cost_check_rel": rel,
        })
        r = rows[-1]
        x_best = x_hom if f_hom <= f_cont else x_cont
        e_pub, m_pub, comm_pub = paper_graph(covariance(geometry, x_pub), geometry, name)
        e_best, m_best, comm_best = paper_graph(covariance(geometry, x_best), geometry, name)
        r.update({"paper_modularity": PAPER_MODULARITY[tag], "pub_graph_edges": e_pub, "pub_graph_modularity": m_pub,
                  "best_graph_edges": e_best, "best_graph_modularity": m_best})
        covariances[f"{tag}_published"] = covariance(geometry, x_pub)
        covariances[f"{tag}_best"] = covariance(geometry, x_best)
        if name == "animals":
            graph_tables.write(out, tag, names[name], *(paper_adjacency(covariances[f"{tag}_{e}"], geometry, name)
                                                        for e in ("published", "best")))
        communities[tag] = {"published_end_point": comm_pub, "best_point": comm_best}
        print(f"{tag:14s} published: {r['pub_iterations']:4d} it ({r['pub_reason']}), |grad| {r['pub_grad']:.1e}, "
              f"gap {r['gap_pub']:.3g}, edges {r['edges_pub']} -> continued: {r['cont_iterations']} it "
              f"({r['cont_reason']}), edges {r['edges_cont']}; best edges {r['edges_best']}", flush=True)

    np.savez(out / "trajectories.npz", **traj)
    np.savez(out / "covariances.npz", **covariances)
    # communities with node names, for comparison with the figures of the article
    named = {t: {k: [[names[t.split("_")[0]][i] for i in c] for c in v] for k, v in d.items()}
             for t, d in communities.items()}
    (out / "communities.json").write_text(json.dumps(named, indent=1, ensure_ascii=False))
    keys = list(rows[0])
    with open(out / "summary.tsv", "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[k]:.10g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    write_preview(out, [r["config"] for r in rows])
    (out / "convergence.json").write_text(json.dumps({
        "script": "3-learning/graph_factor/convergence/main.py",
        "args": {"reference": f"{REPO_URL}@{REF_COMMIT}", "reference_env": " ".join(REF_ENV),
                 "max_iterations": args.max_iterations, "homotopy": HOMOTOPY,
                 "edge_tol": args.edge_tol, "backend": args.backend},
    }, indent=2))


def write_preview(out: Path, tags):
    """Minimal PGFPlots preview (one panel per configuration); the dissertation
    figure is written by hand and reads the .dat tables."""
    panels = []
    for t in tags:
        panels.append(
            "\\nextgroupplot[title={" + t.replace("_", " ") + "}]\n"
            f"\\addplot+[mark=none] table[x=it, y=gap, restrict expr to domain={{\\thisrow{{phase}}}}{{0:0}}] {{{t}.dat}};\n"
            f"\\addplot+[mark=none, dashed] table[x=it, y=gap, restrict expr to domain={{\\thisrow{{phase}}}}{{1:1}}] {{{t}.dat}};")
    (out / "convergence.tex").write_text(
        "\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=2 by 5}, "
        "xmode=log, ymode=log, width=6cm, height=4cm, xlabel={iteration}, ylabel={$f-f^\\star$}]\n"
        + "\n".join(panels) + "\n\\end{groupplot}\n\\end{tikzpicture}\n")


if __name__ == "__main__":
    main()
