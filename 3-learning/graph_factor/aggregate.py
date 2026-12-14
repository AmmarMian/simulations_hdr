"""Aggregate protocol.py results (selection on validation scores only).

    python aggregate.py gnss  RESULTS/gnss  [TABLES]
    python aggregate.py synth RESULTS/synth [TABLES]

With TABLES, the numbers printed are also written there as tab-separated
tables for pgfplots (gnss_*.dat, synth_*.dat).
"""
from __future__ import annotations

import glob
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as P  # noqa: E402

METHODS = {"GGM": ("spd", True), "EGM": ("spd", False), "GGFM": ("factor", True), "EGFM": ("factor", False)}


def method_of(geometry, nu):
    for name, (g, gauss) in METHODS.items():
        if g == geometry and gauss == math.isinf(nu):
            return name


def load(directory):
    # Pickles written by protocol.py in our own results directory, not external input.
    recs = []
    for f in glob.glob(f"{directory}/*.pkl"):
        with open(f, "rb") as h:
            recs.append(pickle.load(h))
    return recs


def select(recs, key):
    """For each (dataset/outer key, method): candidate (nu, k, lambda index) -> mean
    validation score over inner folds; refit record per candidate."""
    val = defaultdict(lambda: defaultdict(list))
    refit = {}
    for r in recs:
        kind, d, o, i, g, nu, k = r["job"]
        m = method_of(g, nu)
        group = key(r["job"])
        for li, step in enumerate(r["path"]):
            cand = (nu, k, li)
            if i == "refit":
                refit[(group, m, cand)] = step
            else:
                val[(group, m)][cand].append(step["score_mean"])
    chosen = {}
    for (group, m), cands in val.items():
        complete = {c: np.mean(v) for c, v in cands.items() if len(v) == len(next(iter(cands.values())))}
        best = max(complete, key=complete.get)
        chosen[(group, m)] = (best, refit.get((group, m, best)))
    return chosen, refit


def jaccard_top(P1, P2, E):
    def top(Pm):
        d = 1 / np.sqrt(np.abs(np.diag(Pm)))
        A = np.abs(Pm * np.outer(d, d))
        iu = np.triu_indices_from(A, 1)
        return set(np.argsort(-A[iu])[:E])
    a, b = top(P1), top(P2)
    return len(a & b) / len(a | b)


def _write(path, header, rows):
    with open(path, "w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in r) + "\n")


def gnss(directory, tables=None):
    recs = load(directory)
    chosen, refit = select(recs, key=lambda job: job[2])
    inc, stations = P.gnss_increments()
    idx = np.arange(inc.shape[0])
    folds = P.blocked_folds(idx, P.GNSS["outer"], P.GNSS["gap"])
    rows = defaultdict(dict)
    flags = 0
    for (o, m), (cand, step) in sorted(chosen.items(), key=lambda t: (t[0][1], t[0][0])):
        if step is None:
            continue
        ll = step["loglik"]
        train, test = folds[o]
        tr, te = P.standardise(inc[train], inc[test])
        norm_tr = np.sqrt(np.nanmean(tr ** 2, axis=1))
        norm_te = np.sqrt(np.nanmean(te ** 2, axis=1))
        rough = norm_te > np.nanquantile(norm_tr, 0.99)
        flags += step["grad"] > 1e-3
        rows[m][o] = dict(all=np.nanmean(ll), calm=np.nanmean(ll[~rough]), rough=np.nanmean(ll[rough]) if rough.any() else np.nan,
                          n_rough=int(rough.sum()), nu=cand[0], k=cand[1], lam=P.LAMBDAS[cand[2]], grad=step["grad"],
                          precision=step["precision"])
    print(f"GNSS : {len(stations)} stations, {inc.shape[0]} jours ; runs choisis au-dessus de grad 1e-3 : {flags}")
    print("log-vraisemblance de test par jour, moyenne ± é.-t. sur les 5 blocs externes")
    for part in ["all", "calm", "rough"]:
        print(f"  [{part}]", "  ".join(f"{m} {np.nanmean([rows[m][o][part] for o in rows[m]]):7.2f} ± {np.nanstd([rows[m][o][part] for o in rows[m]]):.2f}" for m in METHODS if m in rows))
    print("  jours agités par bloc :", [rows["GGM"][o]["n_rough"] for o in sorted(rows["GGM"])])
    for a, b in [("EGM", "GGM"), ("EGFM", "EGM")]:
        for part in ["calm", "rough"]:
            d = [rows[a][o][part] - rows[b][o][part] for o in sorted(rows[a])]
            print(f"  {a} − {b} [{part}]: " + " ".join(f"{x:+.2f}" for x in d))
    print("différences appariées par bloc (toutes les journées)")
    for a, b in [("EGM", "GGM"), ("GGFM", "GGM"), ("EGFM", "EGM"), ("EGFM", "GGM")]:
        if a in rows and b in rows:
            d = [rows[a][o]["all"] - rows[b][o]["all"] for o in sorted(rows[a])]
            print(f"  {a} − {b}: " + " ".join(f"{x:+.2f}" for x in d) + f"   moyenne {np.mean(d):+.2f}")
    print("hyperparamètres choisis (ν, k, λ) par bloc")
    for m in METHODS:
        if m in rows:
            print(f"  {m}: " + "  ".join(f"({rows[m][o]['nu']:g},{rows[m][o]['k']},{rows[m][o]['lam']:.3g})" for o in sorted(rows[m])))
    E = 2 * len(stations)
    print(f"stabilité : Jaccard moyen des {E} plus fortes corrélations partielles entre blocs externes")
    for m in METHODS:
        if m in rows:
            Ps = [rows[m][o]["precision"] for o in sorted(rows[m])]
            js = [jaccard_top(Ps[a], Ps[b], E) for a in range(len(Ps)) for b in range(a + 1, len(Ps))]
            print(f"  {m}: {np.mean(js):.2f} ± {np.std(js):.2f}")
            rows[m]["jaccard"] = (float(np.mean(js)), float(np.std(js)))
    if tables:
        out = Path(tables)
        out.mkdir(parents=True, exist_ok=True)
        folds_ = sorted(o for o in rows["GGM"] if o != "jaccard")
        _write(out / "gnss_folds.dat", ["method", "mi", "fold", "all", "calm", "rough", "n_rough", "nu", "k", "lam", "grad"],
               [(m, mi + 1, o + 1, rows[m][o]["all"], rows[m][o]["calm"], rows[m][o]["rough"], rows[m][o]["n_rough"],
                 rows[m][o]["nu"], rows[m][o]["k"] if rows[m][o]["k"] is not None else "nan", rows[m][o]["lam"], rows[m][o]["grad"])
                for mi, m in enumerate(METHODS) for o in folds_])
        pairs = [("EGM", "GGM"), ("GGFM", "GGM"), ("EGFM", "EGM"), ("EGFM", "GGM")]
        _write(out / "gnss_diffs.dat", ["pair", "pi", "fold", "all", "calm", "rough"],
               [(f"{a}-{b}", pi + 1, o + 1, rows[a][o]["all"] - rows[b][o]["all"], rows[a][o]["calm"] - rows[b][o]["calm"],
                 rows[a][o]["rough"] - rows[b][o]["rough"]) for pi, (a, b) in enumerate(pairs) for o in folds_])
        _write(out / "gnss_summary.dat", ["method", "mi", "all_mean", "all_sd", "calm_mean", "calm_sd", "rough_mean", "rough_sd",
                                          "jaccard_mean", "jaccard_sd"],
               [(m, mi + 1, *[f(np.array([rows[m][o][part] for o in folds_], float)) for part in ("all", "calm", "rough")
                              for f in (np.nanmean, np.nanstd)], *rows[m]["jaccard"]) for mi, m in enumerate(METHODS)])


def synth(directory, tables=None):
    recs = load(directory)
    chosen, refit = select(recs, key=lambda job: job[1])
    table = defaultdict(lambda: defaultdict(list))
    flags = defaultdict(int)
    for (d, m), (cand, step) in chosen.items():
        if step is None:
            continue
        oracle = max((s for (g2, m2, c), s in refit.items() if g2 == d and m2 == m), key=lambda s: s["f1"])
        cfg = d[:3]
        table[cfg][m].append((d[3], step["auc"], step["f1"], oracle["auc"], oracle["f1"]))
        flags[m] += step["grad"] > 1e-3
    print("F1 (|E| plus fortes) au λ choisi par validation croisée [borne oracle], moyenne ± é.-t. sur les tirages")
    for cfg in sorted(table):
        line = f"{'/'.join(map(str, cfg)):16s}"
        for m in METHODS:
            v = np.array([x[1:] for x in sorted(table[cfg][m])])
            if len(v):
                line += f"  {m} {v[:, 1].mean():.2f}±{v[:, 1].std():.2f} [{v[:, 3].mean():.2f}]"
        print(line)
    print("différences appariées de F1 (choix par validation), moyenne et nb de tirages où a > b")
    for a, b in [("EGM", "GGM"), ("GGFM", "GGM"), ("EGFM", "EGM")]:
        parts = []
        for cfg in sorted(table):
            A = dict((x[0], x[2]) for x in table[cfg][a])
            B = dict((x[0], x[2]) for x in table[cfg][b])
            common = sorted(set(A) & set(B))
            dd = np.array([A[t] - B[t] for t in common])
            if len(dd):
                parts.append(f"{'/'.join(map(str, cfg))} {dd.mean():+.3f} ({(dd > 0).sum()}/{len(dd)})")
        print(f"  {a} − {b}: " + " ; ".join(parts))
    print("runs choisis au-dessus de grad 1e-3 :", dict(flags))
    if tables:
        out = Path(tables)
        out.mkdir(parents=True, exist_ok=True)
        rows_f1, rows_d = [], []
        for ci, cfg in enumerate(sorted(table)):
            for mi, m in enumerate(METHODS):
                v = np.array([x[1:] for x in sorted(table[cfg][m])])
                if len(v):
                    rows_f1.append((*map(str, cfg), ci + 1, m, mi + 1, v[:, 1].mean(), v[:, 1].std(), v[:, 3].mean(), len(v)))
            for pi, (a, b) in enumerate([("EGM", "GGM"), ("GGFM", "GGM"), ("EGFM", "EGM")]):
                A = dict((x[0], x[2]) for x in table[cfg][a])
                B = dict((x[0], x[2]) for x in table[cfg][b])
                dd = np.array([A[t] - B[t] for t in sorted(set(A) & set(B))])
                if len(dd):
                    rows_d.append((*map(str, cfg), ci + 1, f"{a}-{b}", pi + 1, dd.mean(), dd.std(), int((dd > 0).sum()), len(dd)))
        _write(out / "synth_f1.dat", ["graph", "law", "n", "ci", "method", "mi", "f1_mean", "f1_sd", "oracle_mean", "draws"], rows_f1)
        _write(out / "synth_diffs.dat", ["graph", "law", "n", "ci", "pair", "pi", "mean", "sd", "wins", "draws"], rows_d)
        _write(out / "synth_flags.dat", ["method", "above_1e-3"], [(m, flags.get(m, 0)) for m in METHODS])


if __name__ == "__main__":
    {"gnss": gnss, "synth": synth}[sys.argv[1]](sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
