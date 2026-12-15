"""Collect the WHU-Hi runs into the tables and PGFPlots bodies of the dissertation figures.

Sources (qanat Mac runs of learning_hyperspectral_rmt):
  61  km_grid_lst_20261210  reference chain: random-label start, windows not centred, 5x5/7x7/9x9;
  65  whuhi_w5_variantes    5x5: start on drawn pixels (--init points), centred windows;
  69  whuhi_w79_variantes   the same two settings at 7x7 and 9x9.

    uv run python 3-learning/hyperspectral-rmt/collect_whuhi.py <out_dir>

Writes in <out_dir>: graines.dat (one row per scene, window, setting, method,
seed), ecarts.dat (RMT minus SCM and minus LW-NL, paired by seed: mean,
bootstrap 95 % interval, seeds won, Wilcoxon p), serie/F_* (reduced forest: each
method at its best chain setting, fig:learning-whuhi), serie/c/<scene>-<setting>.dat (precision by c,
fig:learning-whuhi-c) and serie/A5_* (full forests, one per scene, kept for reference).
"""
import json, glob, os, random, statistics as st, sys
from pathlib import Path
from scipy.stats import wilcoxon
R = Path(__file__).resolve().parents[2] / "results" / "learning_hyperspectral_rmt"
os.makedirs(sys.argv[1], exist_ok=True)
os.chdir(sys.argv[1])
SC = {"longkou": ("LongKou", 8), "hanchuan": ("HanChuan", 6), "honghu": ("HongHu", 12)}
cells = []  # (scene, w, chain, path)
for d in sorted(glob.glob(str(R / "km_grid_lst_20261210/*_d*_w?"))):
    s, dd, w = Path(d).name.split("_"); cells.append((s, int(w[1:]), "brute", d))
for d in sorted(glob.glob(str(R / "whuhi_w5_variantes/*_*"))):
    s, v = Path(d).name.split("_"); cells.append((s, 5, {"points": "pixels", "centred": "centree"}[v], d))
for d in sorted(glob.glob(str(R / "whuhi_w79_variantes/*_*_w?"))):
    s, v, w = Path(d).name.split("_"); cells.append((s, int(w[1:]), {"points": "pixels", "centred": "centree"}[v], d))
long = []
for s, w, ch, d in cells:
    j = json.load(open(Path(d) / "summary.json"))
    for p in j["per_seed"]:
        long.append((s, w, ch, p["method"], p["seed"], p["accuracy"]))
def c_ratio(s, w): return SC[s][1] / (w * w)
with open("graines.dat", "w") as f:
    f.write("scene\tsi\tw\tc\tchaine\tmethode\tmi\tgraine\tacc\n")
    for s, w, ch, m, g, a in long:
        f.write(f"{s}\t{list(SC).index(s)+1}\t{w}\t{c_ratio(s,w):.3f}\t{ch}\t{m}\t{['SCM','LW','LW-NL','RMT'].index(m)+1}\t{g}\t{a:.4f}\n")
rng = random.Random(0)
def boot(d, n=10000):
    b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(n)); return b[int(.025*n)], b[int(.975*n)]
with open("ecarts.dat", "w") as f:
    f.write("scene\tsi\tw\tc\tchaine\tcontre\tmoy\tlo\thi\tgagne\tp\n")
    for s in SC:
        for ch in ("brute", "pixels", "centree"):
            for w in (5, 7, 9):
                by = {}
                for S, W, CH, m, g, a in long:
                    if (S, W, CH) == (s, w, ch): by.setdefault(m, {})[g] = a
                if not by: continue
                for other in ("SCM", "LW-NL"):
                    d = [by["RMT"][g] - by[other][g] for g in sorted(by["RMT"])]
                    lo, hi = boot(d)
                    f.write(f"{s}\t{list(SC).index(s)+1}\t{w}\t{c_ratio(s,w):.3f}\t{ch}\t{other}\t{st.mean(d):.4f}\t{lo:.4f}\t{hi:.4f}\t{sum(x>0 for x in d)}\t{wilcoxon(d).pvalue:.3f}\n")
print(len(long), "lignes")

XR = {"longkou": (0, 1), "hanchuan": (0, 1), "honghu": (0, 1)}
os.makedirs('serie', exist_ok=True)
acc = {}
for s, w, ch, m, g, a in long: acc.setdefault((s, w, ch), {}).setdefault(m, {})[g] = a
# ======================= v5 : precision globale, graines visibles, intervalle de Student
TQ = 2.262  # quantile 97,5 % de Student a 9 degres de liberte
STY5 = {"LW": ("diamond*", "mLW", "mLW", 2.6), "LW-NL": ("square*", "mNL", "mNL", 2.0),
        "SCM": ("*", "mSCM", "white", 2.3), "RMT": ("*", "mRMT", "mRMT", 2.4)}
DOT5 = {"LW": "mLW!45", "LW-NL": "mNL!45", "SCM": "mSCM!45", "RMT": "mRMT!45"}
OFF5 = {"LW": -.42, "LW-NL": -.14, "SCM": .14, "RMT": .42}
CH5 = {"brute": "référence", "pixels": "départ sur pixels", "centree": "fenêtres centrées"}
for s in SC:
    y = 0
    with open(f"serie/A5_{s}.tex", "w") as f:
        for gi, w in enumerate((5, 7, 9)):
            chs = [ch for ch in ("brute", "pixels", "centree") if (s, w, ch) in acc]
            cv = f"{c_ratio(s,w):.2f}".replace(".", ",")
            y += .9 if gi == 0 else 1.7
            f.write(f"\\node[bande] at (axis cs:\\xg,{y:.2f}) {{fenêtre ${w}\\times{w}$}};\n")
            f.write(f"\\node[bandec] at (axis cs:\\Axmax,{y:.2f}) {{$\\cratio={cv}$}};\n")
            f.write(f"\\draw[plencre!55, line width=.35pt] (axis cs:\\xg,{y+.42:.2f}) -- (axis cs:\\Axmax,{y+.42:.2f});\n")
            for k, ch in enumerate(chs):
                y += 1.55
                if k > 0:
                    f.write(f"\\draw[plencre!14, line width=.3pt, dash pattern=on .6pt off 1.6pt] (axis cs:\\xgi,{y-.775:.2f}) --(axis cs:\\Axmax,{y-.775:.2f});\n")
                f.write(f"\\node[rangee] at (axis cs:\\xg,{y:.2f}) {{{CH5[ch]}}};\n")
                b = acc[(s, w, ch)]
                for m in ("LW", "LW-NL", "SCM", "RMT"):
                    mk, col, fill, ms = STY5[m]; v = list(b[m].values()); yy = y + OFF5[m]
                    mu = st.mean(v); h = TQ * st.stdev(v) / len(v) ** .5
                    for x in v:
                        f.write(f"\\fill[{DOT5[m]}] (axis cs:{x:.4f},{yy:.2f}) circle (1.05pt);\n")
                    f.write(f"\\draw[{col}, line width=1.1pt] (axis cs:{mu-h:.4f},{yy:.2f}) -- (axis cs:{mu+h:.4f},{yy:.2f});\n")
                    f.write(f"\\addplot[only marks, mark={mk}, mark size={ms}pt, {col}, mark options={{fill={fill}, line width=.75pt}}] coordinates {{({mu:.4f},{yy:.2f})}};\n")
    open(f"serie/A5_{s}_ymax.tex", "w").write(f"\\def\\Aymax{{{y+.95:.2f}}}\\def\\Axmin{{{XR[s][0]}}}\\def\\Axmax{{{XR[s][1]}}}\n")

def tci(v):
    return st.mean(v), TQ * st.stdev(v) / len(v) ** .5


# ======================= E : precision selon c, un tableau par (scene, reglage) : moyenne et
# demi-intervalle de Student, une ligne par fenetre (9x9, 7x7, 5x5 : c croissant).
SLUG = {"LW": "lw", "LW-NL": "lwnl", "SCM": "scm", "RMT": "rmt"}
os.makedirs("serie/c", exist_ok=True)
for s in SC:
    for ch in ("brute", "pixels", "centree"):
        with open(f"serie/c/{s}-{ch}.dat", "w") as f:
            f.write("k w c " + " ".join(f"{g} {g}_ic" for g in SLUG.values()) + "\n")
            for k, w in enumerate((9, 7, 5), 1):
                vals = [tci(list(acc[(s, w, ch)][m].values())) for m in SLUG]
                f.write(f"{k} {w} {c_ratio(s, w):.3f} " + " ".join(f"{mu:.4f} {h:.4f}" for mu, h in vals) + "\n")

# ======================= F : foret reduite. Par (scene, fenetre), chaque methode a son
# meilleur reglage de la chaine (moyenne sur 10 graines la plus haute) ; une ligne par methode,
# un panneau par scene ; graines en petits points, moyenne +- ecart type ; la forme du marqueur
# dit le reglage.
STYF = {"LW": "mLW", "LW-NL": "mNL", "SCM": "mSCM", "RMT": "mRMT"}
MKF = {"brute": "*", "pixels": "triangle*", "centree": "square*"}
for s in SC:
    with open(f"serie/F_{s}.tex", "w") as f:
        for k, w in enumerate((5, 7, 9)):
            cv = f"{c_ratio(s, w):.2f}".replace(".", "{,}")
            f.write(f"\\whuGroupe{{{5.5 * k:g}}}{{{w}}}{{{cv}}}\n")
            for j, m in enumerate(("LW", "LW-NL", "SCM", "RMT"), 1):
                ch = max(("brute", "pixels", "centree"), key=lambda c: st.mean(acc[(s, w, c)][m].values()))
                v = list(acc[(s, w, ch)][m].values())
                mu, sd, yy, col = st.mean(v), st.stdev(v), 5.5 * k + j, STYF[m]
                for x in v:
                    f.write(f"\\fill[{col}!40] (axis cs:{x:.4f},{yy}) circle (.8pt);\n")
                f.write(f"\\draw[{col}, line width=1.2pt] (axis cs:{mu-sd:.4f},{yy}) -- (axis cs:{mu+sd:.4f},{yy});\n")
                fill = col if ch == "brute" else "white"
                f.write(f"\\addplot[only marks, mark={MKF[ch]}, mark size=2.2pt, {col}, mark options={{fill={fill}, line width=.8pt}}] coordinates {{({mu:.4f},{yy})}};\n")
