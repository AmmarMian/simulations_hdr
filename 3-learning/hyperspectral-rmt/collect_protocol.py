"""Tables of the pre-registered RMT validation protocol.

Reads <dir>/<scene>_<condition>/summary.json, condition in
    P-raw      matched chain, windows not centred (all methods)
    P-centred  matched chain, windows centred (all methods)
    R-base     published baseline chain (SCM, LW; centred, pyriemann-style K-means)
    R-rmt      published chain of the corrected mean (RMT; not centred)
and writes, in <dir>:
    cells.dat  scene condition method acc_mean acc_std miou_mean miou_std n
    plot.dat   the same means in numeric form for a dot plot: scene index
               (alphabetical, from 1), row (condition, 1 to 4, plus a small
               offset per method), method index (SCM, LW, LW-NL, RMT = 1..4)
    tests.dat  one row per hypothesis and scene: mean and std of the paired
               differences (seed by seed), number of seeds where it is > 0,
               and the p-value of a Wilcoxon signed-rank test.
Hypotheses (fixed before the runs, see the dissertation, ch. 2 vol. I):
    H1  the two published chains reproduce the published gap:
        R-rmt RMT - R-base SCM > 0
    H2  centring degrades each method: P-raw m - P-centred m > 0
    H3  with the same windows, RMT beats the best other method (best mean
        among SCM, LW, LW-NL in that condition): RMT - best > 0
    H4  the published K-means protocol alone changes RMT:
        R-rmt RMT - P-raw RMT != 0 (two-sided)
    python collect_protocol.py <dir>
"""
import json
import statistics as st
import sys
from pathlib import Path

from scipy.stats import wilcoxon

root = Path(sys.argv[1])
acc, miou = {}, {}
for summary in sorted(root.glob("*_*/summary.json")):
    scene, cond = summary.parent.name.split("_", 1)
    for r in json.loads(summary.read_text())["per_seed"]:
        acc.setdefault((scene, cond, r["method"]), {})[r["seed"]] = r["accuracy"]
        miou.setdefault((scene, cond, r["method"]), {})[r["seed"]] = r["mIoU"]

sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
with open(root / "cells.dat", "w") as f:
    f.write("scene\tcondition\tmethod\tacc_mean\tacc_std\tmiou_mean\tmiou_std\tn\n")
    for (scene, cond, m), v in sorted(acc.items()):
        a, u = list(v.values()), list(miou[(scene, cond, m)].values())
        f.write(f"{scene}\t{cond}\t{m}\t{st.mean(a):.4f}\t{sd(a):.4f}\t{st.mean(u):.4f}\t{sd(u):.4f}\t{len(a)}\n")


CONDS = ["P-raw", "P-centred", "R-base", "R-rmt"]
METHODS = ["SCM", "LW", "LW-NL", "RMT"]
OFFSET = {"SCM": -0.27, "LW": -0.09, "LW-NL": 0.09, "RMT": 0.27}
scenes = sorted({k[0] for k in acc})
with open(root / "plot.dat", "w") as f:
    f.write("scene\trow\tmethod\tacc_mean\tacc_std\n")
    for (scene, cond, m), v in sorted(acc.items()):
        a = list(v.values())
        f.write(f"{scenes.index(scene) + 1}\t{CONDS.index(cond) + 1 + OFFSET[m]:.2f}\t"
                f"{METHODS.index(m) + 1}\t{st.mean(a):.4f}\t{sd(a):.4f}\n")


def test(name, scene, x, y, alternative, label):
    seeds = sorted(set(x) & set(y))
    d = [x[s] - y[s] for s in seeds]
    p = wilcoxon(d, alternative=alternative).pvalue if any(d) else 1.0
    return (f"{name}\t{scene}\t{label}\t{st.mean(d):+.4f}\t{sd(d):.4f}\t"
            f"{sum(v > 0 for v in d)}\t{len(d)}\t{alternative}\t{p:.4g}\n")


rows = []
for scene in sorted({k[0] for k in acc}):
    g = lambda c, m: acc.get((scene, c, m), {})
    rows.append(test("H1", scene, g("R-rmt", "RMT"), g("R-base", "SCM"), "greater", "R-rmt RMT - R-base SCM"))
    for m in ("SCM", "LW", "LW-NL", "RMT"):
        rows.append(test("H2", scene, g("P-raw", m), g("P-centred", m), "greater", f"P-raw {m} - P-centred {m}"))
    for c in ("P-raw", "P-centred"):
        best = max(("SCM", "LW", "LW-NL"), key=lambda m: st.mean(g(c, m).values()))
        rows.append(test("H3", scene, g(c, "RMT"), g(c, best), "greater", f"{c} RMT - {c} {best}"))
    rows.append(test("H4", scene, g("R-rmt", "RMT"), g("P-raw", "RMT"), "two-sided", "R-rmt RMT - P-raw RMT"))
with open(root / "tests.dat", "w") as f:
    f.write("hypothesis\tscene\tcomparison\tmean_diff\tstd_diff\twins\tn\talternative\tp_value\n")
    f.writelines(rows)
print((root / "cells.dat").read_text())
print((root / "tests.dat").read_text())
