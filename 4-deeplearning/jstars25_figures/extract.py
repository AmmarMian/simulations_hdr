# Numbers of the GPR figures of JSTARS25 (D. Jafuno's thesis), read back from
# the tikzplotlib exports of the article sources, for the SPDnet chapter.
#
# The GPR data are not distributable and the raw per-draw results were not
# kept with the article, so the chapter figures are redrawn from what the
# article plotted, nothing more:
#   - Multiratio.tex, Multierror_percentage.tex: mean accuracy over 100 draws
#     and the 5 % / 95 % quantile band, per method and abscissa;
#   - Multiboxplot_da_{elv,frq,grd,sand}.tex: boxplot of the 100 draws per
#     method (quartiles, median, whisker ends, outliers), scenarios A to D.
# Methods are identified by their colour in the export, as in the legend
# printed in the article (orange = ResNet-34 re-trained, green = fine-tuned;
# the commented legends of Multierror_percentage.tex swap the two, the
# printed figure shares the legend of Multiratio.tex).
#
# Usage: uv run python 4-deeplearning/jstars25_figures/extract.py <figures dir> <out dir>

import os
import re
import sys
from collections import defaultdict

METHODS = ["scnn", "rrt", "rft", "rcnet", "srcnet"]  # box positions 0..4
COLOURS = {"steelblue": "scnn", "darkorange": "rrt", "forestgreen": "rft",
           "crimson": "rcnet", "mediumpurple": "srcnet"}
SCENARIOS = {"elv": "A", "frq": "B", "grd": "C", "sand": "D"}
TITLES = {"A": "A. hauteur du radar", "B": "B. fréquence", "C": "C. gravier sec contre gravier",
          "D": "D. sable humide contre sable sec"}
NUM = r"-?[0-9.]+(?:e-?[0-9]+)?"


def method_of(options):
    for prefix, name in COLOURS.items():
        if prefix in options:
            return name
    raise ValueError(options)


def curves(path):
    text = open(path).read()
    bands = {}
    for options, body in re.findall(r"\\path \[([^\]]*)\]\n(.*?)--cycle;", text, re.S):
        ys = defaultdict(list)
        for x, y in re.findall(rf"\(axis cs:({NUM}),({NUM})\)", body):
            ys[float(x)].append(float(y))
        bands[method_of(options)] = {x: (min(v), max(v)) for x, v in ys.items()}
    rows = []
    for options, body in re.findall(r"\\addplot \[([^\]]*)\]\ntable \{%\n(.*?)\};", text, re.S):
        m = method_of(options)
        for x, y in re.findall(rf"({NUM}) ({NUM})", body):
            lo, hi = bands[m][float(x)]
            rows.append((m, float(x), float(y), lo, hi))
    return rows


def boxes(path):
    text = open(path).read()
    box = {}
    for _, body in re.findall(r"\\path \[draw=black, fill=([a-z]+)\]\n(.*?)--cycle;", text, re.S):
        pts = [(float(x), float(y)) for x, y in re.findall(rf"\(axis cs:({NUM}),({NUM})\)", body)]
        i = round(sum(p[0] for p in pts) / len(pts))
        box[i] = {"q1": min(p[1] for p in pts), "q3": max(p[1] for p in pts), "out": []}
    for options, body in re.findall(r"\\addplot \[([^\]]*)\]\ntable \{%\n(.*?)\};", text, re.S):
        pts = [(float(x), float(y)) for x, y in re.findall(rf"({NUM}) ({NUM})", body)]
        if "only marks" in options:
            for x, y in pts:
                box[round(x)]["out"].append(y)
        elif len(pts) == 2 and pts[0][0] == pts[1][0]:  # whisker: from a quartile to its end
            b = box[round(pts[0][0])]
            start, end = pts[0][1], pts[1][1]
            if end != start:  # a zero-length whisker (end on the quartile) is set below
                b["lo" if end < start else "hi"] = end
        elif len(pts) == 2 and abs(pts[1][0] - pts[0][0] - .5) < 1e-9:  # median across the box
            box[round((pts[0][0] + pts[1][0]) / 2)]["med"] = pts[0][1]
        # caps (width .25) carry no new value
    for b in box.values():
        b.setdefault("lo", b["q1"])
        b.setdefault("hi", b["q3"])
    return box


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for name, tag in (("Multiratio", "ratio"), ("Multierror_percentage", "erreurs")):
        with open(os.path.join(out, f"{tag}.dat"), "w") as f:
            f.write("method x mean q05 q95\n")
            for m, x, y, lo, hi in sorted(curves(os.path.join(src, name + ".tex"))):
                f.write(f"{m} {x:g} {y:.4f} {lo:.4f} {hi:.4f}\n")
    with open(os.path.join(out, "decalage.dat"), "w") as f, \
         open(os.path.join(out, "decalage_atypiques.dat"), "w") as g:
        f.write("scenario method row lo q1 med q3 hi\n")
        g.write("scenario method row acc\n")
        for key, sc in SCENARIOS.items():
            for i, b in sorted(boxes(os.path.join(src, f"Multiboxplot_da_{key}.tex")).items()):
                f.write(f"{sc} {METHODS[i]} {i} {b['lo']} {b['q1']} {b['med']} {b['q3']} {b['hi']}\n")
                for y in b["out"]:
                    g.write(f"{sc} {METHODS[i]} {i} {y}\n")
    # wide tables for PGFPlots: one row per abscissa, columns <method>, <method>_lo, <method>_hi
    for tag in ("ratio", "erreurs"):
        rows = [l.split() for l in open(os.path.join(out, f"{tag}.dat")).read().split("\n")[1:] if l]
        xs = sorted({float(r[1]) for r in rows})
        cell = {(r[0], float(r[1])): r[2:] for r in rows}
        with open(os.path.join(out, f"{tag}_large.dat"), "w") as f:
            f.write("x " + " ".join(f"{m} {m}_lo {m}_hi" for m in METHODS) + "\n")
            for x in xs:
                f.write(f"{x:g} " + " ".join(" ".join(cell[(m, x)]) for m in METHODS) + "\n")
    # boxplot body: one groupplot panel per scenario, one row per method
    ours = {"rcnet", "srcnet"}
    with open(os.path.join(out, "decalage_corps.tex"), "w") as f:
        f.write("% generated by 4-deeplearning/jstars25_figures/extract.py\n")
        table = [l.split() for l in open(os.path.join(out, "decalage.dat")).read().split("\n")[1:] if l]
        odd = [l.split() for l in open(os.path.join(out, "decalage_atypiques.dat")).read().split("\n")[1:] if l]
        for k, sc in enumerate(SCENARIOS.values()):
            f.write(f"\\nextgroupplot[title={{{TITLES[sc]}}}" + ("" if k % 2 == 0 else ", yticklabels={}") + "]\n")
            for scen, m, i, lo, q1, med, q3, hi in table:
                if scen != sc:
                    continue
                c = "ctdefinition" if m in ours else "plencre"
                f.write(f"\\draw[{c}, line width=.5pt] (axis cs:{lo},{i}) -- (axis cs:{hi},{i});\n")
                f.write(f"\\draw[{c}, line width=3.2pt] (axis cs:{q1},{i}) -- (axis cs:{q3},{i});\n")
                f.write(f"\\draw[white, line width=1pt] (axis cs:{med},{float(i) - .17}) -- (axis cs:{med},{float(i) + .17});\n")
                pts = " ".join(f"({y},{j})" for s2, m2, j, y in odd if s2 == sc and m2 == m)
                if pts:
                    f.write(f"\\addplot[only marks, mark=o, mark size=1.1pt, {c}, line width=.4pt] coordinates {{{pts}}};\n")
    for tag in ("ratio", "erreurs", "decalage"):
        print(open(os.path.join(out, f"{tag}.dat")).read())
