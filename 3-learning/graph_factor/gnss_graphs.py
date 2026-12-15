"""GNSS graphs at the hyperparameters chosen by the nested cross-validation.

    python gnss_graphs.py RESULTS/gnss TABLES

For each method and outer block, the model refitted on the training days at the
selected (nu, k, lambda) gives a precision matrix; its 2p largest partial
correlations (p stations, the set whose Jaccard index aggregate.py reports) are
its edges. Writes:

- ``gnss_graph_nodes.dat``: station, position in the figure of the article
  (tex/gnss_results.tex of ahippert/graphfactormodel, c9489d3; units of that
  figure), and its community for each method (greedy modularity on the edges
  present in at least MIN_BLOCKS blocks, 0 = isolated);
- ``gnss_map.png``: shaded relief under the stations, WINDOW in the same units,
  cut from the map of the article (WebObs/IPGP, SRTM/NASA elevation) and
  lightened;
- ``gnss_graph_<method>_edges.dat``: stations, number of outer blocks in which
  the edge is selected, mean partial correlation over the blocks.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np
from networkx.algorithms import community as nx_comm
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "convergence"))
import aggregate as A  # noqa: E402
from graph_tables import rename  # noqa: E402

STATIONS = ("BOMG BORG CASG CRAG DERG DSRG ENCG ENOG FERG FJAG FOAG FREG GBNG GBSG "
            "GITG GPNG GPSG HDLG PRAG RVLG SNEG TRCG").split()
POSITION = {
    "CASG": (3.5, 4), "GBNG": (2.3, 1.85), "FREG": (-2.75, 2.9), "CRAG": (.2, 1.8), "GITG": (-3.15, 2.05),
    "ENCG": (-3.55, .8), "ENOG": (-2.75, 1.15), "BOMG": (-2.1, .99), "SNEG": (-1.7, 1), "DERG": (-1.55, .85),
    "FERG": (-.95, .9), "GPNG": (-.05, .95), "HDLG": (1.75, .4), "BORG": (-2.2, .64), "DSRG": (-1.8, .46),
    "GPSG": (.4, -.45), "GBSG": (1.25, -.75), "PRAG": (-2.15, -1.66), "TRCG": (2.1, -1.65), "FOAG": (-1.64, -.15),
    "RVLG": (-2.48, .13), "FJAG": (-1.45, 1.5),
}
CRATER = (-2.06, .75)              # centre of the star in the figure of the article
MIN_BLOCKS = 3
MAP = Path(__file__).resolve().parents[2] / "data/graphs/graphfactormodel-c9489d3/tex/VIEW.GNSS_map-eps-converted-to.pdf"
MAP_EXTENT = (-5.561, 4.411, -4.701, 5.145)      # x0, x1, y0, y1 of the relief image, units of POSITION
WINDOW = (-4.2, 4.2, -2.35, 4.6)


def background(target):
    """Relief image of the map file, without its labels, cut to WINDOW."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-png", "-f", "1", "-l", "1", str(MAP), f"{tmp}/m"], check=True)
        relief = Image.open(f"{tmp}/m-000.png").convert("RGB")
    x0, x1, y0, y1 = MAP_EXTENT
    w, h = relief.size
    col = lambda x: (x - x0) / (x1 - x0) * w  # noqa: E731
    row = lambda y: (y1 - y) / (y1 - y0) * h  # noqa: E731
    size = [round(150 * (WINDOW[1] - WINDOW[0])), round(150 * (WINDOW[3] - WINDOW[2]))]
    cut = relief.resize(size, Image.LANCZOS, box=(col(WINDOW[0]), row(WINDOW[3]), col(WINDOW[1]), row(WINDOW[2])))
    cut = ImageEnhance.Color(cut).enhance(.75)
    Image.blend(cut, Image.new("RGB", cut.size, "white"), .42).save(target)


def main(results, tables):
    recs = A.load(results)
    chosen, _ = A.select(recs, key=lambda job: job[2])
    names = [STATIONS[i] for i in recs[0]["stations"]]
    p, blocks = len(names), sorted({o for o, _ in chosen})
    iu = np.triu_indices(p, 1)
    tables, community = Path(tables), {}
    for m in A.METHODS:
        count, rho = np.zeros(len(iu[0]), int), np.zeros(len(iu[0]))
        for o in blocks:
            P = chosen[(o, m)][1]["precision"]
            d = 1 / np.sqrt(np.diag(P))
            r = (-P * np.outer(d, d))[iu]
            count[np.argsort(-np.abs(r))[:2 * p]] += 1
            rho += r / len(blocks)
        keep = np.flatnonzero(count)
        with open(tables / f"gnss_graph_{m}_edges.dat", "w") as f:
            f.write("a\tb\tblocks\trho\n")
            for e in sorted(keep, key=lambda e: (count[e], abs(rho[e]))):      # most stable drawn last
                f.write(f"{names[iu[0][e]]}\t{names[iu[1][e]]}\t{count[e]}\t{rho[e]:.4f}\n")
        G = nx.Graph()
        G.add_nodes_from(range(p))
        G.add_weighted_edges_from((iu[0][e], iu[1][e], abs(rho[e])) for e in keep if count[e] >= MIN_BLOCKS)
        groups = [sorted(c) for c in nx_comm.greedy_modularity_communities(G, weight="weight") if len(c) > 1]
        groups.sort(key=lambda c: np.mean([POSITION[names[i]][0] for i in c]))          # west to east
        community[m] = [next((g for g, c in enumerate(groups, 1) if i in c), 0) for i in range(p)]
        print(f"{m}: {(count == len(blocks)).sum()} edges in every block, {(count >= MIN_BLOCKS).sum()} in at least {MIN_BLOCKS}")
        for c in groups:
            print("   ", " ".join(names[i] for i in c))
    reference = np.array(community["EGFM"])         # same number, hence same colour, for similar communities
    community = {m: reference if m == "EGFM" else rename(np.array(c), reference) for m, c in community.items()}
    background(tables / "gnss_map.png")
    with open(tables / "gnss_graph_nodes.dat", "w") as f:
        f.write("station\tx\ty\t" + "\t".join(A.METHODS) + "\n")
        for i, n in enumerate(names):
            f.write(f"{n}\t{POSITION[n][0]}\t{POSITION[n][1]}\t" + "\t".join(str(community[m][i]) for m in A.METHODS) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
