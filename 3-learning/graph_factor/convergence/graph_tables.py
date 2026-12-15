"""Drawable tables of the graphs at the two end points of one configuration.

``write(out, tag, names, published, best)`` takes the two weighted adjacency
matrices and writes, for pgfplots/TikZ and for the docs action:

- ``graph_<tag>_nodes.dat``: node, name, French name, position (cm, the same for
  both graphs so that they can be compared), and community in each graph
  (0 = isolated node). A community of the second graph takes the number of the
  community of the first one it shares most nodes with;
- ``graph_<tag>_{published,best}_edges.dat``: node pairs and weight, relative to
  the largest weight of the graph.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
from networkx.algorithms import community as nx_comm

WIDTH, HEIGHT = 6.0, 5.2           # cm, one panel of the dissertation figure
CHAR, LINE = 0.125, 0.36           # cm, size of a letter and of a line of label
CELL = np.array([1.05, 0.62])      # cm, room taken by one label in the layout

FRENCH = {
    "Elephant": "éléphant", "Rhino": "rhinocéros", "Horse": "cheval", "Cow": "vache",
    "Camel": "chameau", "Giraffe": "girafe", "Chimp": "chimpanzé", "Gorilla": "gorille",
    "Mouse": "souris", "Squirrel": "écureuil", "Tiger": "tigre", "Lion": "lion", "Cat": "chat",
    "Dog": "chien", "Wolf": "loup", "Seal": "phoque", "Dolphin": "dauphin", "Robin": "rouge-gorge",
    "Eagle": "aigle", "Chicken": "poule", "Salmon": "saumon", "Trout": "truite", "Bee": "abeille",
    "Iguana": "iguane", "Alligator": "alligator", "Butterfly": "papillon", "Ant": "fourmi",
    "Finch": "pinson", "Penguin": "manchot", "Cockroach": "cafard", "Whale": "baleine",
    "Ostrich": "autruche", "Deer": "cerf",
}


def communities(A):
    """Label propagation, as in the benchmark scripts; singletons get 0."""
    out = np.zeros(len(A), int)
    groups = [sorted(c) for c in nx_comm.label_propagation_communities(nx.from_numpy_array(A)) if len(c) > 1]
    for i, c in enumerate(sorted(groups, key=lambda c: (-len(c), c)), start=1):
        out[c] = i
    return out


def rename(labels, reference):
    """Number the communities of `labels` after those of `reference` they overlap most."""
    out, free = np.zeros_like(labels), set(range(1, reference.max() + 1))
    spare = reference.max() + 1
    groups = sorted(set(labels) - {0}, key=lambda g: -(labels == g).sum())
    for g in groups:
        counts = {r: int((reference[labels == g] == r).sum()) for r in free}
        best = max(counts, key=lambda r: (counts[r], -r), default=None)
        if best is None or counts[best] == 0:
            best, spare = spare, spare + 1
        free.discard(best)
        out[labels == g] = best
    return out


def layout(A, names):
    """Positions in cm: springs on the edges, repulsion between all labels, inside the panel.

    Distances are measured in label footprints (CELL), wider than high, so that
    a cluster spreads sideways instead of piling its labels up.
    """
    G = nx.from_numpy_array((A > 0).astype(float))
    half = np.array([[len(n) * CHAR / 2 + .08, LINE / 2] for n in names]) / CELL
    box = np.array([WIDTH, HEIGHT]) / CELL
    start = np.array([v for _, v in sorted(nx.spring_layout(G, k=0.5, iterations=500, seed=3).items())])
    pos = half + (start - start.min(0)) / np.ptp(start, axis=0) * (box - 2 * half)
    edge, steps = (A > 0), 4000
    for t in range(steps):
        d = pos[:, None] - pos[None]
        r = np.linalg.norm(d, axis=-1) + np.eye(len(pos))
        repulsion = 0.8 / r ** 3 + 12.0 * np.maximum(1.05 - r, 0)
        spring = np.where(edge, np.maximum(r - 1.2, 0) * 0.12, 0)
        force = (d / r[..., None] * (repulsion - spring)[..., None]).sum(1)
        step = 0.15 * (1 - t / steps)
        length = np.linalg.norm(force, axis=1, keepdims=True)
        pos = np.clip(pos + force * np.minimum(step / np.maximum(length, 1e-9), step), half, box - half)
    return pos * CELL


def write(out: Path, tag, names, published, best):
    french = [FRENCH.get(n, n) for n in names]
    pos = layout(published, french)
    c_pub = communities(published)
    c_best = rename(communities(best), c_pub)
    with open(out / f"graph_{tag}_nodes.dat", "w") as f:
        f.write("node\tname\tnom\tx\ty\tpublished\tbest\n")
        for i, n in enumerate(names):
            f.write(f"{i}\t{n}\t{french[i]}\t{pos[i, 0]:.3f}\t{pos[i, 1]:.3f}\t{c_pub[i]}\t{c_best[i]}\n")
    for key, A in (("published", published), ("best", best)):
        with open(out / f"graph_{tag}_{key}_edges.dat", "w") as f:
            f.write("i\tj\tweight\n")
            for i, j in zip(*np.nonzero(np.triu(A))):
                f.write(f"{i}\t{j}\t{A[i, j] / A.max():.4f}\n")
