# The MDM figure, shared by mdm.py (at the end of a run) and action_plot_mdm.py
# (redrawn from scores.json, without recomputing anything).

import matplotlib.pyplot as plt

METHODS = ("SCM", "LW", "LW-NL", "RMT")
SCORES = ("OA", "AA", "kappa")
PROTOCOL_STYLE = {"method": "-", "mean": "--"}
PROTOCOL_NAME = {"method": "triplet du K-means", "mean": "moyenne seule"}


def _short(scene):
    return {"whuhi-longkou": "LongKou", "whuhi-hanchuan": "HanChuan",
            "whuhi-honghu": "HongHu"}.get(scene, scene)


def draw(results, scenes=None, methods=METHODS, protocols=("method", "mean")):
    """OA, AA and kappa against n: one row per scene, one column per score."""
    if scenes is None:
        scenes = list(dict.fromkeys(r["scene"] for r in results))
    figure, axes = plt.subplots(
        len(scenes), len(SCORES), figsize=(7.2, 2.2 * len(scenes) + 0.8),
        squeeze=False, sharex=True,
    )
    colours = dict(zip(METHODS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for row, scene in enumerate(scenes):
        for column, score in enumerate(SCORES):
            axis = axes[row, column]
            for method in methods:
                for protocol in protocols:
                    points = sorted(
                        (r["n_train"], r[score]) for r in results
                        if r["scene"] == scene and r["method"] == method
                        and r["protocol"] == protocol
                    )
                    if not points:
                        continue
                    x, y = zip(*points)
                    # Only one panel is labelled: matplot2tikz emits one legend
                    # entry per labelled artist and per axis.
                    label = (f"{method}, {PROTOCOL_NAME[protocol]}"
                             if row == len(scenes) - 1 and column == 0 else None)
                    axis.plot(x, y, PROTOCOL_STYLE[protocol], marker="o",
                              markersize=2.5, linewidth=1.0,
                              color=colours.get(method), label=label)
            if row == len(scenes) - 1:
                axis.set_xlabel(r"$n$ par classe")
            axis.set_title(f"{_short(scene)} : {score}", fontsize=8)
            axis.tick_params(labelsize=7)
            axis.grid(True, alpha=0.3)
    # Below the bottom-left panel, as an axis legend: matplot2tikz drops
    # figure legends.
    axes[-1, 0].legend(
        loc="upper left", bbox_to_anchor=(0.0, -0.32), ncol=4,
        frameon=False, fontsize=7,
    )
    figure.tight_layout()
    return figure
