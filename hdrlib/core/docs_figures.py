"""Shared helpers for the qanat ``add_to_docs`` actions.

Each action turns one run into a Plotly JSON under ``docs/docs/assets/data/``,
named ``{experiment}[.{label}].json``, with a ``.source.txt`` sidecar that
records which file of which run it was drawn from. The docs generator embeds
every such JSON in the experiment page.

Typical action::

    args = docs_parser(__doc__).parse_args()
    run_dir, name = resolve_run(args)
    fig = go.Figure()
    fig.add_trace(line(x, y, "offline", PALETTE[0]))
    style(fig, xaxis=axis("T", log=True), yaxis=axis("P<sub>D</sub>"))
    export(fig, name, args.label, source=npz_path)
"""

from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path

import numpy as np

from hdrlib.core.plotly_style import (
    AXIS_LINE, BG, FONT_MONO, FONT_SANS, GRID, INK2, MUTED, C_OFF, C_ON,  # noqa: F401 (MUTED re-exported)
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "docs" / "docs" / "assets" / "data"

# Offline / online first, then distinct hues for further curves.
PALETTE = [C_OFF, C_ON, "#6b8e4e", "#8c5a8c", "#c49a2c", "#3f7f7a",
           "#a04a4a", "#5c4a35", "#7a8fa6", "#b07a5a"]

TICK_FONT = dict(family=FONT_MONO, size=12, color=MUTED)
TITLE_FONT = dict(family=FONT_SANS, size=13, color=INK2)


def docs_parser(description: str | None) -> argparse.ArgumentParser:
    """The arguments every add_to_docs action takes."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--storage_path", required=True,
                   help="Run directory injected by qanat.")
    p.add_argument("--name", default=None,
                   help="Experiment name. Defaults to the parent of storage_path.")
    p.add_argument("--label", default=None,
                   help="Output {name}.{label}.json instead of {name}.json.")
    return p


def resolve_run(args) -> tuple[Path, str]:
    run_dir = Path(args.storage_path)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    return run_dir, args.name or run_dir.parent.name


def find_npz(run_dir: Path, required: set[str]) -> Path | None:
    """Newest .npz in the run directory holding all the required keys."""
    for p in sorted(run_dir.glob("*.npz"), key=lambda q: q.stat().st_mtime,
                    reverse=True):
        with np.load(p) as d:
            if required <= set(d.files):
                return p
    return None


def axis(title: str, log: bool = False, **kw) -> dict:
    a = dict(
        title=dict(text=title, font=TITLE_FONT, standoff=12),
        type="log" if log else "linear",
        tickfont=TICK_FONT,
        ticks="outside", ticklen=5, tickwidth=1, tickcolor=AXIS_LINE,
        linecolor=AXIS_LINE, linewidth=1, showline=True, mirror=False,
        showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
    )
    a.update(kw)
    return a


def line(x, y, name: str, color: str, dash: str = "solid", width: float = 2.0,
         markers: bool = False, hover_x: str = "x", **kw):
    import plotly.graph_objects as go
    return go.Scatter(
        x=np.asarray(x).tolist(), y=np.asarray(y).tolist(),
        mode="lines+markers" if markers else "lines",
        name=name, line=dict(color=color, width=width, dash=dash),
        marker=dict(size=5, color=color),
        hovertemplate=f"<b>{name}</b><br>{hover_x} = %{{x}}<br>%{{y:.4g}}<extra></extra>",
        **kw,
    )


def style(fig, height: int = 420, legend: dict | None = None, **axes) -> None:
    """House layout; ``axes`` are xaxis=, yaxis=, xaxis2=... dicts from axis()."""
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        margin=dict(t=40, r=30, b=60, l=70), dragmode="pan",
        font=dict(family=FONT_SANS, size=13, color=INK2),
        legend=legend or dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                              font=dict(family=FONT_SANS, size=12, color=INK2)),
        **axes,
    )
    fig.update_annotations(font=dict(family=FONT_SANS, size=13, color=INK2))


def png_data_uri(rgb: np.ndarray) -> str:
    """uint8 (H, W, 3) array → data URI, to place a map in a go.Image."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def export(fig, name: str, label: str | None, source: Path) -> Path:
    stem = f"{name}.{label}" if label else name
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / f"{stem}.json"
    out.write_text(fig.to_json())
    src = Path(source).resolve()
    # Relative to the repository: this file is published with the site.
    src = src.relative_to(REPO_ROOT) if src.is_relative_to(REPO_ROOT) else src
    (DATA_DIR / f"{stem}.source.txt").write_text(f"{src}\n")
    print(f"Written {out.relative_to(REPO_ROOT)}  (from {source})")
    return out
