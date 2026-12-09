#!/usr/bin/env python
"""Qanat action: redraw the MDM figure (mdm.pdf, mdm.tex) from scores.json."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdm_figure import draw  # noqa: E402
from hdrlib.core.exporter import save_tikz  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--storage_path", required=True,
    help="Run directory injected by qanat.")
parser.add_argument("--axis_width", default="0.30\\textwidth")
parser.add_argument("--axis_height", default="4.0cm")
args = parser.parse_args()

storage = Path(args.storage_path)
results = json.loads((storage / "scores.json").read_text())
figure = draw(results)
figure.savefig(storage / "mdm.pdf", bbox_inches="tight")
save_tikz(storage / "mdm.tex", axis_width=args.axis_width,
          axis_height=args.axis_height)
print(f"Redrawn {storage / 'mdm.pdf'} and mdm.tex")
